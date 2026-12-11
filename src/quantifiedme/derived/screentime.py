import gzip
import hashlib
import json
import logging
import os
import pickle
import tempfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import aw_research.classify
import click
import pandas as pd
from aw_client import ActivityWatchClient
from aw_core import Event
from aw_research.util import (
    get_week_start,
    split_event_on_time,
    split_into_weeks,
    verify_no_overlap,
)
from aw_transform.union_no_overlap import union_no_overlap

from ..cache import cache_dir, files_fingerprint, memory
from ..config import _get_config_path, load_config
from ..load import activitywatch as aw_load
from ..load.activitywatch import discover_hosts, load_events_host
from ..load.activitywatch import load_events as load_events_activitywatch
from ..load.activitywatch_fake import create_fake_events
from ..load.smartertime import load_events as load_events_smartertime

logger = logging.getLogger(__name__)


# Category rules, as given to aw_research.classify._init_classes: either
# {"new_classes": [(regex, tag, parent_tag), ...]} or {"filename": path}.
CategoryRules = dict


# Bump when the loader changes what ends up in the screentime event cache, so
# existing caches are not reused.
CACHE_VERSION = 1

# How long cached screentime events are reused before being fetched again.
CACHE_TTL = timedelta(days=1)

# Incremental daily-aggregate cache constants (used by load_screentime_daily_df).
DAILY_CACHE_VERSION = 1
RECENT_CACHE_TTL = timedelta(hours=1)
LATE_SYNC_GRACE = timedelta(days=7)

# Cache file names used before the cache was keyed.
_LEGACY_CACHE_FILES = ("events.pickle", "events_fast.pickle")


def _cache_file(fast: bool, key: str) -> Path:
    return cache_dir / f"events-{'fast' if fast else 'full'}-{key}.pickle"


def _daily_cache_file(key: str) -> Path:
    return cache_dir / f"screentime-daily-{key}.json.gz"


def _get_aw_client(testing: bool) -> ActivityWatchClient:
    config = load_config(use_example=testing)
    sec_aw = config["data"].get("activitywatch", {})
    port = sec_aw.get("port", 5600 if not testing else 5666)
    return ActivityWatchClient(port=port, testing=testing)


DatasourceType = Literal["activitywatch", "smartertime_buckets", "fake", "toggl"]


def load_screentime(
    since: datetime | None = None,
    datasources: list[DatasourceType] | None = None,
    hostnames: list[str] | None = None,
    personal: bool = True,
    cache: bool = True,
    awc: ActivityWatchClient | None = None,
) -> list[Event]:
    """Load screentime events from all datasources, categorized."""
    events = _load_screentime_raw(since, datasources, hostnames, personal, cache, awc)
    return classify(events, personal)


def _resolve_datasources(
    config, datasources: list[DatasourceType] | None
) -> list[DatasourceType]:
    """Auto-detect datasources from config if not specified, and validate them."""
    if datasources is None:
        datasources = []
        if "activitywatch" in config["data"]:
            datasources.append("activitywatch")
        if "smartertime_buckets" in config["data"]:
            datasources.append("smartertime_buckets")

    for source in datasources:
        assert source in [
            "activitywatch",
            "smartertime_buckets",
            "fake",
            "toggl",
        ], f"Invalid source: {source}"
    return datasources


def _load_screentime_raw(
    since: datetime | None = None,
    datasources: list[DatasourceType] | None = None,
    hostnames: list[str] | None = None,
    personal: bool = True,
    cache: bool = True,
    awc: ActivityWatchClient | None = None,
) -> list[Event]:
    """Load screentime events from all datasources, not yet categorized."""
    config = load_config(use_example=not personal)

    now = datetime.now(tz=timezone.utc)
    if since is None:
        since = now - timedelta(days=365)
    else:
        assert since.tzinfo

    # The below code does caching using joblib, setting cache=False clears the cache.
    if not cache:
        memory.clear()

    datasources = _resolve_datasources(config, datasources)

    events: list[Event] = []

    if "activitywatch" in datasources:
        if awc is None:
            awc = _get_aw_client(not personal)
        events = _join_events(
            events,
            _load_activitywatch(awc, config, since, now, hostnames),
            "activitywatch",
        )

    if "smartertime_buckets" in datasources:
        events_smartertime = load_events_smartertime(since)
        events = _join_events(events, events_smartertime, "smartertime")

    # if "toggl" in datasources:
    #    events_toggl = load_toggl(since, now)
    #    events = _join_events(events, events_toggl, "toggl")

    if "fake" in datasources:
        events_fake = list(create_fake_events(start=since, end=now))
        events = _join_events(events, events_fake, "fake")

    # Verify that no events are older than `since`
    print(f"Query start: {since}")
    print(f"Events start: {events[0].timestamp}")
    assert all(since <= e.timestamp for e in events)

    # Verify that no events take place in the future
    # FIXME: Doesn't work with fake data, atm
    if "fake" not in datasources:
        assert all(e.timestamp + e.duration <= now for e in events)

    # Verify that no events overlap
    verify_no_overlap(events)

    return events


def _discover_aw_hosts(
    awc: ActivityWatchClient, config, hostnames: list[str] | None = None
) -> list:
    """The ActivityWatch hosts to load, per the ``[data.activitywatch]`` settings."""
    sec_aw = config["data"].get("activitywatch", {})
    return discover_hosts(
        awc.get_buckets(),
        hostnames=hostnames or sec_aw.get("hostnames") or None,
        exclude=sec_aw.get("exclude_hostnames", []),
        include_mobile=sec_aw.get("include_mobile", True),
    )


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _host_last_updated(buckets: dict, host: tuple) -> datetime | None:
    """Latest `last_updated` timestamp for a host's primary bucket, or None if unknown."""
    bid = host[2]
    b = buckets.get(bid)
    if not isinstance(b, dict):
        return None
    return _parse_iso_utc(b.get("last_updated"))


def _load_activitywatch_range(
    awc: ActivityWatchClient,
    hosts: list,
    host_last_updated: dict[tuple, datetime | None],
    dtstart: datetime,
    dtend: datetime,
    *,
    use_joblib: bool = True,
) -> list[Event]:
    """Load and join ActivityWatch events across all active hosts for one time range."""
    events: list[Event] = []
    skip_cutoff = dtstart - timedelta(days=1)
    for host in hosts:
        lu = host_last_updated.get(host)
        if lu is not None and lu < skip_cutoff:
            continue
        hostname = host[1]
        if aw_load.HAS_MULTIDEVICE:
            fn = load_events_host if use_joblib else load_events_host.func
            events_aw = fn(awc, host, since=dtstart, end=dtend)
        else:
            fn = (
                load_events_activitywatch
                if use_joblib
                else load_events_activitywatch.func
            )
            events_aw = fn(awc, hostname, since=dtstart, end=dtend)
        if not events_aw:
            continue
        for e in events_aw:
            e.data["$hostname"] = hostname
            e.data["$source"] = "activitywatch"
        events = _join_events(events, events_aw, f"activitywatch {hostname}")
    return events


def _load_activitywatch(
    awc: ActivityWatchClient,
    config,
    since: datetime,
    now: datetime,
    hostnames: list[str] | None = None,
) -> list[Event]:
    """Load events from all ActivityWatch hosts, combined without overlap.

    Hosts are discovered from bucket metadata (including buckets synced with
    aw-sync), so new devices are picked up automatically. Config options in
    ``[data.activitywatch]``:

    - ``hostnames``: only use these hosts, in this priority order (optional)
    - ``exclude_hostnames``: hosts to skip (optional)
    - ``include_mobile``: include Android devices (default: true, needs
      aw-client with multidevice support)

    Where hosts overlap in time, the earlier (higher priority) host wins.
    """
    buckets = awc.get_buckets()
    sec_aw = config["data"].get("activitywatch", {})
    hosts = discover_hosts(
        buckets,
        hostnames=hostnames or sec_aw.get("hostnames") or None,
        exclude=sec_aw.get("exclude_hostnames", []),
        include_mobile=sec_aw.get("include_mobile", True),
    )
    logger.info(f"ActivityWatch hosts (in priority order): {[h[1] for h in hosts]}")

    # Split up into weeks, to take advantage of caching
    # TODO: Split up into whole days
    # One query per host, combined here in priority order (first host wins
    # where hosts overlap), so each event keeps its $hostname.
    host_lu = {h: _host_last_updated(buckets, h) for h in hosts}
    events: list[Event] = []
    for host in hosts:
        hostname = host[1]
        lu = host_lu.get(host)
        logger.info(f"Getting events for {hostname}...")
        events_aw: list[Event] = []
        for dtstart, dtend in split_into_weeks(since, now):
            if lu is not None and lu < dtstart - timedelta(days=1):
                continue
            if aw_load.HAS_MULTIDEVICE:
                events_aw += load_events_host(awc, host, since=dtstart, end=dtend)
            else:
                # aw-client without multidevice support: aw-research query
                events_aw += load_events_activitywatch(
                    awc, hostname, since=dtstart, end=dtend
                )
            logger.debug(f"{len(events_aw)} events retreived")
        for e in events_aw:
            e.data["$hostname"] = hostname
            e.data["$source"] = "activitywatch"
        events = _join_events(events, events_aw, f"activitywatch {hostname}")
    return events


def screentime_cache_key(
    datasources: list[DatasourceType] | None = None,
    hostnames: list[str] | None = None,
    personal: bool = True,
    awc: ActivityWatchClient | None = None,
    rules: CategoryRules | None = None,
) -> str:
    """Key for the screentime event cache.

    Covers the configuration that changes the cached (categorized) events: the
    category rules, the datasources, the ActivityWatch host settings, and
    :data:`CACHE_VERSION`. The discovered hosts are checked separately (see
    :func:`_discover_hosts_for_cache`), so a fresh cache still works offline.
    """
    config = load_config(use_example=not personal)
    datasources = _resolve_datasources(config, datasources)
    sec_aw = config["data"].get("activitywatch", {})
    if rules is None:
        rules = load_category_rules(personal)
    parts: dict = {
        "version": CACHE_VERSION,
        "categories": _category_rules_fingerprint(rules),
        "personal": personal,
        "datasources": sorted(datasources),
        "hostnames": hostnames,
        "activitywatch": {
            k: sec_aw.get(k)
            for k in ("port", "hostnames", "exclude_hostnames", "include_mobile")
        },
    }
    if "smartertime_buckets" in datasources:
        st_cfg = config["data"]["smartertime_buckets"]
        parts["smartertime_buckets"] = st_cfg
        st_paths = [
            Path(p).expanduser()
            for p in st_cfg.values()
            if Path(p).expanduser().exists()
        ]
        if st_paths:
            parts["smartertime_fingerprint"] = files_fingerprint(st_paths)
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _discover_hosts_for_cache(
    datasources: list[DatasourceType] | None,
    hostnames: list[str] | None,
    personal: bool,
    awc: ActivityWatchClient | None,
) -> list[str] | None:
    """The ActivityWatch hosts a load would use, or None if unknown.

    Stored with the cache, so a newly discovered device invalidates it. None if
    ActivityWatch isn't a datasource or aw-server can't be reached (then a fresh
    cache is reused as is).
    """
    config = load_config(use_example=not personal)
    if "activitywatch" not in _resolve_datasources(config, datasources):
        return None
    try:
        hosts = _discover_aw_hosts(
            awc or _get_aw_client(not personal), config, hostnames
        )
    except Exception as e:
        logger.warning(f"Failed to discover ActivityWatch hosts: {e}")
        return None
    # sorted: discovery orders hosts by most recent activity, which changes
    # whenever another device is used
    return sorted(json.dumps(h) for h in hosts)


def _read_cache(
    path: Path, since: datetime, hosts: list[str] | None
) -> list[Event] | None:
    """Return the cached events if fresh, covering `since`, and for the same hosts."""
    if not path.exists():
        return None
    if datetime.now() - datetime.fromtimestamp(path.stat().st_mtime) > CACHE_TTL:
        return None
    with open(path, "rb") as f:
        cached = pickle.load(f)
    if cached["since"] > since:
        return None
    # hosts unknown now (aw-server unreachable): reuse. Unknown when cached: miss.
    if hosts is not None and cached["hosts"] != hosts:
        return None
    print(f"Loading from cache: {path}")
    return cached["events"]


def _cleanup_cache(fast: bool, keep: Path) -> None:
    """Remove cache files written under other keys (and pre-key legacy files)."""
    mode = "fast" if fast else "full"
    stale = [p for p in cache_dir.glob(f"events-{mode}-*.pickle") if p != keep]
    stale += [cache_dir / name for name in _LEGACY_CACHE_FILES]
    for p in stale:
        if p.exists():
            logger.info(f"Removing stale screentime cache: {p}")
            p.unlink()


def load_screentime_cached(
    since: datetime | None = None, fast=False, **kwargs
) -> list[Event]:
    """Like :func:`load_screentime`, but reuses events cached within the last day.

    The cache holds categorized events, keyed by :func:`screentime_cache_key` and
    checked against the discovered hosts, so changing the category rules,
    datasources or hosts loads fresh events rather than reusing stale ones. (Categorizing is too slow to redo on every load:
    O(events x rules). Re-fetching is mostly served by the per-week joblib cache
    in ``load.activitywatch``.) ``fast`` loads (a short range, used
    by :func:`load_all_df`) get their own cache file so they don't evict the full
    one, and can be served from a full cache that covers their range.
    """
    personal = kwargs.get("personal", True)
    if since is None:
        since = datetime.now(tz=timezone.utc) - timedelta(days=365)
    rules = load_category_rules(personal)
    key = screentime_cache_key(
        kwargs.get("datasources"),
        kwargs.get("hostnames"),
        personal,
        kwargs.get("awc"),
        rules,
    )
    hosts = _discover_hosts_for_cache(
        kwargs.get("datasources"), kwargs.get("hostnames"), personal, kwargs.get("awc")
    )
    path = _cache_file(fast, key)
    candidates = [path, _cache_file(False, key)] if fast else [path]
    for candidate in candidates:
        events = _read_cache(candidate, since, hosts)
        if events is not None:
            return [e for e in events if e.timestamp >= since]

    events = classify(_load_screentime_raw(since=since, **kwargs), personal, rules)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # write to a unique temp file and rename, so concurrent loads can't corrupt it
    fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump({"since": since, "hosts": hosts, "events": events}, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    _cleanup_cache(fast, keep=path)
    return events


def _join_events(
    old_events: list[Event], new_events: list[Event], source: str
) -> list[Event]:
    if not new_events:
        logger.info(f"No events found from {source}, continuing...")
        return old_events

    logger.info(f"Fetch from {source} complete, joining with the rest...")

    event_first = min(new_events, key=lambda e: e.timestamp)
    event_last = max(new_events, key=lambda e: e.timestamp)
    logger.info(f"  Count: {len(new_events)}")
    logger.info(f"  Start: {event_first.timestamp}")
    logger.info(f"  End:   {event_last.timestamp}")
    verify_no_overlap(new_events)
    events = union_no_overlap(old_events, new_events)
    verify_no_overlap(events)
    return events


# Config value for `[data] categories` that selects the aw-server category rules.
SERVER_CATEGORIES = "server"

# Regex that never matches, for categories whose rule type is "none" (pure parents).
_NEVER_MATCH = "(?!)"


def _category_tags(names: list[list[str]]) -> dict[tuple[str, ...], str]:
    """Pick a unique tag for each category path.

    aw_research identifies categories by a single name, while aw-server categories
    are paths (e.g. ["Media", "Games"] and ["P", "Games"]). The tag is the leaf name
    when that is unambiguous, otherwise the shortest path suffix that is unique,
    joined with ">" (e.g. "Media>Games"). Surrounding double quotes are stripped
    (the web UI allows names like '"Social"').
    """
    paths = [tuple(n.strip('"') for n in name) for name in names]
    tags: dict[tuple[str, ...], str] = {}
    used: set[str] = set()
    # sorted, so tags don't depend on the order of rules in the server settings
    for orig, path in sorted(zip(names, paths, strict=True), key=lambda x: x[1]):
        tag = None
        for n in range(1, len(path) + 1):
            # compare the joined strings, since names may themselves contain ">"
            cand = ">".join(path[-n:])
            if cand not in used and sum(">".join(p[-n:]) == cand for p in paths) == 1:
                tag = cand
                break
        if tag is None:
            tag = ">".join(path)
            i = 2
            while f"{tag}#{i}" in used or tag in used:
                tag = f"{'>'.join(path)}#{i}"
                i += 1
        used.add(tag)
        tags[tuple(orig)] = tag
    return tags


def server_classes_to_aw_research(
    classes: list[tuple[list[str], dict]],
) -> list[tuple[str, str, str | None]]:
    """Convert aw-server categories to aw_research's (regex, tag, parent_tag) tuples.

    Missing parents are added, `ignore_case` becomes an inline `(?i)` flag, and
    categories without a regex get a never-matching one so they still register as
    parents.
    """
    rules = {tuple(name): rule for name, rule in classes}
    for name in list(rules):
        for n in range(1, len(name)):
            rules.setdefault(name[:n], {"type": "none"})

    tags = _category_tags([list(name) for name in rules])
    result: list[tuple[str, str, str | None]] = []
    for name, rule in rules.items():
        if name == ("Uncategorized",):
            continue
        regex = rule.get("regex") if rule.get("type") == "regex" else None
        if regex and rule.get("ignore_case"):
            regex = f"(?i){regex}"
        parent = tags[name[:-1]] if len(name) > 1 else None
        result.append((regex or _NEVER_MATCH, tags[name], parent))
    return result


def load_server_classes(testing: bool = False) -> list[tuple[list[str], dict]]:
    """Fetch the category rules configured in aw-server (the same ones the web UI uses)."""
    awc = _get_aw_client(testing)
    try:
        classes = awc.get_setting("classes")
    except Exception as e:
        classes = None
        logger.warning(f"Failed to get categories from aw-server: {e}")
    if not classes:
        from aw_client.classes import default_classes

        logger.warning("No categories set in aw-server, using the default categories")
        return default_classes
    return [(c["name"], c["rule"]) for c in classes]


def load_category_rules(personal: bool = True) -> CategoryRules:
    """Load the category rules selected by `[data] categories` in the config.

    "server" (or unset) uses the categories configured in aw-server, anything
    else is a path to a categories file in aw_research's TOML or CSV format
    (relative paths are relative to the config file).
    """
    config = load_config(use_example=not personal)
    categories = config["data"].get("categories", SERVER_CATEGORIES)
    if categories == SERVER_CATEGORIES:
        classes = server_classes_to_aw_research(load_server_classes(not personal))
        return {"new_classes": classes}
    categories_path = Path(categories).expanduser()
    if not categories_path.is_absolute():
        categories_path = (
            _get_config_path(use_example=not personal).parent / categories_path
        )
    return {"filename": str(categories_path)}


def _category_rules_fingerprint(rules: CategoryRules) -> str:
    """Hash of the effective category rules (a file's contents, not just its path)."""
    if "filename" in rules:
        path = Path(rules["filename"])
        content = path.read_bytes() if path.exists() else b""
        blob = rules["filename"].encode() + b"\0" + content
    else:
        blob = json.dumps(rules["new_classes"]).encode()
    return hashlib.sha256(blob).hexdigest()


def classify(
    events: list[Event], personal: bool, rules: CategoryRules | None = None
) -> list[Event]:
    """Categorize events, using the aw-server category rules by default.

    See :func:`load_category_rules` for how the rules are selected.
    """
    if rules is None:
        rules = load_category_rules(personal)
    aw_research.classify._init_classes(**rules)
    return aw_research.classify.classify(events)


def _write_json_atomic(path: Path, payload: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with (
            os.fdopen(fd, "wb") as raw_f,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=6) as gz,
        ):
            gz.write(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json_gzip(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _aggregate_events_by_day(events: list[Event]) -> dict[str, dict]:
    """Summarize classified events into {iso_date: {'all_s': float, 'cats': {cat: hours}}}."""
    all_s: dict[date, float] = defaultdict(float)
    cats: dict[date, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for e in events:
        d = e.timestamp.date()
        secs = e.duration.total_seconds()
        all_s[d] += secs
        hours = secs / 3600.0
        path = e.data.get("$category_path")
        if path is None:
            path = [c.strip() for c in e.data["$category_hierarchy"].split("->")]
        day_cats = cats[d]
        for cat in set(path):
            day_cats[cat] += hours
    return {
        d.isoformat(): {"all_s": all_s[d], "cats": dict(cats[d])} for d in sorted(all_s)
    }


def _week_is_fresh(
    entry: dict,
    week_end: datetime,
    now: datetime,
) -> bool:
    """Return True if a cached week entry can be reused without re-querying."""
    fetched_at = _parse_iso_utc(entry.get("fetched_at"))
    if fetched_at is None:
        return False
    # Completed weeks cached after the late-sync grace window never change.
    if (
        entry.get("complete")
        and week_end <= now
        and fetched_at >= week_end + LATE_SYNC_GRACE
    ):
        return True
    # In-progress or recently closed weeks refresh periodically.
    return (now - fetched_at) <= RECENT_CACHE_TTL


def _daily_weeks_to_df(
    weeks: dict[str, dict],
    week_keys: list[str],
    since_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Assemble the daily category DataFrame from cached per-week summaries."""
    day_all_s: dict[date, float] = {}
    cat_daily: dict[str, dict[date, float]] = defaultdict(dict)
    for wk in week_keys:
        entry = weeks.get(wk)
        if not entry:
            continue
        for day_str, info in entry.get("days", {}).items():
            d = date.fromisoformat(day_str)
            if d < since_date or d > end_date:
                continue
            day_all_s[d] = day_all_s.get(d, 0.0) + float(info.get("all_s", 0.0))
            for cat, hours in info.get("cats", {}).items():
                cat_daily[cat][d] = cat_daily[cat].get(d, 0.0) + float(hours)

    if not day_all_s:
        return pd.DataFrame(
            columns=["All_cols", "All_events"],
            index=pd.DatetimeIndex([], freq="D"),
        )

    idx = pd.date_range(min(day_all_s), max(day_all_s), freq="D")
    dates = [d.date() for d in idx]
    data = {
        cat: [day_map.get(d, 0.0) for d in dates] for cat, day_map in cat_daily.items()
    }
    df = pd.DataFrame(data, index=idx, dtype=float)
    df["All_cols"] = df.sum(axis=1)
    df["All_events"] = [timedelta(seconds=day_all_s.get(d, 0.0)) for d in dates]
    return df


def load_screentime_daily_df(
    since: datetime | None = None,
    datasources: list[DatasourceType] | None = None,
    hostnames: list[str] | None = None,
    personal: bool = True,
    cache: bool = True,
    awc: ActivityWatchClient | None = None,
    fast: bool = False,
) -> pd.DataFrame:
    """Load the daily categorized screentime DataFrame with incremental weekly caching.

    Processes one UTC week at a time and caches only daily category aggregates
    in a compact JSON file (~1-2 MB for 5 years), avoiding holding millions of
    raw ``Event`` objects in RAM or writing gigabytes of raw-event pickles.
    """
    del fast  # range is controlled by `since`; all ranges share one incremental cache
    config = load_config(use_example=not personal)
    now = datetime.now(tz=timezone.utc)
    if since is None:
        since = now - timedelta(days=365)
    else:
        assert since.tzinfo
        since = since.astimezone(timezone.utc)

    datasources = _resolve_datasources(config, datasources)
    rules = load_category_rules(personal)
    key = screentime_cache_key(datasources, hostnames, personal, awc, rules)
    path = _daily_cache_file(key)

    # Discover AW hosts & bucket metadata once (falls back to cached data if offline)
    buckets: dict = {}
    hosts_specs: list = []
    hosts_sig: list[str] | None = None
    if "activitywatch" in datasources:
        try:
            if awc is None:
                awc = _get_aw_client(not personal)
            buckets = awc.get_buckets()
            sec_aw = config["data"].get("activitywatch", {})
            hosts_specs = discover_hosts(
                buckets,
                hostnames=hostnames or sec_aw.get("hostnames") or None,
                exclude=sec_aw.get("exclude_hostnames", []),
                include_mobile=sec_aw.get("include_mobile", True),
            )
            hosts_sig = sorted(json.dumps(h) for h in hosts_specs)
        except Exception as e:
            logger.warning(f"Failed to discover ActivityWatch hosts: {e}")
            hosts_sig = None

    cached: dict = {}
    if cache and path.exists():
        try:
            raw_cached = _read_json_gzip(path)
            if raw_cached.get("version") == DAILY_CACHE_VERSION and (
                hosts_sig is None or raw_cached.get("hosts") == hosts_sig
            ):
                cached = raw_cached
        except Exception as e:
            logger.warning(f"Ignoring unreadable screentime daily cache {path}: {e}")

    weeks_cache: dict[str, dict] = dict(cached.get("weeks", {}))
    smartertime_empty_after = _parse_iso_utc(cached.get("smartertime_empty_after"))

    # Align to full UTC weeks [Monday 00:00Z, next Monday 00:00Z) so cache keys
    # never bust on current-time microseconds.
    first_week = get_week_start(since)
    week_ranges: list[tuple[str, datetime, datetime]] = []
    cur = first_week
    while cur < now:
        nxt = cur + timedelta(days=7)
        week_ranges.append((cur.date().isoformat(), cur, min(nxt, now)))
        cur = nxt

    todo: list[tuple[str, datetime, datetime]] = []
    for wk, dtstart, dtend in week_ranges:
        entry = weeks_cache.get(wk)
        if (
            not cache
            or entry is None
            or not _week_is_fresh(entry, dtstart + timedelta(days=7), now)
        ):
            todo.append((wk, dtstart, dtend))

    if todo and (hosts_sig is not None or "activitywatch" not in datasources):
        host_lu = {h: _host_last_updated(buckets, h) for h in hosts_specs}
        aw_research.classify._init_classes(**rules)

        # Lazily load SmarterTime only if any uncached week could overlap it.
        # Load all SmarterTime events (since epoch) when overlapping so events
        # starting before min_todo_start whose duration crosses into a todo week
        # still contribute their tail, and smartertime_empty_after reflects the
        # true global max event end timestamp across all configured files.
        smartertime_by_week: dict[str, list[Event]] = defaultdict(list)
        min_todo_start = min(dtstart for _, dtstart, _ in todo)
        todo_weeks = {wk for wk, _, _ in todo}
        if "smartertime_buckets" in datasources and (
            smartertime_empty_after is None or min_todo_start < smartertime_empty_after
        ):
            st_events = load_events_smartertime(
                datetime(1970, 1, 1, tzinfo=timezone.utc)
            )
            if st_events:
                max_st_end = max(
                    ev.timestamp.astimezone(timezone.utc) + ev.duration
                    for ev in st_events
                )
                smartertime_empty_after = max_st_end
                for ev in st_events:
                    ev_end = ev.timestamp.astimezone(timezone.utc) + ev.duration
                    if ev_end <= min_todo_start:
                        continue
                    cur_ev = ev
                    while True:
                        ev_start = cur_ev.timestamp.astimezone(timezone.utc)
                        wk_start = get_week_start(ev_start)
                        wk_end = wk_start + timedelta(days=7)
                        wk_key = wk_start.date().isoformat()
                        if ev_start + cur_ev.duration > wk_end:
                            part, cur_ev = split_event_on_time(cur_ev, wk_end)
                            if wk_key in todo_weeks:
                                smartertime_by_week[wk_key].append(part)
                        else:
                            if wk_key in todo_weeks:
                                smartertime_by_week[wk_key].append(cur_ev)
                            break
            else:
                smartertime_empty_after = datetime(1970, 1, 1, tzinfo=timezone.utc)
            del st_events

        def _flush_cache() -> None:
            payload = {
                "version": DAILY_CACHE_VERSION,
                "hosts": hosts_sig,
                "smartertime_empty_after": (
                    smartertime_empty_after.isoformat()
                    if smartertime_empty_after is not None
                    else None
                ),
                "weeks": weeks_cache,
            }
            _write_json_atomic(path, payload)

        for idx_i, (wk, dtstart, dtend) in enumerate(todo, 1):
            week_events: list[Event] = []
            if "activitywatch" in datasources and awc is not None:
                week_events = _load_activitywatch_range(
                    awc, hosts_specs, host_lu, dtstart, dtend, use_joblib=False
                )
            if "smartertime_buckets" in datasources:
                st_wk = smartertime_by_week.pop(wk, [])
                if st_wk:
                    week_events = _join_events(week_events, st_wk, "smartertime")
            if "fake" in datasources:
                fake_wk = list(create_fake_events(start=dtstart, end=dtend))
                if fake_wk:
                    week_events = _join_events(week_events, fake_wk, "fake")

            if week_events:
                week_events = aw_research.classify.classify(week_events)
                days_agg = _aggregate_events_by_day(week_events)
            else:
                days_agg = {}

            week_full_end = dtstart + timedelta(days=7)
            weeks_cache[wk] = {
                "fetched_at": now.isoformat(),
                "complete": week_full_end <= now,
                "days": days_agg,
            }
            del week_events

            if idx_i % 20 == 0:
                _flush_cache()

        _flush_cache()
        for stale in cache_dir.glob("screentime-daily-*.json*"):
            if stale != path and stale.suffix in (".json", ".gz"):
                stale.unlink(missing_ok=True)

    return _daily_weeks_to_df(
        weeks_cache,
        [wk for wk, _, _ in week_ranges],
        since.date(),
        now.date(),
    )


def load_category_df(events: list[Event]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=["All_cols", "All_events"],
            index=pd.DatetimeIndex([], freq="D"),
        )

    cat_daily: dict[str, dict[date, float]] = defaultdict(lambda: defaultdict(float))
    all_events_daily: dict[date, timedelta] = defaultdict(timedelta)
    min_d: date | None = None
    max_d: date | None = None

    for e in events:
        d = e.timestamp.date()
        if min_d is None or d < min_d:
            min_d = d
        if max_d is None or d > max_d:
            max_d = d
        dur = e.duration
        all_events_daily[d] += dur
        hours = dur.total_seconds() / 3600.0
        path = e.data.get("$category_path")
        if path is None:
            path = [c.strip() for c in e.data["$category_hierarchy"].split("->")]
        for cat in set(path):
            cat_daily[cat][d] += hours

    assert min_d is not None and max_d is not None
    idx = pd.date_range(min_d, max_d, freq="D")
    dates = [d.date() for d in idx]
    data = {
        cat: [day_map.get(d, 0.0) for d in dates] for cat, day_map in cat_daily.items()
    }
    df = pd.DataFrame(data, index=idx, dtype=float)
    df["All_cols"] = df.sum(axis=1)
    df["All_events"] = [all_events_daily.get(d, timedelta(0)) for d in dates]
    return df


@click.command()
@click.option("--csv", is_flag=True, help="Print as CSV")
def screentime(csv: bool):
    """Loads screentime data, and prints total duration."""
    events = load_screentime(
        since=datetime.now(tz=timezone.utc) - timedelta(days=90),
        datasources=["activitywatch"],
        personal=True,
    )
    logger.info(f"Total duration: {sum((e.duration for e in events), timedelta(0))}")

    df = load_category_df(events)
    if csv:
        print(df.to_csv())
    else:
        print(df)


if __name__ == "__main__":
    screentime()
