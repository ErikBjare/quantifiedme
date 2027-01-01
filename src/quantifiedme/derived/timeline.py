"""
What you were doing at every moment: sleep, workouts and screen time as one
timeline of intervals that don't overlap.

The other derived modules aggregate per day, which hides when things happened.
This one keeps the start and end of everything, for plots with a row per day.

States, highest priority first (where two overlap, the first wins):

- ``sleep``: Whoop, naps included. Above screen time, because a film that plays
  on after you fall asleep counts as use in ActivityWatch.
- ``workout``: Whoop, with the sport as detail.
- ``work``: desktop time in the ``Work`` category.
- ``screen``: all other desktop time (and consoles).
- ``phone``: Android.

Time without an interval is time no source knows anything about: away from every
screen, or a device that hasn't synced.
"""

import json
import logging
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click
import pandas as pd
from aw_client import ActivityWatchClient
from aw_core import Event
from aw_research.util import get_week_start

from ..cache import cache_dir
from ..load import whoop
from . import screentime as st

logger = logging.getLogger(__name__)

COLUMNS = ["start", "end", "state", "detail"]
WORK_CATEGORY = "Work"

# Two intervals of the same state closer than this are one.
JOIN_GAP = timedelta(seconds=60)

# Bump when what ends up in the cache changes.
CACHE_VERSION = 2


def _event(start: datetime, end: datetime, state: str, detail: str = "") -> Event:
    return Event(
        timestamp=start, duration=end - start, data={"state": state, "detail": detail}
    )


def _end(e: Event) -> datetime:
    return e.timestamp + e.duration


def join_neighbours(events: Iterable[Event], gap: timedelta = JOIN_GAP) -> list[Event]:
    """Join consecutive events with the same data that are at most ``gap`` apart.

    Takes events that don't overlap, and never joins across an event in between.
    """
    out: list[Event] = []
    for e in sorted(events, key=lambda e: e.timestamp):
        if out and out[-1].data == e.data and e.timestamp - _end(out[-1]) <= gap:
            out[-1].duration = max(_end(out[-1]), _end(e)) - out[-1].timestamp
        else:
            out.append(Event(timestamp=e.timestamp, duration=e.duration, data=e.data))
    return out


def clip(events: Iterable[Event], since: datetime, until: datetime) -> list[Event]:
    """The parts of the events between ``since`` and ``until``."""
    cut = ((max(e.timestamp, since), min(_end(e), until), e.data) for e in events)
    return [Event(timestamp=a, duration=b - a, data=d) for a, b, d in cut if a < b]


def fill_gaps(taken: list[Event], layer: Iterable[Event]) -> list[Event]:
    """``taken`` plus the parts of ``layer`` that fall where nothing is taken.

    ``taken`` must be in order and free of overlap. ``layer`` need not be: where
    its own events overlap, the one that started first wins. (aw-core's
    ``union_no_overlap`` leaves overlaps behind before 0.6.0.)
    """
    out = list(taken)
    first = 0
    done = datetime.min.replace(tzinfo=timezone.utc)
    for e in sorted(layer, key=lambda e: e.timestamp):
        start, end = max(e.timestamp, done), _end(e)
        done = max(done, end)
        while first < len(taken) and _end(taken[first]) <= start:
            first += 1
        i = first
        while start < end:
            free_until = min(end, taken[i].timestamp) if i < len(taken) else end
            if start < free_until:
                out.append(Event(timestamp=start, duration=free_until - start, data=e.data))  # fmt: skip
            if i == len(taken):
                break
            start = max(start, _end(taken[i]))
            i += 1
    return sorted(out, key=lambda e: e.timestamp)


def combine(layers: list[list[Event]], gap: timedelta = JOIN_GAP) -> list[Event]:
    """One timeline out of several, where an earlier layer hides the later ones."""
    combined: list[Event] = []
    for layer in layers:
        combined = fill_gaps(combined, layer)
    return join_neighbours(combined, gap)


def screen_state(e: Event, mobile_hosts: set[str | None]) -> str:
    """The state of a classified screen time event."""
    if e.data.get("$hostname") in mobile_hosts:
        return "phone"
    top = e.data["$category_hierarchy"].split("->")[0].strip()
    return "work" if top == WORK_CATEGORY else "screen"


def by_state(classified: list[Event], mobile_hosts: set[str | None]) -> list[Event]:
    """Classified events of all devices as one timeline, by the priority of the states."""
    layers: dict[str, list[Event]] = {"work": [], "screen": [], "phone": []}
    for e in classified:
        state = screen_state(e, mobile_hosts)
        layers[state].append(_event(e.timestamp, _end(e), state))
    return combine(list(layers.values()))


def _load_screen_events(
    since: datetime, now: datetime, awc: ActivityWatchClient | None = None
) -> list[Event]:
    """Desktop and phone time as joined intervals, cached per week.

    Uses the weeks and the freshness rules of ``load_screentime_daily_df``: a
    week is settled once it was fetched a grace period after it ended, since
    other devices sync late.
    """
    config = st.load_config()
    awc = awc or st._get_aw_client(False)
    rules = st.load_category_rules()
    buckets = awc.get_buckets()
    hosts = st._discover_aw_hosts(awc, config)
    hosts_sig = sorted(json.dumps(h) for h in hosts)
    mobile = {h[1] for h in hosts if h[0] == "android"}
    last_updated = {h: st._host_last_updated(buckets, h) for h in hosts}

    key = st.screentime_cache_key(["activitywatch"], awc=awc, rules=rules)
    path = cache_dir / f"timeline-{key}.json.gz"
    weeks: dict[str, dict] = {}
    if path.exists():
        cached = st._read_json_gzip(path)
        if cached.get("version") == CACHE_VERSION and cached.get("hosts") == hosts_sig:
            weeks = cached["weeks"]

    events: list[Event] = []
    fetched = False
    start = get_week_start(since)
    while start < now:
        week_end = start + timedelta(days=7)
        end = min(week_end, now)
        wk = start.date().isoformat()
        entry = weeks.get(wk)
        if entry is None or not st._week_is_fresh(entry, week_end, now):
            # One host at a time: given several, the loader settles overlaps by
            # the order of the hosts, and a film on one would hide work on another.
            raw = [
                e
                for host in hosts
                for e in st._load_activitywatch_range(
                    awc, [host], last_updated, start, end, use_joblib=False
                )
            ]
            joined = by_state(st.classify(raw, True, rules) if raw else [], mobile)
            entry = weeks[wk] = {
                "fetched_at": now.isoformat(),
                "complete": week_end <= now,
                "intervals": [
                    [e.timestamp.timestamp(), _end(e).timestamp(), e.data["state"]]
                    for e in joined
                ],
            }
            fetched = True
        events += [
            _event(
                datetime.fromtimestamp(a, timezone.utc),
                datetime.fromtimestamp(b, timezone.utc),
                state,
            )
            for a, b, state in entry["intervals"]
        ]
        start = week_end

    if fetched:
        st._write_json_atomic(
            path, {"version": CACHE_VERSION, "hosts": hosts_sig, "weeks": weeks}
        )
        for stale in cache_dir.glob("timeline-*.json.gz"):
            if stale != path:
                stale.unlink(missing_ok=True)
    return events


def _whoop_events(since: datetime, now: datetime, fetch: bool) -> list[list[Event]]:
    """Sleep and workouts as layers, the part of them between ``since`` and ``now``."""
    sleep = whoop.load_sleep_intervals_df(fetch=fetch)
    workouts = whoop.load_workouts_df(fetch=fetch)
    layers = []
    for df, state, details in (
        (sleep, "sleep", ["nap" if nap else "" for nap in sleep["nap"]]),
        (workouts, "workout", [str(a or "") for a in workouts["activity"]]),
    ):
        rows = zip(df["start"], df["end"], details, strict=True)
        events = (
            _event(start.to_pydatetime(), end.to_pydatetime(), state, detail)
            for start, end, detail in rows
        )
        layers.append(clip(events, since, now))
    return layers


def load_timeline_df(
    since: datetime | None = None,
    fetch: bool = True,
    awc: ActivityWatchClient | None = None,
) -> pd.DataFrame:
    """The timeline as a dataframe with ``start``, ``end``, ``state`` and ``detail``.

    Rows are in order and don't overlap. ``fetch=False`` uses Whoop data that is
    already cached (see :func:`quantifiedme.load.whoop_api.fetch_collection`).
    """
    now = datetime.now(tz=timezone.utc)
    since = (since or now - timedelta(days=90)).astimezone(timezone.utc)
    layers = [
        *_whoop_events(since, now, fetch),
        clip(_load_screen_events(since, now, awc), since, now),
    ]
    return pd.DataFrame(
        [
            (e.timestamp, _end(e), e.data["state"], e.data["detail"])
            for e in combine(layers)
        ],
        columns=COLUMNS,
    )


@click.command()
@click.option("--days", default=90, show_default=True, help="How far back to go")
@click.option(
    "--json",
    "json_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write [start, end, state, detail] rows (unix seconds) to this file",
)
@click.option(
    "--fetch/--no-fetch", default=True, help="Fetch from Whoop, or only use its cache"
)
def timeline(days: int, json_path: Path | None, fetch: bool):
    """Sleep, workouts and screen time as one timeline"""
    since = datetime.now(tz=timezone.utc) - timedelta(days=days)
    df = load_timeline_df(since, fetch=fetch)
    if json_path:
        rows = [
            [round(a.timestamp()), round(b.timestamp()), state, detail]
            for a, b, state, detail in df.itertuples(index=False)
        ]
        json_path.write_text(json.dumps(rows, separators=(",", ":")))
        return
    if df.empty:
        print(f"Nothing recorded in the last {days} days")
        return
    hours = (df["end"] - df["start"]).dt.total_seconds() / 3600
    print(f"{len(df)} intervals, hours per day on average:")
    print((hours.groupby(df["state"]).sum() / days).round(1).to_string())
