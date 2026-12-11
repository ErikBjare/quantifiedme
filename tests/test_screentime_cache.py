"""Tests for the screentime event cache (keying and reuse)."""

import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from aw_core import Event

from quantifiedme.derived import screentime


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Isolated cache dir, config, host discovery, loader and classifier."""
    state: dict[str, Any] = {
        "config": {
            "data": {
                "activitywatch": {
                    "port": 5600,
                    "hostnames": None,
                    "exclude_hostnames": [],
                    "include_mobile": True,
                }
            }
        },
        "hosts": [
            ("desktop", "laptop", "w-laptop", "a-laptop", ()),
            ("android", "phone", "a-phone"),
        ],
        "rules": {"new_classes": [("GitHub", "Programming", None)]},
        "loads": 0,
    }

    def load_config(use_example=False):
        return state["config"]

    def load_raw(since=None, **kwargs):
        state["loads"] += 1
        now = datetime.now(tz=timezone.utc)
        return [
            Event(
                timestamp=now - timedelta(days=d, hours=1),
                duration=timedelta(minutes=1),
                data={"title": "GitHub"},
            )
            for d in range(60)
            if now - timedelta(days=d, hours=1) >= since
        ]

    def classify(events, personal, rules=None):
        tags = {
            regex: tag for regex, tag, _ in (rules or state["rules"])["new_classes"]
        }
        for e in events:
            e.data["$tags"] = {tags.get(e.data["title"], "Uncategorized")}
        return events

    monkeypatch.setattr(screentime, "cache_dir", tmp_path)
    monkeypatch.setattr(screentime, "load_config", load_config)
    monkeypatch.setattr(screentime, "_get_aw_client", lambda testing: object())
    monkeypatch.setattr(
        screentime, "_discover_aw_hosts", lambda awc, config, hn: state["hosts"]
    )
    monkeypatch.setattr(screentime, "_load_screentime_raw", load_raw)
    monkeypatch.setattr(screentime, "classify", classify)
    monkeypatch.setattr(screentime, "load_category_rules", lambda p: state["rules"])
    state["dir"] = tmp_path
    return state


def _since(days: int) -> datetime:
    return datetime.now(tz=timezone.utc) - timedelta(days=days)


def test_unchanged_config_reuses_cache(env):
    key = screentime.screentime_cache_key()
    assert screentime.screentime_cache_key() == key
    screentime.load_screentime_cached(since=_since(30))
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 1


@pytest.mark.parametrize(
    "setting,value",
    [
        ("hostnames", ["laptop"]),
        ("exclude_hostnames", ["phone"]),
        ("include_mobile", False),
        ("port", 5666),
    ],
)
def test_host_settings_change_key(env, setting, value):
    key = screentime.screentime_cache_key()
    env["config"]["data"]["activitywatch"][setting] = value
    assert screentime.screentime_cache_key() != key


def test_hostnames_argument_changes_key(env):
    assert screentime.screentime_cache_key() != screentime.screentime_cache_key(
        hostnames=["laptop"]
    )


def test_new_discovered_host_reloads_but_host_order_does_not(env):
    screentime.load_screentime_cached(since=_since(30))
    env["hosts"] = list(reversed(env["hosts"]))
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 1
    env["hosts"] = env["hosts"] + [("desktop", "new", "w-new", "a-new", ())]
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 2


def test_fresh_cache_used_when_server_unreachable(env, monkeypatch):
    screentime.load_screentime_cached(since=_since(30))

    def unreachable(awc, config, hn):
        raise ConnectionError

    monkeypatch.setattr(screentime, "_discover_aw_hosts", unreachable)
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 1


def test_cache_written_without_hosts_is_not_reused_once_known(env, monkeypatch):
    def unreachable(awc, config, hn):
        raise ConnectionError

    with monkeypatch.context() as m:
        m.setattr(screentime, "_discover_aw_hosts", unreachable)
        screentime.load_screentime_cached(since=_since(30))
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 2


def test_cache_version_changes_key(env, monkeypatch):
    key = screentime.screentime_cache_key()
    monkeypatch.setattr(screentime, "CACHE_VERSION", screentime.CACHE_VERSION + 1)
    assert screentime.screentime_cache_key() != key


def test_ruleset_change_changes_key_and_recategorizes(env):
    key = screentime.screentime_cache_key()
    events = screentime.load_screentime_cached(since=_since(30))
    assert events[0].data["$tags"] == {"Programming"}
    env["rules"] = {"new_classes": [("GitHub", "Work", None)]}
    assert screentime.screentime_cache_key() != key
    events = screentime.load_screentime_cached(since=_since(30))
    assert events[0].data["$tags"] == {"Work"}
    assert env["loads"] == 2


def test_rules_file_fingerprint_tracks_contents(tmp_path):
    path = tmp_path / "categories.toml"
    path.write_text('[categories]\nWork = ["GitHub"]\n')
    rules = {"filename": str(path)}
    fp = screentime._category_rules_fingerprint(rules)
    assert screentime._category_rules_fingerprint(rules) == fp
    path.write_text('[categories]\nWork = ["GitLab"]\n')
    assert screentime._category_rules_fingerprint(rules) != fp
    assert screentime._category_rules_fingerprint({"new_classes": []}) != fp


def test_host_change_reloads_and_removes_stale_files(env):
    screentime.load_screentime_cached(since=_since(30))
    (env["dir"] / "events.pickle").write_bytes(b"legacy")
    env["config"]["data"]["activitywatch"]["include_mobile"] = False
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 2
    files = sorted(p.name for p in env["dir"].iterdir())
    assert files == [f"events-full-{screentime.screentime_cache_key()}.pickle"]


def test_since_not_covered_reloads(env):
    screentime.load_screentime_cached(since=_since(10))
    events = screentime.load_screentime_cached(since=_since(10))
    assert env["loads"] == 1
    assert all(e.timestamp >= _since(10) for e in events)
    # even slightly earlier than the cached start is not covered
    screentime.load_screentime_cached(since=_since(10) - timedelta(hours=1))
    assert env["loads"] == 2


def test_fast_is_served_from_full_cache(env):
    screentime.load_screentime_cached(since=_since(30))
    events = screentime.load_screentime_cached(since=_since(10), fast=True)
    assert env["loads"] == 1
    assert events and all(e.timestamp >= _since(10) for e in events)


def test_expired_cache_reloads(env):
    screentime.load_screentime_cached(since=_since(30))
    path = screentime._cache_file(False, screentime.screentime_cache_key())
    old = time.time() - 2 * 24 * 3600
    os.utime(path, (old, old))
    screentime.load_screentime_cached(since=_since(30))
    assert env["loads"] == 2


def test_daily_cache_incremental_and_parity(monkeypatch, tmp_path):
    """load_screentime_daily_df matches load_category_df, caches completed weeks,
    and refreshes only the active/recent weeks on subsequent runs."""
    import json as _json

    import aw_research.classify

    from quantifiedme.load import activitywatch as aw_load

    monkeypatch.setattr(screentime, "cache_dir", tmp_path)
    monkeypatch.setattr(
        screentime,
        "load_config",
        lambda use_example=False: {
            "data": {"activitywatch": {"port": 5600, "include_mobile": True}}
        },
    )
    rules = {
        "new_classes": [
            ("(?!)", "Work", None),
            ("GitHub", "Programming", "Work"),
            ("YouTube", "Media", None),
        ]
    }
    monkeypatch.setattr(screentime, "load_category_rules", lambda p: rules)
    monkeypatch.setattr(aw_load, "HAS_MULTIDEVICE", False)

    now = datetime.now(tz=timezone.utc)
    sample_events = [
        Event(
            timestamp=now - timedelta(days=18, hours=2),
            duration=timedelta(hours=2),
            data={"title": "GitHub", "app": "Browser"},
        ),
        Event(
            timestamp=now - timedelta(days=10, hours=3),
            duration=timedelta(hours=1.5),
            data={"title": "YouTube", "app": "Browser"},
        ),
        Event(
            timestamp=now - timedelta(days=1, hours=1),
            duration=timedelta(hours=3),
            data={"title": "GitHub", "app": "Code"},
        ),
    ]

    class _FakeAWC:
        def get_buckets(self):
            return {
                "aw-watcher-window_laptop": {
                    "type": "currentwindow",
                    "hostname": "laptop",
                    "last_updated": now.isoformat(),
                },
                "aw-watcher-afk_laptop": {
                    "type": "afkstatus",
                    "hostname": "laptop",
                    "last_updated": now.isoformat(),
                },
                "aw-watcher-window_oldbox": {
                    "type": "currentwindow",
                    "hostname": "oldbox",
                    "last_updated": "2022-01-01T00:00:00+00:00",
                },
                "aw-watcher-afk_oldbox": {
                    "type": "afkstatus",
                    "hostname": "oldbox",
                    "last_updated": "2022-01-01T00:00:00+00:00",
                },
            }

    queries: list[tuple[str, datetime, datetime]] = []

    def fake_load_aw(awc, hostname, since, end):
        queries.append((hostname, since, end))
        return [
            Event(timestamp=e.timestamp, duration=e.duration, data=dict(e.data))
            for e in sample_events
            if since <= e.timestamp < end and hostname == "laptop"
        ]

    class _Wrapped:
        func = staticmethod(fake_load_aw)

        def __call__(self, *a, **kw):
            return fake_load_aw(*a, **kw)

    monkeypatch.setattr(screentime, "load_events_activitywatch", _Wrapped())
    monkeypatch.setattr(screentime, "_get_aw_client", lambda testing: _FakeAWC())

    since = now - timedelta(days=20)
    df1 = screentime.load_screentime_daily_df(
        since=since, datasources=["activitywatch"]
    )

    # Dead host `oldbox` (last_updated 2022) must never be queried for 2026 weeks
    assert all(h == "laptop" for h, _, _ in queries)
    first_run_queries = len(queries)
    assert first_run_queries >= 3

    # Verify exact parity against classify + load_category_df
    aw_research.classify._init_classes(new_classes=rules["new_classes"])
    expected = screentime.load_category_df(
        aw_research.classify.classify(
            [
                Event(timestamp=e.timestamp, duration=e.duration, data=dict(e.data))
                for e in sample_events
            ]
        )
    )
    assert df1.index.equals(expected.index)
    for col in ("Work", "Programming", "Media", "All_cols"):
        assert (df1[col] - expected[col]).abs().max() < 1e-9
    assert (df1["All_events"] == expected["All_events"]).all()

    # Second call immediately after: 0 queries (all weeks fresh!)
    df2 = screentime.load_screentime_daily_df(
        since=since, datasources=["activitywatch"]
    )
    assert len(queries) == first_run_queries
    assert df2.equals(df1)

    # Simulate cache aging by 2 hours (> RECENT_CACHE_TTL): completed week (>7d grace)
    # stays cached, only recent/in-progress weeks re-query.
    import gzip as _gzip

    cache_file = next(tmp_path.glob("screentime-daily-*.json.gz"))
    with _gzip.open(cache_file, "rt", encoding="utf-8") as f:
        data = _json.load(f)
    old_ts = (now - timedelta(hours=2)).isoformat()
    for wk_entry in data["weeks"].values():
        wk_entry["fetched_at"] = old_ts
    with _gzip.open(cache_file, "wt", encoding="utf-8") as f:
        _json.dump(data, f)

    df3 = screentime.load_screentime_daily_df(
        since=since, datasources=["activitywatch"]
    )
    requeried = len(queries) - first_run_queries
    assert 1 <= requeried < first_run_queries
    assert df3.equals(df1)


def test_daily_cache_preserves_cross_week_smartertime_tail(monkeypatch, tmp_path):
    """A SmarterTime event crossing a Monday 00:00Z boundary keeps its Monday tail
    even when only the Monday week is later refreshed."""
    import gzip as _gzip
    import json as _json

    import pandas as pd

    monkeypatch.setattr(screentime, "cache_dir", tmp_path)
    monkeypatch.setattr(
        screentime,
        "load_config",
        lambda use_example=False: {
            "data": {"smartertime_buckets": {"phone": str(tmp_path / "st.json")}}
        },
    )
    rules = {"new_classes": [("phone:Chat", "Comms", None)]}
    monkeypatch.setattr(screentime, "load_category_rules", lambda p: rules)

    # Sunday 23:50Z lasting 20m -> 10m on Sunday (week 1), 10m on Monday (week 2)
    now = datetime.now(tz=timezone.utc)
    this_monday = screentime.get_week_start(now)
    sunday_ev = Event(
        timestamp=this_monday - timedelta(minutes=10),
        duration=timedelta(minutes=20),
        data={"app": "phone:Chat", "title": "phone:Chat"},
    )

    def fake_st(since):
        return [
            Event(
                timestamp=sunday_ev.timestamp,
                duration=sunday_ev.duration,
                data=dict(sunday_ev.data),
            )
            for _ in [0]
            if since < sunday_ev.timestamp
        ]

    monkeypatch.setattr(screentime, "load_events_smartertime", fake_st)

    since = this_monday - timedelta(days=10)
    df1 = screentime.load_screentime_daily_df(
        since=since, datasources=["smartertime_buckets"]
    )
    mon_ts = pd.Timestamp(this_monday.date())
    assert pytest.approx(df1.loc[mon_ts, "Comms"], abs=1e-6) == 10 / 60

    # Mark week 1 as permanently fresh, expire only week 2 (current week), and refresh
    cache_file = next(tmp_path.glob("screentime-daily-*.json.gz"))
    with _gzip.open(cache_file, "rt", encoding="utf-8") as f:
        data = _json.load(f)
    wk2 = this_monday.date().isoformat()
    wk1 = (this_monday - timedelta(days=7)).date().isoformat()
    data["weeks"][wk1]["complete"] = True
    data["weeks"][wk1]["fetched_at"] = (this_monday + timedelta(days=10)).isoformat()
    data["weeks"][wk2]["fetched_at"] = (now - timedelta(hours=2)).isoformat()
    with _gzip.open(cache_file, "wt", encoding="utf-8") as f:
        _json.dump(data, f)

    df2 = screentime.load_screentime_daily_df(
        since=since, datasources=["smartertime_buckets"]
    )
    assert pytest.approx(df2.loc[mon_ts, "Comms"], abs=1e-6) == 10 / 60
