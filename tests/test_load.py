import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from aw_core import Event
from qslang import Event as QSEvent
from quantifiedme.config import has_config, load_config
from quantifiedme.derived.all_df import load_all_df
from quantifiedme.derived.screentime import classify, load_category_df, load_screentime
from quantifiedme.load.habitbull import load_df as load_habitbull_df
from quantifiedme.load.location import load_all_dfs
from quantifiedme.load.oura import load_activity_df, load_readiness_df, load_sleep_df
from quantifiedme.load.qslang import _load_df, load_df, to_series
from quantifiedme.load.toggl_ import load_toggl

now = datetime.now(tz=timezone.utc)


@pytest.fixture(scope="session", autouse=True)
def setup():
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.max_columns", None)
    # pd.set_option('display.max_rows', None)


def load_example_events() -> list[Event]:
    events_cached_fast = Path("notebooks/events_fast.pickle")
    if events_cached_fast.exists():
        with events_cached_fast.open("rb") as f:
            events = pickle.load(f)
    else:
        events = [
            Event(timestamp=now, data={"title": "Mozilla Firefox", "app": "Firefox"}),
        ]

    events = classify(events, personal=False)
    return events


def test_load_example_events():
    events = load_example_events()
    assert events


@pytest.mark.slow
def test_load_all_df():
    print("loading events")
    events = load_example_events()
    print("loaded events")
    df = load_all_df(
        fast=True, screentime_events=events, ignore=["heartrate", "location", "sleep"]
    )
    print(df)


@pytest.mark.skipif(not has_config(), reason="no config available for test data")
def test_load_qslang():
    df = load_df()
    assert not df.empty

    for tag in ["alcohol"]:
        series = to_series(df, tag=tag)
        assert not series[series != 0].empty

    for subst in ["Caffeine"]:
        series = to_series(df, substance=subst)
        assert not series[series != 0].empty

        # Check that all values in reasonable range
        series_nonzero = series[series != 0]

        # More than 10mg
        assert (10e-6 <= series_nonzero).all()

        # Less than 500mg
        assert (series_nonzero <= 500e-6).all(), series_nonzero[
            series_nonzero >= 500e-6
        ]

    for subst in ["Phenibut"]:
        series = to_series(df, substance=subst)
        assert not series[series != 0].empty

        # Check that all values in reasonable range
        series_nonzero = series[series != 0]

        # More than 100mg
        assert (100e-6 <= series_nonzero).all()

        # Less than 5000mg
        # FIXME: Seems some entries have >5000mg?
        print(series_nonzero[series_nonzero >= 5000e-6])
        # assert (series_nonzero <= 5000e-6).all()


def test_qslang_unknown_dose():
    events = [
        QSEvent(
            timestamp=now, type="dose", data={"substance": "Caffeine", "amount": "?g"}
        ),
        QSEvent(
            timestamp=now,
            type="dose",
            data={"substance": "Caffeine", "amount": "100mg"},
        ),
        QSEvent(
            timestamp=now,
            type="dose",
            data={"substance": "Caffeine", "amount": "200mg"},
        ),
    ]
    df = load_df(events)
    assert 0.00015 == df.iloc[0]["dose"]


def test_qslang_date_offset():
    """A 03:30 dose counts toward the previous day with the 04:00 boundary."""
    assert load_config(use_example=True)["me"]["date_offset_hours"] == 4
    events = [
        QSEvent(
            timestamp=datetime(2026, 12, 17, 3, 30),
            type="dose",
            data={"substance": "Caffeine", "amount": "100mg"},
        ),
        QSEvent(
            timestamp=datetime(2026, 12, 17, 4, 30),
            type="dose",
            data={"substance": "Caffeine", "amount": "100mg"},
        ),
    ]
    df = _load_df.func("", 4, events)
    assert [str(d) for d in df["date"]] == ["2026-12-16", "2026-12-17"]


def test_qslang_missing_dates_uses_config_offset(monkeypatch, capsys):
    """_missing_dates buckets by the configured offset, not a hardcoded one."""
    import quantifiedme.load.qslang as qsl

    ts = pd.Series(
        pd.to_datetime(["2026-12-01 12:00", "2026-12-04 05:30", "2026-12-05 12:00"])
    )
    monkeypatch.setattr(qsl, "load_df", lambda: pd.DataFrame({"timestamp": ts}))
    # 05:30 on the 4th is the 4th with a 4h offset, but the 3rd with a 6h offset
    for offset, missing, present in (
        (4, "2026, 12, 3", "2026, 12, 4"),
        (6, "2026, 12, 4", "2026, 12, 3"),
    ):
        monkeypatch.setattr(
            qsl, "load_config", lambda o=offset: {"me": {"date_offset_hours": o}}
        )
        qsl._missing_dates()
        out = capsys.readouterr().out
        assert missing in out and present not in out, (offset, out)


@pytest.mark.slow
def test_load_screentime():
    events = load_screentime(
        datetime.now(tz=timezone.utc) - timedelta(days=90),
        datasources=["fake"],
        hostnames=[],
        personal=False,
    )
    assert not load_category_df(events).empty


def test_load_category_df_all_events():
    day1 = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
    day2 = datetime(2026, 1, 2, 10, tzinfo=timezone.utc)

    def event(ts: datetime, hours: float, cat: str) -> Event:
        return Event(
            timestamp=ts,
            duration=timedelta(hours=hours),
            data={"$tags": [cat], "$category_hierarchy": cat, "$category_path": [cat]},
        )

    events = [
        event(day1, 1, "Work"),
        event(day1 + timedelta(hours=2), 0.5, "Media"),
        event(day2, 2, "Work"),
    ]
    df = load_category_df(events)
    assert list(df["All_events"]) == [timedelta(hours=1.5), timedelta(hours=2)]
    assert list(df["All_cols"]) == [1.5, 2]


def test_load_toggl():
    pytest.skip("Broken")

    now = datetime.now(tz=timezone.utc)
    events = load_toggl(now - timedelta(days=90), now)
    print(events)
    assert events
    # assert False


@pytest.mark.skipif(not has_config(), reason="no config available for test data")
def test_load_location():
    assert load_all_dfs()


@pytest.mark.skipif(not has_config(), reason="no config available for test data")
def test_load_habitbull():
    assert not load_habitbull_df().empty


@pytest.mark.skipif(not has_config(), reason="no config available for test data")
def test_load_oura():
    assert not load_sleep_df().empty

    activity_df = load_activity_df()
    assert not activity_df.empty

    assert not load_readiness_df().empty
