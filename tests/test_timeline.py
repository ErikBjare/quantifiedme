"""Tests for the combined timeline of sleep, workouts and screen time."""

import random
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest
from aw_core import Event
from click.testing import CliRunner

from quantifiedme.derived import timeline as tl

T0 = datetime(2026, 5, 10, tzinfo=timezone.utc)


def ev(start_min: float, end_min: float, state: str, detail: str = "") -> Event:
    return Event(
        timestamp=T0 + timedelta(minutes=start_min),
        duration=timedelta(minutes=end_min - start_min),
        data={"state": state, "detail": detail},
    )


def spans(events: list[Event]) -> list[tuple[float, float, str]]:
    def minutes(t: datetime) -> float:
        return (t - T0).total_seconds() / 60

    return [
        (minutes(e.timestamp), minutes(e.timestamp + e.duration), e.data["state"])
        for e in events
    ]


def test_join_neighbours_joins_only_the_same_state_within_the_gap():
    events = [
        ev(0, 10, "work"),
        ev(10.5, 20, "work"),  # 30 s later: the same stretch of work
        ev(25, 30, "work"),  # 5 min later: a new one
        ev(30, 31, "phone"),
        ev(31, 40, "work"),  # never joined across the phone
    ]
    assert spans(tl.join_neighbours(events)) == [
        (0, 20, "work"),
        (25, 30, "work"),
        (30, 31, "phone"),
        (31, 40, "work"),
    ]


def test_join_neighbours_keeps_different_details_apart_and_its_input_unchanged():
    events = [ev(0, 10, "workout", "cycling"), ev(10, 20, "workout", "sauna")]
    assert len(tl.join_neighbours(events)) == 2
    same = [ev(0, 10, "work"), ev(10, 20, "work")]
    tl.join_neighbours(same)
    assert spans(same) == [(0, 10, "work"), (10, 20, "work")]


def test_sleep_hides_a_film_that_plays_on():
    film = [ev(0, 500, "phone")]
    sleep = [ev(30, 480, "sleep")]
    assert spans(tl.combine([sleep, film])) == [
        (0, 30, "phone"),
        (30, 480, "sleep"),
        (480, 500, "phone"),
    ]


def test_combine_never_overlaps_and_respects_priority():
    layers = [
        [ev(0, 60, "sleep")],
        [ev(50, 90, "workout", "cycling")],
        [ev(40, 70, "work"), ev(80, 120, "screen")],
    ]
    combined = spans(tl.combine(layers))
    assert combined == [
        (0, 60, "sleep"),
        (60, 90, "workout"),
        (90, 120, "screen"),
    ]


def test_combine_matches_a_minute_by_minute_merge():
    rng = random.Random(1)

    def layer(state: str) -> list[tuple[int, int, str]]:
        """Events in order of start, which may overlap each other."""
        out, t = [], 0
        for _ in range(rng.randint(1, 6)):
            t += rng.randint(0, 12)
            out.append((t, t + rng.randint(1, 15), state))
        return out

    for _ in range(500):
        layers = [layer("sleep"), layer("work"), layer("phone")]
        expected: dict[int, str] = {}
        for events in reversed(layers):
            expected.update({m: s for a, b, s in events for m in range(a, b)})
        combined = spans(
            tl.combine([[ev(*e) for e in events] for events in layers], timedelta(0))
        )
        got = [(m, s) for a, b, s in combined for m in range(int(a), int(b))]
        assert len(got) == len(dict(got)), "overlap"
        assert dict(got) == expected


def test_screen_state():
    def classified(host: str, hierarchy: str) -> Event:
        data: dict[str, Any] = {"$hostname": host, "$category_hierarchy": hierarchy}
        return Event(timestamp=T0, duration=60, data=data)

    mobile: set[str | None] = {"pixel"}
    assert tl.screen_state(classified("mac", "Work -> Programming"), mobile) == "work"
    assert tl.screen_state(classified("mac", "Media -> Video"), mobile) == "screen"
    assert tl.screen_state(classified("pixel", "Work -> Email"), mobile) == "phone"
    # Only the top category counts, not a name that starts the same
    assert tl.screen_state(classified("mac", "Workshop"), mobile) == "screen"


def test_work_on_one_device_wins_over_a_film_on_another():
    def on(host: str, a: float, b: float, hierarchy: str) -> Event:
        e = ev(a, b, "")
        e.data = {"$hostname": host, "$category_hierarchy": hierarchy}
        return e

    # Whichever device comes first
    film = on("xbox", 0, 60, "Media -> Video")
    work = on("mac", 20, 40, "Work -> Programming")
    mail = on("pixel", 50, 70, "Work -> Email")
    expected = [
        (0, 20, "screen"),
        (20, 40, "work"),
        (40, 60, "screen"),
        (60, 70, "phone"),
    ]
    assert spans(tl.by_state([film, work, mail], {"pixel"})) == expected
    assert spans(tl.by_state([mail, work, film], {"pixel"})) == expected


SLEEP_FROM_20_MIN = pd.DataFrame(
    {
        "start": [pd.Timestamp(T0 + timedelta(minutes=20))],
        "end": [pd.Timestamp(T0 + timedelta(minutes=420))],
        "nap": [False],
    }
)


def test_command_says_so_when_there_is_nothing(monkeypatch):
    empty = pd.DataFrame(columns=tl.COLUMNS)
    monkeypatch.setattr(tl, "load_timeline_df", lambda since, fetch: empty)
    result = CliRunner().invoke(tl.timeline, ["--days", "7"])
    assert result.exit_code == 0
    assert "Nothing recorded in the last 7 days" in result.output


@pytest.fixture
def whoop_data(monkeypatch):
    def at(minutes: float) -> pd.Timestamp:
        return pd.Timestamp(T0 + timedelta(minutes=minutes))

    sleep = pd.DataFrame(
        {"start": [at(-60), at(700)], "end": [at(420), at(730)], "nap": [False, True]}
    )
    # A lift logged inside a longer, automatically detected activity
    workouts = pd.DataFrame(
        {
            "start": [at(600), at(610)],
            "end": [at(660), at(640)],
            "activity": ["activity", "weightlifting"],
        }
    )
    monkeypatch.setattr(tl.whoop, "load_sleep_intervals_df", lambda fetch: sleep)
    monkeypatch.setattr(tl.whoop, "load_workouts_df", lambda fetch: workouts)


def test_whoop_events_are_cut_to_the_range(whoop_data):
    sleep, workouts = tl._whoop_events(T0, T0 + timedelta(minutes=720), fetch=False)
    assert spans(sleep) == [(0, 420, "sleep"), (700, 720, "sleep")]
    assert [e.data["detail"] for e in sleep] == ["", "nap"]
    assert spans(tl.combine([workouts])) == [(600, 660, "workout")]


def test_load_timeline_df(whoop_data, monkeypatch):
    now = datetime.now(tz=timezone.utc)
    monkeypatch.setattr(
        tl,
        "_load_screen_events",
        # The week before the range is fetched too, and a film may cross its start
        lambda since, now, awc: [
            ev(-300, -200, "phone"),
            ev(-100, 30, "phone"),
            ev(400, 620, "work"),
        ],
    )
    monkeypatch.setattr(
        tl.whoop, "load_sleep_intervals_df", lambda fetch: SLEEP_FROM_20_MIN
    )
    df = tl.load_timeline_df(T0, fetch=False)
    assert list(df.columns) == tl.COLUMNS
    assert df["start"].is_monotonic_increasing
    assert all(a <= b for a, b in zip(df["end"], df["start"].iloc[1:], strict=False))
    assert df["end"].max() <= now
    phone = df[df["state"] == "phone"]
    assert list(phone["start"]) == [T0]
    assert list(phone["end"]) == [T0 + timedelta(minutes=20)]
    work = df[df["state"] == "work"].iloc[0]
    assert work["start"] == T0 + timedelta(minutes=420)  # after waking up
    assert work["end"] == T0 + timedelta(minutes=600)  # until the workout
