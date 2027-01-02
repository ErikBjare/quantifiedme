"""Tests for the Home Assistant environmental sensor data loader."""

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from quantifiedme.load.home_assistant import (
    DailyFeature,
    aggregate_daily_features,
    aggregate_statistics_features,
    create_fake_sensor_df,
    load_daily_df,
    load_daily_df_from_statistics,
    load_sensor_df,
    load_sensor_df_api,
    load_statistics_export,
)


def _create_modern_db(path: Path) -> Path:
    """Create a minimal HA SQLite DB with modern schema (2023+)."""
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE states_meta (
            metadata_id INTEGER PRIMARY KEY,
            entity_id TEXT NOT NULL
        );
        CREATE TABLE states (
            state_id INTEGER PRIMARY KEY,
            metadata_id INTEGER NOT NULL,
            state TEXT,
            last_updated_ts REAL
        );
        INSERT INTO states_meta VALUES (1, 'sensor.temperature_bedroom');
        INSERT INTO states_meta VALUES (2, 'sensor.co2_office');
        INSERT INTO states VALUES (1, 1, '20.5', 1704067200.0);
        INSERT INTO states VALUES (2, 1, '21.0', 1704070800.0);
        INSERT INTO states VALUES (3, 2, '850', 1704067200.0);
        INSERT INTO states VALUES (4, 2, 'unavailable', 1704074400.0);
    """)
    con.commit()
    con.close()
    return path


def _create_legacy_db(path: Path) -> Path:
    """Create a minimal HA SQLite DB with legacy schema (pre-2023)."""
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE states (
            state_id INTEGER PRIMARY KEY,
            entity_id TEXT,
            state TEXT,
            last_updated TEXT
        );
        INSERT INTO states VALUES (1, 'sensor.temperature_bedroom', '19.8', '2024-01-01 00:00:00');
        INSERT INTO states VALUES (2, 'sensor.temperature_bedroom', '20.1', '2024-01-01 01:00:00');
        INSERT INTO states VALUES (3, 'sensor.co2_office', 'unavailable', '2024-01-01 00:00:00');
    """)
    con.commit()
    con.close()
    return path


@pytest.fixture
def modern_db(tmp_path: Path) -> Path:
    return _create_modern_db(tmp_path / "home-assistant_v2.db")


@pytest.fixture
def legacy_db(tmp_path: Path) -> Path:
    return _create_legacy_db(tmp_path / "home-assistant_v2.db")


def test_load_sensor_df_modern(modern_db: Path) -> None:
    df = load_sensor_df(path=modern_db)

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "timestamp"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert "entity_id" in df.columns
    assert "state" in df.columns
    assert "unit" in df.columns
    # 'unavailable' row should be dropped: 4 rows - 1 = 3
    assert len(df) == 3
    assert df["state"].notna().all()
    # Without units mapping, unit column should be None/NaN
    assert df["unit"].isna().all()


def test_load_sensor_df_with_units(modern_db: Path) -> None:
    units = {"sensor.temperature_bedroom": "°C", "sensor.co2_office": "ppm"}
    df = load_sensor_df(path=modern_db, units=units)

    assert "unit" in df.columns
    temp_rows = df[df["entity_id"] == "sensor.temperature_bedroom"]
    co2_rows = df[df["entity_id"] == "sensor.co2_office"]
    assert (temp_rows["unit"] == "°C").all()
    assert (co2_rows["unit"] == "ppm").all()


def test_load_sensor_df_modern_filter_entity(modern_db: Path) -> None:
    df = load_sensor_df(path=modern_db, entity_ids=["sensor.temperature_bedroom"])

    assert len(df) == 2
    assert (df["entity_id"] == "sensor.temperature_bedroom").all()


def test_load_sensor_df_modern_sorted(modern_db: Path) -> None:
    df = load_sensor_df(path=modern_db)
    assert df.index.is_monotonic_increasing


def test_load_sensor_df_legacy(legacy_db: Path) -> None:
    df = load_sensor_df(path=legacy_db)

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "timestamp"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    # 'unavailable' dropped: 3 rows - 1 = 2
    assert len(df) == 2
    assert df["state"].notna().all()


def test_load_sensor_df_legacy_filter_entity(legacy_db: Path) -> None:
    df = load_sensor_df(path=legacy_db, entity_ids=["sensor.temperature_bedroom"])

    assert len(df) == 2
    assert (df["entity_id"] == "sensor.temperature_bedroom").all()


def test_load_sensor_df_empty_entity_ids(modern_db: Path) -> None:
    """entity_ids=[] should return empty DataFrame, not all entities."""
    df = load_sensor_df(path=modern_db, entity_ids=[])

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert "entity_id" in df.columns
    assert "state" in df.columns
    assert "unit" in df.columns
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"


def test_load_sensor_df_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Home Assistant database not found"):
        load_sensor_df(path=tmp_path / "nonexistent.db")


HA_API_RESPONSE = [
    [
        {
            "entity_id": "sensor.temperature_bedroom",
            "state": "20.5",
            "last_updated": "2024-01-01T00:00:00+00:00",
        },
        {
            "entity_id": "sensor.temperature_bedroom",
            "state": "21.0",
            "last_updated": "2024-01-01T01:00:00+00:00",
        },
        {
            "entity_id": "sensor.temperature_bedroom",
            "state": "unavailable",
            "last_updated": "2024-01-01T02:00:00+00:00",
        },
    ],
    [
        {
            "entity_id": "sensor.co2_office",
            "state": "850",
            "last_updated": "2024-01-01T00:00:00+00:00",
        },
    ],
]


def _make_api_mock(response_data: object) -> MagicMock:
    mock_response = MagicMock()
    mock_response.json.return_value = response_data
    mock_response.raise_for_status.return_value = None
    return mock_response


def test_load_sensor_df_api() -> None:
    with patch("requests.get", return_value=_make_api_mock(HA_API_RESPONSE)):
        df = load_sensor_df_api(
            url="http://homeassistant.local:8123",
            token="test-token",
            entity_ids=["sensor.temperature_bedroom", "sensor.co2_office"],
        )

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "timestamp"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert "entity_id" in df.columns
    assert "state" in df.columns
    assert "unit" in df.columns
    # 'unavailable' row dropped: 4 rows - 1 = 3
    assert len(df) == 3
    assert df["state"].notna().all()
    assert df["unit"].isna().all()


def test_load_sensor_df_api_with_units() -> None:
    units = {"sensor.temperature_bedroom": "°C", "sensor.co2_office": "ppm"}
    with patch("requests.get", return_value=_make_api_mock(HA_API_RESPONSE)):
        df = load_sensor_df_api(
            url="http://homeassistant.local:8123",
            token="test-token",
            entity_ids=["sensor.temperature_bedroom", "sensor.co2_office"],
            units=units,
        )

    temp_rows = df[df["entity_id"] == "sensor.temperature_bedroom"]
    co2_rows = df[df["entity_id"] == "sensor.co2_office"]
    assert (temp_rows["unit"] == "°C").all()
    assert (co2_rows["unit"] == "ppm").all()


def test_load_sensor_df_api_sorted() -> None:
    with patch("requests.get", return_value=_make_api_mock(HA_API_RESPONSE)):
        df = load_sensor_df_api(
            url="http://homeassistant.local:8123", token="test-token"
        )

    assert df.index.is_monotonic_increasing


def test_load_sensor_df_api_empty_entity_ids() -> None:
    df = load_sensor_df_api(
        url="http://homeassistant.local:8123",
        token="test-token",
        entity_ids=[],
    )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert "entity_id" in df.columns
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"


def test_load_sensor_df_api_empty_response() -> None:
    with patch("requests.get", return_value=_make_api_mock([])):
        df = load_sensor_df_api(
            url="http://homeassistant.local:8123", token="test-token"
        )

    assert len(df) == 0
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"


def test_load_sensor_df_api_http_error() -> None:
    import requests  # type: ignore[import-untyped]

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.HTTPError("401 Unauthorized")
    with patch("requests.get", return_value=mock_response):
        with pytest.raises(requests.HTTPError):
            load_sensor_df_api(url="http://homeassistant.local:8123", token="bad-token")


def _sauna_readings() -> pd.DataFrame:
    """Long-format readings: day 1 has a sauna session (max 82 °C), day 2 does not (max 22 °C)."""
    rows = [
        # 2024-01-01: idle then a hot session
        ("sensor.sauna_probe_temperature", 20.0, "2024-01-01T08:00:00+00:00"),
        ("sensor.sauna_probe_temperature", 82.0, "2024-01-01T18:00:00+00:00"),
        ("sensor.sauna_probe_temperature", 65.0, "2024-01-01T19:00:00+00:00"),
        # 2024-01-02: never heated
        ("sensor.sauna_probe_temperature", 19.0, "2024-01-02T08:00:00+00:00"),
        ("sensor.sauna_probe_temperature", 22.0, "2024-01-02T18:00:00+00:00"),
        # CO2 readings on day 1 only: two at night, one in the evening that doesn't count
        (
            "sensor.wifi_smart_switch_carbon_dioxide",
            500.0,
            "2024-01-01T01:00:00+00:00",
        ),
        (
            "sensor.wifi_smart_switch_carbon_dioxide",
            900.0,
            "2024-01-01T05:00:00+00:00",
        ),
        (
            "sensor.wifi_smart_switch_carbon_dioxide",
            3000.0,
            "2024-01-01T23:00:00+00:00",
        ),
    ]
    df = pd.DataFrame(rows, columns=["entity_id", "state", "ts"])
    df["timestamp"] = pd.to_datetime(df["ts"], utc=True)
    return df.drop(columns=["ts"]).set_index("timestamp")


def test_aggregate_daily_features_sauna_boolean() -> None:
    df = aggregate_daily_features(_sauna_readings())

    assert df.index.name == "date"
    assert "sauna" in df.columns
    assert "bedroom_co2" in df.columns
    # Day 1 crossed 60 °C → True; day 2 peaked at 22 °C → False
    assert bool(df.loc["2024-01-01", "sauna"]) is True
    assert bool(df.loc["2024-01-02", "sauna"]) is False
    # CO2 mean of 500 and 900 on day 1, without the evening's 3000
    assert df.loc["2024-01-01", "bedroom_co2"] == pytest.approx(700.0)


def test_aggregate_daily_features_missing_day_is_nan_not_false() -> None:
    """A day with no readings must stay NaN (unknown), never coerced to False."""
    df = aggregate_daily_features(_sauna_readings())
    # Day 2 has no CO2 readings → NaN, not a fabricated value
    assert pd.isna(df.loc["2024-01-02", "bedroom_co2"])


def test_aggregate_daily_features_absent_sensor_all_nan() -> None:
    """A configured feature whose sensor never appears yields an all-NaN column."""
    features = [
        DailyFeature(name="never", entity_id="sensor.does_not_exist", agg="mean")
    ]
    df = aggregate_daily_features(_sauna_readings(), features=features)
    assert "never" in df.columns
    assert df["never"].isna().all()


def test_aggregate_daily_features_rejects_bad_agg() -> None:
    features = [
        DailyFeature(name="x", entity_id="sensor.sauna_probe_temperature", agg="median")
    ]
    with pytest.raises(ValueError, match="Unsupported agg"):
        aggregate_daily_features(_sauna_readings(), features=features)


def test_load_daily_df_from_sqlite(tmp_path: Path) -> None:
    """load_daily_df reads only the configured sensors and returns daily features."""
    db = tmp_path / "home-assistant_v2.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE states_meta (metadata_id INTEGER PRIMARY KEY, entity_id TEXT NOT NULL);
        CREATE TABLE states (
            state_id INTEGER PRIMARY KEY, metadata_id INTEGER NOT NULL,
            state TEXT, last_updated_ts REAL
        );
        INSERT INTO states_meta VALUES (1, 'sensor.sauna_probe_temperature');
        INSERT INTO states VALUES (1, 1, '20.0', 1704096000.0);
        INSERT INTO states VALUES (2, 1, '82.0', 1704132000.0);
    """)
    con.commit()
    con.close()

    features = [
        DailyFeature(
            name="sauna",
            entity_id="sensor.sauna_probe_temperature",
            agg="max",
            threshold=60.0,
        )
    ]
    df = load_daily_df(path=db, features=features)
    assert "sauna" in df.columns
    assert bool(df["sauna"].iloc[0]) is True


def test_aggregate_daily_features_index_union() -> None:
    """Second feature with longer date range must not lose its extra days (P1 fix)."""
    # sauna: 1 day; co2: 3 days — result must have 3 rows, not 1
    rows = [
        ("sensor.sauna_probe_temperature", 80.0, "2024-01-01T12:00:00+00:00"),
        ("sensor.wifi_smart_switch_carbon_dioxide", 800.0, "2024-01-01T03:00:00+00:00"),
        ("sensor.wifi_smart_switch_carbon_dioxide", 900.0, "2024-01-02T03:00:00+00:00"),
        ("sensor.wifi_smart_switch_carbon_dioxide", 950.0, "2024-01-03T03:00:00+00:00"),
    ]
    df = pd.DataFrame(rows, columns=["entity_id", "state", "ts"])
    df["timestamp"] = pd.to_datetime(df["ts"], utc=True)
    df = df.drop(columns=["ts"]).set_index("timestamp")

    result = aggregate_daily_features(df)
    assert len(result) == 3, "CO2 days 2 and 3 must not be dropped when sauna ends on day 1"
    assert pd.isna(result.loc["2024-01-02", "sauna"])
    assert pd.isna(result.loc["2024-01-03", "sauna"])
    assert result.loc["2024-01-02", "bedroom_co2"] == pytest.approx(900.0)


def test_aggregate_daily_features_sum_threshold_empty_day_is_nan() -> None:
    """Empty day with agg='sum' must stay NaN (not coerced to False via zero-sum)."""
    rows = [
        ("sensor.steps", 8500.0, "2024-01-01T12:00:00+00:00"),
        # day 2: no readings at all
        ("sensor.steps", 12000.0, "2024-01-03T12:00:00+00:00"),
    ]
    df = pd.DataFrame(rows, columns=["entity_id", "state", "ts"])
    df["timestamp"] = pd.to_datetime(df["ts"], utc=True)
    df = df.drop(columns=["ts"]).set_index("timestamp")

    features = [DailyFeature(name="active", entity_id="sensor.steps", agg="sum", threshold=10000.0)]
    result = aggregate_daily_features(df, features)
    assert bool(result.loc["2024-01-01", "active"]) is False   # 8500 < 10000
    assert pd.isna(result.loc["2024-01-02", "active"]), "empty day must be NaN, not False"
    assert bool(result.loc["2024-01-03", "active"]) is True    # 12000 > 10000


def _write_statistics_export(path: Path) -> Path:
    """Write a ha.py-style statistics --json export: epoch-ms start + mean/min/max."""
    export = {
        "sensor.sauna_probe_temperature": [
            # 2024-01-01: hot session (max 82) ; 2024-01-02: never heated (max 22)
            {"start": 1704067200000, "mean": 40.0, "min": 20.0, "max": 82.0},
            {"start": 1704153600000, "mean": 20.5, "min": 19.0, "max": 22.0},
        ],
        "sensor.wifi_smart_switch_carbon_dioxide": [
            # ISO-string start form; day 1 only
            {"start": "2024-01-01T00:00:00+00:00", "mean": 700.0, "min": 500.0, "max": 900.0},
        ],
    }
    path.write_text(json.dumps(export))
    return path


def test_load_statistics_export_parses_both_start_formats(tmp_path: Path) -> None:
    stats = load_statistics_export(_write_statistics_export(tmp_path / "stats.json"))
    sauna = stats["sensor.sauna_probe_temperature"]
    assert list(sauna.columns) == ["mean", "min", "max"]
    assert sauna.index.name == "date"
    assert sauna.loc["2024-01-01", "max"] == 82.0
    # ISO-string start parsed to the same date-normalized index
    co2 = stats["sensor.wifi_smart_switch_carbon_dioxide"]
    assert co2.loc["2024-01-01", "mean"] == 700.0


def test_load_statistics_export_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_statistics_export(tmp_path / "nonexistent.json")


def test_aggregate_statistics_features_selects_agg_column(tmp_path: Path) -> None:
    stats = load_statistics_export(_write_statistics_export(tmp_path / "stats.json"))
    df = aggregate_statistics_features(stats)
    # sauna: agg=max, threshold 60 → day1 True (82), day2 False (22)
    assert bool(df.loc["2024-01-01", "sauna"]) is True
    assert bool(df.loc["2024-01-02", "sauna"]) is False
    # bedroom_co2: agg=mean → picks the mean column
    assert df.loc["2024-01-01", "bedroom_co2"] == pytest.approx(700.0)


def test_aggregate_statistics_features_missing_day_is_nan_not_false(tmp_path: Path) -> None:
    stats = load_statistics_export(_write_statistics_export(tmp_path / "stats.json"))
    df = aggregate_statistics_features(stats)
    # CO2 has no day-2 row → NaN, never a fabricated value
    assert pd.isna(df.loc["2024-01-02", "bedroom_co2"])


def test_aggregate_statistics_features_absent_sensor_all_nan(tmp_path: Path) -> None:
    stats = load_statistics_export(_write_statistics_export(tmp_path / "stats.json"))
    features = [DailyFeature(name="never", entity_id="sensor.does_not_exist", agg="mean")]
    df = aggregate_statistics_features(stats, features=features)
    assert "never" in df.columns
    assert df["never"].isna().all()


def test_aggregate_statistics_features_rejects_bad_agg(tmp_path: Path) -> None:
    stats = load_statistics_export(_write_statistics_export(tmp_path / "stats.json"))
    features = [
        DailyFeature(name="x", entity_id="sensor.sauna_probe_temperature", agg="median")
    ]
    with pytest.raises(ValueError, match="Unsupported agg"):
        aggregate_statistics_features(stats, features=features)


def test_load_daily_df_from_statistics(tmp_path: Path) -> None:
    """End-to-end: export file → daily feature df with the real 60 °C sauna threshold."""
    path = _write_statistics_export(tmp_path / "stats.json")
    df = load_daily_df_from_statistics(path)
    assert "sauna" in df.columns
    assert bool(df.loc["2024-01-01", "sauna"]) is True


def _hourly_co2(path: Path) -> Path:
    """Hourly rows for one night in Stockholm (UTC+1): 400 ppm outside 00-07, 1000 inside."""
    hours = pd.date_range("2024-01-09T12:00", "2024-01-10T11:00", freq="h", tz="UTC")
    local = hours.tz_convert("Europe/Stockholm")
    rows = [
        {
            "start": int(t.timestamp() * 1000),
            "mean": v,
            "min": v - 10,
            "max": v + 10,
        }
        for t, v in zip(
            hours, [1000.0 if h < 7 else 400.0 for h in local.hour], strict=True
        )
    ]
    path.write_text(json.dumps({"sensor.wifi_smart_switch_carbon_dioxide": rows}))
    return path


def test_statistics_hourly_rows_become_days(tmp_path: Path) -> None:
    stats = load_statistics_export(
        _hourly_co2(tmp_path / "s.json"), local_tz="Europe/Stockholm"
    )
    co2 = stats["sensor.wifi_smart_switch_carbon_dioxide"]
    assert [str(d)[:10] for d in co2.index] == ["2024-01-09", "2024-01-10"]
    assert co2.loc["2024-01-09", "mean"] == pytest.approx(400.0)
    assert co2.loc["2024-01-10", "min"] == 390.0
    assert co2.loc["2024-01-10", "max"] == 1010.0


def test_statistics_night_hours_in_local_time(tmp_path: Path) -> None:
    """The night counts on the date it ended, and its first hour is 23:00 UTC the day before."""
    df = load_daily_df_from_statistics(
        _hourly_co2(tmp_path / "s.json"), local_tz="Europe/Stockholm"
    )
    assert df["bedroom_co2"].dropna().to_dict() == {
        pd.Timestamp("2024-01-10"): pytest.approx(1000.0)
    }


@pytest.mark.parametrize("tz", ["America/New_York", "Europe/Stockholm", None])
def test_statistics_daily_rows_survive_night_hours(
    tmp_path: Path, tz: str | None
) -> None:
    """A daily row starts at UTC midnight, which is 19:00 in New York."""
    path = tmp_path / "s.json"
    rows = [
        {"start": f"2024-01-0{d}T00:00:00+00:00", "mean": 600.0 + d} for d in (1, 2, 3)
    ]
    path.write_text(json.dumps({"sensor.wifi_smart_switch_carbon_dioxide": rows}))
    df = load_daily_df_from_statistics(path, local_tz=tz)
    assert sorted(df["bedroom_co2"].dropna()) == [601.0, 602.0, 603.0]


def test_statistics_few_hourly_rows_are_not_daily(tmp_path: Path) -> None:
    """One row on each of two dates, six hours apart: only the one at night counts."""
    path = tmp_path / "s.json"
    rows = [
        {"start": "2024-01-09T21:00:00+00:00", "mean": 400.0},
        {"start": "2024-01-10T03:00:00+00:00", "mean": 1000.0},
    ]
    path.write_text(json.dumps({"sensor.wifi_smart_switch_carbon_dioxide": rows}))
    df = load_daily_df_from_statistics(path, local_tz="Europe/Stockholm")
    assert df["bedroom_co2"].dropna().to_list() == [1000.0]


def test_statistics_one_sensor_at_different_hours(tmp_path: Path) -> None:
    co2 = "sensor.wifi_smart_switch_carbon_dioxide"
    features = [
        DailyFeature(name="morning", entity_id=co2, hours=(7, 12)),
        DailyFeature(name="day", entity_id=co2),
        DailyFeature(name="night", entity_id=co2, hours=(0, 7)),
    ]
    df = load_daily_df_from_statistics(
        _hourly_co2(tmp_path / "s.json"), features, local_tz="Europe/Stockholm"
    )
    assert list(df.columns) == ["morning", "day", "night"]
    row = df.loc["2024-01-10"]
    assert row["morning"] == pytest.approx(400.0)
    assert row["night"] == pytest.approx(1000.0)
    assert 400.0 < row["day"] < 1000.0


def test_readings_night_hours_ignore_the_day_offset() -> None:
    """With days starting at 04:00 the night still belongs to the date it ended on."""
    times = pd.date_range("2024-01-09T12:00", "2024-01-10T11:00", freq="h", tz="UTC")
    night = times.tz_convert("Europe/Stockholm").hour < 7
    df = pd.DataFrame(
        {
            "entity_id": "sensor.wifi_smart_switch_carbon_dioxide",
            "state": [1000.0 if n else 400.0 for n in night],
        },
        index=times,
    )
    out = aggregate_daily_features(
        df, date_offset_hours=4, local_tz="Europe/Stockholm"
    )
    assert out["bedroom_co2"].dropna().to_dict() == {
        pd.Timestamp("2024-01-10"): pytest.approx(1000.0)
    }


def test_statistics_weight_only_on_days_with_a_weighing(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    rows = [
        {"start": "2024-01-01T19:00:00+00:00", "mean": 80.0, "min": 80.0, "max": 80.0},
        {"start": "2024-01-04T07:00:00+00:00", "mean": 79.0, "min": 79.0, "max": 79.0},
    ]
    path.write_text(json.dumps({"sensor.withings_weight": rows}))
    df = load_daily_df_from_statistics(path, local_tz="Europe/Stockholm")
    assert df["weight"].dropna().to_dict() == {
        pd.Timestamp("2024-01-01"): 80.0,
        pd.Timestamp("2024-01-04"): 79.0,
    }


def test_create_fake_sensor_df() -> None:
    df = create_fake_sensor_df(start="2024-01-01", end="2024-01-07")

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "timestamp"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert "entity_id" in df.columns
    assert "state" in df.columns
    assert "unit" in df.columns
    assert len(df) > 0
    assert df["state"].notna().all()
    assert df["unit"].notna().all()
