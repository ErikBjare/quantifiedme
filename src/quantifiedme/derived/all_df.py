import itertools
import logging
import os
import sqlite3
from datetime import (
    date,
    datetime,
    timedelta,
    timezone,
)
from pathlib import Path
from typing import Literal, TypeAlias

import click
import pandas as pd
from aw_core import Event

from ..config import load_config
from ..load.aw_input import load_daily_df as load_input_daily_df
from ..load.home_assistant import load_daily_df as load_ha_daily_df
from ..load.home_assistant import (
    load_daily_df_from_statistics as load_ha_statistics_daily_df,
)
from ..load.location import load_daily_df as load_location_daily_df
from ..load.qslang import load_daily_df as load_drugs_df
from ..load.whoop import load_cycles_df as load_whoop_cycles_df
from ..load.whoop import load_journal_daily_df as load_whoop_journal_daily_df
from ..load.whoop import load_workouts_daily_df as load_whoop_workouts_daily_df
from .heartrate import load_heartrate_summary_df
from .screentime import (
    load_category_df,
    load_screentime_daily_df,
)
from .sleep import load_sleep_df

logger = logging.getLogger(__name__)

Sources = Literal[
    "screentime",
    "heartrate",
    "drugs",
    "location",
    "sleep",
    "journal",
    "cycles",
    "input",
    "home_assistant",
    "vape",
]
ExerciseSources = Literal["workouts", "hevy", "steps"]


def load_all_df(
    fast=True,
    screentime_events: list[Event] | None = None,
    ignore: list[Sources | ExerciseSources] | None = None,
    days: int | None = None,
) -> pd.DataFrame:
    """
    Loads a bunch of data into a single dataframe with one row per day.
    Serves as a useful starting point for further analysis.
    """
    if ignore is None:
        ignore = []
    df = pd.DataFrame()
    if days is not None:
        since = datetime.now(tz=timezone.utc) - timedelta(days=days)
    else:
        since = datetime.now(tz=timezone.utc) - timedelta(days=30 if fast else 2 * 365)
    print(f"Loading data since {since}")

    if "screentime" not in ignore:
        print("\n# Adding screentime")
        if screentime_events is None:
            df_time = load_screentime_daily_df(fast=fast, since=since)
        else:
            df_time = load_category_df(screentime_events)
        # df_time = df_time[["Work", "Media", "ActivityWatch"]]
        df = join(df, df_time.add_prefix("time:"))
        print(f"Range: {min(df.index)}/{max(df.index)}")

    if "input" not in ignore:
        print("\n# Adding input (aw-watcher-input intensity)")
        try:
            df_input = load_input_daily_df(since=since)
        except (FileNotFoundError, NotImplementedError, KeyError) as e:
            # Optional source: aw-watcher-input may not run on every host, and
            # the config may lack a `data.activitywatch` entry entirely.
            logger.warning(f"Skipping input source: {e}")
        else:
            if not df_input.empty:
                df_input.index = pd.DatetimeIndex(df_input.index.date)  # type: ignore
                df = join(df, df_input.add_prefix("input:"))

    if "heartrate" not in ignore:
        print("\n# Adding heartrate")
        df_hr = load_heartrate_summary_df(freq="D")
        df_hr.index = pd.DatetimeIndex(df_hr.index.date)  # type: ignore
        df = join(df, df_hr)

    if "drugs" not in ignore:
        print("\n# Adding drugs")
        # keep only columns starting with "tag"
        df_drugs: pd.DataFrame = load_drugs_df()
        columns = df_drugs.columns[df_drugs.columns.str.startswith("tag")]
        df_drugs = df_drugs[columns]  # type: ignore
        df = join(df, df_drugs)

    if "location" not in ignore:
        print("\n# Adding location")
        # TODO: add boolean for if sleeping together
        df_location = load_location_daily_df()
        df_location.index = pd.DatetimeIndex(df_location.index.date)  # type: ignore
        df = join(df, df_location.add_prefix("loc:"))

    if "sleep" not in ignore:
        print("\n# Adding sleep")
        df_sleep = load_sleep_df()
        df_sleep.index = pd.DatetimeIndex(df_sleep.index.date)  # type: ignore
        df = join(df, df_sleep.add_prefix("sleep:"))

    if "cycles" not in ignore:
        print("\n# Adding Whoop cycles (recovery, HRV, RHR, strain, SpO2)")
        try:
            df_cycles = load_whoop_cycles_df()
        except (FileNotFoundError, NotImplementedError, KeyError) as e:
            logger.warning(f"Skipping cycles source: {e}")
        else:
            df_cycles.index = pd.DatetimeIndex(df_cycles.index.date)  # type: ignore
            df = join(df, df_cycles.add_prefix("whoop:"))

    if "workouts" not in ignore:
        print(
            "\n# Adding Whoop workouts (count, minutes, strain, kcal, per-sport minutes)"
        )
        try:
            df_workouts = load_whoop_workouts_daily_df()
        except (FileNotFoundError, NotImplementedError, KeyError) as e:
            logger.warning(f"Skipping workouts source: {e}")
        else:
            df = join(df, df_workouts.add_prefix("workout:"))

    if "hevy" not in ignore:
        print("\n# Adding Hevy strength training")
        from ..load.hevy import load_daily_df as load_hevy_daily_df

        try:
            df_hevy = load_hevy_daily_df()
        except (FileNotFoundError, KeyError) as e:
            # Optional source: KeyError when `data.hevy` isn't configured
            logger.warning(f"Skipping hevy source: {e}")
        else:
            df = join(df, df_hevy.add_prefix("hevy:"))

    if "vape" not in ignore:
        print("\n# Adding nicotine vaping (OpenElfbar)")
        from ..load.openelfbar import load_daily_df as load_vape_daily_df

        try:
            df_vape = load_vape_daily_df()
        except (FileNotFoundError, KeyError) as e:
            # Optional source: KeyError when `data.openelfbar` isn't configured
            logger.warning(f"Skipping vape source: {e}")
        else:
            df = join(df, df_vape.add_prefix("vape:"))

    if "steps" not in ignore:
        print("\n# Adding steps (Home Assistant long-term statistics)")
        from ..load.steps import load_daily_df as load_steps_daily_df

        try:
            # remote query: only fetch the requested window
            steps_days = (datetime.now(tz=timezone.utc) - since).days + 1
            df_steps = load_steps_daily_df(days=steps_days)
        except (KeyError, FileNotFoundError, ImportError) as e:
            # Optional source: KeyError when `data.steps` isn't configured
            logger.warning(f"Skipping steps source: {e}")
        except Exception as e:
            # Network/auth failures shouldn't take down the whole daily frame
            logger.warning(f"Skipping steps source, failed to fetch: {e!r}")
        else:
            df = join(df, df_steps)  # single `steps` column

    if "journal" not in ignore:
        print("\n# Adding journal (Whoop self-reports)")
        # include_notes defaults to False — free-text notes are excluded for
        # privacy. Pass include_notes=True via the loader directly if needed.
        try:
            df_journal = load_whoop_journal_daily_df()
        except (FileNotFoundError, NotImplementedError, KeyError) as e:
            # Journal source is optional: only ships in the standard Whoop
            # export, and may not be configured at all. KeyError is raised
            # by _whoop_dir when the config has no `data.whoop` entry.
            logger.warning(f"Skipping journal source: {e}")
        else:
            df_journal.index = pd.DatetimeIndex(df_journal.index.date)  # type: ignore
            df = join(df, df_journal.add_prefix("journal:"))

    if "home_assistant" not in ignore:
        print("\n# Adding Home Assistant behaviors (sauna, CO2, weight)")
        # Prefer long-term statistics export (full history) over the SQLite states
        # table (purged after ~10 days). Fall back to SQLite when no export path is set.
        try:
            config = load_config()
            ha_stats_path_str = config.get("data", {}).get("ha_statistics_export")
        except Exception:
            ha_stats_path_str = None
            config = {}
        try:
            if ha_stats_path_str:
                local_tz = config.get("data", {}).get("ha_local_tz")
                try:
                    df_ha = load_ha_statistics_daily_df(
                        Path(ha_stats_path_str).expanduser(),
                        local_tz=local_tz or None,
                    )
                    # Supplement with SQLite so recent days not yet captured in the
                    # export snapshot are included.  SQLite takes precedence for
                    # overlapping days (fresher than the snapshot).
                    # Skip when ha_local_tz is set: statistics use local calendar
                    # dates; SQLite always groups by UTC day, so combining them
                    # without alignment would place readings on the wrong day.
                    if not local_tz:
                        try:
                            df_ha_recent = load_ha_daily_df()
                            # Statistics export takes precedence for overlapping days
                            # (the export has complete daily values; SQLite may only
                            # cover a partial day at the retention boundary).
                            # SQLite fills in only days not covered by the export.
                            df_ha = df_ha.combine_first(df_ha_recent)
                        except Exception as e:
                            logger.warning(
                                f"SQLite supplement failed, using statistics export only: {e}"
                            )
                except (FileNotFoundError, KeyError) as e:
                    logger.warning(
                        f"Statistics export unavailable ({e}); falling back to SQLite"
                    )
                    df_ha = load_ha_daily_df(local_tz=local_tz or None)
            else:
                _date_offset_hours = config.get("me", {}).get("date_offset_hours", 0)
                df_ha = load_ha_daily_df(
                    date_offset_hours=_date_offset_hours,
                    local_tz=config.get("data", {}).get("ha_local_tz") or None,
                )
        except (FileNotFoundError, KeyError, sqlite3.Error) as e:
            logger.warning(f"Skipping home_assistant source: {e}")
        else:
            if not df_ha.empty:
                df_ha.index = pd.DatetimeIndex(df_ha.index.date)  # type: ignore
                df = join(df, df_ha.add_prefix("ha:"))

    print()

    # TODO: add "time spent in movement" data
    # TODO: add "time spent still but not sleeping and not in front of device"

    # look for all-na columns, emit a warning, and drop them
    na_cols = df.columns[df.isna().all()]
    if len(na_cols) > 0:
        logger.warning(f"Warning: dropping all-NA columns: {list(na_cols)!s}")
        df = df.drop(columns=na_cols)

    df.index.name = "date"
    return df


def join(df_target: pd.DataFrame, df_source: pd.DataFrame) -> pd.DataFrame:
    if not df_target.empty:
        check_new_data_in_range(df_source, df_target)
    print(
        f"Adding new columns: {list(df_source.columns.difference(df_target.columns))!s}"
    )
    return df_target.join(df_source, how="outer") if not df_target.empty else df_source


DateLike: TypeAlias = datetime | date | pd.Timestamp


def datelike_to_date(d: DateLike) -> date:
    if isinstance(d, (datetime, pd.Timestamp)):
        return d.date()
    if isinstance(d, date):
        return d
    raise ValueError(f"Invalid type for datelike: {type(d)}")


def check_new_data_in_range(df_source: pd.DataFrame, df_target: pd.DataFrame) -> None:
    # check that source data covers target data, or emit warning
    source_start = datelike_to_date(df_source.index.min())
    source_end = datelike_to_date(df_source.index.max())
    target_start = datelike_to_date(df_target.index.min())
    target_end = datelike_to_date(df_target.index.max())

    # check the worst case
    if source_start > target_end or source_end < target_start:
        logger.warning(
            f"source does not cover ANY of target: ({source_start}/{source_end}) not in ({target_start}/{target_end})"
        )
    elif source_start > target_start:
        logger.warning(
            f"source starts after target (partial): {source_start} > {target_start}"
        )
    elif source_end < target_end:
        logger.warning(
            f"source ends before target (partial): {source_end} < {target_end}"
        )


@click.command()
@click.option(
    "--fast",
    is_flag=True,
    help="Load smaller datasets for faster testing",
    default=os.environ.get("FAST", "0").lower() in ["1", "true"],
)
@click.option(
    "--csv",
    help="Save to CSV",
)
def all_df(fast=False, csv=None):
    """Loads all data and prints a summary."""
    logging.basicConfig(level=logging.INFO)

    # capture output if csv
    df = load_all_df(fast=fast)

    # convert duration columns that are timedelta to hours
    for col in itertools.chain(
        df.columns[df.dtypes == "timedelta64[ns]"],
        df.columns[df.dtypes == "timedelta64[us]"],
    ):
        df[col] = df[col].dt.total_seconds() / 3600

    # dont truncate output
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)

    print(df.describe())

    # check for missing data
    df_days_na = df.isna().sum()
    df_days_na = df_days_na[df_days_na > 0]
    if len(df_days_na) > 0:
        print(f"Missing data for {len(df_days_na)} out of {len(df.columns)} columns")
        print(df_days_na)
    print("Total days: ", len(df))

    # drop columns with too much missing data
    columns_to_drop = df.columns[df.isna().sum() > len(df) * 0.5]
    df = df.dropna(axis=1, thresh=int(len(df) * 0.5))
    print("Dropped columns with too much missing data: ", columns_to_drop)

    # keep days with full coverage
    # df = df.dropna()
    # print("Total days with full coverage: ", len(df))

    print("Final dataframe:")
    print(df)

    if csv:
        print(f"Saving to {csv}")
        with open(csv, "w") as f:
            f.write(df.to_csv())


if __name__ == "__main__":
    all_df()
