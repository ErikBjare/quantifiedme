import hashlib
import json
import logging
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pint
from qslang.config import load_config as load_qslang_config
from qslang.dose import ureg
from qslang.main import load_events
from qslang.main import main as qslang_main

from qslang import Event

from ..cache import cached_pickle, files_fingerprint, memory
from ..config import load_config

logger = logging.getLogger(__name__)


class DuplicateFilter:
    """
    Filters away duplicate log messages.
    Modified version of: https://stackoverflow.com/a/31953563/965332
    """

    def __init__(self, logger):
        self.msgs = set()
        self.logger = logger

    def filter(self, record):
        msg = str(record.msg)
        is_duplicate = msg in self.msgs
        if not is_duplicate:
            self.msgs.add(msg)
        return not is_duplicate

    def __enter__(self):
        self.logger.addFilter(self)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.removeFilter(self)


def load_df(events: list[Event] | None = None) -> pd.DataFrame:
    if events is None:
        events = load_events()
    events = list(events)
    # Keyed on a hash of the events rather than the events themselves: joblib
    # stores the repr of arguments next to each cache entry.
    date_offset_hours = load_config()["me"]["date_offset_hours"]
    return _load_df(joblib.hash(events), date_offset_hours, events)


@memory.cache(ignore=["events"])
def _load_df(
    events_hash: str, date_offset_hours: float, events: list[Event]
) -> pd.DataFrame:
    with DuplicateFilter(logger):
        for e in events:
            if e.type != "dose":
                continue
            try:
                # event data can contain either:
                #  - "amount" (string-formatted amount)
                #  - "dose" (dict with "amount" and "unit" keys)

                # If amount is unknown, we should use the mean dose for the substance in its place,
                # so we'll set it to np.nan in the meantime
                if "?" in e.data.get("amount", ""):
                    e.data["amount_pint"] = np.nan
                else:
                    dose = e.data.get("dose")
                    if dose:
                        amount = dose.get("amount", "")
                        unit = dose.get("unit", "")
                        e.data["amount_pint"] = ureg(f"{amount}{unit}")
                    else:
                        assert "amount" in e.data
                        e.data["amount_pint"] = ureg(e.data["amount"])

                    if not isinstance(e.data["amount_pint"], (int, float)):
                        e.data["amount_pint"] = (
                            e.data["amount_pint"].to_base_units().magnitude
                        )
            except pint.UndefinedUnitError as e:
                logger.warning(e)

    date_offset = timedelta(hours=date_offset_hours)

    df = pd.DataFrame(
        [
            {
                "timestamp": e.timestamp,
                "date": (e.timestamp - date_offset).date(),
                "substance": e.data.get("substance"),
                "dose": e.data.get("amount_pint") or 0,
                # FIXME: Only supports one tag
                "tag": sorted(e.data.get("tags") or {"none"})[0],
                "data": e.data,
            }
            for e in events
        ]
    )

    # Replace NaN with mean of non-zero doses
    for substance in set(df["substance"]):
        doses = df[df["substance"] == substance]["dose"]
        mean_dose = doses.dropna().mean()
        df.loc[df["substance"] == substance, ["dose"]] = doses.replace(
            np.nan, mean_dose
        )

    return df


def to_series(
    df: pd.DataFrame, tag: str | None = None, substance: str | None = None
) -> pd.Series:
    """
    Takes a dataframe with multiple dose events and returns a date series with the
    total daily dose (if substance specified) or the daily count of doses (if tag specified).
    """
    assert tag or substance
    key = "tag" if tag else "substance"
    val = tag or substance

    # Filter for the tag/substance we want
    df = df[df[key] == val]

    # Drop the tag/substance column
    df.drop(key, axis=1)

    if substance:
        # Sum weight of doses for same substance
        series = df.groupby(["date"]).agg({"dose": "sum"})["dose"]
    else:
        # Count doses if different substance with same tag
        series = df.groupby(["date"]).agg({"timestamp": "size"})["timestamp"]
        # series = series.clip(0, 1)

    # Reindex
    series.index = pd.DatetimeIndex(series.index)

    # Resample and insert zero for days with no data
    series = series.resample("1D").asfreq().replace(np.nan, 0)

    return series


def _qslang_sources_cache_key(date_offset_hours: float) -> str | None:
    """Fingerprint all configured QSlang input files + config for daily cache invalidation."""
    try:
        qcfg = load_qslang_config()
    except Exception:
        return None
    data = qcfg.get("data", {})
    paths: list[Path] = []

    sn_dir = data.get("standardnotes")
    if sn_dir:
        p = Path(sn_dir).expanduser()
        if p.exists():
            for sep in "._":
                for ext in ("md", "txt"):
                    paths.extend(p.glob(f"*{sep}{ext}"))

    sn_exp = data.get("standardnotes_export")
    if sn_exp:
        p = Path(sn_exp).expanduser()
        if p.exists():
            paths.append(p)

    evernote_dir = Path("./data/private/Evernote")
    if evernote_dir.exists():
        paths.extend(evernote_dir.glob("*.md"))

    openelfbar = data.get("openelfbar")
    if openelfbar:
        p = Path(openelfbar).expanduser()
        if p.exists():
            paths.append(p)

    if not paths:
        return None

    blob = json.dumps(
        {
            "v": 1,
            "fp": files_fingerprint(paths),
            "qcfg": qcfg,
            "date_offset_hours": date_offset_hours,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _compute_daily_df(events: list[Event]) -> pd.DataFrame:
    """Vectorized daily aggregation matching :func:`to_series` per tag/substance."""
    date_offset_hours = load_config()["me"]["date_offset_hours"]
    df_src = _load_df.func("", date_offset_hours, events)
    if df_src.empty:
        return pd.DataFrame()

    all_dates = pd.DatetimeIndex(df_src["date"])
    full_idx = pd.date_range(all_dates.min(), all_dates.max(), freq="D")

    tags = sorted({tag for e in events for tag in e.data.get("tags", [])})
    tag_pivot = (
        df_src.groupby(["date", "tag"]).size().unstack(fill_value=0)
        if tags
        else pd.DataFrame()
    )
    if not tag_pivot.empty:
        tag_pivot.index = pd.DatetimeIndex(tag_pivot.index)
        tag_pivot = tag_pivot.reindex(full_idx, fill_value=0)
    tag_cols: dict[str, pd.Series] = {}
    for tag in tags:
        if tag in tag_pivot.columns:
            tag_cols[f"tag:{tag}"] = tag_pivot[tag].astype(float)
        else:
            tag_cols[f"tag:{tag}"] = pd.Series(0.0, index=full_idx)

    sub_df = df_src[df_src["substance"].notna() & (df_src["substance"] != "")]
    subst_cols: dict[str, pd.Series] = {}
    if not sub_df.empty:
        sub_pivot = (
            sub_df.groupby(["date", "substance"])["dose"].sum().unstack(fill_value=0.0)
        )
        sub_pivot.index = pd.DatetimeIndex(sub_pivot.index)
        sub_pivot = sub_pivot.reindex(full_idx, fill_value=0.0)
        for subst in sub_pivot.columns:
            col = str(subst).lower().replace("-", "").replace(" ", "")
            subst_cols[col] = sub_pivot[subst].astype(float)

    df = pd.concat(
        [
            pd.DataFrame(tag_cols, index=full_idx),
            pd.DataFrame(subst_cols, index=full_idx),
        ],
        axis=1,
    )
    return df.fillna(0.0)


def load_daily_df(events: list[Event] | None = None) -> pd.DataFrame:
    """Returns a daily dataframe"""
    if events is not None:
        return _compute_daily_df(list(events))

    date_offset_hours = load_config()["me"]["date_offset_hours"]
    key = _qslang_sources_cache_key(date_offset_hours)
    if key is None:
        return _compute_daily_df(list(load_events()))
    return cached_pickle(
        "qslang-daily",
        key,
        lambda: _compute_daily_df(list(load_events())),
    )


def _missing_dates():
    # Useful helper function to find dates without any entries
    df = load_df()
    date_offset = timedelta(hours=load_config()["me"]["date_offset_hours"])
    dates_with_entries = sorted({(d - date_offset).date() for d in df["timestamp"]})
    all_dates = sorted(
        d.date()
        for d in pd.date_range(min(dates_with_entries), max(dates_with_entries))
    )
    dates_without_entries = sorted(set(all_dates) - set(dates_with_entries))
    print(dates_without_entries)


# Entrypoint
main = qslang_main


if __name__ == "__main__":
    _missing_dates()
    # main()
