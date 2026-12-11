import hashlib
import json
from pathlib import Path

import click
import pandas as pd

from ..cache import cached_pickle, files_fingerprint
from ..config import load_config
from ..load import fitbit, oura, whoop


# load heartrate from multiple sources, combine into a single dataframe
def load_heartrate_df() -> pd.DataFrame:
    dfs = []

    print("# Loading Oura heartrate data")
    oura_df = oura.load_heartrate_df()
    oura_df["source"] = "oura"
    dfs.append(oura_df)

    print("# Loading Fitbit heartrate data")
    fitbit_df = fitbit.load_heartrate_df()
    fitbit_df["source"] = "fitbit"
    dfs.append(fitbit_df)

    print("# Loading Whoop heartrate data")
    try:
        whoop_df = whoop.load_heartrate_df()
    except NotImplementedError as e:
        # Standard Whoop CSV export ships only daily HR (cycles), not per-minute.
        # Skip granular HR cleanly so the rest of the pipeline still runs.
        print(f"  Skipped: {e}")
    else:
        whoop_df["source"] = "whoop"
        dfs.append(whoop_df)

    df = pd.concat(dfs)
    df = df.sort_index()
    return df


def load_heartrate_minutes_df():
    """We consider using minute-resolution a decent starting point for summary heartrate data.

    NOTE: ignores source, combines all sources into a single point per freq.
    """
    df = load_heartrate_df().drop(columns=["source"])
    df = df.resample("1min").mean()
    return df


def _heartrate_cache_key(zones: dict[str, int], freq: str) -> str | None:
    try:
        data_cfg = load_config().get("data", {})
    except Exception:
        return None
    paths: list[Path] = []
    for key_name in ("oura-heartrate", "oura-sleep"):
        if key_name in data_cfg:
            p = Path(data_cfg[key_name]).expanduser()
            if p.exists():
                paths.append(p)
    if "fitbit" in data_cfg:
        fb = Path(data_cfg["fitbit"]).expanduser()
        if fb.exists():
            paths.extend(sorted(fb.glob("Global Export Data/heart_rate-*.json")))
    if "whoop" in data_cfg:
        wp = Path(data_cfg["whoop"]).expanduser()
        if wp.exists():
            paths.extend(sorted(wp.rglob("*.csv")))
    if not paths:
        return None
    blob = json.dumps(
        {
            "v": 1,
            "fp": files_fingerprint(paths),
            "zones": zones,
            "freq": freq,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_heartrate_summary_df(
    zones: dict[str, int] | None = None, freq="D"
) -> pd.DataFrame:
    """
    Load heartrates, group into freq, bin by zone, and return a dataframe.
    """
    if zones is None:
        zones = {"resting": 0, "low": 100, "med": 140, "high": 160}

    def _compute() -> pd.DataFrame:
        source_df = load_heartrate_minutes_df()
        df = pd.DataFrame()
        df["hr_mean"] = source_df["hr"].groupby(pd.Grouper(freq=freq)).mean()

        # compute time spent in each zone
        df_zones = pd.cut(
            source_df["hr"], bins=[*zones.values(), 300], labels=[*zones.keys()]
        )
        for zone in zones:
            df[f"hr_duration_{zone}"] = df_zones[df_zones == zone].groupby(
                pd.Grouper(freq=freq)
            ).count() * pd.Timedelta(minutes=1)
        # replace NaT with 0
        df = df.fillna(pd.Timedelta(0))
        return df

    key = _heartrate_cache_key(zones, freq)
    if key is None:
        return _compute()
    return cached_pickle("heartrate-summary", key, _compute)


@click.command()
@click.option("--freq", default="D")
def heartrate(freq: str):
    """Loads heartrate data."""
    df = load_heartrate_summary_df(freq=freq)
    print(df)


if __name__ == "__main__":
    heartrate()
