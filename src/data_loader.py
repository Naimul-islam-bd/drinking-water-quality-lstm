"""Fetch daily water-quality data from USGS NWIS and tidy it into one frame.

The heavy lifting is done by the USGS-maintained ``dataretrieval`` package. The
only real work here is turning NWIS' column names (e.g. ``63680_Mean``) into the
human-readable names defined in :mod:`src.config`, and caching the raw pull so
the notebooks do not hammer the web service on every re-run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src import config


def _cache_path(site: str, cache_dir: Path) -> Path:
    return cache_dir / f"raw_{site}.csv"


def _rename_nwis_columns(df: pd.DataFrame, parameters: dict[str, str]) -> pd.DataFrame:
    """Rename NWIS value columns to friendly names; drop the qualifier columns.

    NWIS daily-value columns look like ``63680_Mean`` (value) and
    ``63680_Mean_cd`` (a data-qualifier string). We keep the value column for
    each requested parameter code and discard everything else.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw frame as returned by ``dataretrieval.nwis.get_dv``.
    parameters : dict
        Mapping of USGS parameter code -> friendly column name.

    Returns
    -------
    pandas.DataFrame
        Frame with one column per parameter that was actually present.
    """
    renamed: dict[str, pd.Series] = {}
    for code, name in parameters.items():
        # A value column starts with the code and is not a "_cd" qualifier.
        candidates = [
            c for c in df.columns
            if c.startswith(code) and not c.endswith("_cd")
        ]
        if not candidates:
            continue
        # Prefer the daily-mean column when several statistics came back.
        mean_cols = [c for c in candidates if re.search(r"mean", c, re.I)]
        chosen = mean_cols[0] if mean_cols else candidates[0]
        renamed[name] = pd.to_numeric(df[chosen], errors="coerce")

    out = pd.DataFrame(renamed)
    # Reorder to the canonical feature order, keeping only what we got.
    cols = [c for c in config.FEATURES if c in out.columns]
    return out[cols]


def _to_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    """Force a clean, sorted, daily DatetimeIndex named ``date``."""
    idx = pd.to_datetime(df.index)
    df = df.copy()
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df.index.name = "date"
    return df


def coverage_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column coverage table: % present, n observations, first/last date."""
    rows = []
    for col in df.columns:
        s = df[col]
        present = s.notna()
        n = int(present.sum())
        first = s[present].index.min() if n else pd.NaT
        last = s[present].index.max() if n else pd.NaT
        rows.append(
            {
                "parameter": col,
                "coverage_pct": round(100 * n / len(df), 1) if len(df) else 0.0,
                "n_obs": n,
                "first": first,
                "last": last,
            }
        )
    return pd.DataFrame(rows).set_index("parameter")


def fetch_usgs_data(
    site: str = config.USGS_SITE,
    parameters: dict[str, str] | None = None,
    start: str | None = config.START_DATE,
    end: str | None = config.END_DATE,
    cache_dir: Path = config.DATA_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return a tidy daily DataFrame of water-quality variables for one site.

    Parameters
    ----------
    site : str
        USGS site number, e.g. ``"05464420"``.
    parameters : dict, optional
        Mapping of parameter code -> friendly name. Defaults to
        :data:`src.config.USGS_PARAMETERS`.
    start, end : str or None
        ``YYYY-MM-DD`` bounds. ``end=None`` means up to today.
    cache_dir : pathlib.Path
        Directory for the ``raw_<site>.csv`` cache.
    force_refresh : bool
        If True, ignore any cache and re-pull from NWIS.

    Returns
    -------
    pandas.DataFrame
        Daily frame indexed by date with one column per available parameter.
    """
    parameters = parameters or config.USGS_PARAMETERS
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(site, cache_dir)

    if cache.exists() and not force_refresh:
        df = pd.read_csv(cache, parse_dates=["date"], index_col="date")
        print(f"Loaded cached data from {cache} ({len(df)} rows).")
        return df

    # Imported lazily so the rest of the package (and the synthetic smoke test)
    # does not require network access just to import this module.
    from dataretrieval import nwis

    print(f"Fetching {site} from NWIS ({start} -> {end or 'today'}) ...")
    raw, _meta = nwis.get_dv(
        sites=site,
        parameterCd=list(parameters.keys()),
        statCd="00003",  # daily mean
        start=start,
        end=end,
        multi_index=False,
    )

    if raw is None or raw.empty:
        raise RuntimeError(
            f"NWIS returned no daily data for site {site}. "
            "Check the site number and parameter availability."
        )

    df = _rename_nwis_columns(raw, parameters)
    df = _to_daily_index(df)

    df.to_csv(cache)
    print(f"Cached {len(df)} rows to {cache}.")

    summary = coverage_summary(df)
    print("\nParameter coverage:")
    print(summary.to_string())

    return df
