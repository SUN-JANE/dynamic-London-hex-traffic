from __future__ import annotations

from typing import Iterable

import pandas as pd

from .io import logger

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None
    logger.warning("zoneinfo unavailable; times will be treated as naive")


DEFAULT_TZ = "Europe/London"


def time_index(cfg: dict) -> pd.DatetimeIndex:
    """Return a pandas DatetimeIndex covering the configured day at the bin size."""

    time_cfg = cfg.get("time", {})
    date_str = time_cfg.get("date")
    if not date_str:
        raise ValueError("time.date missing from config")

    freq = time_cfg.get("bin", "1H")
    if isinstance(freq, str):
        freq = freq.replace("H", "h")
    tz_name = time_cfg.get("timezone", DEFAULT_TZ)
    tz = ZoneInfo(tz_name) if ZoneInfo else None

    start = pd.Timestamp(date_str)
    if tz:
        start = start.tz_localize(tz)
    end = start + pd.Timedelta(days=1)
    return pd.date_range(start=start, end=end, freq=freq, inclusive="left")


def to_datetime(series: Iterable, tz: str | None = DEFAULT_TZ) -> pd.Series:
    """Parse datetimes and optionally localise to timezone."""

    result = pd.to_datetime(series, errors="coerce")
    if tz and ZoneInfo and getattr(result.dt, "tz", None) is None:
        result = result.dt.tz_localize(ZoneInfo(tz), ambiguous="NaT", nonexistent="shift_forward")
    return result


def bin_datetimes(values: pd.Series, bins: pd.DatetimeIndex) -> pd.Series:
    """Assign datetimes to bins (left-inclusive, right-exclusive)."""

    if bins.tz is not None:
        series_tz = getattr(values.dt, "tz", None)
        if series_tz is None:
            values = values.dt.tz_localize(bins.tz, ambiguous="NaT", nonexistent="shift_forward")
        elif series_tz != bins.tz:
            values = values.dt.tz_convert(bins.tz)
    return pd.cut(values, bins, right=False, labels=bins)
