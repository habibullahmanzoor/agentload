"""Completed-hour clocks for the proposed independent evaluation.

These functions preserve the published UCI clock, including its documented
daylight-saving conventions. They do not reconstruct physical elapsed time.
Actual publication delays are unavailable in these retrospective datasets.
"""
import pandas as pd


def opsd_completed_hours(stamps):
    """OPSD labels interval starts in UTC; use fixed UTC+1 completion labels."""
    return pd.DatetimeIndex(pd.to_datetime(stamps, utc=True)).tz_localize(None) + pd.Timedelta(hours=2)


def uci_completed_hours(stamps, values):
    """Aggregate four quarter-hour-end observations; require every observation."""
    clock = pd.DatetimeIndex(pd.to_datetime(stamps))
    if clock.has_duplicates or not clock.is_monotonic_increasing:
        raise ValueError("UCI interval timestamps are duplicated or unsorted")
    if not ((clock.minute % 15 == 0) & (clock.second == 0)).all():
        raise ValueError("UCI observations are off the quarter-hour grid")
    frame = values.copy()
    frame.index = clock
    grouped = frame.groupby(clock.ceil("h"))
    means = grouped.mean().where(grouped.count() == 4)
    return means.reindex(pd.date_range(means.index.min(), means.index.max(), freq="h"))
