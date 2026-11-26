"""Trading calendar.

v1 uses a weekday calendar with fixed US holidays (pandas USFederalHolidayCalendar is *not* the NYSE
calendar, so we keep a small explicit NYSE rule set). Swap for ``exchange_calendars`` in production.
"""

from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)

TRADING_DAYS = 252


class NYSECalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("USIndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_BDAY = pd.offsets.CustomBusinessDay(calendar=NYSECalendar())


def business_sessions(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=_BDAY)


def is_session(day: str | pd.Timestamp) -> bool:
    d = pd.Timestamp(day).normalize()
    return len(business_sessions(d, d)) == 1


def previous_session(day: str | pd.Timestamp) -> pd.Timestamp:
    d = pd.Timestamp(day).normalize()
    return (d - _BDAY) if not is_session(d) else d


def next_session(day: str | pd.Timestamp) -> pd.Timestamp:
    """First trading session strictly after ``day``."""
    return pd.Timestamp(day).normalize() + _BDAY


def close_time_utc(day: pd.Timestamp, lag_minutes: int = 15) -> pd.Timestamp:
    """16:00 New York + lag, in UTC (DST-aware)."""
    local = pd.Timestamp(day.date()).tz_localize("America/New_York") + pd.Timedelta(hours=16, minutes=lag_minutes)
    return local.tz_convert("UTC")
