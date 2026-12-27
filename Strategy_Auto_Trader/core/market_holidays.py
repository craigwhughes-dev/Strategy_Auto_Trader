"""LSE and NYSE full-day closures and early closes, computed from rules.

Rules rather than a dated table, so there is nothing to refresh each year and no extra
dependency to sync into the prod checkout. One-off closures (royal events, moved bank
holidays, US days of mourning) cannot be derived from rules: add those to `ONE_OFF_CLOSURES`.

Exchanges are keyed by timezone because that is what each market's config already carries.
"""

from __future__ import annotations

from datetime import date, time
from functools import lru_cache

from pandas.tseries.holiday import (
    MO,
    TH,
    AbstractHolidayCalendar,
    DateOffset,
    EasterMonday,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    next_monday,
    next_monday_or_tuesday,
    previous_friday,
    sunday_to_monday,
)

LONDON = "Europe/London"
NEW_YORK = "America/New_York"

ONE_OFF_CLOSURES: dict[str, frozenset[date]] = {
    LONDON: frozenset(),
    NEW_YORK: frozenset(),
}


class _LseHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=next_monday),
        GoodFriday,
        EasterMonday,
        Holiday("Early May", month=5, day=1, offset=DateOffset(weekday=MO(1))),
        Holiday("Spring", month=5, day=31, offset=DateOffset(weekday=MO(-1))),
        Holiday("Summer", month=8, day=31, offset=DateOffset(weekday=MO(-1))),
        Holiday("Christmas Day", month=12, day=25, observance=next_monday),
        Holiday("Boxing Day", month=12, day=26, observance=next_monday_or_tuesday),
    ]


class _NyseHolidays(AbstractHolidayCalendar):
    rules = [
        # A Saturday New Year's Day is not observed on the Friday, unlike the other holidays.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


class _LseEarlyCloses(AbstractHolidayCalendar):
    rules = [
        Holiday("Last session before Christmas", month=12, day=24, observance=previous_friday),
        Holiday("Last session of the year", month=12, day=31, observance=previous_friday),
    ]


class _NyseEarlyCloses(AbstractHolidayCalendar):
    rules = [
        Holiday("Before Independence Day", month=7, day=3),
        Holiday("Day after Thanksgiving", month=11, day=1, offset=[DateOffset(weekday=TH(4)), DateOffset(days=1)]),
        Holiday("Christmas Eve", month=12, day=24),
    ]


_HOLIDAYS = {LONDON: _LseHolidays(), NEW_YORK: _NyseHolidays()}
_EARLY_CLOSES = {
    LONDON: (_LseEarlyCloses(), time(12, 30)),
    NEW_YORK: (_NyseEarlyCloses(), time(13, 0)),
}


@lru_cache(maxsize=32)
def _dates_in_year(calendar: AbstractHolidayCalendar, year: int) -> frozenset[date]:
    return frozenset(ts.date() for ts in calendar.holidays(date(year, 1, 1), date(year, 12, 31)))


def is_market_holiday(timezone: str, day: date) -> bool:
    """True when `day` is a full-day closure. Weekends are not covered here.

    A timezone with no known exchange has no holidays, i.e. behaves as before this existed.
    """
    calendar = _HOLIDAYS.get(timezone)
    if calendar is None:
        return False
    return day in ONE_OFF_CLOSURES[timezone] or day in _dates_in_year(calendar, day.year)


def early_close(timezone: str, day: date) -> time | None:
    """Local closing time if `day` is a shortened session, else None."""
    if timezone not in _EARLY_CLOSES or is_market_holiday(timezone, day):
        return None
    calendar, close = _EARLY_CLOSES[timezone]
    return close if day in _dates_in_year(calendar, day.year) else None
