"""Tests for core/market_holidays.py, checked against published exchange calendars."""

from __future__ import annotations

from datetime import date, time

import pytest

from Strategy_Auto_Trader.core import market_holidays
from Strategy_Auto_Trader.core.market_holidays import LONDON, NEW_YORK, early_close, is_market_holiday


def _weekday_holidays(timezone: str, year: int) -> list[str]:
    days = (date.fromordinal(n) for n in range(date(year, 1, 1).toordinal(), date(year, 12, 31).toordinal() + 1))
    return [d.strftime("%m-%d") for d in days if d.weekday() < 5 and is_market_holiday(timezone, d)]


@pytest.mark.parametrize("year,expected", [
    (2024, ["01-01", "03-29", "04-01", "05-06", "05-27", "08-26", "12-25", "12-26"]),
    (2026, ["01-01", "04-03", "04-06", "05-04", "05-25", "08-31", "12-25", "12-28"]),
    (2027, ["01-01", "03-26", "03-29", "05-03", "05-31", "08-30", "12-27", "12-28"]),
])
def test_lse_full_year(year, expected):
    assert _weekday_holidays(LONDON, year) == expected


@pytest.mark.parametrize("year,expected", [
    (2024, ["01-01", "01-15", "02-19", "03-29", "05-27", "06-19", "07-04", "09-02", "11-28", "12-25"]),
    (2026, ["01-01", "01-19", "02-16", "04-03", "05-25", "06-19", "07-03", "09-07", "11-26", "12-25"]),
    (2027, ["01-01", "01-18", "02-15", "03-26", "05-31", "06-18", "07-05", "09-06", "11-25", "12-24"]),
])
def test_nyse_full_year(year, expected):
    assert _weekday_holidays(NEW_YORK, year) == expected


def test_boxing_day_substitute_shuts_london_but_not_new_york():
    assert is_market_holiday(LONDON, date(2026, 12, 28))
    assert not is_market_holiday(NEW_YORK, date(2026, 12, 28))


def test_christmas_on_sunday_gives_london_monday_and_tuesday():
    assert is_market_holiday(LONDON, date(2022, 12, 26))
    assert is_market_holiday(LONDON, date(2022, 12, 27))


def test_saturday_new_year_is_not_observed_on_friday_in_new_york():
    assert not is_market_holiday(NEW_YORK, date(2027, 12, 31))
    assert is_market_holiday(LONDON, date(2028, 1, 3))


@pytest.mark.parametrize("timezone,day,expected", [
    (LONDON, date(2026, 12, 24), time(12, 30)),
    (LONDON, date(2026, 12, 31), time(12, 30)),
    (LONDON, date(2023, 12, 22), time(12, 30)),   # 24 Dec was a Sunday: moves to the Friday
    (LONDON, date(2026, 12, 30), None),
    (NEW_YORK, date(2026, 11, 27), time(13, 0)),
    (NEW_YORK, date(2024, 11, 29), time(13, 0)),  # November starting on a Friday
    (NEW_YORK, date(2026, 12, 24), time(13, 0)),
    (NEW_YORK, date(2025, 7, 3), time(13, 0)),
    (NEW_YORK, date(2026, 7, 3), None),           # full closure: 4 July observed
    (NEW_YORK, date(2027, 12, 24), None),         # full closure: Christmas observed
    (NEW_YORK, date(2026, 12, 31), None),
])
def test_early_close(timezone, day, expected):
    assert early_close(timezone, day) == expected


def test_one_off_closure_is_honoured(monkeypatch):
    day = date(2026, 7, 1)
    assert not is_market_holiday(LONDON, day)
    monkeypatch.setitem(market_holidays.ONE_OFF_CLOSURES, LONDON, frozenset({day}))
    assert is_market_holiday(LONDON, day)


def test_unknown_timezone_has_no_holidays():
    assert not is_market_holiday("Asia/Tokyo", date(2026, 12, 25))
    assert early_close("Asia/Tokyo", date(2026, 12, 24)) is None
