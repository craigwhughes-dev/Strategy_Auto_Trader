"""Tests for allocation/shadow_benchmark.py."""

import json
from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from Strategy_Auto_Trader.allocation.shadow_benchmark import compute_shadow_benchmark

SINCE = date(2026, 12, 23)
CHRISTMAS = date(2026, 12, 25)


def _compute(closes: list[float]) -> dict | None:
    index = pd.date_range(SINCE, periods=len(closes), freq="D")
    history = pd.DataFrame({"Close": closes}, index=index, dtype=float)
    with patch("Strategy_Auto_Trader.allocation.shadow_benchmark.yf.Ticker") as ticker:
        ticker.return_value.history.return_value = history
        return compute_shadow_benchmark(SINCE, CHRISTMAS)


def test_pnl_from_first_to_last_close():
    result = _compute([100.0, 105.0, 110.0])
    assert result["entry_price"] == 100.0
    assert result["latest_price"] == 110.0
    assert result["value_gbp"] == pytest.approx(1100.0)
    assert result["pnl_gbp"] == pytest.approx(100.0)
    assert result["pnl_pct"] == pytest.approx(10.0)


def test_holiday_nan_close_uses_last_real_close():
    result = _compute([52590.0, 53110.0, float("nan")])
    assert result["latest_price"] == 53110.0
    json.dumps(result, allow_nan=False)  # raises if any NaN would reach app_status.json


@pytest.mark.parametrize("closes", [[], [float("nan")], [float("nan"), float("nan")]])
def test_no_usable_close_returns_none(closes):
    assert _compute(closes) is None
