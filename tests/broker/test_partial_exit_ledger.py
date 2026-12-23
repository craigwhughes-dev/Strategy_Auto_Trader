"""A part-filled SELL keeps the unsold units in the ledger, on every path that records an exit."""

from __future__ import annotations

import logging
from unittest import mock

import pytest

from Strategy_Auto_Trader.broker.portfolio import PortfolioManager
from Strategy_Auto_Trader.broker.types import FillResult
from Strategy_Auto_Trader.markov_cli import manual_commands

LOG = logging.getLogger("test_partial_exit_ledger")


@pytest.fixture
def ledger(tmp_path):
    pm = PortfolioManager(20_000, tmp_path / "state.json")
    pm.record_entry("AAPL", FillResult("AAPL", "BUY", 100.0, 10, "t"), 0.5, 90.0, 120.0,
                    market="sp500", currency="USD")
    return pm


def _sell(quantity, partial):
    return FillResult("AAPL", "SELL", 110.0, quantity, "t", partial=partial)


def test_partial_exit_keeps_the_rest_and_splits_entry_cost(ledger):
    entry_cost = ledger.positions["AAPL"]["entry_cost"]
    ledger.record_exit("AAPL", _sell(4, True))
    pos = ledger.positions["AAPL"]
    assert (pos["quantity"], pos["cost_value"], pos["stop_level"]) == (6, 600.0, 90.0)
    assert pos["entry_cost"] == pytest.approx(entry_cost * 0.6)
    ledger.record_exit("AAPL", _sell(6, False))
    assert "AAPL" not in ledger.positions


def test_full_exit_still_removes_the_position(ledger):
    ledger.record_exit("AAPL", _sell(10, False))
    assert "AAPL" not in ledger.positions


def test_manual_sell_keeps_the_rest(ledger):
    broker = mock.Mock()
    broker.place_order.return_value = _sell(4, True)
    ok, fill, _ = manual_commands._execute_sell("AAPL", ledger, broker, LOG)
    assert ok and fill.quantity == 4
    assert ledger.positions["AAPL"]["quantity"] == 6


def test_sell_all_reports_a_partial_as_incomplete(ledger):
    broker = mock.Mock()
    broker.place_order.return_value = _sell(4, True)
    ok, fills, summary = manual_commands._execute_sell_all(ledger, broker, LOG)
    assert not ok and len(fills) == 1 and "still held" in summary
    assert ledger.positions["AAPL"]["quantity"] == 6
