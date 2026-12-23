"""Tier switches end to end: allocator + chunked execution against a simulated T212 account."""

from __future__ import annotations

from datetime import date
import logging

import pytest

from Strategy_Auto_Trader.allocation.allocation_manager import MultiTierAllocationManager
from Strategy_Auto_Trader.broker.types import FillResult, InsufficientFundsError
from Strategy_Auto_Trader.markov_cli import live_daemon

LOG = logging.getLogger("test_tier_switch_execution")
PRICES = {"EQGB.L": 400.0, "CSH2.L": 120.0}
TODAY = date(2026, 12, 23)
CALM, SPIKE = 20.0, 27.0


class Account:
    """T212 stand-in. `script` maps the nth order (from 0) to a filled fraction; default fills whole."""

    def __init__(self, cash, positions, script=None, buy_reserve=0.065):
        self.cash, self.positions = cash, dict(positions)
        self.script, self.buy_reserve = script or {}, buy_reserve
        self.sent = []

    def place_order(self, order):
        value = order.quantity * PRICES[order.ticker]
        if order.action == "BUY" and value * (1 + self.buy_reserve) > self.cash + 1e-6:
            raise InsufficientFundsError("insufficient-free-for-stocks-buy")
        share = self.script.get(len(self.sent), 1.0)
        self.sent.append((order.action, order.ticker, value))
        if share == 0:
            return None
        qty = order.quantity * share
        sign = 1 if order.action == "BUY" else -1
        self.positions[order.ticker] = self.positions.get(order.ticker, 0.0) + sign * qty
        self.cash -= sign * qty * PRICES[order.ticker]
        return FillResult(order.ticker, order.action, PRICES[order.ticker], qty, "t", partial=share < 1)

    def value(self, ticker):
        return self.positions.get(ticker, 0.0) * PRICES[ticker]


class Ledger:
    def record_tier_fill(self, *args): pass
    def save(self): pass


@pytest.fixture
def alerts(monkeypatch):
    sent = []
    monkeypatch.setattr("Strategy_Auto_Trader.output.emailer.send_incomplete_switch_alert",
                        lambda target, short: sent.append((target, short)))
    monkeypatch.setattr(live_daemon, "save_daemon_state", lambda state: None)
    return sent


def _mgr(held, max_order_gbp=10_000.0, cash=0.0):
    m = MultiTierAllocationManager(vxn_threshold=23, vxn_exit_threshold=24, lower_tiers_enabled=False,
                                   max_order_gbp=max_order_gbp)
    m.current_asset = held
    m.release_cash(cash)
    return m


def _cycle(m, acct, vxn, state=None, config=None):
    acct.sent.clear()
    orders = m.rebalance(TODAY, vxn=vxn, vix=25.0, current_price=PRICES,
                         available_cash=m.spendable_cash(acct.cash), positions=acct.positions, logger=LOG)
    live_daemon._execute_allocation_orders(
        orders, m, acct, Ledger(), config or {}, {} if state is None else state,
        PRICES, "ftse", LOG, before_order=lambda: None)
    return acct.sent


def _in_nasdaq(**kw):
    return Account(50.0, {"EQGB.L": 150.0, "CSH2.L": 0.08}, **kw)


def _in_cash(**kw):
    return Account(50.0, {"EQGB.L": 0.02, "CSH2.L": 500.0}, **kw)


def test_exit_sells_everything_in_chunks_before_buying(alerts):
    acct = _in_nasdaq()
    sent = list(_cycle(_mgr("EQGB.L", cash=50.0), acct, SPIKE))
    actions = [a for a, _, _ in sent]
    assert actions == sorted(actions, reverse=True)  # all SELLs, then all BUYs
    assert actions.count("SELL") == 6
    assert max(v for _, _, v in sent) <= 10_050
    assert acct.value("EQGB.L") == pytest.approx(12, abs=5)
    assert acct.value("CSH2.L") > 59_800
    assert alerts == []


def test_entry_alternates_sells_and_buys(alerts):
    acct = _in_cash()
    sent = list(_cycle(_mgr("CSH2.L", cash=50.0), acct, CALM))
    assert [a for a, _, _ in sent[:6]] == ["SELL", "BUY"] * 3
    assert max(v for _, _, v in sent) <= 10_050
    assert acct.value("EQGB.L") > 59_800
    assert alerts == []


def test_zero_max_order_sends_the_sell_whole(alerts):
    acct = _in_nasdaq()
    sent = list(_cycle(_mgr("EQGB.L", max_order_gbp=0.0, cash=50.0), acct, SPIKE))
    assert [v for a, _, v in sent if a == "SELL"] == [pytest.approx(59_988, abs=10)]


def test_unfilled_sell_is_resent_next_cycle(alerts):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq(script={0: 0})
    _cycle(m, acct, SPIKE)
    assert acct.value("EQGB.L") == 60_000 and m.switch_pending
    acct.script = {}
    _cycle(m, acct, SPIKE)
    assert acct.value("EQGB.L") < 20 and acct.value("CSH2.L") > 59_800
    _cycle(m, acct, SPIKE)
    assert not m.switch_pending


def test_failed_sell_stops_the_leg_and_parks_only_what_was_freed(alerts):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq(script={2: 0.5})
    sent = list(_cycle(m, acct, SPIKE))
    assert [a for a, _, _ in sent].count("SELL") == 3
    assert acct.value("EQGB.L") == pytest.approx(35_000)
    assert 24_500 < acct.value("CSH2.L") < 25_100
    assert acct.cash >= 0


def test_mostly_filled_switch_survives_the_nightly_bounce(alerts):
    """More than half sold: the largest holding is already the new tier, so adoption alone would strand the rest."""
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq(script={4: 0})
    _cycle(m, acct, SPIKE)
    assert acct.value("EQGB.L") == pytest.approx(20_000)

    restarted = _mgr("VUSA", cash=acct.cash)
    restarted.restore_last_signal(m.to_persisted_dict())
    restarted.adopt_held_tier(acct.positions, PRICES, LOG)
    assert restarted.current_asset == "CSH2.L" and restarted.switch_pending
    acct.script = {}
    _cycle(restarted, acct, SPIKE)
    assert acct.value("EQGB.L") < 20


def test_signal_reversing_mid_switch_goes_back(alerts):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq(script={3: 0})
    _cycle(m, acct, SPIKE)
    acct.script = {}
    _cycle(m, acct, CALM)
    assert acct.value("EQGB.L") > 59_800 and acct.value("CSH2.L") < 200


def test_reading_inside_the_deadband_does_not_undo_a_started_exit(alerts):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq(script={0: 0})
    _cycle(m, acct, SPIKE)
    acct.script = {}
    _cycle(m, acct, 23.5)
    assert acct.value("EQGB.L") < 20


def test_settled_book_keeps_a_manual_holding(alerts):
    m, acct = _mgr("CSH2.L"), Account(0.0, {"EQGB.L": 5.0, "CSH2.L": 400.0})
    assert _cycle(m, acct, SPIKE) == []


def test_failed_target_buy_stops_further_sells_then_recovers(alerts):
    m, acct = _mgr("CSH2.L", cash=50.0), _in_cash(script={1: 0})
    sent = list(_cycle(m, acct, CALM))
    assert [a for a, _, _ in sent] == ["SELL", "BUY"]
    acct.script = {}
    _cycle(m, acct, CALM)
    assert acct.value("EQGB.L") > 59_000  # 7% headroom on the cash already in hand waits a cycle
    _cycle(m, acct, CALM)
    assert acct.value("EQGB.L") > 59_800


def test_alert_sent_once_per_target_per_day(alerts):
    m, acct, state = _mgr("EQGB.L", cash=50.0), _in_nasdaq(script={0: 0}), {}
    _cycle(m, acct, SPIKE, state)
    _cycle(m, acct, SPIKE, state)
    assert len(alerts) == 1
    target, short = alerts[0]
    assert target == "CSH2.L" and short[0][:2] == ("SELL", "EQGB.L") and short[0][3] == 0


def test_paused_daemon_sells_but_does_not_buy(alerts):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq()
    sent = list(_cycle(m, acct, SPIKE, {"paused_by_user": True}))
    assert {a for a, _, _ in sent} == {"SELL"}
    assert alerts == []


def test_closed_exchange_defers_without_alert_and_resumes(alerts, monkeypatch):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq()
    config = {"markets": {"ftse": {"timezone": "Europe/London"}}}
    monkeypatch.setattr(live_daemon, "is_trading_hours", lambda *a, **k: False)
    assert _cycle(m, acct, SPIKE, config=config) == []
    assert alerts == [] and m.switch_pending
    monkeypatch.setattr(live_daemon, "is_trading_hours", lambda *a, **k: True)
    _cycle(m, acct, SPIKE, config=config)
    assert acct.value("EQGB.L") < 20


def test_fill_without_a_price_is_valued_at_the_quote(alerts):
    m, acct = _mgr("EQGB.L", cash=50.0), _in_nasdaq()
    real = acct.place_order

    def unpriced(order):
        fill = real(order)
        fill.fill_price = 0.0
        return fill

    acct.place_order = unpriced
    _cycle(m, acct, SPIKE)
    assert acct.value("CSH2.L") > 59_800


def test_late_fill_is_credited_only_while_switching():
    m = _mgr("CSH2.L", cash=0.0)
    m.note_unseen_fills({"EQGB.L": 150.0}, {"EQGB.L": 125.0}, PRICES)
    assert m.cash_budget == 0.0
    m.switch_pending = True
    m.note_unseen_fills({"EQGB.L": 150.0}, {"EQGB.L": 125.0}, PRICES)
    assert m.cash_budget == pytest.approx(10_000, rel=1e-3)


def test_max_order_config():
    assert MultiTierAllocationManager.from_config({"max_order_gbp": 20000}).max_order_gbp == 20_000
    assert MultiTierAllocationManager().max_order_gbp == 10_000
    with pytest.raises(ValueError, match="max_order_gbp"):
        MultiTierAllocationManager(max_order_gbp=-1)


def test_alert_email_builds(monkeypatch):
    from Strategy_Auto_Trader.output import emailer
    sent = []
    monkeypatch.setattr(emailer, "_send", lambda subject, html, to=None: sent.append((subject, html)))
    emailer.send_incomplete_switch_alert("CSH2.L", [("SELL", "EQGB.L", 60_000.0, 25_000.0)])
    assert "CSH2.L" in sent[0][0] and "25,000" in sent[0][1]
