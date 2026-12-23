"""T212 orders that time out part-filled report what traded instead of 'not filled'."""

from __future__ import annotations

import pytest

from Strategy_Auto_Trader.broker.types import OrderRequest
from tests.broker.test_t212_adapter import FakeRequest, make_adapter


def _positions(qty, price=200.0):
    return [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": qty, "currentPrice": price}]


def _run(monkeypatch, responses, held=100.0, qty=25, fill_timeout=0.0):
    adapter = make_adapter(fill_timeout=fill_timeout)
    adapter._last_known_positions = {"AAPL": {"quantity": held, "currentPrice": 200.0}}
    monkeypatch.setattr(adapter, "_request", FakeRequest(responses))
    return adapter, adapter.place_order(OrderRequest("AAPL", "SELL", qty))


def test_partial_reported_with_final_quantity_after_cancel(monkeypatch):
    adapter, fill = _run(monkeypatch, [
        {"id": 1}, {"status": "PARTIALLY_FILLED", "filledQuantity": -10}, _positions(90.0), {},
        {"status": "CANCELLED", "filledQuantity": -12, "fillPrice": 201.0},
    ])
    assert (fill.quantity, fill.partial, fill.fill_price) == (12, True, 201.0)
    assert adapter._last_known_positions["AAPL"]["quantity"] == 88.0
    assert adapter._pending_cancels == []


def test_partial_inferred_from_holding_when_order_is_unreadable(monkeypatch):
    adapter, fill = _run(monkeypatch, [{"id": 1}, {}, _positions(90.0), {}, {}])
    assert (fill.quantity, fill.partial, fill.fill_price) == (10, True, 200.0)
    assert len(adapter._pending_cancels) == 1  # cancel never confirmed, so keep checking


@pytest.mark.parametrize("post_qty", [130.0, 40.0])
def test_holding_move_that_cannot_be_this_order_is_not_a_fill(monkeypatch, post_qty):
    _, fill = _run(monkeypatch, [{"id": 1}, {}, _positions(post_qty), {}])
    assert fill is None


def test_order_completing_during_the_cancel_is_a_full_fill(monkeypatch):
    adapter, fill = _run(monkeypatch, [
        {"id": 1}, {"status": "PARTIALLY_FILLED", "filledQuantity": 10}, _positions(90.0), {},
        {"status": "FILLED", "filledQuantity": 25, "fillPrice": 201.0},
    ])
    assert (fill.quantity, fill.partial) == (25, False)
    assert adapter._pending_cancels == []


def test_broker_cancelled_order_reports_its_partial(monkeypatch):
    _, fill = _run(monkeypatch, [{"id": 1}, {"status": "CANCELLED", "filledQuantity": 5, "fillPrice": 200.0}])
    assert (fill.quantity, fill.partial) == (5, True)


def test_second_chunk_is_measured_from_after_the_first(monkeypatch):
    """No position read happens between chunks, so the first fill must move the baseline."""
    adapter, _ = _run(monkeypatch, [{"id": 1}, {"status": "FILLED", "fillPrice": 200.0}])
    monkeypatch.setattr(adapter, "_request", FakeRequest([{"id": 2}, {}, _positions(50.0)]))
    fill = adapter.place_order(OrderRequest("AAPL", "SELL", 25))
    assert fill is not None and fill.quantity == 25 and not fill.partial


class _Clock:
    """Stands in for the adapter's `time`: sleeping advances it, so polling runs instantly."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _run_clocked(monkeypatch, order_reads, position_reads):
    """Sell 25 of 100 with the real 300s deadline. Each script repeats its last entry."""
    clock = _Clock()
    monkeypatch.setattr("Strategy_Auto_Trader.broker.t212_adapter.time", clock)
    adapter = make_adapter()
    adapter._last_known_positions = {"AAPL": {"quantity": 100.0, "currentPrice": 200.0}}

    def request(method, path, body=None):
        if method == "POST":
            return {"id": 1}
        if method == "DELETE":
            return {}
        script = position_reads if path.endswith("/positions") else order_reads
        value = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(adapter, "_request", request)
    return clock, adapter, adapter.place_order(OrderRequest("AAPL", "SELL", 25))


def test_fill_that_reads_404_is_confirmed_in_seconds(monkeypatch):
    clock, adapter, fill = _run_clocked(monkeypatch, [{"status": "NEW"}, {}], [_positions(75.0)])
    assert fill.quantity == 25 and not fill.partial
    assert clock.now <= 10
    assert adapter._pending_cancels == []


def test_early_check_waits_for_a_lagging_position(monkeypatch):
    clock, _, fill = _run_clocked(monkeypatch, [{}], [_positions(100.0), _positions(90.0), _positions(75.0)])
    assert fill.quantity == 25 and not fill.partial
    assert clock.now <= 25


def test_failed_early_check_keeps_polling(monkeypatch):
    _, _, fill = _run_clocked(monkeypatch, [{}], [RuntimeError("T212 failed: 429"), _positions(75.0)])
    assert fill.quantity == 25


def test_working_order_still_gets_the_full_deadline(monkeypatch):
    clock, adapter, fill = _run_clocked(monkeypatch, [{"status": "NEW"}], [_positions(100.0)])
    assert fill is None and clock.now >= 300
    assert len(adapter._pending_cancels) == 1
