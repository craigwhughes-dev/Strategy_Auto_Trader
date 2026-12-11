"""Tests for the Trading212 adapter and its account-identity guard.

T212Adapter._request() is the sole network seam — every test replaces it
with a stub rather than hitting the real API, mirroring how ibkr_adapter
tests fake the ib_async IB object.
"""

from __future__ import annotations

import pytest

from Strategy_Auto_Trader.broker.t212_adapter import (
    T212Adapter,
    T212AccountMismatchError,
)
from Strategy_Auto_Trader.broker.protocols import BrokerAdapterProtocol
from Strategy_Auto_Trader.broker.types import OrderRequest, StopOrderRequest
from Strategy_Auto_Trader.broker import t212_symbols


SYMBOL_MAP = {"AAPL": "AAPL_US_EQ", "SPY": "SPY_US_EQ"}


def make_adapter(**kwargs):
    kwargs.setdefault("symbol_map", dict(SYMBOL_MAP))
    return T212Adapter(api_key="k", api_secret="s", **kwargs)


class FakeRequest:
    """Records calls and returns queued responses in order."""

    def __init__(self, responses):
        self.calls = []
        self._responses = list(responses)

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        if not self._responses:
            raise AssertionError(f"no more stubbed responses, got {method} {path}")
        resp = self._responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


class TestProtocolAndGuard:
    def test_satisfies_protocol(self):
        assert isinstance(make_adapter(), BrokerAdapterProtocol)

    def test_demo_is_default_and_allowed_without_real_money(self):
        adapter = make_adapter()
        assert adapter._environment == "demo"
        assert adapter._base_url.startswith("https://demo.")

    def test_live_without_allow_live_account_raises(self):
        with pytest.raises(T212AccountMismatchError, match="allow_live_account"):
            make_adapter(environment="live", allow_live_account=False)

    def test_live_with_allow_live_account_constructs(self):
        adapter = make_adapter(environment="live", allow_live_account=True)
        assert adapter._base_url.startswith("https://live.")

    def test_invalid_environment_raises(self):
        with pytest.raises(ValueError):
            make_adapter(environment="paper")


class TestPlaceOrder:
    def test_buy_fills(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([
            {"id": 42},                                  # POST market order
            {"status": "FILLED", "fillPrice": 195.5},    # poll
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        fill = adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert fill.fill_price == pytest.approx(195.5)
        assert fill.quantity == 10
        method, path, body = fake.calls[0]
        assert method == "POST" and path == "/api/v0/equity/orders/market"
        assert body == {"ticker": "AAPL_US_EQ", "quantity": 10}

    def test_sell_sends_negative_quantity(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([
            {"id": 7},
            {"status": "FILLED", "fillPrice": 100.0},
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        adapter.place_order(OrderRequest("AAPL", "SELL", 5))
        _, _, body = fake.calls[0]
        assert body == {"ticker": "AAPL_US_EQ", "quantity": -5}

    def test_unmapped_ticker_raises(self):
        adapter = make_adapter()
        with pytest.raises(KeyError, match="no T212 instrument code"):
            adapter.place_order(OrderRequest("UNKNOWN", "BUY", 1))

    def test_rejected_order_returns_none(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([
            {"id": 8},
            {"status": "REJECTED"},
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.place_order(OrderRequest("AAPL", "BUY", 1)) is None

    def test_unfilled_at_deadline_cancels_and_registers_pending(self, monkeypatch):
        adapter = make_adapter(fill_timeout=0.0)
        fake = FakeRequest([
            {"id": 9},
            {"status": "WORKING"},   # single poll, deadline already passed
            {},                      # DELETE cancel response
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        result = adapter.place_order(OrderRequest("AAPL", "BUY", 1))
        assert result is None
        assert len(adapter._pending_cancels) == 1
        assert adapter._pending_cancels[0]["order_id"] == 9

    def test_timed_out_poll_confirmed_as_filled_via_position_delta(self, monkeypatch):
        """A fill that lands fast enough to be archived off the by-id endpoint before the poll ever
        reads FILLED must not be cancelled out from under the user — 404 "not visible yet" and 404
        "already filled and gone" look identical to _get_order, so the broker position moving by
        exactly the requested amount is what proves the fill (2026-10-21 live CSH2.L buy: a 6.63-share
        order filled but polled as status=None the whole way to the deadline, got DELETE-cancelled
        anyway, and desynced the internal ledger from the real position)."""
        adapter = make_adapter(fill_timeout=0.0)
        adapter._positions_cache = {"AAPL": {"quantity": 1.0, "currentPrice": 195.5}}
        adapter._positions_cache_at = 0.0
        fake = FakeRequest([
            {"id": 9},                                                                      # POST market order
            {},                                                                              # poll: 404 -> status=None, deadline already past
            [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 11.0, "currentPrice": 196.0}],  # GET positions
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        fill = adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert fill is not None
        assert fill.quantity == 10
        assert fill.fill_price == pytest.approx(196.0)
        assert adapter._pending_cancels == []
        assert all(call[0] != "DELETE" for call in fake.calls)

    def test_timed_out_poll_with_baseline_but_no_position_move_still_cancels(self, monkeypatch):
        """The position-delta check only short-circuits a real fill — when the position truly
        hasn't moved, a baseline must not change the original cancel-and-flag behavior."""
        adapter = make_adapter(fill_timeout=0.0)
        adapter._positions_cache = {"AAPL": {"quantity": 1.0, "currentPrice": 195.5}}
        adapter._positions_cache_at = 0.0
        fake = FakeRequest([
            {"id": 9},
            {"status": "WORKING"},
            [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 1.0, "currentPrice": 195.5}],  # unchanged
            {},                                                                                   # DELETE cancel
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        result = adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert result is None
        assert len(adapter._pending_cancels) == 1
        assert adapter._pending_cancels[0]["order_id"] == 9

    def test_cold_ttl_cache_falls_back_to_last_known_positions_for_delta_check(self, monkeypatch):
        """self._positions_cache alone being cold (TTL expired, or cleared by the previous order's
        own "next read must go to the API" reset) must not drop the delta-check fallback entirely:
        self._last_known_positions is never cleared, so it still holds whatever was last actually
        read, however many cycles ago, and that's enough of a baseline to run the check (2026-10-21
        CSH2.L miscredit: this call was the first broker call of its cycle, so the TTL cache alone
        was always going to be cold — the real fix can't depend on it being warm)."""
        adapter = make_adapter(fill_timeout=0.0)
        adapter._positions_cache = None
        adapter._last_known_positions = {"AAPL": {"quantity": 1.0, "currentPrice": 195.5}}
        fake = FakeRequest([
            {"id": 9},                                                                      # POST market order
            {},                                                                              # poll: 404 -> status=None, deadline already past
            [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 11.0, "currentPrice": 196.0}],  # GET positions
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        fill = adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert fill is not None
        assert fill.quantity == 10
        assert fill.fill_price == pytest.approx(196.0)
        assert adapter._pending_cancels == []
        assert all(call[0] != "DELETE" for call in fake.calls)

    def test_both_caches_cold_still_falls_back_to_cancel_and_flag(self, monkeypatch):
        """No positions read of any kind, ever (fresh adapter, or broker never reachable) means
        no baseline exists at all — must preserve the original safe behavior, not invent one."""
        adapter = make_adapter(fill_timeout=0.0)
        assert adapter._positions_cache is None and adapter._last_known_positions is None
        fake = FakeRequest([
            {"id": 9},
            {"status": "WORKING"},
            {},  # DELETE cancel response
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        result = adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert result is None
        assert len(adapter._pending_cancels) == 1

    def test_poll_interval_uses_the_gentler_constant_not_one_second(self, monkeypatch):
        """Regression: polling every 1s for up to fill_timeout seconds can itself burn through
        T212's rate quota confirming a single order (2026-10-19 CSH2.L buy, ~120 GET calls for
        one order). ORDER_POLL_INTERVAL_SECONDS (3.0) must be what's actually slept, not 1.0."""
        import Strategy_Auto_Trader.broker.t212_adapter as mod
        sleeps = []
        monkeypatch.setattr(mod.time, "sleep", lambda s: sleeps.append(s))
        adapter = make_adapter()
        fake = FakeRequest([
            {"id": 11},
            {"status": "WORKING"},
            {"status": "FILLED", "fillPrice": 100.0},
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        adapter.place_order(OrderRequest("AAPL", "BUY", 1))
        assert sleeps == [mod.ORDER_POLL_INTERVAL_SECONDS]

    def test_fill_poll_deadline_is_independent_of_http_timeout(self, monkeypatch):
        """Regression: the fill-poll deadline must use fill_timeout, not the per-request
        HTTP timeout — a tiny HTTP timeout (sized for one socket call) must not prematurely
        cancel an order that's still genuinely polling toward a fill (previously both used
        the same `timeout` value, so a single rate-limited status check mid-poll could burn
        the whole deadline and cancel a perfectly fine order — 2026-10-19 cold-start seed buys)."""
        import Strategy_Auto_Trader.broker.t212_adapter as mod
        monkeypatch.setattr(mod.time, "sleep", lambda s: None)
        adapter = make_adapter(timeout=0.0)  # tiny HTTP timeout, default fill_timeout
        fake = FakeRequest([
            {"id": 10},
            {"status": "WORKING"},
            {"status": "FILLED", "fillPrice": 100.0},
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        result = adapter.place_order(OrderRequest("AAPL", "BUY", 1))
        assert result is not None
        assert result.fill_price == 100.0


class TestCheckPendingCancels:
    def _record(self, order_id=9, **overrides):
        import time
        record = {
            "order_id": order_id, "ticker": "AAPL", "action": "BUY",
            "quantity": 1, "requested_at": time.monotonic(), "alerted": False,
        }
        record.update(overrides)
        return record

    def test_404_lookup_resolves_as_unknown_not_assumed_cancelled(self, monkeypatch):
        """Order vanishing from T212 (404) means it's gone, not unreachable — must stop
        polling, not retry every cycle indefinitely. But a 404 does NOT prove it was
        cancelled: a filled order can equally be no-longer-listed by the time this GET
        runs (confirmed live 2026-10-19 — a CSH2.L buy resolved this way had actually
        filled at T212). Must resolve as "unknown" so the caller checks real broker
        positions, not silently treat it as a clean, no-op cancel."""
        adapter = make_adapter()
        adapter._pending_cancels = [self._record()]
        fake = FakeRequest([RuntimeError("T212 GET /api/v0/equity/orders/9 failed: 404 {}")])
        monkeypatch.setattr(adapter, "_request", fake)

        events = adapter.check_pending_cancels()

        assert len(events) == 1
        assert events[0].outcome == "unknown"
        assert events[0].ticker == "AAPL"
        assert adapter._pending_cancels == []

    def test_non_404_lookup_failure_keeps_retrying(self, monkeypatch):
        adapter = make_adapter()
        adapter._pending_cancels = [self._record()]
        fake = FakeRequest([RuntimeError("T212 GET /api/v0/equity/orders/9 failed: 500 {}")])
        monkeypatch.setattr(adapter, "_request", fake)

        events = adapter.check_pending_cancels()

        assert events == []
        assert len(adapter._pending_cancels) == 1

    def test_filled_lookup_resolves_as_filled(self, monkeypatch):
        adapter = make_adapter()
        adapter._pending_cancels = [self._record()]
        fake = FakeRequest([{"status": "FILLED", "fillPrice": 195.5}])
        monkeypatch.setattr(adapter, "_request", fake)

        events = adapter.check_pending_cancels()

        assert len(events) == 1
        assert events[0].outcome == "filled"
        assert events[0].fill.fill_price == pytest.approx(195.5)
        assert adapter._pending_cancels == []

    def test_still_working_keeps_retrying(self, monkeypatch):
        adapter = make_adapter()
        adapter._pending_cancels = [self._record()]
        fake = FakeRequest([{"status": "WORKING"}])
        monkeypatch.setattr(adapter, "_request", fake)

        events = adapter.check_pending_cancels()

        assert events == []
        assert len(adapter._pending_cancels) == 1


class TestPositionsAndOrders:
    def test_get_open_positions_maps_back_to_yfinance_ticker(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([
            [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 10}],
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.get_open_positions() == {"AAPL": 10}

    def test_get_open_positions_skips_unmapped(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([
            [{"instrument": {"ticker": "MYSTERY_EQ"}, "quantity": 3},
             {"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 1}],
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.get_open_positions() == {"AAPL": 1}

    def test_get_open_positions_reads_positions_endpoint_and_keeps_fractions(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([
            [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 0.34094783}],
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.get_open_positions() == {"AAPL": pytest.approx(0.34094783)}
        assert fake.calls[0][1] == "/api/v0/equity/positions"

    def test_fetch_positions_updates_last_known_positions(self, monkeypatch):
        """_last_known_positions is place_order's fallback baseline when the TTL cache is cold —
        it must track every real read, not just the ones place_order itself triggers."""
        adapter = make_adapter()
        fake = FakeRequest([
            [{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 3}],
        ])
        monkeypatch.setattr(adapter, "_request", fake)
        adapter.get_open_positions()
        assert adapter._last_known_positions == {
            "AAPL": {"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 3}
        }

    def test_place_order_polls_through_transient_404(self, monkeypatch):
        adapter = make_adapter()
        monkeypatch.setattr("Strategy_Auto_Trader.broker.t212_adapter.time.sleep", lambda s: None)
        not_yet_visible = RuntimeError("T212 GET /api/v0/equity/orders/7 failed: 404 {\"detail\":\"Order not found\"}")
        fake = FakeRequest([{"id": 7}, not_yet_visible, {"status": "FILLED", "fillPrice": 201.0}])
        monkeypatch.setattr(adapter, "_request", fake)
        fill = adapter.place_order(OrderRequest("AAPL", "SELL", 5))
        assert fill is not None
        assert fill.fill_price == pytest.approx(201.0)

    def test_place_order_maps_free_cash_rejection_to_insufficient_funds(self, monkeypatch):
        from Strategy_Auto_Trader.broker.types import InsufficientFundsError
        adapter = make_adapter()
        rejected = RuntimeError('T212 POST /api/v0/equity/orders/market failed: 400 {"type":"/api-errors/insufficient-free-for-stocks-buy"}')
        monkeypatch.setattr(adapter, "_request", FakeRequest([rejected]))
        with pytest.raises(InsufficientFundsError):
            adapter.place_order(OrderRequest("AAPL", "BUY", 10))

    def test_network_error_on_order_cancels_matching_open_order_and_raises_ambiguous(self, monkeypatch):
        from Strategy_Auto_Trader.broker.types import AmbiguousOrderError
        adapter = make_adapter()
        open_orders = [{"id": 9, "ticker": "AAPL_US_EQ", "side": "BUY"}, {"id": 4, "ticker": "AAPL_US_EQ", "side": "SELL"}]
        fake = FakeRequest([TimeoutError("timed out"), open_orders, {}])
        monkeypatch.setattr(adapter, "_request", fake)
        with pytest.raises(AmbiguousOrderError):
            adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        deletes = [c for c in fake.calls if c[0] == "DELETE"]
        assert [c[1] for c in deletes] == ["/api/v0/equity/orders/9"]

    def test_rejection_is_not_reconciled(self, monkeypatch):
        adapter = make_adapter()
        rejected = RuntimeError('T212 POST /api/v0/equity/orders/market failed: 400 {"type":"/api-errors/quantity-precision-mismatch"}')
        fake = FakeRequest([rejected])
        monkeypatch.setattr(adapter, "_request", fake)
        with pytest.raises(RuntimeError, match="400"):
            adapter.place_order(OrderRequest("AAPL", "SELL", 1))
        assert len(fake.calls) == 1

    def test_ambiguous_error_still_raised_when_open_orders_cannot_be_listed(self, monkeypatch):
        from Strategy_Auto_Trader.broker.types import AmbiguousOrderError
        adapter = make_adapter()
        fake = FakeRequest([TimeoutError("timed out"), TimeoutError("list timed out")])
        monkeypatch.setattr(adapter, "_request", fake)
        with pytest.raises(AmbiguousOrderError):
            adapter.place_order(OrderRequest("AAPL", "BUY", 10))

    def test_get_available_cash_reads_account_summary(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([{"cash": {"availableToTrade": 15958.68}}])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.get_available_cash() == pytest.approx(15958.68)
        assert fake.calls[0][1] == "/api/v0/equity/account/summary"

    def test_cancel_stop_order_not_found(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([None])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.cancel_stop_order(123) == "NotFound"

    def test_cancel_stop_order_already_filled(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([{"status": "FILLED"}])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.cancel_stop_order(123) == "Filled"

    def test_cancel_stop_order_cancels(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([{"status": "WORKING"}, {}])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.cancel_stop_order(123) == "Cancelled"


class TestStopOrders:
    def test_place_stop_order_sends_negative_quantity(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([{"id": 55}])
        monkeypatch.setattr(adapter, "_request", fake)
        result = adapter.place_stop_order(StopOrderRequest("AAPL", 10, 190.0))
        assert result.perm_id == 55
        assert result.stop_price == 190.0
        _, _, body = fake.calls[0]
        assert body == {"ticker": "AAPL_US_EQ", "quantity": -10, "stopPrice": 190.0}


class TestPriceCache:
    def test_get_last_price_raises_when_neither_set_nor_held(self, monkeypatch):
        adapter = make_adapter()
        monkeypatch.setattr(adapter, "_request", FakeRequest([[]]))
        with pytest.raises(ValueError, match="no price available"):
            adapter.get_last_price("AAPL")

    def test_get_last_price_returns_cached_value_without_hitting_api(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([])
        monkeypatch.setattr(adapter, "_request", fake)
        adapter.set_prices({"AAPL": 201.25})
        assert adapter.get_last_price("AAPL") == pytest.approx(201.25)
        assert fake.calls == []

    def test_get_last_price_falls_back_to_held_position_current_price(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([[{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 2, "currentPrice": 201.5}]])
        monkeypatch.setattr(adapter, "_request", fake)
        assert adapter.get_last_price("AAPL") == pytest.approx(201.5)

    def test_held_prices_cached_within_ttl(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([[{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 2, "currentPrice": 201.5}]])
        monkeypatch.setattr(adapter, "_request", fake)
        clock = [1000.0]
        monkeypatch.setattr("Strategy_Auto_Trader.broker.t212_adapter.time.monotonic", lambda: clock[0])
        adapter.get_last_price("AAPL")
        clock[0] += 5.0
        assert adapter.get_last_price("AAPL") == pytest.approx(201.5)
        assert len(fake.calls) == 1

    def test_set_prices_takes_precedence_over_held_price(self, monkeypatch):
        adapter = make_adapter()
        fake = FakeRequest([[{"instrument": {"ticker": "AAPL_US_EQ"}, "quantity": 2, "currentPrice": 201.5}]])
        monkeypatch.setattr(adapter, "_request", fake)
        adapter.set_prices({"AAPL": 200.0})
        assert adapter.get_last_price("AAPL") == pytest.approx(200.0)
        assert fake.calls == []


class TestSymbolMap:
    def test_load_symbol_map_missing_file_returns_empty(self, tmp_path):
        assert t212_symbols.load_symbol_map(tmp_path / "nope.json") == {}

    def test_t212_ticker_raises_when_unmapped(self):
        with pytest.raises(KeyError, match="no T212 instrument code"):
            t212_symbols.t212_ticker("ZZZZ", {})

    def test_t212_ticker_resolves(self):
        assert t212_symbols.t212_ticker("AAPL", SYMBOL_MAP) == "AAPL_US_EQ"

    def test_yfinance_ticker_from_t212_inverse(self):
        assert t212_symbols.yfinance_ticker_from_t212("AAPL_US_EQ", SYMBOL_MAP) == "AAPL"

    def test_yfinance_ticker_from_t212_raises_when_unmapped(self):
        with pytest.raises(KeyError, match="reverse lookup"):
            t212_symbols.yfinance_ticker_from_t212("UNKNOWN_EQ", SYMBOL_MAP)


class TestOrderLogging:
    def test_free_cash_refusal_logs_t212_reason(self, monkeypatch, caplog):
        from Strategy_Auto_Trader.broker.types import InsufficientFundsError
        adapter = make_adapter()
        rejected = RuntimeError('T212 POST /api/v0/equity/orders/market failed: 400 {"type":"/api-errors/insufficient-free-for-stocks-buy"}')
        monkeypatch.setattr(adapter, "_request", FakeRequest([rejected]))
        with caplog.at_level("INFO", logger="Strategy_Auto_Trader.broker.t212_adapter"), pytest.raises(InsufficientFundsError):
            adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert "T212 refused BUY AAPL qty=10" in caplog.text
        assert "insufficient-free-for-stocks-buy" in caplog.text

    def test_accepted_and_filled_orders_are_logged(self, monkeypatch, caplog):
        adapter = make_adapter()
        monkeypatch.setattr(adapter, "_request", FakeRequest([{"id": 42}, {"status": "FILLED", "fillPrice": 195.5}]))
        with caplog.at_level("INFO", logger="Strategy_Auto_Trader.broker.t212_adapter"):
            adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert "T212 accepted BUY AAPL qty=10 as order 42" in caplog.text
        assert "T212 filled order 42 BUY AAPL qty=10 at 195.5" in caplog.text

    def test_ambiguous_order_with_no_open_match_logs_resolution(self, monkeypatch, caplog):
        from Strategy_Auto_Trader.broker.types import AmbiguousOrderError
        adapter = make_adapter()
        fake = FakeRequest([TimeoutError("timed out"), [{"id": 4, "ticker": "AAPL_US_EQ", "side": "SELL"}]])
        monkeypatch.setattr(adapter, "_request", fake)
        with caplog.at_level("INFO", logger="Strategy_Auto_Trader.broker.t212_adapter"), pytest.raises(AmbiguousOrderError):
            adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert "No open BUY AAPL order after ambiguous error" in caplog.text


class TestRateLimitRetry:
    """_request retries T212 429s; _send is the only place urlopen is called."""

    @staticmethod
    def _http_error(code, body='{"code":"BusinessException","context":{"type":"TooManyRequests"}}', retry_after=None):
        import email.message
        import io
        import urllib.error
        headers = email.message.Message()
        if retry_after is not None:
            headers["Retry-After"] = retry_after
        return urllib.error.HTTPError("https://demo.trading212.com/x", code, "err", headers, io.BytesIO(body.encode()))

    @staticmethod
    def _urlopen_script(monkeypatch, outcomes):
        """Replace urlopen with scripted outcomes: HTTPError instances raise, anything else is a 200 body."""
        import io
        import Strategy_Auto_Trader.broker.t212_adapter as mod
        calls = []

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake(req, timeout):
            calls.append(req.full_url)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return Resp(outcome)

        monkeypatch.setattr(mod.urllib.request, "urlopen", fake)
        return calls

    def test_429_honours_retry_after_then_succeeds(self, monkeypatch, caplog):
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        calls = self._urlopen_script(monkeypatch, [self._http_error(429, retry_after="7"), b'{"ok": true}'])
        with caplog.at_level("WARNING", logger="Strategy_Auto_Trader.broker.t212_adapter"):
            assert adapter._request("GET", "/api/v0/equity/account/summary") == {"ok": True}
        assert sleeps == [7.0]
        assert len(calls) == 2
        assert "rate limited (429), retry 1/4 in 7.0s" in caplog.text

    def test_429_without_retry_after_backs_off_exponentially(self, monkeypatch):
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        self._urlopen_script(monkeypatch, [self._http_error(429)] * 3 + [b'{}'])
        adapter._request("GET", "/api/v0/equity/orders")
        assert sleeps == [5.0, 10.0, 20.0]

    def test_retry_after_capped_at_max_wait(self, monkeypatch):
        from Strategy_Auto_Trader.broker.t212_adapter import RATE_LIMIT_MAX_WAIT_SECONDS
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        self._urlopen_script(monkeypatch, [self._http_error(429, retry_after="600"), b'{}'])
        adapter._request("GET", "/api/v0/equity/orders")
        assert sleeps == [RATE_LIMIT_MAX_WAIT_SECONDS]

    def test_non_numeric_retry_after_falls_back_to_backoff(self, monkeypatch):
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        self._urlopen_script(monkeypatch, [self._http_error(429, retry_after="Wed, 21 Oct 2026 07:28:00 GMT"), b'{}'])
        adapter._request("GET", "/api/v0/equity/orders")
        assert sleeps == [5.0]

    def test_persistent_429_raises_after_retries_with_429_in_message(self, monkeypatch):
        from Strategy_Auto_Trader.broker.t212_adapter import RATE_LIMIT_RETRIES
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        calls = self._urlopen_script(monkeypatch, [self._http_error(429)] * (RATE_LIMIT_RETRIES + 1))
        with pytest.raises(RuntimeError, match=r"failed: 429 "):
            adapter._request("GET", "/api/v0/equity/account/summary")
        assert len(calls) == RATE_LIMIT_RETRIES + 1
        assert len(sleeps) == RATE_LIMIT_RETRIES

    def test_other_http_errors_are_not_retried(self, monkeypatch):
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        calls = self._urlopen_script(monkeypatch, [self._http_error(400, body='{"type":"/api-errors/quantity-precision-mismatch"}')])
        with pytest.raises(RuntimeError, match="failed: 400"):
            adapter._request("POST", "/api/v0/equity/orders/market", {"ticker": "X", "quantity": 1})
        assert len(calls) == 1
        assert sleeps == []

    @pytest.mark.parametrize("code", [401, 403])
    def test_401_403_raise_authentication_error(self, monkeypatch, code):
        from Strategy_Auto_Trader.broker.t212_adapter import T212AuthenticationError
        adapter = make_adapter()
        calls = self._urlopen_script(monkeypatch, [self._http_error(code)])
        with pytest.raises(T212AuthenticationError, match=f"failed: {code}"):
            adapter._request("GET", "/api/v0/equity/account/info")
        assert len(calls) == 1

    def test_other_http_errors_are_not_authentication_errors(self, monkeypatch):
        from Strategy_Auto_Trader.broker.t212_adapter import T212AuthenticationError
        adapter = make_adapter()
        self._urlopen_script(monkeypatch, [self._http_error(500, body="boom")])
        with pytest.raises(RuntimeError) as exc_info:
            adapter._request("GET", "/api/v0/equity/account/info")
        assert not isinstance(exc_info.value, T212AuthenticationError)

    def test_market_order_survives_429_on_post(self, monkeypatch):
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        self._urlopen_script(monkeypatch, [
            self._http_error(429, retry_after="1"),                 # POST refused by quota, not processed
            b'{"id": 77}',                                          # POST accepted on retry
            b'{"status": "FILLED", "fillPrice": 195.5}',            # poll
        ])
        fill = adapter.place_order(OrderRequest("AAPL", "BUY", 10))
        assert fill is not None and fill.fill_price == pytest.approx(195.5)
        assert sleeps == [5.0]

    def test_retry_after_zero_still_waits_backoff(self, monkeypatch):
        sleeps = []
        adapter = make_adapter(sleep=sleeps.append)
        self._urlopen_script(monkeypatch, [self._http_error(429, retry_after="0"), self._http_error(429, retry_after="0"), b'{}'])
        adapter._request("GET", "/api/v0/equity/orders")
        assert sleeps == [5.0, 10.0]
