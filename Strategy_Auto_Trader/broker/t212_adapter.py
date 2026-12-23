"""Trading212 execution adapter via the T212 Public API (REST, beta).

*** VERIFICATION STATUS: UNVERIFIED AGAINST A LIVE T212 ACCOUNT ***
This adapter was written from docs.trading212.com without access to a real
API key — field names (order status enum, response shapes) are best-effort
from the published docs, not confirmed by a live call the way every comment
in ibkr_adapter.py / symbols.py is dated against a verified paper-Gateway
lookup. Before `real_money: true` (or any live order) is enabled with this
adapter:
  1. Run against https://demo.trading212.com against a demo API key first.
  2. Confirm order status enum values in _TERMINAL_NON_FILL_STATUSES below
     actually match what GET /api/v0/equity/orders/{id} returns.
  3. Confirm whether LSE-instrument prices/stop prices are quoted in pence
     or pounds (ibkr_adapter.py's pence handling was verified live; this
     adapter deliberately does NOT replicate that conversion unverified).
  4. Populate config/t212_symbol_map.json (see t212_symbols.py) and confirm
     each mapped ticker against a real position/order on the demo account.

No price-feed endpoint exists in the T212 public API (confirmed from docs:
no last-price/quote/historical-bar route). get_last_price() reads from an
in-memory cache that must be fed externally via set_prices() — same pattern
as NullBroker — typically from the same hourly bars the daemon already
fetches for signal computation, not from T212 itself.

Auth: HTTP Basic, base64("API_KEY:API_SECRET"). Env split by base URL, not by
account id (T212 has no DU/DF-style paper-account prefix) — demo and live use
different hosts and different, separately-generated API keys, so pointing
this adapter at the live host is the only way to touch real money, mirroring
ibkr_adapter.py's allow_live_account gate.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone

from .t212_symbols import load_symbol_map, t212_ticker, yfinance_ticker_from_t212
from .types import (
    AmbiguousOrderError,
    FillResult,
    InsufficientFundsError,
    OpenOrderInfo,
    OrderRequest,
    PendingCancelEvent,
    StopOrderRequest,
    StopOrderResult,
)

logger = logging.getLogger(__name__)

DEMO_BASE_URL = "https://demo.trading212.com"
LIVE_BASE_URL = "https://live.trading212.com"

# Confirmed from docs.trading212.com/api/orders/orders: FILLED, CANCELLED,
# PARTIALLY_FILLED are real enum values. REJECTED/EXPIRED are assumed by
# analogy with IBKR's terminal-non-fill set, NOT confirmed in T212 docs —
# verify against a demo order before relying on this set (see module banner).
_FILLED_STATUS = "FILLED"

# Held-position prices are re-read at most this often; the daemon asks for prices every cycle (~60s)
POSITION_PRICE_TTL_SECONDS = 30.0

# T212 answers 429 "TooManyRequests" when the daemon's reads outpace its quota. Retries are capped so a
# sustained limit surfaces as an error rather than stalling a cycle.
RATE_LIMIT_RETRIES = 4
RATE_LIMIT_BACKOFF_SECONDS = 5.0
RATE_LIMIT_MAX_WAIT_SECONDS = 30.0

# Order-status polling interval. At 1s (the old value) a 120s fill_timeout alone burns up to
# ~120 GET calls confirming a single order — on top of sizing retries (each a separate POST) and
# the cycle's other API calls (price checks, account summary), that volume was enough on its own
# to trigger the 429s this file already retries around, which could then still eat into the poll
# deadline and cancel an order that was simply taking a while, not stuck (2026-10-19 CSH2.L buy).
ORDER_POLL_INTERVAL_SECONDS = 3.0

# T212 drops a filled order from the by-id endpoint, so it reads 404 and never FILLED (every fill in the
# live and demo logs to 2026-12-23: 25 of 25). While an order reads 404, the holding is checked this often
# instead of only at the fill deadline, which made each fill cost the full 5 minutes. Slower than the order
# poll because the positions endpoint is rate limited too.
POSITION_CHECK_INTERVAL_SECONDS = 6.0

# Separate from the raw per-HTTP-request timeout: a single rate-limited order-status check can
# itself consume up to ~65s inside _request()'s own retry/backoff loop (RATE_LIMIT_RETRIES=4,
# doubling from RATE_LIMIT_BACKOFF_SECONDS, capped at RATE_LIMIT_MAX_WAIT_SECONDS each) before it
# even returns. Reusing the short per-request timeout as the fill-poll deadline let one
# rate-limited status check cancel an order that was never actually slow to fill — the 429 was on
# our own GET, not on the order itself (2026-10-19 cold-start seed buys). 180s (not the original
# 120s) because a thin-volume tier asset (CSH2.L) was observed still genuinely unfilled
# (status=NEW, not a 429 artifact) over two minutes after acceptance — see module banner
# UNVERIFIED note; this remains tuned from live data points, not a documented SLA from T212.
# Bumped 180->300 on 2026-12-18: same CSH2.L-unfilled symptom (status=NEW past deadline, then
# cancelled) recurred at 180s, so that value wasn't yet a reliable ceiling for this ticker.
DEFAULT_FILL_TIMEOUT_SECONDS = 300.0


class RateLimitedError(RuntimeError):
    """T212 429. `retry_after` is the server's Retry-After in seconds, or None when it sent none."""

    def __init__(self, message: str, retry_after: float | None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _parse_retry_after(value: str | None) -> float | None:
    """Retry-After as seconds. HTTP-date form is not used by T212, so anything non-numeric reads as absent."""
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


# T212's error type for a buy that exceeds free cash, as it appears in the RuntimeError text
_INSUFFICIENT_FREE_CASH = "insufficient-free-for-stocks-buy"
_TERMINAL_NON_FILL_STATUSES = ("CANCELLED", "REJECTED", "EXPIRED")

# How long a cancel can stay unconfirmed before check_pending_cancels()
# raises one alert about it — mirrors ibkr_adapter.py's same constant.
PENDING_CANCEL_ALERT_SECONDS = 30 * 60


class T212AccountMismatchError(RuntimeError):
    """Refusing to trade — live host requested without allow_live_account."""


class T212AuthenticationError(RuntimeError):
    """T212 401/403 — bad or revoked API key, not a transient connectivity failure.

    Callers must not apply connectivity-style retry/backoff to this: a dead
    credential will not self-heal on retry.
    """


class T212Adapter:
    """Satisfies BrokerAdapterProtocol via T212's REST API.

    No persistent connection (REST, not a socket) — connect()/disconnect()
    exist to satisfy the protocol and to run the one-time account-identity
    check, not to hold a session open.
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        environment: str = "demo",
        allow_live_account: bool = False,
        timeout: float = 30.0,
        fill_timeout: float = DEFAULT_FILL_TIMEOUT_SECONDS,
        symbol_map: dict[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if environment not in ("demo", "live"):
            raise ValueError(f"environment must be 'demo' or 'live', got {environment!r}")
        if environment == "live" and not allow_live_account:
            raise T212AccountMismatchError(
                "environment='live' requested without allow_live_account — "
                "refusing to construct an adapter that could place real-money orders"
            )
        self._base_url = LIVE_BASE_URL if environment == "live" else DEMO_BASE_URL
        self._environment = environment
        self._auth_header = "Basic " + base64.b64encode(
            f"{api_key}:{api_secret}".encode("utf-8")
        ).decode("ascii")
        self._timeout = timeout
        self._fill_timeout = fill_timeout
        self._sleep = sleep
        self._symbol_map = symbol_map if symbol_map is not None else load_symbol_map()
        self._connected = False
        self._prices: dict[str, float] = {}
        self._positions_cache: dict[str, dict] | None = None
        self._positions_cache_at = 0.0
        # Unlike _positions_cache (cleared after every order, re-fetched on its own TTL), this
        # is never cleared — it's a fallback baseline for place_order when the TTL cache is cold,
        # better than no baseline at all even if stale by a cycle or more.
        self._last_known_positions: dict[str, dict] | None = None
        self._pending_cancels: list[dict] = []

    def set_prices(self, prices: dict[str, float]) -> None:
        """Feed last-close prices from the daemon's own data fetch.

        T212's API has no quote endpoint — see module docstring. Called
        each cycle the same way NullBroker.set_prices() is.
        """
        self._prices.update(prices)

    def _request(self, method: str, path: str, body: dict | None = None):
        """Issue one REST call, raising RuntimeError with T212's own message on failure.

        A 429 is retried after Retry-After (or exponential backoff) — it is a quota refusal, so the
        call is not processed and a retry cannot double an order. Other failures are raised at once.
        """
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                return self._send(method, path, body)
            except RateLimitedError as e:
                if attempt == RATE_LIMIT_RETRIES:
                    raise
                wait = self._rate_limit_wait(e.retry_after, attempt)
                logger.warning(f"T212 {method} {path} rate limited (429), retry "
                               f"{attempt + 1}/{RATE_LIMIT_RETRIES} in {wait:.1f}s")
                self._sleep(wait)
        raise AssertionError("unreachable: retry loop always returns or raises")

    def _send(self, method: str, path: str, body: dict | None = None):
        """One HTTP round trip, no retry."""
        url = self._base_url + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", self._auth_header)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            message = f"T212 {method} {path} failed: {e.code} {detail}"
            if e.code == 429:
                retry_after = _parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
                raise RateLimitedError(message, retry_after=retry_after) from e
            if e.code in (401, 403):
                raise T212AuthenticationError(message) from e
            raise RuntimeError(message) from e
        except urllib.error.URLError as e:
            raise ConnectionError(f"T212 {method} {path} unreachable: {e.reason}") from e

    def _rate_limit_wait(self, retry_after: float | None, attempt: int) -> float:
        """Seconds to wait before retry `attempt`: doubling backoff, or Retry-After if larger.

        A Retry-After of 0 must not mean "retry now": the limit is still in force, and immediate retries
        just get refused again.
        """
        backoff = RATE_LIMIT_BACKOFF_SECONDS * (2 ** attempt)
        base = backoff if retry_after is None else max(retry_after, backoff)
        return min(base, RATE_LIMIT_MAX_WAIT_SECONDS)

    def connect(self) -> None:
        """Verify credentials against GET /api/v0/equity/account/info."""
        self._request("GET", "/api/v0/equity/account/info")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_last_price(self, ticker: str) -> float:
        if ticker in self._prices:
            return self._prices[ticker]
        held = self._held_prices()
        if ticker in held:
            return held[ticker]
        raise ValueError(
            f"{ticker}: no price available — T212 only prices held positions and there is no quote "
            f"endpoint; call set_prices() with this cycle's latest closes or buy the instrument first"
        )

    def _held_prices(self) -> dict[str, float]:
        """currentPrice of each held position. Units are the quote currency (pence for GBX lines), as sizing_price expects."""
        return {
            ticker: float(pos["currentPrice"])
            for ticker, pos in self._cached_positions().items()
            if pos.get("currentPrice")
        }

    def _cached_positions(self) -> dict[str, dict]:
        """Positions from one shared read, refreshed at most every POSITION_PRICE_TTL_SECONDS.

        T212 rate-limits the positions endpoint (429 when the daemon reads it every cycle), so the price
        fallback and the position reconciliation share one read. place_order clears it after each order.
        """
        now = time.monotonic()
        if self._positions_cache is None or now - self._positions_cache_at >= POSITION_PRICE_TTL_SECONDS:
            self._positions_cache = self._fetch_positions()
            self._positions_cache_at = now
        return self._positions_cache

    def _fetch_positions(self) -> dict[str, dict]:
        """Raw position records keyed by yfinance ticker; instruments outside the symbol map are skipped."""
        result: dict[str, dict] = {}
        for pos in self._request("GET", "/api/v0/equity/positions") or []:
            code = (pos.get("instrument") or {}).get("ticker")
            if code is None:
                continue
            try:
                ticker = yfinance_ticker_from_t212(code, self._symbol_map)
            except KeyError as e:
                logger.warning(f"Skipping unmapped T212 position: {e}")
                continue
            result[ticker] = pos
        self._last_known_positions = result
        return result

    def _get_order(self, order_id: int) -> dict:
        """One order read. T212 can 404 an order for a moment after placing it; that reads as not visible yet."""
        try:
            return self._request("GET", f"/api/v0/equity/orders/{order_id}")
        except RuntimeError as e:
            if " failed: 404 " in str(e):
                return {}
            raise

    def _poll_order(self, order_id: int, deadline: float,
                    fill_from_position: Callable[[], FillResult | None]) -> tuple[dict, FillResult | None]:
        """Poll GET .../orders/{id} until a terminal status, a fill seen in the holding, or the deadline.

        Returns the last order read, and the fill when it was the holding that proved it.
        """
        order = self._get_order(order_id)
        status = order.get("status")
        last_check = time.monotonic()
        while (
            status != _FILLED_STATUS
            and status not in _TERMINAL_NON_FILL_STATUSES
            and time.monotonic() < deadline
        ):
            time.sleep(min(ORDER_POLL_INTERVAL_SECONDS, max(0.0, deadline - time.monotonic())))
            order = self._get_order(order_id)
            status = order.get("status")
            # Only while the order is unreadable: one that still reads NEW is working, not filled
            if status is None and time.monotonic() - last_check >= POSITION_CHECK_INTERVAL_SECONDS:
                try:
                    fill = fill_from_position()
                except (RuntimeError, OSError) as e:  # the deadline check still decides
                    logger.warning(f"Position check for order {order_id} failed, still polling: {e}")
                    fill = None
                if fill is not None:
                    return order, fill
                last_check = time.monotonic()
        return order, None

    def _fill_from_position(self, req: OrderRequest, order_id: int, baseline_qty: float | None) -> FillResult | None:
        """The order's full fill if the holding has moved by exactly its size, else None.

        The price is the holding's current price: T212 never returned the order's own.
        """
        if baseline_qty is None:
            return None
        self._positions_cache = None
        positions = self._cached_positions()
        held = positions.get(req.ticker, {})
        post_qty = held.get("quantity", 0.0)
        signed_qty = req.quantity if req.action == "BUY" else -req.quantity
        if abs(post_qty - (baseline_qty + signed_qty)) >= 1e-4:
            return None
        fill_price = float(held.get("currentPrice") or 0.0)
        logger.info(
            f"T212 order {order_id} {req.action} {req.ticker} confirmed by position: "
            f"{baseline_qty:g} -> {post_qty:g}, matching the requested fill — treating "
            f"as filled at ~{fill_price} (approximate: no fill price was ever returned)"
        )
        return FillResult(
            ticker=req.ticker,
            action=req.action,
            fill_price=fill_price,
            quantity=req.quantity,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def place_order(self, req: OrderRequest) -> FillResult | None:
        t212_ticker(req.ticker, self._symbol_map)  # unmapped tickers fail here, before anything is sent
        # Whatever's already cached (e.g. from this cycle's price lookups) is the last position
        # read from before this order existed — exactly the baseline a timed-out poll needs to spot
        # a real fill through a ghost 404 (see _place_market_order). Grabbed before the line below
        # clears it. A cold TTL cache (e.g. the first broker call of a cycle) falls back to
        # _last_known_positions instead of nothing — the exact gap that let a fast real fill get
        # cancelled as a ghost 404 and miscredited (order 56800521351): that field is never cleared
        # (unlike _positions_cache, which deliberately resets after every order), so it still holds
        # whatever was last fetched, however many cycles ago, rather than forcing a fresh call here.
        baseline_positions = self._positions_cache
        if baseline_positions is None:
            baseline_positions = self._last_known_positions
        self._positions_cache = None  # the fill changes holdings, so the next read must go to the API
        try:
            return self._place_market_order(req, baseline_positions)
        except RuntimeError as e:
            if " failed: 400 " in str(e) or isinstance(e, InsufficientFundsError):
                # Logged here, not only by the caller, so T212's refusal reason survives the retry loop
                logger.warning(f"T212 refused {req.action} {req.ticker} qty={req.quantity}: {e}")
                raise  # T212 refused the order outright, so nothing was placed
            self._reconcile_unconfirmed(req, e)
            raise AmbiguousOrderError(f"{req.action} {req.ticker} state unknown after: {e}") from e
        except Exception as e:  # timeouts and dropped connections: the order may have been placed
            self._reconcile_unconfirmed(req, e)
            raise AmbiguousOrderError(f"{req.action} {req.ticker} state unknown after: {e}") from e

    def _reconcile_unconfirmed(self, req: OrderRequest, cause: Exception) -> None:
        """Cancel any open order matching an ambiguous one, so it cannot fill unseen.

        An order that already filled is not open and nothing is cancelled. The next position read shows which.
        """
        self._positions_cache = None
        code = t212_ticker(req.ticker, self._symbol_map)
        try:
            open_orders = self._request("GET", "/api/v0/equity/orders") or []
        except Exception as e:
            logger.error(f"Order state unknown for {req.action} {req.ticker} ({cause}); could not list open orders ({e}) "
                         f"— check T212 before trading this ticker")
            return
        matched = [o for o in open_orders if o.get("ticker") == code and o.get("side") == req.action]
        if not matched:
            logger.info(f"No open {req.action} {req.ticker} order after ambiguous error ({cause}): "
                        f"already filled or never placed; next position read decides")
        for order in matched:
            try:
                self._request("DELETE", f"/api/v0/equity/orders/{order['id']}")
                logger.warning(f"Cancelled open {req.action} {req.ticker} order {order['id']} left by an ambiguous error ({cause})")
            except Exception as e:
                logger.error(f"Could not cancel open {req.action} {req.ticker} order {order['id']}: {e}")

    def _set_known_quantity(self, ticker: str, quantity: float) -> None:
        """Set the timed-out-poll baseline to the holding a known fill leaves.

        Orders for one ticker can follow each other with no position read between them (a tier
        switch sent in chunks), so without this the next chunk would be compared with the holding
        from before the previous chunk. Copies, because the TTL cache may share the dict.
        """
        if self._last_known_positions is None:
            return
        record = {**self._last_known_positions.get(ticker, {}), "quantity": quantity}
        self._last_known_positions = {**self._last_known_positions, ticker: record}

    @staticmethod
    def _filled_quantity(order: dict) -> float | None:
        """Units T212 says an order has filled, or None when the response does not carry it."""
        value = order.get("filledQuantity")
        return None if value is None else abs(float(value))

    def _place_market_order(self, req: OrderRequest, baseline_positions: dict | None) -> FillResult | None:
        code = t212_ticker(req.ticker, self._symbol_map)
        signed_qty = req.quantity if req.action == "BUY" else -req.quantity
        # None now only means no position read has ever succeeded on this adapter (fresh
        # instance, or broker unreachable so far); the delta check below can't run, so the
        # ambiguous-timeout branch falls back to the original cancel-and-flag behavior.
        baseline_qty = (
            baseline_positions.get(req.ticker, {}).get("quantity", 0.0)
            if baseline_positions is not None else None
        )
        try:
            resp = self._request(
                "POST", "/api/v0/equity/orders/market",
                {"ticker": code, "quantity": signed_qty},
            )
        except RuntimeError as e:
            if _INSUFFICIENT_FREE_CASH in str(e):
                raise InsufficientFundsError(str(e)) from e
            raise
        order_id = resp.get("id")
        if order_id is None:
            logger.warning(f"T212 market order for {req.ticker} accepted but no id returned: {resp}")
            return None
        logger.info(f"T212 accepted {req.action} {req.ticker} qty={req.quantity} as order {order_id}")

        deadline = time.monotonic() + self._fill_timeout
        order, fill = self._poll_order(
            order_id, deadline, lambda: self._fill_from_position(req, order_id, baseline_qty))
        if fill is not None:
            return fill
        status = order.get("status")

        if status == _FILLED_STATUS:
            logger.info(f"T212 filled order {order_id} {req.action} {req.ticker} qty={req.quantity} "
                        f"at {order.get('fillPrice') or order.get('averagePrice')}")
            if baseline_qty is not None:
                self._set_known_quantity(req.ticker, baseline_qty + signed_qty)
        if status != _FILLED_STATUS:
            filled = self._filled_quantity(order)
            position_price = 0.0
            if status not in _TERMINAL_NON_FILL_STATUSES:
                # _get_order reads a 404 as "not visible yet", which is right immediately after
                # placing but wrong once the order has already filled and T212 has archived it off
                # the by-id endpoint — that 404s too, identically. A fast fill can therefore poll as
                # 404 the whole way to the deadline and land here never having been seen as FILLED.
                # With a baseline to compare against, ask the position itself before assuming
                # nothing happened: it is unaffected by which kind of 404 the order endpoint gave us.
                if baseline_qty is not None:
                    fill = self._fill_from_position(req, order_id, baseline_qty)
                    if fill is not None:
                        return fill
                    held = self._cached_positions().get(req.ticker, {})
                    post_qty = held.get("quantity", 0.0)
                    position_price = float(held.get("currentPrice") or 0.0)
                    if not filled:
                        # The order read showed no filled quantity: infer it from the holding, but
                        # only a move in the order's direction and within its size is this order's.
                        moved = (post_qty - baseline_qty) * (1 if req.action == "BUY" else -1)
                        filled = moved if 1e-4 < moved < req.quantity else 0.0
                # No baseline, or position didn't move as expected — genuinely still open (or
                # cancelled elsewhere). Cancel it ourselves rather than leave it resting unattended
                # (mirrors ibkr_adapter.py).
                try:
                    self._request("DELETE", f"/api/v0/equity/orders/{order_id}")
                except Exception as e:
                    logger.warning(f"Cancel request failed for order {order_id}: {e}")
                if filled:
                    # More can trade between the last poll and the cancel, so read the final amount
                    try:
                        final = self._get_order(order_id)
                    except Exception as e:
                        logger.warning(f"Could not re-read part-filled order {order_id} after cancel: {e}")
                        final = {}
                    filled = max(filled, self._filled_quantity(final) or 0.0)
                    order = {**order, **final}
                    status = order.get("status")
                    if status == _FILLED_STATUS:
                        filled = req.quantity
                if not filled or status not in (_FILLED_STATUS, *_TERMINAL_NON_FILL_STATUSES):
                    self._pending_cancels.append({
                        "order_id": order_id,
                        "ticker": req.ticker,
                        "action": req.action,
                        "quantity": req.quantity,
                        "requested_at": time.monotonic(),
                        "alerted": False,
                    })
                if filled:
                    return self._partial_fill(req, order_id, order, filled, position_price, baseline_qty)
                logger.warning(
                    f"Order not filled for {req.ticker}: cancel requested but "
                    f"unconfirmed (status={status}) — will keep checking each cycle"
                )
                return None
            if filled:  # T212 ended the order itself after part of it traded
                return self._partial_fill(req, order_id, order, filled, position_price, baseline_qty)
            logger.warning(f"Order not filled for {req.ticker}: status={status}, requested_qty={req.quantity}")
            return None

        fill_price = float(order.get("fillPrice") or order.get("averagePrice") or 0.0)
        return FillResult(
            ticker=req.ticker,
            action=req.action,
            fill_price=fill_price,
            quantity=req.quantity,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _partial_fill(self, req: OrderRequest, order_id: int, order: dict, filled: float,
                      position_price: float, baseline_qty: float | None) -> FillResult:
        """Report the traded part of an order that did not complete, so its cash and units are counted."""
        filled = min(filled, req.quantity)
        partial = filled < req.quantity - 1e-4
        self._positions_cache = None
        if baseline_qty is not None:
            self._set_known_quantity(req.ticker, baseline_qty + (filled if req.action == "BUY" else -filled))
        logger.warning(f"T212 order {order_id} {req.action} {req.ticker} "
                       f"{'part-' if partial else ''}filled: {filled:g} of {req.quantity:g}, "
                       f"remainder cancelled (status={order.get('status')})")
        return FillResult(
            ticker=req.ticker,
            action=req.action,
            fill_price=float(order.get("fillPrice") or order.get("averagePrice") or position_price or 0.0),
            quantity=filled,
            timestamp=datetime.now(timezone.utc).isoformat(),
            partial=partial,
        )

    def get_available_cash(self) -> float:
        """Cash the account can trade with now, from the account summary (GBP)."""
        summary = self._request("GET", "/api/v0/equity/account/summary") or {}
        return float(summary["cash"]["availableToTrade"])

    def get_open_positions(self) -> dict[str, float]:
        return {
            ticker: float(pos["quantity"])
            for ticker, pos in self._cached_positions().items()
            if pos.get("quantity")
        }

    def get_open_orders(self) -> list[dict]:
        orders = self._request("GET", "/api/v0/equity/orders") or []
        result = []
        for order in orders:
            status = order.get("status")
            if status in (_FILLED_STATUS, *_TERMINAL_NON_FILL_STATUSES):
                continue
            code = order.get("ticker")
            try:
                ticker = yfinance_ticker_from_t212(code, self._symbol_map)
            except KeyError as e:
                logger.warning(f"Skipping unmapped open order: {e}")
                continue
            result.append({"ticker": ticker, "action": order.get("side"), "status": status})
        return result

    def place_stop_order(self, req: StopOrderRequest) -> StopOrderResult | None:
        code = t212_ticker(req.ticker, self._symbol_map)
        resp = self._request(
            "POST", "/api/v0/equity/orders/stop",
            {"ticker": code, "quantity": -req.quantity, "stopPrice": req.stop_price},
        )
        order_id = resp.get("id")
        if order_id is None:
            logger.warning(f"T212 stop order for {req.ticker} accepted but no id returned: {resp}")
            return None
        return StopOrderResult(
            perm_id=order_id,
            stop_price=req.stop_price,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def get_open_stop_orders(self) -> dict[int, OpenOrderInfo]:
        orders = self._request("GET", "/api/v0/equity/orders") or []
        result = {}
        for order in orders:
            if (
                order.get("type") == "STOP"
                and order.get("side") == "SELL"
                and order.get("status") not in (_FILLED_STATUS, *_TERMINAL_NON_FILL_STATUSES)
            ):
                order_id = order.get("id")
                code = order.get("ticker")
                try:
                    ticker = yfinance_ticker_from_t212(code, self._symbol_map)
                except KeyError as e:
                    logger.warning(f"Skipping unmapped open stop order: {e}")
                    continue
                result[order_id] = OpenOrderInfo(
                    ticker=ticker,
                    quantity=abs(float(order.get("quantity", 0))),
                    stop_price=float(order.get("stopPrice", 0.0)),
                    perm_id=order_id,
                )
        return result

    def cancel_stop_order(self, perm_id: int) -> str:
        try:
            order = self._request("GET", f"/api/v0/equity/orders/{perm_id}")
        except Exception as e:
            logger.warning(f"Error looking up stop order {perm_id}: {e}")
            return "Error"
        if order is None:
            return "NotFound"
        if order.get("status") == _FILLED_STATUS:
            return "Filled"
        try:
            self._request("DELETE", f"/api/v0/equity/orders/{perm_id}")
        except Exception as e:
            logger.warning(f"Error cancelling stop order {perm_id}: {e}")
            return "Error"
        return "Cancelled"

    def get_stop_fill(self, perm_id: int) -> FillResult | None:
        try:
            order = self._request("GET", f"/api/v0/equity/orders/{perm_id}")
        except Exception as e:
            logger.warning(f"Error retrieving stop fill for {perm_id}: {e}")
            return None
        if order is None or order.get("status") != _FILLED_STATUS:
            return None
        code = order.get("ticker")
        try:
            ticker = yfinance_ticker_from_t212(code, self._symbol_map)
        except KeyError:
            return None
        return FillResult(
            ticker=ticker,
            action="SELL",
            fill_price=float(order.get("fillPrice") or order.get("averagePrice") or 0.0),
            quantity=abs(float(order.get("filledQuantity") or order.get("quantity") or 0)),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def check_pending_cancels(self) -> list[PendingCancelEvent]:
        if not self._pending_cancels:
            return []
        events: list[PendingCancelEvent] = []
        survivors: list[dict] = []
        for record in self._pending_cancels:
            try:
                order = self._request("GET", f"/api/v0/equity/orders/{record['order_id']}")
            except RuntimeError as e:
                if " failed: 404 " in str(e):
                    # Order no longer exists at T212 — stop polling, but a 404 here
                    # does NOT prove it was cancelled: a filled order can equally be
                    # "no longer listed" by the time this GET runs (confirmed live
                    # 2026-10-19 — a CSH2.L buy resolved "cancelled" by this exact
                    # path had actually filled at T212). Only a live terminal status
                    # read back from T212 earns "cancelled"; this is "unknown" and
                    # must be checked against real broker positions, not assumed.
                    events.append(PendingCancelEvent(
                        ticker=record["ticker"], action=record["action"],
                        quantity=record["quantity"], outcome="unknown",
                    ))
                    continue
                logger.warning(f"check_pending_cancels: lookup failed for {record['order_id']}: {e}")
                survivors.append(record)
                continue
            except Exception as e:
                logger.warning(f"check_pending_cancels: lookup failed for {record['order_id']}: {e}")
                survivors.append(record)
                continue
            status = order.get("status") if order else None
            if status == _FILLED_STATUS:
                events.append(PendingCancelEvent(
                    ticker=record["ticker"], action=record["action"],
                    quantity=record["quantity"], outcome="filled",
                    fill=FillResult(
                        ticker=record["ticker"], action=record["action"],
                        fill_price=float(order.get("fillPrice") or order.get("averagePrice") or 0.0),
                        quantity=record["quantity"],
                        timestamp=datetime.now(timezone.utc).isoformat(),
                    ),
                ))
                continue
            if status in _TERMINAL_NON_FILL_STATUSES:
                events.append(PendingCancelEvent(
                    ticker=record["ticker"], action=record["action"],
                    quantity=record["quantity"], outcome="cancelled",
                ))
                continue
            elapsed = time.monotonic() - record["requested_at"]
            if elapsed >= PENDING_CANCEL_ALERT_SECONDS and not record["alerted"]:
                record["alerted"] = True
                events.append(PendingCancelEvent(
                    ticker=record["ticker"], action=record["action"],
                    quantity=record["quantity"], outcome="timeout_alert",
                    elapsed_minutes=elapsed / 60.0,
                ))
            survivors.append(record)
        self._pending_cancels = survivors
        return events
