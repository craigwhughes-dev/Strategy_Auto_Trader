"""Send the tier allocator's orders in chunks no larger than `max_order_gbp`.

Chunks go back to back, each only after the previous one has filled: spreading them over hourly
cycles would leave the book in the wrong tier for hours to save a few pounds of spread.

Into the money market, every sell goes first (get out of the risk asset, then park the cash). Into
any other tier, sells and buys alternate so exposure builds as cash is freed. Buys only ever spend
cash that is actually there, so a switch that stops half way stays consistent. A leg that fails is
stopped rather than hammered; the allocator re-plans the remainder from real holdings next cycle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import logging
import math

from .allocation_manager import MIN_HOLD_CASH_HEADROOM, MIN_TRADE_GBP, MIN_TRADE_UNITS, TIER_ASSETS, AllocationOrder

MONEY_MARKET = TIER_ASSETS[4]
# After an order's first chunk, a remainder below this is folded into the previous chunk or left to
# the next cycle, so a switch does not trail off into a string of tiny orders.
MIN_FOLLOW_UP_GBP = 50.0
# Share of an order that must be missing before it is reported. A free-cash refusal shrinks a buy by
# up to ~9% in normal running, which is not a failure.
REPORT_SHORTFALL_SHARE = 0.10


@dataclass
class OrderProgress:
    """One planned order and how much of it has traded."""
    order: AllocationOrder
    price: float
    filled: float = 0.0
    stopped: bool = False  # no more chunks this cycle
    failed: bool = False   # stopped because an order did not fill, not because the market is shut

    @property
    def remaining(self) -> float:
        return round(self.order.quantity - self.filled, 5)

    @property
    def open(self) -> bool:
        return not self.stopped and self.remaining >= MIN_TRADE_UNITS

    @property
    def shortfall(self) -> bool:
        return self.failed and self.remaining > self.order.quantity * REPORT_SHORTFALL_SHARE


def execute_orders(
    orders: list[AllocationOrder],
    prices: dict[str, float],
    cash: float,
    max_order_gbp: float,
    commission_pct: float,
    place: Callable[[AllocationOrder], object | None],
    can_trade: Callable[[AllocationOrder], bool],
    logger: logging.Logger,
) -> list[OrderProgress]:
    """Work through `orders` in chunks and return the progress of each.

    Args:
        prices: pounds per unit
        cash: free cash the allocator may spend before any sell
        max_order_gbp: largest single order; 0 sends each order whole
        place: sends one order; returns its FillResult (price in pounds) or None if it did not fill
        can_trade: re-checked before every chunk (exchange hours, entry halts)
    """
    rate = commission_pct / 100
    progress = [OrderProgress(o, prices[o.ticker]) for o in orders]
    sells = [p for p in progress if p.order.action == "SELL"]
    buys = [p for p in progress if p.order.action == "BUY"]
    alternate = bool(buys) and buys[-1].order.ticker != MONEY_MARKET  # the target is always the last buy

    def chunk_size(leg: OrderProgress) -> float:
        if max_order_gbp <= 0:
            return leg.remaining
        size = max(math.floor(max_order_gbp / leg.price * 100) / 100, MIN_TRADE_UNITS)
        if (leg.remaining - size) * leg.price < MIN_FOLLOW_UP_GBP:
            return leg.remaining
        return size

    def send(leg: OrderProgress, quantity: float) -> None:
        nonlocal cash
        order = replace(leg.order, quantity=quantity)
        if not can_trade(order):
            leg.stopped = True
            return
        if quantity < leg.order.quantity:
            logger.info(f"Tier chunk: {order.action} {quantity:g} {order.ticker} (~£{quantity * leg.price:,.0f}), "
                        f"{leg.filled:g} of {leg.order.quantity:g} done")
        fill = place(order)
        if fill is None or fill.quantity <= 0:
            leg.stopped = leg.failed = True
            return
        leg.filled += fill.quantity
        value = fill.quantity * (fill.fill_price or leg.price)
        cash += value * (1 - rate) if order.action == "SELL" else -value * (1 + rate)
        # A buy filled short of its chunk was only shrunk to fit free cash, unless flagged partial.
        # A short sell was refused at full size, so repeating it would only be refused again.
        short = fill.quantity < quantity - 1e-6
        if fill.partial or (short and order.action == "SELL"):
            leg.stopped = leg.failed = True

    def buy_next() -> bool:
        """Send one buy chunk from the cash in hand. False when there is nothing to buy or spend."""
        for leg in buys:
            if not leg.open:
                continue
            affordable = cash * (1 - MIN_HOLD_CASH_HEADROOM) / (leg.price * (1 + rate))
            quantity = math.floor(min(chunk_size(leg), affordable) * 100 + 1e-6) / 100
            floor_gbp = MIN_FOLLOW_UP_GBP if leg.filled else MIN_TRADE_GBP
            if quantity * leg.price < floor_gbp:
                continue
            send(leg, quantity)
            return True
        return False

    for leg in sells:
        while leg.open:
            send(leg, chunk_size(leg))
            if alternate:
                buy_next()
                if buys[-1].failed:
                    break  # nothing to gain from selling more while the target will not fill
        if alternate and buys[-1].failed:
            break
    while buy_next():
        pass
    return progress
