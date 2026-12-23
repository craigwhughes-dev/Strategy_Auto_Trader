"""Multi-tier allocation manager for live daemon.

Manages rebalancing between Nasdaq/VUSA/ISF.L/CSH2.L based on VXN + VIX tiers. The signal is
re-read every cycle from the latest COMPLETED hourly VIX/VXN bar (see index_feed.py), so a tier
change can happen at any hourly boundary while the LSE is open.

Tier 1 (VXN ≤ gate to enter, held until VXN > exit gate): Nasdaq/EQGB.L (growth). The (enter, exit)
    VXN pair is picked by the day's confirmed VVIX band (see live_daemon.py's `update_vvix_band`,
    which owns the N-consecutive-day confirmation and is out of this class's scope — this class
    only picks the pair once told which band applies): 'calm' -> (vxn_calm_enter, vxn_calm_exit)
    (wider, more permissive), 'base' -> (vxn_threshold, vxn_exit_threshold) (the original rule,
    unaffected by VVIX), 'stressed' -> (vxn_stressed_enter, vxn_stressed_exit) (narrower). A
    daemon never passing `vvix_band` (or always passing "base") reproduces the pre-VVIX behavior
    exactly — this is a strict superset, not a replacement.
Tier 2 (VIX ≤ vix_tier1): VUSA (balanced)
Tier 3 (vix_tier1 < VIX ≤ vix_tier2): ISF.L (defensive). Two alternative gates are available,
    mutually exclusive, both OFF by default (plain VIX is what's live):
    - `ftse_vol_gate_enabled=False`: ISF.L's own rolling realized volatility, deadbanded like tier 1
      (enter ≤ ftse_vol_enter, hold until > ftse_vol_exit), researched 2026-12-08 (BACKTEST_LOG.md,
      N=5d/50-60% found).
    - `ftse_ivi_gate_enabled=False`: the FTSE 100 Implied Volatility Index (IVI), same deadband
      shape (enter ≤ ivi_enter, hold until > ivi_exit), researched 2026-12-10/11 against a
      chart-digitized historical replica (`allocation/intraday_engine.py`); whether that transfers
      to the user's own live IVI replica is still undecided, hence OFF. The live reading itself
      (`live_daemon.py`'s `get_current_ivi`) is a once-per-hour option-chain fetch via the
      vendored calculator (`Strategy_Auto_Trader/ivi/`), falling back to the daily
      `Build_IVI_VFTSE_Replica/history.csv` row when that fetch fails or the gate is off.
    This class only applies the deadband to a caller-supplied `ftse_vol`/`ivi` reading — it does
    not fetch ISF.L history or IVI itself. Still gated by `lower_tiers_enabled` either way.
Tier 4 (otherwise): CSH2.L (money-market)

All thresholds and the VIX/VXN refresh timing come from the `tier_allocation` section of
config/overnight_strategy.json (see `from_config`); nothing is hard-coded in the daemon.

Rebalance: if target asset differs from current, generate sell (current) + buy (target) orders.
`current_asset` is the tier decided on; `switch_pending` stays True until the old tier has actually been
sold down, so a sell that did not fill (or part-filled) is re-sent on the next cycle. Orders are sent whole
unless `max_order_gbp` is set, which caps each one (see order_execution.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import logging
import math
import time

import pandas as pd

from .index_feed import MAX_OUTAGE_SECONDS, REFRESH_SECONDS, IndexFeed

_log = logging.getLogger(__name__)

# Keys accepted in the `tier_allocation` section of config/overnight_strategy.json. Anything else
# is rejected so a typo cannot silently leave a threshold at its built-in default.
_NUMBER_KEYS = frozenset({
    "vxn_threshold", "vxn_exit_threshold", "vix_tier1", "vix_tier2",
    "index_refresh_seconds", "index_max_outage_seconds", "commission_pct",
    "vvix_edge_low", "vvix_edge_high", "vvix_confirm_days",
    "vxn_calm_enter", "vxn_calm_exit", "vxn_stressed_enter", "vxn_stressed_exit",
    "min_hold_gbp", "max_order_gbp", "ftse_vol_window", "ftse_vol_enter", "ftse_vol_exit",
    "ivi_enter", "ivi_exit",
})
_BOOL_KEYS = frozenset({"lower_tiers_enabled", "ftse_vol_gate_enabled", "ftse_ivi_gate_enabled"})
_CONFIG_KEYS = _NUMBER_KEYS | _BOOL_KEYS

TIER_ASSETS = {1: "EQGB.L", 2: "VUSA", 3: "ISF.L", 4: "CSH2.L"}
ASSET_TIERS = {"EQGB.L": 1, "VUSA": 2, "ISF.L": 3, "CSH2.L": 4}
# Smallest fractional trade the allocator places (2 dp, accepted by T212 for every mapped tier asset)
MIN_TRADE_UNITS = 0.01
# T212's real floor is a notional value, not a share count (CSH2.L at ~£5/share rejects anything
# below ~0.199 units, i.e. ~£1) — a flat 0.01-share gate lets tiny top-ups through that are always
# below that floor, so the min-hold rebalance sizing gates below check notional value instead.
MIN_TRADE_GBP = 1.0
# Share of allocatable cash the allocator leaves unspent, for ask-over-quote fills on market buys.
# 1% (plus a 0.05% commission buffer) repeatedly undersized T212 buys by ~6.5% in practice (two
# shrink-retries needed on both the 12:56 and 13:03 2026-10-19 CSH2.L cycles) — T212 evidently
# reserves more than get_available_cash()'s availableToTrade figure reports, for reasons not
# confirmed (FX/settlement hold, real spread on a thin instrument, or something else broker-side).
# 7% is sized from that one day's observed gap, not a documented T212 reserve — revisit with more data.
MIN_HOLD_CASH_HEADROOM = 0.07


def confirmed_vvix_band(calm_streak: int, stressed_streak: int, n_confirm: int) -> str:
    """Streaks-to-band confirmation rule, the SINGLE implementation shared by the decision path
    (live_daemon.update_vvix_band) and the dashboard (`_display_band`) so the displayed band can
    never silently diverge from the band the next decision actually uses."""
    if calm_streak >= n_confirm:
        return "calm"
    if stressed_streak >= n_confirm:
        return "stressed"
    return "base"


@dataclass
class AllocationOrder:
    """Single buy/sell order for rebalancing. Fractional units (T212)."""
    ticker: str
    action: str  # "BUY" | "SELL"
    quantity: float
    limit_price: float | None = None
    reason: str = ""


@dataclass
class AllocationSignal:
    """Daily allocation decision."""
    date: date
    vix: float | None
    vxn: float | None
    tier: int
    target_asset: str
    current_asset: str
    needs_rebalance: bool
    reason: str
    vvix_band: str = "base"  # "calm" | "base" | "stressed" — which VXN pair tier 1 used


class MultiTierAllocationManager:
    """Manage daily 4-tier allocation rebalances with VXN + VIX gating.

    Tier 1: Nasdaq/EQGB.L (VXN ≤ vxn_threshold)
    Tier 2: VUSA (VIX ≤ vix_tier1)
    Tier 3: ISF.L (vix_tier1 < VIX ≤ vix_tier2)
    Tier 4: CSH2.L (defensive, always available)
    """

    def __init__(
        self,
        vxn_threshold: float = 18.0,
        vix_tier1: float = 15.0,
        vix_tier2: float = 17.5,
        commission_pct: float = 0.05,
        vxn_exit_threshold: float | None = None,
        index_refresh_seconds: float = REFRESH_SECONDS,
        index_max_outage_seconds: float = MAX_OUTAGE_SECONDS,
        lower_tiers_enabled: bool = True,
        vvix_edge_low: float = 76.0,
        vvix_edge_high: float = 122.0,
        vvix_confirm_days: float = 3.0,
        vxn_calm_enter: float | None = None,
        vxn_calm_exit: float | None = None,
        vxn_stressed_enter: float | None = None,
        vxn_stressed_exit: float | None = None,
        min_hold_gbp: float = 10.0,
        max_order_gbp: float = 0.0,
        ftse_vol_gate_enabled: bool = False,
        ftse_vol_window: float = 5.0,
        ftse_vol_enter: float = 0.50,
        ftse_vol_exit: float = 0.60,
        ftse_ivi_gate_enabled: bool = False,
        ivi_enter: float = 20.0,
        ivi_exit: float = 30.0,
    ):
        """Initialize allocation manager.

        Args:
            vxn_threshold: VXN level to ENTER tier 1 (Nasdaq). VXN ≤ this → Nasdaq. This is also
                the 'base' band's enter level (see vvix_* args below) — unaffected by VVIX.
            vix_tier1: VIX threshold for tier 2 (VUSA). VIX ≤ this → VUSA
            vix_tier2: VIX threshold for tier 3 (ISF.L). VIX ≤ this → ISF.L
            commission_pct: Commission per side as % of order value. IBKR UK Tiered is 0.05 (0.05%),
                min GBP 1; UK ETFs pay no stamp duty or PTM levy, so this is the whole cost
            vxn_exit_threshold: deadband upper edge. While Nasdaq is HELD it stays tier 1 until
                VXN > this. None (default) means no deadband: exit at vxn_threshold. Also the
                'base' band's exit level.
            index_refresh_seconds: how often VIX/VXN hourly data is re-fetched
            index_max_outage_seconds: how long a failed fetch keeps the last good reading
            lower_tiers_enabled: when False the S&P (tier 2) and FTSE (tier 3) tiers never pass, so the
                allocation is Nasdaq or cash only. Their VIX cuts stay configured for when it is switched on.
            vvix_edge_low: VVIX level below which (once confirmed, see live_daemon.py) the 'calm'
                band applies to tier 1's VXN pair. Only has an effect when `signal()`/`rebalance()`
                are called with vvix_band != "base" — otherwise unused.
            vvix_edge_high: VVIX level at/above which (once confirmed) the 'stressed' band applies.
            vvix_confirm_days: consecutive daily VVIX readings past an edge required before the
                calm/stressed band is considered confirmed (live_daemon.py owns the actual
                counting; this class just stores the threshold for it to read).
            vxn_calm_enter / vxn_calm_exit: tier 1's (enter, exit) VXN pair while the 'calm' VVIX
                band is confirmed — wider than vxn_threshold/vxn_exit_threshold (more permissive).
                None (default) falls back to vxn_threshold/vxn_exit_threshold unchanged, i.e. VVIX
                has no effect unless these are explicitly configured.
            vxn_stressed_enter / vxn_stressed_exit: tier 1's pair while 'stressed' is confirmed —
                narrower than the base pair. Same None-means-no-effect default as the calm pair.
            min_hold_gbp: every tier asset is held at this GBP value and the target takes the rest
                (fractional units, see `_rebalance_tiers`). Must be > 0.
            max_order_gbp: largest single order sent to the broker; bigger trades go as consecutive
                chunks, each sent once the previous one has filled. 0 (default) sends every trade whole:
                single orders of ~£65k filled in full on 2026-12-23, so size was not what stalled fills.
            ftse_vol_gate_enabled: when True, tier 3 (ISF.L) is gated on a caller-supplied
                realized-vol reading (deadbanded by ftse_vol_enter/ftse_vol_exit) instead of VIX.
                Default False reproduces the pre-existing VIX-gated tier 3 exactly — this class
                never computes the realized-vol reading itself, only applies the deadband to
                whatever `ftse_vol` the caller passes to `signal()`/`rebalance()`. Still subject
                to `lower_tiers_enabled` either way.
            ftse_vol_window: trading-day lookback the caller's realized-vol reading is expected
                to use. Stored for config visibility/documentation only — this class does not
                read ISF.L history, so it never enforces this value against `ftse_vol`.
            ftse_vol_enter / ftse_vol_exit: tier 3's (enter, exit) realized-vol deadband pair when
                `ftse_vol_gate_enabled` is True. Enter ISF.L when ftse_vol <= ftse_vol_enter; once
                held, stay until ftse_vol > ftse_vol_exit. Unused when the gate is disabled.
            ftse_ivi_gate_enabled: when True, tier 3 (ISF.L) is gated on a caller-supplied FTSE IVI
                reading (deadbanded by ivi_enter/ivi_exit) instead of VIX. Mutually exclusive with
                `ftse_vol_gate_enabled` — both True raises. Default False reproduces the
                pre-existing VIX-gated tier 3 exactly, same as `ftse_vol_gate_enabled`.
            ivi_enter / ivi_exit: tier 3's (enter, exit) IVI deadband pair when
                `ftse_ivi_gate_enabled` is True. Enter ISF.L when ivi <= ivi_enter; once held, stay
                until ivi > ivi_exit. Unused when the gate is disabled.
        """
        if min_hold_gbp <= 0:
            raise ValueError(f"min_hold_gbp ({min_hold_gbp}) must be > 0")
        if max_order_gbp < 0:
            raise ValueError(f"max_order_gbp ({max_order_gbp}) must be >= 0 (0 = no chunking)")
        if vxn_exit_threshold is None:
            vxn_exit_threshold = vxn_threshold
        if vxn_exit_threshold < vxn_threshold:
            raise ValueError(f"vxn_exit_threshold ({vxn_exit_threshold}) must be >= vxn_threshold ({vxn_threshold})")
        if vix_tier1 >= vix_tier2:
            raise ValueError(f"vix_tier1 ({vix_tier1}) must be < vix_tier2 ({vix_tier2})")
        if commission_pct < 0:
            raise ValueError(f"commission_pct ({commission_pct}) must be >= 0")
        if vvix_edge_high <= vvix_edge_low:
            raise ValueError(f"vvix_edge_high ({vvix_edge_high}) must be > vvix_edge_low ({vvix_edge_low})")
        if vvix_confirm_days < 1:
            raise ValueError(f"vvix_confirm_days ({vvix_confirm_days}) must be >= 1")
        if vxn_calm_enter is None:
            vxn_calm_enter = vxn_threshold
        if vxn_calm_exit is None:
            vxn_calm_exit = vxn_exit_threshold
        if vxn_calm_exit < vxn_calm_enter:
            raise ValueError(f"vxn_calm_exit ({vxn_calm_exit}) must be >= vxn_calm_enter ({vxn_calm_enter})")
        if vxn_stressed_enter is None:
            vxn_stressed_enter = vxn_threshold
        if vxn_stressed_exit is None:
            vxn_stressed_exit = vxn_exit_threshold
        if vxn_stressed_exit < vxn_stressed_enter:
            raise ValueError(f"vxn_stressed_exit ({vxn_stressed_exit}) must be >= vxn_stressed_enter ({vxn_stressed_enter})")
        if ftse_vol_exit < ftse_vol_enter:
            raise ValueError(f"ftse_vol_exit ({ftse_vol_exit}) must be >= ftse_vol_enter ({ftse_vol_enter})")
        if ivi_exit < ivi_enter:
            raise ValueError(f"ivi_exit ({ivi_exit}) must be >= ivi_enter ({ivi_enter})")
        if ftse_vol_gate_enabled and ftse_ivi_gate_enabled:
            raise ValueError("ftse_vol_gate_enabled and ftse_ivi_gate_enabled cannot both be True")
        self.vxn_threshold = vxn_threshold
        self.vxn_exit_threshold = vxn_exit_threshold
        self.vix_tier1 = vix_tier1
        self.vix_tier2 = vix_tier2
        self.lower_tiers_enabled = lower_tiers_enabled
        self.commission_pct = commission_pct
        self.vvix_edge_low = vvix_edge_low
        self.vvix_edge_high = vvix_edge_high
        self.vvix_confirm_days = vvix_confirm_days
        self.vxn_calm_enter = vxn_calm_enter
        self.vxn_calm_exit = vxn_calm_exit
        self.vxn_stressed_enter = vxn_stressed_enter
        self.vxn_stressed_exit = vxn_stressed_exit
        self.min_hold_gbp = min_hold_gbp
        self.max_order_gbp = max_order_gbp
        self.ftse_vol_gate_enabled = ftse_vol_gate_enabled
        self.ftse_vol_window = ftse_vol_window
        self.ftse_vol_enter = ftse_vol_enter
        self.ftse_vol_exit = ftse_vol_exit
        self.ftse_ivi_gate_enabled = ftse_ivi_gate_enabled
        self.ivi_enter = ivi_enter
        self.ivi_exit = ivi_exit
        self.current_asset = "VUSA"  # Default starting position
        self.switch_pending = False  # a tier change was ordered and the old tier is not yet sold down
        self.allocatable_cash = 0.0  # cash the last rebalance() was allowed to spend
        self.current_price = None  # Snapshot of entry price for tracking
        self.last_rebalance_date = None
        self._last_known_cash = None  # Track cash for detecting user deposits
        self._last_cash_check_time = None  # Timestamp of last cash baseline
        # Min-hold only: broker cash the allocator may spend. None = all broker cash.
        self.cash_budget: float | None = None

        # Timer-refreshed readers (not a once-a-day cache): latest completed hourly bar
        self._vix_feed = IndexFeed("VIX", index_refresh_seconds, index_max_outage_seconds)
        self._vxn_feed = IndexFeed("VXN", index_refresh_seconds, index_max_outage_seconds)

        # Last tier allocation info for app_status.json
        self._last_vix = None
        self._last_vxn = None
        self._last_ftse_vol = None
        self._last_ivi = None
        self._last_vvix_band = "base"
        self._last_tier_num = None
        self._last_target_asset = None  # Target asset selected by last signal
        self._last_action = None  # "HOLD" | "BUY" | "SELL"
        self._last_signal_date = None  # date the above were computed on
        self._tier_active_since = None  # date self._last_tier_num last changed (any tier, not just cash)
        self._data_outage = False  # both indices lost for longer than the outage limit
        # Latest indicator readings for the dashboard, refreshed outside the decision cycle
        # (live_daemon.refresh_indicators). Display only — never read by signal evaluation.
        self._indicators: dict = {"vix": None, "vxn": None, "vvix": None, "ftse_vol": None, "ivi": None, "as_of": None}
        self.outage_limit_hours = index_max_outage_seconds / 3600

    @classmethod
    def from_config(cls, section: dict | None) -> "MultiTierAllocationManager":
        """Build from the `tier_allocation` section of overnight_strategy.json.

        A missing section falls back to the built-in defaults (with a warning) so an older config
        still starts; an unknown key or non-numeric value raises, since a silently ignored typo
        would trade on the wrong threshold.
        """
        if not section:
            _log.warning("config has no `tier_allocation` section — using built-in thresholds")
            return cls()
        unknown = set(section) - _CONFIG_KEYS
        if unknown:
            raise ValueError(f"unknown tier_allocation keys {sorted(unknown)}; allowed: {sorted(_CONFIG_KEYS)}")
        for key, value in section.items():
            if key in _BOOL_KEYS:
                if not isinstance(value, bool):
                    raise ValueError(f"tier_allocation.{key} must be true or false, got {value!r}")
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"tier_allocation.{key} must be a number, got {value!r}")
        return cls(**{key: (value if key in _BOOL_KEYS else float(value)) for key, value in section.items()})

    def _ftse_vol_gate(self, current_asset: str | None = None) -> float:
        """Realized-vol level tier 3 must satisfy right now, deadband style: the wider exit edge
        while ISF.L is already held, else the entry edge. Mirrors `_nasdaq_gate` exactly. Only
        meaningful when `ftse_vol_gate_enabled` is True."""
        held = self.current_asset if current_asset is None else current_asset
        return self.ftse_vol_exit if held == "ISF.L" else self.ftse_vol_enter

    def _ivi_gate(self, current_asset: str | None = None) -> float:
        """IVI level tier 3 must satisfy right now, deadband style — mirrors `_ftse_vol_gate`
        exactly. Only meaningful when `ftse_ivi_gate_enabled` is True."""
        held = self.current_asset if current_asset is None else current_asset
        return self.ivi_exit if held == "ISF.L" else self.ivi_enter

    def thresholds_summary(self) -> str:
        if not self.lower_tiers_enabled:
            lower = "S&P/FTSE tiers OFF"
        elif self.ftse_vol_gate_enabled:
            lower = (f"S&P VIX<={self.vix_tier1:g}; "
                     f"FTSE realized-vol enter<={self.ftse_vol_enter:.0%}/exit>{self.ftse_vol_exit:.0%} "
                     f"({self.ftse_vol_window:g}d)")
        elif self.ftse_ivi_gate_enabled:
            lower = (f"S&P VIX<={self.vix_tier1:g}; "
                     f"FTSE IVI enter<={self.ivi_enter:g}/exit>{self.ivi_exit:g}")
        else:
            lower = f"S&P VIX<={self.vix_tier1:g}; FTSE VIX<={self.vix_tier2:g}"
        vvix_note = (
            f"; VVIX band: calm {self.vxn_calm_enter:g}/{self.vxn_calm_exit:g}, "
            f"base {self.vxn_threshold:g}/{self.vxn_exit_threshold:g}, "
            f"stressed {self.vxn_stressed_enter:g}/{self.vxn_stressed_exit:g} "
            f"(edges {self.vvix_edge_low:g}/{self.vvix_edge_high:g})"
            if (self.vxn_calm_enter, self.vxn_calm_exit, self.vxn_stressed_enter, self.vxn_stressed_exit)
            != (self.vxn_threshold, self.vxn_exit_threshold, self.vxn_threshold, self.vxn_exit_threshold)
            else ""
        )
        return (f"Nasdaq enter VXN<={self.vxn_threshold:g}, hold until VXN>{self.vxn_exit_threshold:g}; "
                f"{lower}; else cash{vvix_note}")

    def _lower_tier_detail(self, vix: float | None, gate: float) -> str:
        if not self.lower_tiers_enabled:
            return "disabled by config (lower_tiers_enabled=false)"
        return f"VIX={vix:.2f} vs gate={gate}" if vix is not None else "VIX unavailable"

    def _ftse_vol_tier_detail(self, ftse_vol: float | None, gate: float) -> str:
        if not self.lower_tiers_enabled:
            return "disabled by config (lower_tiers_enabled=false)"
        if not self.ftse_vol_gate_enabled:
            return "disabled by config (ftse_vol_gate_enabled=false)"
        return f"ftse_vol={ftse_vol:.2%} vs gate={gate:.0%}" if ftse_vol is not None else "FTSE realized vol unavailable"

    def _ivi_tier_detail(self, ivi: float | None, gate: float) -> str:
        if not self.lower_tiers_enabled:
            return "disabled by config (lower_tiers_enabled=false)"
        if not self.ftse_ivi_gate_enabled:
            return "disabled by config (ftse_ivi_gate_enabled=false)"
        return f"ivi={ivi:.2f} vs gate={gate:.2f}" if ivi is not None else "FTSE IVI unavailable"

    def _nasdaq_pair(self, vvix_band: str) -> tuple[float, float]:
        """(enter, exit) VXN pair for the given confirmed VVIX band. 'base' always reproduces the
        plain vxn_threshold/vxn_exit_threshold rule, regardless of any vvix_* config — a daemon
        that never passes a non-"base" band trades identically to before this feature existed."""
        if vvix_band == "calm":
            return self.vxn_calm_enter, self.vxn_calm_exit
        if vvix_band == "stressed":
            return self.vxn_stressed_enter, self.vxn_stressed_exit
        if vvix_band != "base":
            raise ValueError(f"unknown vvix_band {vvix_band!r}; expected 'calm', 'base', or 'stressed'")
        return self.vxn_threshold, self.vxn_exit_threshold

    def _nasdaq_gate(self, vvix_band: str = "base", current_asset: str | None = None) -> float:
        """VXN level tier 1 must satisfy right now, for the given confirmed VVIX band: the wider
        exit edge while Nasdaq is already held (deadband, so small wobbles around the entry level
        do not trade), else the entry level. `current_asset` defaults to the actually-held asset;
        pass a counterfactual asset to ask which gate a differently-positioned book would face."""
        enter_at, exit_above = self._nasdaq_pair(vvix_band)
        held = self.current_asset if current_asset is None else current_asset
        return exit_above if held == "EQGB.L" else enter_at

    def would_pick_nasdaq(self, vxn: float | None, vvix_band: str = "base",
                          assume_asset: str | None = None) -> bool:
        """Whether the base VXN/VVIX-banded rule would pick tier 1 (Nasdaq) right now, with
        no side effects — unlike `signal()`, which mutates `_last_tier_num`/`_tier_active_since`
        on every call. For callers (e.g. the crash-recovery override) that need to know "what
        would the base rule do" without disturbing app_status.json's tier-active-since tracking.

        `assume_asset` evaluates the counterfactual book instead of the actual one: while the
        crash-recovery override is holding EQGB.L the un-overridden base rule is notionally still
        in cash, so "base caught up" must be judged at the ENTRY gate (`assume_asset="CSH2.L"`),
        not the wider hold/exit gate that the override's own position would otherwise select."""
        return vxn is not None and vxn <= self._nasdaq_gate(vvix_band, current_asset=assume_asset)

    def signal(
        self,
        today: date,
        vxn: float | None,
        vix: float | None,
        vvix_band: str = "base",
        logger=None,
        verbose: bool = True,
        force_tier1: bool = False,
        ftse_vol: float | None = None,
        ivi: float | None = None,
    ) -> AllocationSignal:
        """Compute daily allocation decision.

        Args:
            today: Current date
            vxn: Daily VXN close (None if unavailable)
            vix: Daily VIX close (None if unavailable)
            vvix_band: "calm" | "base" | "stressed" — today's confirmed VVIX regime, owned and
                computed by the caller (live_daemon.py's `update_vvix_band`, which persists the
                N-consecutive-day confirmation across restarts). This class does not fetch VVIX or
                track confirmation state itself — it only picks the VXN pair for the band it's
                told. Default "base" reproduces pre-VVIX behavior exactly.
            logger: Logger to use (if None, uses module logger)
            verbose: Log the full tier-by-tier breakdown at INFO level. Set False for
                a quiet lookup (e.g. speculative pre-checks) so the breakdown appears
                only once, at the call site that actually acts on it.
            force_tier1: owned by the crash-recovery override (live_daemon.py, via
                allocation/crash_recovery_override.py), never a CLI flag or engine default.
                When True, tier 1 passes regardless of the VXN gate. Default False reproduces
                behavior exactly as if the override didn't exist.
            ftse_vol: ISF.L's own rolling realized vol (annualised fraction, e.g. 0.50 = 50%), only
                consulted when `ftse_vol_gate_enabled` is True. Default None is a no-op whenever
                the gate is disabled (the default) — this class never fetches or computes it.
            ivi: FTSE IVI reading, only consulted when `ftse_ivi_gate_enabled` is True. Default
                None is a no-op whenever the gate is disabled (the default) — this class never
                fetches or computes it.

        Returns:
            AllocationSignal with tier, target asset, and rebalance decision
        """
        log = logger or _log
        log_level = log.info if verbose else log.debug
        log_level(
            f"[{today}] Signal evaluation: VXN={vxn}, VIX={vix}, vvix_band={vvix_band}, "
            f"current_asset={self.current_asset}"
        )

        # Evaluate every tier independently (each computes its own pass/fail + reason),
        # log the result, then pick the best (lowest-numbered) tier that passed.
        nasdaq_gate = self._nasdaq_gate(vvix_band)
        tier1_passed = force_tier1 or (vxn is not None and vxn <= nasdaq_gate)
        tier1_detail = (
            f"VXN={vxn:.2f} vs gate={nasdaq_gate:g} [{vvix_band}] "
            f"({'hold' if self.current_asset == 'EQGB.L' else 'enter'})"
            if vxn is not None else "VXN unavailable"
        )
        if force_tier1:
            tier1_detail += " (crash-recovery override forced)"
        if self.ftse_ivi_gate_enabled:
            ivi_gate = self._ivi_gate()
            tier3 = (3, "ISF.L", "Defensive", "FTSE_IVI",
                     ivi, ivi_gate,
                     self.lower_tiers_enabled and ivi is not None and ivi <= ivi_gate,
                     self._ivi_tier_detail(ivi, ivi_gate))
        elif self.ftse_vol_gate_enabled:
            ftse_gate = self._ftse_vol_gate()
            tier3 = (3, "ISF.L", "Defensive", "FTSE_RV",
                     ftse_vol, ftse_gate,
                     self.lower_tiers_enabled and ftse_vol is not None and ftse_vol <= ftse_gate,
                     self._ftse_vol_tier_detail(ftse_vol, ftse_gate))
        else:
            tier3 = (3, "ISF.L", "Defensive", "VIX",
                     vix, self.vix_tier2,
                     self.lower_tiers_enabled and vix is not None and self.vix_tier1 < vix <= self.vix_tier2,
                     self._lower_tier_detail(vix, self.vix_tier2))
        tiers = [
            (1, "EQGB.L", "Nasdaq", "VXN",
             vxn, nasdaq_gate,
             tier1_passed,
             tier1_detail),
            (2, "VUSA", "Balanced", "VIX",
             vix, self.vix_tier1,
             self.lower_tiers_enabled and vix is not None and vix <= self.vix_tier1,
             self._lower_tier_detail(vix, self.vix_tier1)),
            tier3,
            (4, "CSH2.L", "Money-Market", "none", None, None, True, "always available fallback"),
        ]

        for tier_num, asset, label, index, curr_val, gate_val, passed, detail in tiers:
            log_level(f"[{today}]   Tier {tier_num} ({asset}/{label}): {detail} [{'PASS' if passed else 'FAIL'}]")

        tier, target_asset, reason = next(
            (t, asset, f"Tier {t} ({asset}/{label}): {detail}")
            for t, asset, label, index, curr_val, gate_val, passed, detail in tiers
            if passed
        )

        log_level(f"[{today}]   → SELECTED: Tier {tier} ({target_asset})")

        needs_rebalance = target_asset != self.current_asset
        if needs_rebalance:
            log_level(f"[{today}]   ACTION: {self.current_asset} → {target_asset} (REBALANCE)")
            action = "BUY"
        else:
            log.debug(f"[{today}]   ACTION: HOLD {target_asset} (no change)")
            action = "HOLD"

        # Store tier info for app_status_dict
        if tier != self._last_tier_num:
            self._tier_active_since = today
        self._last_vix = vix
        self._last_vxn = vxn
        self._last_ftse_vol = ftse_vol
        self._last_ivi = ivi
        self._last_vvix_band = vvix_band
        self._last_tier_num = tier
        self._last_target_asset = target_asset
        self._last_action = action
        self._last_signal_date = today

        return AllocationSignal(
            date=today,
            vix=vix,
            vxn=vxn,
            tier=tier,
            target_asset=target_asset,
            current_asset=self.current_asset,
            needs_rebalance=needs_rebalance,
            reason=reason,
            vvix_band=vvix_band,
        )

    def rebalance(
        self,
        today: date,
        vxn: float | None,
        vix: float | None,
        current_price: dict[str, float],
        available_cash: float,
        positions: dict[str, int],
        vvix_band: str = "base",
        logger=None,
        force_tier1: bool = False,
        ftse_vol: float | None = None,
        ivi: float | None = None,
    ) -> list[AllocationOrder]:
        """Generate rebalance orders if target tier differs from current.

        Args:
            today: Current date
            vxn: Daily VXN close
            vix: Daily VIX close
            current_price: Dict {ticker: price} for all four assets
            available_cash: Available cash to buy
            positions: Current positions {ticker: quantity}
            vvix_band: "calm" | "base" | "stressed" — see `signal()`. Default "base" is a no-op.
            logger: Logger to use (if None, uses module logger)
            force_tier1: see `signal()`. Default False is a no-op.
            ftse_vol: see `signal()`. Default None is a no-op whenever `ftse_vol_gate_enabled`
                is False (the default).
            ivi: see `signal()`. Default None is a no-op whenever `ftse_ivi_gate_enabled` is False
                (the default).

        Returns:
            List of AllocationOrder (sell current + buy target, or empty if no rebalance needed)
        """
        log = logger or _log
        log.info(f"[{today}] Rebalance: available_cash={available_cash:.2f}, positions={positions}")

        # Exclude recent cash increases (deposits or manual sales) for 1 hour
        # to allow user to place manual trades before daemon allocates the cash
        allocatable_cash = self._filter_cash_for_allocation(available_cash)
        log.info(f"[{today}]   allocatable_cash={allocatable_cash:.2f} (after grace period filter)")

        # Verbose tier breakdown logged here (not at any earlier speculative signal()
        # call) so it lands right next to the resulting order, not 10-20s earlier
        # across an unrelated price-fetch gap.
        signal = self.signal(today, vxn, vix, vvix_band=vvix_band, logger=log, force_tier1=force_tier1,
                              ftse_vol=ftse_vol, ivi=ivi)

        return self._rebalance_tiers(today, signal, current_price, allocatable_cash, positions, log)

    def enabled_assets(self) -> list[str]:
        """Tier assets the strategy trades. The S&P and FTSE tiers are off unless lower_tiers_enabled."""
        return [a for a, tier in ASSET_TIERS.items() if self.lower_tiers_enabled or tier in (1, 4)]

    def adopt_held_tier(self, positions: dict[str, float], prices: dict[str, float | None], log=None) -> None:
        """Set current_asset to the enabled tier holding the most value, as the broker reports it.

        Min-hold keeps every enabled tier at the minimum, so several tiers are held at once. The
        target holds the rest, so it is the largest. Disabled tiers are ignored entirely. If an
        enabled held tier has no price, the value cannot be compared, so current_asset is left unchanged.
        An unfinished switch restored from the last run also keeps current_asset: the largest holding may
        be either side of it, and re-deciding from that would leave the unsold part behind.
        """
        log = log or _log
        if self.switch_pending:
            log.warning(f"Allocation: switch to {self.current_asset} was unfinished at the last shutdown — resuming it")
            return
        enabled = self.enabled_assets()
        held = {a: float(positions.get(a) or 0) for a in enabled if float(positions.get(a) or 0) > 0}
        if not held:
            return
        unpriced = [a for a in held if not prices.get(a) or prices[a] <= 0]
        if unpriced:
            log.warning(f"Allocation: held tier(s) {unpriced} unpriced at startup — current_asset left at {self.current_asset}")
            return
        values = {a: units * prices[a] for a, units in held.items()}
        self.current_asset = max(values, key=values.get)
        log.info(f"Allocation: adopted held tier {self.current_asset} (value £{values[self.current_asset]:.2f}) from broker")

    def release_cash(self, amount: float) -> None:
        """Set the cash the min-hold allocator may spend, until the next release (daily start)."""
        self.cash_budget = max(0.0, amount)

    def spendable_cash(self, broker_cash: float) -> float:
        """Broker cash capped at the released budget. Cash that landed after the release waits."""
        if self.cash_budget is None:
            return broker_cash
        return min(broker_cash, self.cash_budget)

    def note_fill(self, action: str, value: float) -> None:
        """Track a min-hold fill against the budget: buys spend it, sells replenish it.

        The deposit baseline moves too, so proceeds of our own sells are not mistaken for a deposit
        and held back for an hour by `_filter_cash_for_allocation`.
        """
        rate = self.commission_pct / 100
        change = value * (1 - rate) if action == "SELL" else -value * (1 + rate)
        if self._last_known_cash is not None:
            self._last_known_cash = max(0.0, self._last_known_cash + change)
        if self.cash_budget is not None:
            self.cash_budget = max(0.0, self.cash_budget + change)

    def note_unseen_fills(self, ledger_units: dict[str, float], broker_units: dict[str, float],
                          prices: dict[str, float | None]) -> None:
        """Count fills of an unfinished switch that the daemon never saw confirmed.

        An order can fill after its cancel was requested; the broker's holding then differs from the
        ledger's. Without this the proceeds stay outside the cash budget until the next restart. Only
        while switching, and only sells of the old tier or buys of the new one: anything else is manual.
        """
        if not self.switch_pending:
            return
        for asset in self.enabled_assets():
            price = prices.get(asset)
            if not price or price <= 0:
                continue
            moved = float(broker_units.get(asset) or 0) - float(ledger_units.get(asset) or 0)
            if asset == self.current_asset and moved > 0:
                self.note_fill("BUY", moved * price)
            elif asset != self.current_asset and moved < 0:
                self.note_fill("SELL", -moved * price)

    def _rebalance_tiers(
        self,
        today: date,
        signal: AllocationSignal,
        current_price: dict[str, float],
        allocatable_cash: float,
        positions: dict[str, float],
        log,
    ) -> list[AllocationOrder]:
        """Rebalance tier assets: every tier asset is held at `min_hold_gbp`, the target takes the rest.

        On a tier change, and on later cycles until it has completed, the other assets are trimmed or
        topped to the minimum. Otherwise they keep any
        value above it, and only the shortfall below it is bought. Either way the target takes what the
        others leave, so spare cash is invested and daily price drift does not trade.
        Quantities are rounded to 2 dp, which T212 accepts for every mapped tier asset. Sells come
        before buys so the cash they free funds the buys.
        """
        enabled = self.enabled_assets()
        missing = [a for a in enabled if not current_price.get(a) or current_price[a] <= 0]
        if missing:
            log.warning(f"[{today}] min-hold rebalance: no price for enabled {missing} — skipping")
            return []

        # A disabled tier with no price is left out entirely: it can neither block nor be traded
        priced = [a for a in ASSET_TIERS if current_price.get(a) and current_price[a] > 0]
        held_units = {a: float(positions.get(a, 0) or 0) for a in priced}
        held_value = {a: held_units[a] * current_price[a] for a in priced}
        total_value = allocatable_cash + sum(held_value.values())
        target = signal.target_asset
        others = [a for a in priced if a != target]

        # Enabled others sit at the minimum on a tier change. Disabled tiers are only ever topped up to the
        # minimum, never trimmed. Otherwise others keep any value above it. The target takes what the others
        # leave, so spare cash is invested without trading on price drift.
        switching = signal.needs_rebalance or self.switch_pending
        desired = {}
        for a in others:
            if a in enabled and switching:
                desired[a] = self.min_hold_gbp
            else:
                desired[a] = max(held_value[a], self.min_hold_gbp)
        desired[target] = max(total_value - sum(desired.values()), 0.0)

        trades = {}
        for asset in priced:
            units = round((desired[asset] - held_value[asset]) / current_price[asset], 2)
            if abs(units) * current_price[asset] >= MIN_TRADE_GBP:
                trades[asset] = units

        # Pending until a later cycle reads holdings with nothing material left to trim (2 dp rounding of a
        # high-priced unit alone can leave a few pounds)
        self.switch_pending = switching and any(
            -units * current_price[a] >= self.min_hold_gbp
            for a, units in trades.items() if a != target and a in enabled)
        self.allocatable_cash = allocatable_cash

        orders: list[AllocationOrder] = []
        # Market buys fill at the ask, above the quoted price, and T212 rejects a buy that exceeds free cash
        budget = allocatable_cash * (1 - MIN_HOLD_CASH_HEADROOM)
        for asset, units in trades.items():
            if units < 0 and asset in enabled:  # disabled tiers are never trimmed
                orders.append(AllocationOrder(
                    ticker=asset, action="SELL", quantity=-units, limit_price=None,
                    reason=f"Min-hold: trim {asset} to £{self.min_hold_gbp:g}",
                ))
                budget += -units * current_price[asset] * (1 - self.commission_pct / 100)

        # Minimum top-ups first, target last, so the target cannot spend the cash the minimums need
        buy_order = sorted(trades, key=lambda a: a == target)
        for asset in buy_order:
            units = trades[asset]
            if units <= 0:
                continue
            unit_cost = current_price[asset] * (1 + self.commission_pct / 100)
            affordable = math.floor(min(units, budget / unit_cost) * 100) / 100
            if affordable * unit_cost < MIN_TRADE_GBP:
                log.warning(f"[{today}]   Insufficient cash for {asset}: budget {budget:.2f}, need {units * unit_cost:.2f}")
                continue
            log.info(f"[{today}]   BUY sizing {asset}: qty={affordable} price={current_price[asset]:.4f} "
                     f"unit_cost={unit_cost:.4f} desired={desired[asset]:.2f} budget={budget:.2f}")
            orders.append(AllocationOrder(
                ticker=asset, action="BUY", quantity=affordable, limit_price=None,
                reason=f"Min-hold: {'enter' if asset == target else 'top up'} {asset} (tier {ASSET_TIERS[asset]})",
            ))
            budget -= affordable * unit_cost

        if orders:
            self.current_asset = target
            self.current_price = current_price[target]
            self.last_rebalance_date = today
            self._last_action = "REBALANCE" if len(orders) > 1 else orders[0].action
            log.info(f"[{today}] Min-hold rebalance: {signal.reason}; orders={[(o.action, o.ticker, o.quantity) for o in orders]}")
        return orders

    def _filter_cash_for_allocation(self, current_cash: float) -> float:
        """Filter cash to exclude recent deposits/increases.

        If cash increased within the last hour (user added funds or made manual trades),
        allocate only the baseline amount to give user time to deploy their own trades.
        After 1 hour, treat the increase as "user had time to deploy it" and allocate all.

        Returns: allocatable_cash (may be less than current_cash if increase is recent)
        """
        now = time.time()
        grace_period_seconds = 3600  # 1 hour

        if self._last_known_cash is None:
            # First call: initialize baseline
            self._last_known_cash = current_cash
            self._last_cash_check_time = now
            return current_cash

        increase = current_cash - self._last_known_cash
        time_since_baseline = now - self._last_cash_check_time

        if increase > 0 and time_since_baseline < grace_period_seconds:
            # Recent increase detected: allocate only the baseline
            _log.info(
                f"Cash increase detected (+{increase:.2f}); "
                f"grace period {grace_period_seconds - time_since_baseline:.0f}s remaining. "
                f"Allocating baseline {self._last_known_cash:.2f} only."
            )
            return self._last_known_cash
        elif increase > 0:
            # Grace period expired: update baseline and allocate all
            _log.info(f"Cash grace period expired; updating baseline to {current_cash:.2f}")
            self._last_known_cash = current_cash
            self._last_cash_check_time = now
            return current_cash
        else:
            # No increase (decrease or flat): update baseline if time has passed
            if time_since_baseline >= grace_period_seconds:
                self._last_known_cash = current_cash
                self._last_cash_check_time = now
            return current_cash

    def data_outage(self) -> tuple[bool, bool]:
        """(outage active, outage newly started this call).

        An outage is both VIX and VXN having had no successful fetch for longer than the feeds' outage limit.
        While active, the daemon must still call rebalance() with both readings None so the signal falls to
        cash; when either feed recovers the flag clears and the normal rule resumes from cash.
        """
        lost = self._vix_feed.is_lost() and self._vxn_feed.is_lost()
        newly = lost and not self._data_outage
        self._data_outage = lost
        return lost, newly

    def _get_vix_current(self, fetcher) -> float | None:
        """Close of the latest completed hourly VIX bar (re-fetched at most every few minutes).

        Args:
            fetcher: callable that fetches the VIX hourly DataFrame from IBKR

        Returns:
            VIX close, or None if unavailable
        """
        return self._vix_feed.current(fetcher)

    def _get_vxn_current(self, fetcher) -> float | None:
        """Close of the latest completed hourly VXN bar. VXN has no London-morning print, so before
        US open this is the prior US session's last bar."""
        return self._vxn_feed.current(fetcher)

    def to_persisted_dict(self) -> dict | None:
        """Snapshot of the last signal, for daemon_state.json so a restart (e.g. over a weekend,
        when the broker refuses connection and no fresh signal can run) still has something to
        show — `restore_last_signal` reloads it. None if no signal has run yet this process."""
        if self._last_tier_num is None:
            return None
        return {
            "vix": self._last_vix,
            "vxn": self._last_vxn,
            "ftse_vol": self._last_ftse_vol,
            "ivi": self._last_ivi,
            "vvix_band": self._last_vvix_band,
            "tier_num": self._last_tier_num,
            "target_asset": self._last_target_asset,
            "switch_pending": self.switch_pending,
            "action": self._last_action,
            "signal_date": self._last_signal_date.isoformat() if self._last_signal_date else None,
            "tier_active_since": self._tier_active_since.isoformat() if self._tier_active_since else None,
        }

    def restore_last_signal(self, data: dict) -> None:
        """Hydrate the last-signal fields from a prior session's `to_persisted_dict()`."""
        self._last_vix = data.get("vix")
        self._last_vxn = data.get("vxn")
        self._last_ftse_vol = data.get("ftse_vol")
        self._last_ivi = data.get("ivi")
        self._last_vvix_band = data.get("vvix_band", "base")
        self._last_tier_num = data.get("tier_num")
        self._last_target_asset = data.get("target_asset")
        if data.get("switch_pending") and self._last_target_asset in self.enabled_assets():
            self.current_asset = self._last_target_asset
            self.switch_pending = True
        self._last_action = data.get("action")
        signal_date = data.get("signal_date")
        self._last_signal_date = date.fromisoformat(signal_date) if signal_date else None
        tier_active_since = data.get("tier_active_since")
        self._tier_active_since = date.fromisoformat(tier_active_since) if tier_active_since else self._last_signal_date

    def set_indicator_readings(self, vix: float | None, vxn: float | None, vvix: float | None,
                                ftse_vol: float | None = None, ivi: float | None = None) -> None:
        """Record the latest completed-bar VIX/VXN/VVIX (and, optionally, FTSE realized vol / IVI)
        for app_status.json. Display only: the decision path keeps its own `_last_vix`/`_last_vxn`/
        `_last_ftse_vol`/`_last_ivi` from the reading it acted on. `ftse_vol`/`ivi` default None —
        no existing caller needs to change to keep working."""
        from datetime import datetime, timezone
        self._indicators = {"vix": vix, "vxn": vxn, "vvix": vvix, "ftse_vol": ftse_vol, "ivi": ivi,
                             "as_of": datetime.now(timezone.utc).isoformat()}

    def _display_band(self, daemon_state: dict | None) -> str:
        """The confirmed VVIX band the next decision will use (from the persisted streaks), falling
        back to the band the last decision used when no streak state is available."""
        if not daemon_state or not ({"vvix_calm_streak_days", "vvix_stressed_streak_days"} & daemon_state.keys()):
            return self._last_vvix_band
        return confirmed_vvix_band(
            daemon_state.get("vvix_calm_streak_days", 0),
            daemon_state.get("vvix_stressed_streak_days", 0),
            self.vvix_confirm_days,
        )

    def _ftse_vol_tier_status(self) -> dict:
        """Tier-3 app_status.json block for the realized-vol gate variant. Only called when
        `ftse_vol_gate_enabled` is True."""
        ftse_vol = self._indicators.get("ftse_vol") if self._indicators.get("ftse_vol") is not None else self._last_ftse_vol
        gate = self._ftse_vol_gate()
        return {
            "tier_num": 3,
            "asset": "ISF.L",
            "label": "Defensive" + ("" if self.lower_tiers_enabled else " (disabled)"),
            "index": "FTSE_RV",
            "gate_value": gate,
            "enter_gate_value": self.ftse_vol_enter,
            "exit_gate_value": self.ftse_vol_exit,
            "window_days": self.ftse_vol_window,
            "enabled": self.lower_tiers_enabled,
            "current_value": ftse_vol,
            "passes": self.lower_tiers_enabled and ftse_vol is not None and ftse_vol <= gate,
        }

    def _ivi_tier_status(self) -> dict:
        """Tier-3 app_status.json block for the IVI gate variant. Only called when
        `ftse_ivi_gate_enabled` is True."""
        ivi = self._indicators.get("ivi") if self._indicators.get("ivi") is not None else self._last_ivi
        gate = self._ivi_gate()
        return {
            "tier_num": 3,
            "asset": "ISF.L",
            "label": "Defensive" + ("" if self.lower_tiers_enabled else " (disabled)"),
            "index": "FTSE_IVI",
            "gate_value": gate,
            "enter_gate_value": self.ivi_enter,
            "exit_gate_value": self.ivi_exit,
            "enabled": self.lower_tiers_enabled,
            "current_value": ivi,
            "passes": self.lower_tiers_enabled and ivi is not None and ivi <= gate,
        }

    def app_status_dict(self, daemon_state: dict | None = None) -> dict:
        """Return current state for app_status.json.

        Args:
            daemon_state: live_daemon's persisted state dict, read-only here, for the raw VVIX
                reading and streak counters `update_vvix_band` writes there (this class only
                tracks the confirmed band it was told, not VVIX itself). None (e.g. in tests that
                construct this class standalone) omits the `vvix` block's daemon_state-sourced
                fields rather than raising.
        """
        tier_allocation = None
        if self._last_tier_num is not None:
            # Build tier breakdown for display from the LATEST indicator readings (refreshed hourly
            # through US hours, outside the decision cycle); the reading the last decision acted on
            # is kept under "decision". Falls back to the decision readings before the first refresh.
            ind = self._indicators
            vix = ind["vix"] if ind["vix"] is not None else self._last_vix
            vxn = ind["vxn"] if ind["vxn"] is not None else self._last_vxn
            band = self._display_band(daemon_state)
            enter_at, exit_above = self._nasdaq_pair(band)
            tiers = [
                {
                    "tier_num": 1,
                    "asset": "EQGB.L",
                    "label": "Nasdaq",
                    "index": "VXN",
                    "gate_value": self._nasdaq_gate(band),
                    "enter_gate_value": enter_at,
                    "exit_gate_value": exit_above,
                    "current_value": vxn,
                    "vvix_band": band,
                    "passes": vxn is not None and vxn <= self._nasdaq_gate(band),
                },
                {
                    "tier_num": 2,
                    "asset": "VUSA",
                    "label": "Balanced" + ("" if self.lower_tiers_enabled else " (disabled)"),
                    "index": "VIX",
                    "gate_value": self.vix_tier1,
                    "enabled": self.lower_tiers_enabled,
                    "current_value": vix,
                    "passes": (self.lower_tiers_enabled and vix is not None
                               and vix <= self.vix_tier1),
                },
                (self._ivi_tier_status() if self.ftse_ivi_gate_enabled
                 else self._ftse_vol_tier_status() if self.ftse_vol_gate_enabled else {
                    "tier_num": 3,
                    "asset": "ISF.L",
                    "label": "Defensive" + ("" if self.lower_tiers_enabled else " (disabled)"),
                    "index": "VIX",
                    "gate_value": self.vix_tier2,
                    "enabled": self.lower_tiers_enabled,
                    "current_value": vix,
                    "passes": (self.lower_tiers_enabled and vix is not None
                               and self.vix_tier1 < vix <= self.vix_tier2),
                }),
                {
                    "tier_num": 4,
                    "asset": "CSH2.L",
                    "label": "Money-Market",
                    "index": "none",
                    "gate_value": None,
                    "current_value": None,
                    "passes": True,
                },
            ]

            ivi_now = ind["ivi"] if ind["ivi"] is not None else self._last_ivi
            tier_allocation = {
                "vix_current": vix,
                "vxn_current": vxn,
                "ivi_current": ivi_now,
                "vvix_band": band,
                "indicators_as_of": ind["as_of"],
                "decision": {
                    "vix": self._last_vix,
                    "vxn": self._last_vxn,
                    "vvix_band": self._last_vvix_band,
                },
                "tiers": tiers,
                "selected_tier_num": self._last_tier_num,
                "selected_asset": self._last_target_asset,
                "action": self._last_action,
                "as_of_date": self._last_signal_date.isoformat() if self._last_signal_date else None,
                "stale": self._last_signal_date is not None and self._last_signal_date != date.today(),
                "tier_active_since": self._tier_active_since.isoformat() if self._tier_active_since else None,
                "vvix": {
                    "current": ind["vvix"] if ind["vvix"] is not None else (daemon_state or {}).get("vvix_last_value"),
                    "last_close": (daemon_state or {}).get("vvix_last_value"),
                    "band": band,
                    "calm_streak_days": (daemon_state or {}).get("vvix_calm_streak_days", 0),
                    "stressed_streak_days": (daemon_state or {}).get("vvix_stressed_streak_days", 0),
                    "confirm_days": self.vvix_confirm_days,
                    "edge_low": self.vvix_edge_low,
                    "edge_high": self.vvix_edge_high,
                    "last_date": (daemon_state or {}).get("vvix_last_date"),
                    "vxn_thresholds": {
                        "calm": {"enter": self.vxn_calm_enter, "exit": self.vxn_calm_exit},
                        "base": {"enter": self.vxn_threshold, "exit": self.vxn_exit_threshold},
                        "stressed": {"enter": self.vxn_stressed_enter, "exit": self.vxn_stressed_exit},
                    },
                },
            }

        return {
            "current_asset": self.current_asset,
            "switch_pending": self.switch_pending,
            "current_price": self.current_price,
            "last_rebalance_date": self.last_rebalance_date.isoformat() if self.last_rebalance_date else None,
            "data_outage": self._data_outage,
            "tier_allocation": tier_allocation,
        }
