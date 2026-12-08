"""Annual breakdown, 2-tier (FTSE-or-cash) vs 3-tier (Nasdaq/FTSE/cash) side by side.

Both fixed at N=5d, threshold=50% (the point found in the 2026-12-08 2-tier exploration,
reused unchanged for the 3-tier cascade). The 2-tier run was previously only reported as
aggregate real/train/test stats (BACKTEST_LOG 2026-12-08) -- this recomputes its annual series
fresh so it lines up year-by-year against the 3-tier annual table already produced this
session. No engine change: 2-tier tiers built inline as FTSE-vol-gate-only (no Nasdaq leg),
same gate function, same convention as tiers_vxn_realized_vol minus the VXN branch.

No verdict -- see feedback_dont_issue_verdicts_on_backtest_results.md.

Run: uv run python scripts/tier_analysis/ftse_realized_vol_gate_2v3tier_annual.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from Strategy_Auto_Trader.allocation.intraday_engine import (
    ASSETS,
    DEFAULT_COST_BPS,
    _CASH,
    annual_returns,
    buy_and_hold,
    load_inputs,
    realized_vol_for_grid,
    simulate,
    tiers_vxn_deadband_realized_vol,
    window_stats,
)
from Strategy_Auto_Trader.allocation.multi_tier_allocator_4tier import MultiTierAllocator4Tier

VXN_ENTER, VXN_EXIT = 23.0, 24.0
FTSE_WINDOW, FTSE_VOL_CUT = 5, 0.50
_FTSE_IDX = ASSETS.index("FTSE")

_REAL_START = {"FTSE": pd.Timestamp("2004-04-16"), "NASDAQ": pd.Timestamp("2005-08-17"), "CASH": pd.Timestamp("2015-09-02")}


def tiers_ftse_or_cash(ftse_vol: np.ndarray, ftse_vol_cut: float) -> np.ndarray:
    """FTSE if its own realized vol <= cut, else cash. No Nasdaq leg."""
    return np.where(ftse_vol <= ftse_vol_cut, _FTSE_IDX, _CASH)


def _annual_maxdd(run) -> pd.Series:
    daily = pd.Series(run.daily, index=run.days)
    out = {}
    for year, rets in daily.groupby(daily.index.year):
        r = rets.to_numpy()
        out[year] = MultiTierAllocator4Tier._compute_summary(r, 1.0, float(np.prod(1 + r)))["max_drawdown_pct"]
    return pd.Series(out).round(1)


def _pct_tier(tiers: np.ndarray, day_codes: np.ndarray, days: pd.DatetimeIndex, tier_value: int) -> pd.Series:
    day_tier_last = pd.Series(tiers, index=day_codes).groupby(level=0).last()
    tier_by_day = np.full(len(days), _CASH)
    tier_by_day[day_tier_last.index.to_numpy()] = day_tier_last.to_numpy()
    s = pd.Series(tier_by_day, index=days)
    return s


def main() -> None:
    print("... loading dataset ...")
    inp = load_inputs()
    ftse_vol = realized_vol_for_grid(inp, "FTSE", FTSE_WINDOW)

    tiers_2t = tiers_ftse_or_cash(ftse_vol, FTSE_VOL_CUT)
    tiers_3t = tiers_vxn_deadband_realized_vol(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, FTSE_VOL_CUT)

    run_2t = simulate(inp, tiers_2t, cost_bps=DEFAULT_COST_BPS)
    run_3t = simulate(inp, tiers_3t, cost_bps=DEFAULT_COST_BPS)
    bh_ftse = buy_and_hold(inp, "FTSE")
    bh_nasdaq = buy_and_hold(inp, "NASDAQ")

    print(f"\nConfig: N={FTSE_WINDOW}d, threshold={FTSE_VOL_CUT:.0%}. 2-tier = FTSE-or-cash only. "
          f"3-tier = Nasdaq VXN {VXN_ENTER:.0f}/{VXN_EXIT:.0f} deadband, else FTSE leg, else cash.")

    print("\n" + "=" * 100)
    print("Table A -- full-backtest stats, 2-tier vs 3-tier (recomputed this run, both configs)")
    print("=" * 100)
    hdr = f"  {'window':<10} | {'2t xSh':>7} {'ret%':>9} {'maxDD%':>8} | {'3t xSh':>7} {'ret%':>9} {'maxDD%':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for wk in ("real", "train", "test"):
        s2, s3 = window_stats(run_2t, wk), window_stats(run_3t, wk)
        print(f"  {wk:<10} | {s2['xsharpe']:>+7.3f} {s2['ret_pct']:>+9.1f} {s2['max_dd_pct']:>8.1f} | "
              f"{s3['xsharpe']:>+7.3f} {s3['ret_pct']:>+9.1f} {s3['max_dd_pct']:>8.1f}")

    annual_2t = annual_returns(run_2t)
    annual_3t = annual_returns(run_3t)
    dd_2t = _annual_maxdd(run_2t)
    dd_3t = _annual_maxdd(run_3t)
    ftse_bh_annual = annual_returns(bh_ftse)
    nasdaq_bh_annual = annual_returns(bh_nasdaq)

    pct_ftse_2t = _pct_tier(tiers_2t, inp.day_codes, inp.days, _FTSE_IDX)
    pct_ftse_3t = _pct_tier(tiers_3t, inp.day_codes, inp.days, _FTSE_IDX)
    pct_nasdaq_3t = _pct_tier(tiers_3t, inp.day_codes, inp.days, 0)

    print("\n" + "=" * 100)
    print("Table B -- Annual breakdown, 2-tier (FTSE-or-cash) vs 3-tier (Nasdaq/FTSE/cash), side by side")
    print("=" * 100)
    hdr2 = (f"  {'yr':>5} | {'2t %':>7} {'2t DD%':>7} {'2t %FTSE':>8} | "
            f"{'3t %':>7} {'3t DD%':>7} {'3t %Nsdq':>8} {'3t %FTSE':>8} | "
            f"{'FTSEbh%':>8} {'Nsdqbh%':>8} | {'FTSE':>6} {'Nsdq':>6} {'Cash':>6}")
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for year in range(1999, 2027):
        if year not in annual_2t.index and year not in annual_3t.index:
            continue
        a2 = annual_2t.get(year, float("nan"))
        d2 = dd_2t.get(year, float("nan"))
        p2f = float((pct_ftse_2t[pct_ftse_2t.index.year == year] == _FTSE_IDX).sum() / (pct_ftse_2t.index.year == year).sum() * 100)
        a3 = annual_3t.get(year, float("nan"))
        d3 = dd_3t.get(year, float("nan"))
        p3n = float((pct_nasdaq_3t[pct_nasdaq_3t.index.year == year] == 0).sum() / (pct_nasdaq_3t.index.year == year).sum() * 100)
        p3f = float((pct_ftse_3t[pct_ftse_3t.index.year == year] == _FTSE_IDX).sum() / (pct_ftse_3t.index.year == year).sum() * 100)
        fbh = ftse_bh_annual.get(year, float("nan"))
        nbh = nasdaq_bh_annual.get(year, float("nan"))
        jan1 = pd.Timestamp(f"{year}-01-01")
        flag_ftse = "real" if jan1 >= _REAL_START["FTSE"] else "bridge"
        flag_nasdaq = "real" if jan1 >= _REAL_START["NASDAQ"] else "bridge"
        flag_cash = "real" if jan1 >= _REAL_START["CASH"] else "bridge"
        print(f"  {year:>5} | {a2:>+7.1f} {d2:>7.1f} {p2f:>8.1f} | "
              f"{a3:>+7.1f} {d3:>7.1f} {p3n:>8.1f} {p3f:>8.1f} | "
              f"{fbh:>+8.1f} {nbh:>+8.1f} | {flag_ftse:>6} {flag_nasdaq:>6} {flag_cash:>6}")


if __name__ == "__main__":
    main()
