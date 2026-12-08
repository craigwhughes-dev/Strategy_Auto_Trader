"""3-tier report: deployed Nasdaq VXN deadband (23/24) cascading into the FTSE realized-vol
gate found in the 2026-12-08 2-tier exploration (N=5d, threshold 50%), else cash.

Not a sweep -- a fixed-point report at the one config the owner asked to test this session:
    tiers_vxn_deadband_realized_vol(vxn, realized_vol_for_grid(inp, "FTSE", 5), 23.0, 24.0, 0.50)

Prints:
  1. Full-backtest stats (real/train/test) for the 3-tier cascade vs the deployed Nasdaq/cash
     baseline.
  2. Annual breakdown 1999-2026: strategy %, strategy maxDD%, Nasdaq B&H %, FTSE B&H %,
     % of year in each tier, switches/yr, and a real/bridged flag per leg (FTSE, Nasdaq, Cash).

No verdict is printed or implied -- see feedback_dont_issue_verdicts_on_backtest_results.md.

Run: uv run python scripts/tier_analysis/ftse_realized_vol_gate_3tier_report.py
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
    buy_and_hold,
    load_inputs,
    realized_vol_for_grid,
    simulate,
    tiers_vxn_deadband,
    tiers_vxn_deadband_realized_vol,
    window_stats,
)
from Strategy_Auto_Trader.allocation.multi_tier_allocator_4tier import MultiTierAllocator4Tier

VXN_ENTER, VXN_EXIT = 23.0, 24.0
FTSE_WINDOW, FTSE_VOL_CUT = 5, 0.50

_REPORT_WINDOWS = [
    ("real  2007-11-20+", "real"),
    ("train 2007-2019", "train"),
    ("test  2020+", "test"),
]

# Real-data start per leg (handoff 2026-12-08); before these dates the leg is correlated-bridge.
_REAL_START = {"FTSE": pd.Timestamp("2004-04-16"), "NASDAQ": pd.Timestamp("2005-08-17"), "CASH": pd.Timestamp("2015-09-02")}


def _print_stats_table(title: str, rows: list[tuple[str, dict]]) -> None:
    print(f"\n{title}")
    hdr = f"  {'window':<20} {'xSh':>7} {'Sharpe':>7} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for label, s in rows:
        print(f"  {label:<20} {s['xsharpe']:>+7.3f} {s['sharpe']:>+7.3f} {s['ret_pct']:>+9.1f} {s['max_dd_pct']:>8.1f} {s['sw_per_yr']:>7.1f}")


def main() -> None:
    print("... loading dataset ...")
    inp = load_inputs()

    ftse_vol = realized_vol_for_grid(inp, "FTSE", FTSE_WINDOW)
    tiers_3t = tiers_vxn_deadband_realized_vol(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, FTSE_VOL_CUT)
    tiers_base = tiers_vxn_deadband(inp.vxn, VXN_ENTER, VXN_EXIT)

    run_3t = simulate(inp, tiers_3t, cost_bps=DEFAULT_COST_BPS)
    run_base = simulate(inp, tiers_base, cost_bps=DEFAULT_COST_BPS)
    bh_nasdaq = buy_and_hold(inp, "NASDAQ")
    bh_ftse = buy_and_hold(inp, "FTSE")

    print("\n" + "=" * 100)
    print(f"CONFIG: 3-tier cascade -- Nasdaq VXN {VXN_ENTER:.0f}/{VXN_EXIT:.0f} deadband (unchanged, deployed),")
    print(f"        else FTSE if its own {FTSE_WINDOW}d realized vol <= {FTSE_VOL_CUT:.0%}, else cash. {DEFAULT_COST_BPS:.0f}bps/switch.")
    print("=" * 100)

    rows_3t = [(lbl, window_stats(run_3t, wk)) for lbl, wk in _REPORT_WINDOWS]
    _print_stats_table("Table 1a -- 3-tier cascade (this session's config)", rows_3t)

    rows_base = [(lbl, window_stats(run_base, wk)) for lbl, wk in _REPORT_WINDOWS]
    _print_stats_table("Table 1b -- Reference: deployed Nasdaq/cash-only (VXN 23/24, no FTSE leg)", rows_base)

    print(
        "\nTable 1c -- Reference: 2-tier FTSE/cash-only, N=5d/50% (prior session, logged BACKTEST_LOG 2026-12-08,"
        " not recomputed this run)"
    )
    print(f"  {'window':<20} {'xSh':>7} {'ret%':>9} {'maxDD%':>8}")
    print(f"  {'real  2007-11-20+':<20} {'+0.317':>7} {'+183.2':>9} {'-26.6':>8}")
    print(f"  {'train 2007-2019':<20} {'+0.296':>7} {'+73.9':>9} {'-24.5':>8}")
    print(f"  {'test  2020+':<20} {'+0.362':>7} {'+62.9':>9} {'-23.7':>8}")

    for name, bh in (("Nasdaq B&H", bh_nasdaq), ("FTSE B&H", bh_ftse)):
        s = window_stats(bh, "real")
        print(f"\n  {name} (real window): xSh={s['xsharpe']:+.3f}  ret%={s['ret_pct']:+.1f}  maxDD%={s['max_dd_pct']:.1f}")

    # ---- annual breakdown, 3-tier config ----
    print("\n" + "=" * 100)
    print("Table 2 -- Annual breakdown 1999-2026, 3-tier cascade (this session's config)")
    print("=" * 100)

    daily = pd.Series(run_3t.daily, index=run_3t.days)
    switches = pd.Series(run_3t.switches, index=run_3t.days)
    tier_by_day = np.full(len(inp.days), _CASH)
    # tiers_3t is on the hourly grid; take the last bar of each London day as that day's tier
    day_tier_last = pd.Series(tiers_3t, index=inp.day_codes).groupby(level=0).last()
    tier_by_day[day_tier_last.index.to_numpy()] = day_tier_last.to_numpy()
    tier_series = pd.Series(tier_by_day, index=inp.days)

    bh_nasdaq_daily = pd.Series(bh_nasdaq.daily, index=bh_nasdaq.days)
    bh_ftse_daily = pd.Series(bh_ftse.daily, index=bh_ftse.days)

    hdr2 = (
        f"  {'year':>5} {'strat%':>8} {'maxDD%':>8} {'Nsdq B&H%':>10} {'FTSE B&H%':>10} "
        f"{'%Nsdq':>6} {'%FTSE':>6} {'%Cash':>6} {'sw/yr':>6} {'FTSE':>6} {'Nsdq':>6} {'Cash':>6}"
    )
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))

    for year in range(1999, 2027):
        yr_mask = daily.index.year == year
        if yr_mask.sum() == 0:
            continue
        rets = daily[yr_mask].to_numpy()
        strat_pct = (float(np.prod(1 + rets) - 1) * 100) if len(rets) else float("nan")
        max_dd = MultiTierAllocator4Tier._compute_summary(rets, 1.0, float(np.prod(1 + rets)))["max_drawdown_pct"] if len(rets) else float("nan")

        nasdaq_rets = bh_nasdaq_daily[bh_nasdaq_daily.index.year == year].to_numpy()
        nasdaq_pct = (float(np.prod(1 + nasdaq_rets) - 1) * 100) if len(nasdaq_rets) else float("nan")
        ftse_rets = bh_ftse_daily[bh_ftse_daily.index.year == year].to_numpy()
        ftse_pct = (float(np.prod(1 + ftse_rets) - 1) * 100) if len(ftse_rets) else float("nan")

        yr_tiers = tier_series[tier_series.index.year == year]
        n = len(yr_tiers)
        pct_nasdaq = float((yr_tiers == 0).sum() / n * 100) if n else float("nan")
        pct_ftse = float((yr_tiers == 2).sum() / n * 100) if n else float("nan")
        pct_cash = float((yr_tiers == _CASH).sum() / n * 100) if n else float("nan")

        sw_yr = float(switches[switches.index.year == year].sum())

        jan1 = pd.Timestamp(f"{year}-01-01")
        flag_ftse = "real" if jan1 >= _REAL_START["FTSE"] else "bridge"
        flag_nasdaq = "real" if jan1 >= _REAL_START["NASDAQ"] else "bridge"
        flag_cash = "real" if jan1 >= _REAL_START["CASH"] else "bridge"

        print(
            f"  {year:>5} {strat_pct:>+8.1f} {max_dd:>8.1f} {nasdaq_pct:>+10.1f} {ftse_pct:>+10.1f} "
            f"{pct_nasdaq:>6.1f} {pct_ftse:>6.1f} {pct_cash:>6.1f} {sw_yr:>6.0f} "
            f"{flag_ftse:>6} {flag_nasdaq:>6} {flag_cash:>6}"
        )


if __name__ == "__main__":
    main()
