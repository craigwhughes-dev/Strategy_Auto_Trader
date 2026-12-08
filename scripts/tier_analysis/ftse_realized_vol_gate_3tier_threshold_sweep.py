"""3-tier cascade, FTSE realized-vol threshold swept at fixed N=5d.

Follow-up to the fixed-point 3-tier report (2026-12-08): that report showed the FTSE leg only
ever engages when the deployed Nasdaq VXN gate has ALREADY failed -- so its vol threshold is
gating entry into a tier that is, by construction, only reachable during periods the baseline
already judged risky. The owner asked to see how sensitive the 2000-2002 damage (and the
2009/2020/2021 benefit) is to the threshold, keeping N=5d fixed, across {30,40,50,60,70}%.

Prints:
  1. Full-backtest stats (real/train/test) per threshold.
  2. Annual strat% and %FTSE-tier-engaged, one column per threshold, alongside the deployed
     Nasdaq/cash baseline and FTSE B&H for reference.

No verdict -- see feedback_dont_issue_verdicts_on_backtest_results.md.

Run: uv run python scripts/tier_analysis/ftse_realized_vol_gate_3tier_threshold_sweep.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from Strategy_Auto_Trader.allocation.intraday_engine import (
    DEFAULT_COST_BPS,
    _CASH,
    annual_returns,
    buy_and_hold,
    load_inputs,
    realized_vol_for_grid,
    simulate,
    tiers_vxn_deadband,
    tiers_vxn_deadband_realized_vol,
    window_stats,
)

VXN_ENTER, VXN_EXIT = 23.0, 24.0
FTSE_WINDOW = 5
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]
_REPORT_WINDOWS = [("real", "real"), ("train", "train"), ("test", "test")]


def main() -> None:
    print("... loading dataset ...")
    inp = load_inputs()
    ftse_vol = realized_vol_for_grid(inp, "FTSE", FTSE_WINDOW)

    tiers_base = tiers_vxn_deadband(inp.vxn, VXN_ENTER, VXN_EXIT)
    run_base = simulate(inp, tiers_base, cost_bps=DEFAULT_COST_BPS)
    bh_ftse = buy_and_hold(inp, "FTSE")

    runs = {}
    tiers_by_thr = {}
    for thr in THRESHOLDS:
        tiers = tiers_vxn_deadband_realized_vol(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, thr)
        tiers_by_thr[thr] = tiers
        runs[thr] = simulate(inp, tiers, cost_bps=DEFAULT_COST_BPS)

    print("\n" + "=" * 100)
    print(f"Table 1 -- Full-backtest stats, 3-tier cascade, N={FTSE_WINDOW}d fixed, threshold swept")
    print("=" * 100)
    hdr = f"  {'thr':>5} | {'real xSh':>8} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>6} | {'train xSh':>9} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>6} | {'test xSh':>8} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>6}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for thr in THRESHOLDS:
        row = [f"  {thr:>4.0%} |"]
        for _, wk in _REPORT_WINDOWS:
            s = window_stats(runs[thr], wk)
            row.append(f" {s['xsharpe']:>+8.3f} {s['ret_pct']:>+9.1f} {s['max_dd_pct']:>8.1f} {s['sw_per_yr']:>6.1f} |")
        print("".join(row))

    s = window_stats(run_base, "real")
    print(f"\n  Reference (deployed Nasdaq/cash only): real xSh={s['xsharpe']:+.3f} ret%={s['ret_pct']:+.1f} maxDD%={s['max_dd_pct']:.1f}")

    print("\n" + "=" * 100)
    print("Table 2 -- Annual strat%, one column per threshold, vs deployed baseline and FTSE B&H")
    print("=" * 100)
    base_annual = annual_returns(run_base)
    ftse_bh_annual = annual_returns(bh_ftse)
    thr_annual = {thr: annual_returns(runs[thr]) for thr in THRESHOLDS}

    hdr2 = f"  {'yr':>5} {'base%':>7} {'FTSEbh%':>8} |" + "".join(f" {t:>5.0%}%" for t in THRESHOLDS)
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for year in range(1999, 2027):
        if year not in base_annual.index:
            continue
        row = f"  {year:>5} {base_annual[year]:>+7.1f} {ftse_bh_annual.get(year, float('nan')):>+8.1f} |"
        for thr in THRESHOLDS:
            v = thr_annual[thr].get(year, float("nan"))
            row += f" {v:>+6.1f}"
        print(row)

    print("\n" + "=" * 100)
    print("Table 3 -- Annual %-of-year FTSE-tier-engaged (tier==2 on last bar/day), one column per threshold")
    print("=" * 100)
    pct_ftse_by_thr = {}
    for thr in THRESHOLDS:
        tiers = tiers_by_thr[thr]
        day_tier_last = pd.Series(tiers, index=inp.day_codes).groupby(level=0).last()
        tier_by_day = np.full(len(inp.days), _CASH)
        tier_by_day[day_tier_last.index.to_numpy()] = day_tier_last.to_numpy()
        pct_ftse_by_thr[thr] = pd.Series(tier_by_day, index=inp.days)

    hdr3 = f"  {'yr':>5} |" + "".join(f" {t:>5.0%}%" for t in THRESHOLDS)
    print(hdr3)
    print("  " + "-" * (len(hdr3) - 2))
    for year in range(1999, 2027):
        yr_mask_days = inp.days.year == year
        if yr_mask_days.sum() == 0:
            continue
        row = f"  {year:>5} |"
        for thr in THRESHOLDS:
            s_year = pct_ftse_by_thr[thr][pct_ftse_by_thr[thr].index.year == year]
            pct = float((s_year == 2).sum() / len(s_year) * 100) if len(s_year) else float("nan")
            row += f" {pct:>6.1f}"
        print(row)


if __name__ == "__main__":
    main()
