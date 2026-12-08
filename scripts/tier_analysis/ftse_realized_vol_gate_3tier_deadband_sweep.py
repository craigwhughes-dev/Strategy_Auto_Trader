"""3-tier cascade, FTSE leg given a persistent deadband instead of a single threshold.

Follow-up to the 2026-12-08 fixed-point report and threshold sweep: both showed heavy
whipsaw in some months (2025: 22 switches/yr vs the deployed Nasdaq/cash-only baseline's 18),
driven by FTSE's own realized vol oscillating around the 50% cut. New engine function
tiers_vxn_deadband_realized_vol_deadband gives the FTSE leg the same persistent-deadband
mechanism already used for the Nasdaq leg (enter <= ftse_enter, hold until > ftse_exit).

N=5d and ftse_enter=50% held fixed (both already investigated and preferred this session);
only ftse_exit (the band's upper edge) is swept, same shape as the deployed Nasdaq 23/24 band.

No verdict -- see feedback_dont_issue_verdicts_on_backtest_results.md.

Run: uv run python scripts/tier_analysis/ftse_realized_vol_gate_3tier_deadband_sweep.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from Strategy_Auto_Trader.allocation.intraday_engine import (
    DEFAULT_COST_BPS,
    load_inputs,
    realized_vol_for_grid,
    simulate,
    tiers_vxn_deadband,
    tiers_vxn_deadband_realized_vol,
    tiers_vxn_deadband_realized_vol_deadband,
    window_stats,
)

VXN_ENTER, VXN_EXIT = 23.0, 24.0
FTSE_WINDOW = 5
FTSE_ENTER = 0.50
FTSE_EXITS = [0.50, 0.55, 0.60, 0.65, 0.70]  # 0.50 = zero-width band, reduces to the plain threshold
_REPORT_WINDOWS = [("real", "real"), ("train", "train"), ("test", "test")]


def main() -> None:
    print("... loading dataset ...")
    inp = load_inputs()
    ftse_vol = realized_vol_for_grid(inp, "FTSE", FTSE_WINDOW)

    tiers_base = tiers_vxn_deadband(inp.vxn, VXN_ENTER, VXN_EXIT)
    run_base = simulate(inp, tiers_base, cost_bps=DEFAULT_COST_BPS)
    s_base = window_stats(run_base, "real")

    tiers_plain = tiers_vxn_deadband_realized_vol(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, FTSE_ENTER)
    run_plain = simulate(inp, tiers_plain, cost_bps=DEFAULT_COST_BPS)

    print("\n" + "=" * 100)
    print(f"Table 1 -- Full-backtest stats, FTSE deadband sweep (N={FTSE_WINDOW}d, enter={FTSE_ENTER:.0%} fixed)")
    print("=" * 100)
    hdr = (f"  {'exit':>5} | {'real xSh':>8} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>6} | "
           f"{'train xSh':>9} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>6} | {'test xSh':>8} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>6}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for exit_thr in FTSE_EXITS:
        tiers = tiers_vxn_deadband_realized_vol_deadband(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, FTSE_ENTER, exit_thr)
        run = simulate(inp, tiers, cost_bps=DEFAULT_COST_BPS)
        row = [f"  {exit_thr:>4.0%} |"]
        for _, wk in _REPORT_WINDOWS:
            s = window_stats(run, wk)
            row.append(f" {s['xsharpe']:>+8.3f} {s['ret_pct']:>+9.1f} {s['max_dd_pct']:>8.1f} {s['sw_per_yr']:>6.1f} |")
        print("".join(row))

    print(f"\n  Plain threshold (exit=enter={FTSE_ENTER:.0%}, this session's earlier fixed-point config):")
    for label, wk in _REPORT_WINDOWS:
        s = window_stats(run_plain, wk)
        print(f"    {label:<6} xSh={s['xsharpe']:+.3f}  ret%={s['ret_pct']:+.1f}  maxDD%={s['max_dd_pct']:.1f}  sw/yr={s['sw_per_yr']:.1f}")

    print(f"\n  Reference (deployed Nasdaq/cash only): real xSh={s_base['xsharpe']:+.3f} "
          f"ret%={s_base['ret_pct']:+.1f} maxDD%={s_base['max_dd_pct']:.1f} sw/yr={s_base['sw_per_yr']:.1f}")

    print("\n" + "=" * 100)
    print("Table 2 -- 2025 switches/yr (the whipsaw year under discussion), per exit width")
    print("=" * 100)
    for exit_thr in FTSE_EXITS:
        tiers = tiers_vxn_deadband_realized_vol_deadband(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, FTSE_ENTER, exit_thr)
        run = simulate(inp, tiers, cost_bps=DEFAULT_COST_BPS)
        import pandas as pd
        sw = pd.Series(run.switches, index=run.days)
        sw_2025 = float(sw[sw.index.year == 2025].sum())
        ret_2025 = float(np.prod(1 + pd.Series(run.daily, index=run.days)[sw.index.year == 2025]) - 1) * 100
        print(f"  exit={exit_thr:>4.0%}  2025 switches={sw_2025:>4.0f}  2025 return%={ret_2025:>+7.2f}")


if __name__ == "__main__":
    main()
