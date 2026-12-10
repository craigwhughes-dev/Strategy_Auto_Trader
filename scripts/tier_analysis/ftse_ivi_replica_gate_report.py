"""3-tier cascade with FTSE gated on the chart-digitized IVI replica, vs the existing realized-vol
gate (N=5d, threshold 50%) and the deployed Nasdaq/cash baseline -- all three compared ONLY over
the IVI replica's coverage window (2020-06-30..2026-06-30), since that series has no data at all
outside it (see BACKTEST_LOG 2026-12-10, allocation.intraday_engine.load_ftse_ivi_replica_daily).

This is NOT a train/test split: the window is six years, far too short to hold out a test period
and still have a meaningful train period, so the IVI threshold sweep below is reported in-sample
only, with no selection-bias protection. Treat it as a single exploratory look, not a validated
result -- no verdict is printed or implied, see feedback_dont_issue_verdicts_on_backtest_results.md.

Run: uv run python scripts/tier_analysis/ftse_ivi_replica_gate_report.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from Strategy_Auto_Trader.allocation.intraday_engine import (
    DEFAULT_COST_BPS,
    _bounds,
    buy_and_hold,
    ftse_ivi_for_grid,
    load_inputs,
    realized_vol_for_grid,
    simulate,
    tiers_vxn_deadband,
    tiers_vxn_deadband_ivi,
    tiers_vxn_deadband_realized_vol,
    window_stats,
)

VXN_ENTER, VXN_EXIT = 23.0, 24.0
RV_WINDOW, RV_CUT = 5, 0.50
IVI_CUTS = [12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0]
WINDOW = "ivi_window"


def _row(label: str, s: dict) -> str:
    return f"  {label:<28} {s['xsharpe']:>+7.3f} {s['sharpe']:>+7.3f} {s['ret_pct']:>+9.1f} {s['max_dd_pct']:>8.1f} {s['sw_per_yr']:>7.1f}"


def main() -> None:
    print("... loading dataset ...")
    inp = load_inputs()

    ivi = ftse_ivi_for_grid(inp.grid)
    ftse_rv = realized_vol_for_grid(inp, "FTSE", RV_WINDOW)

    base_tiers = tiers_vxn_deadband(inp.vxn, VXN_ENTER, VXN_EXIT)
    rv_tiers = tiers_vxn_deadband_realized_vol(inp.vxn, ftse_rv, VXN_ENTER, VXN_EXIT, RV_CUT)

    base_run = simulate(inp, base_tiers, cost_bps=DEFAULT_COST_BPS)
    rv_run = simulate(inp, rv_tiers, cost_bps=DEFAULT_COST_BPS)
    bh_ftse = buy_and_hold(inp, "FTSE")
    bh_nasdaq = buy_and_hold(inp, "NASDAQ")

    print("\n" + "=" * 100)
    print(f"Comparison window: {WINDOW} only (IVI replica has no data outside it) -- not a train/test split")
    print("=" * 100)

    hdr = f"  {'config':<28} {'xSh':>7} {'Sharpe':>7} {'ret%':>9} {'maxDD%':>8} {'sw/yr':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    print(_row("deployed Nasdaq/cash", window_stats(base_run, WINDOW)))
    print(_row(f"realized-vol gate 5d/50%", window_stats(rv_run, WINDOW)))

    sl = _bounds(inp.days, WINDOW)
    bar_in_window = np.isin(inp.day_codes, np.arange(sl.start, sl.stop))

    print(f"\n  IVI-gate threshold sweep (in-sample, {WINDOW}) -- %FTSE is the share of bars in")
    print("  the window actually held in FTSE under that cut, to flag degenerate (near-0%) cuts:")
    for cut in IVI_CUTS:
        ivi_tiers = tiers_vxn_deadband_ivi(inp.vxn, ivi, VXN_ENTER, VXN_EXIT, cut)
        ivi_run = simulate(inp, ivi_tiers, cost_bps=DEFAULT_COST_BPS)
        pct_ftse = float((ivi_tiers[bar_in_window] == 2).mean() * 100)
        print(_row(f"IVI gate cut={cut:.0f} (FTSE {pct_ftse:4.1f}%)", window_stats(ivi_run, WINDOW)))

    for name, bh in (("FTSE B&H", bh_ftse), ("Nasdaq B&H", bh_nasdaq)):
        s = window_stats(bh, WINDOW)
        print(f"\n  {name} ({WINDOW}): xSh={s['xsharpe']:+.3f}  ret%={s['ret_pct']:+.1f}  maxDD%={s['max_dd_pct']:.1f}")


if __name__ == "__main__":
    main()
