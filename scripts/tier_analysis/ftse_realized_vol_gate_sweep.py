"""FTSE tier gate, swept: ISF.L's own rolling realized vol instead of VIX.

The FTSE/ISF.L tier (cascading after Nasdaq's VXN gate fails) has been tested and rejected
twice gated on VIX (BACKTEST_LOG 2026-09-19 cascade form, 2026-09-29 weighted-basket form) —
`lower_tiers_enabled=false` in prod today. VIX is a US index and a known-poor proxy for FTSE
stress (BACKTEST_LOG 2026-09-19: "falls with equities in the stress zone just above the exit,
only pays after extreme panic"). VFTSE (the natural gate) is unavailable
(project_tier_strategy_vftse_decision.md, confirmed 2026-09-16, not re-checked since).

This script tests a variant nobody has tried: gate FTSE entry on ISF.L's OWN rolling realized
volatility (allocation.intraday_engine.realized_vol_for_grid / tiers_vxn_deadband_realized_vol)
instead of VIX. Nasdaq keeps its deployed VXN 23/24 deadband unchanged; this only swaps what
decides the FTSE leg. Still a cascade (Nasdaq wins if its own gate passes, else FTSE, else
cash) -- not a weighted basket (that form was separately rejected 2026-09-29, a different
question).

Sweep: lookback window N in {10,15,20,30,45,60,90,120} trading days x FTSE-vol threshold (swept
as a percentile of ISF.L's own historical vol distribution ON TRAIN, since the raw annualised-
vol scale has no prior calibration -- unlike VIX, which the project has used for years).

Selection discipline, same double-criterion already used elsewhere in this project
(scripts/tier_analysis/realized_vol_override.py, BACKTEST_LOG 2026-09-20): percentile
thresholds are picked from TRAIN data only; a config only survives if it beats the reference
on BOTH train AND test xSharpe. Reference is the CURRENTLY DEPLOYED rule (VXN 23/24,
Nasdaq/cash only) -- not the old, already-rejected VIX-gated FTSE variants.

Run: uv run python scripts/tier_analysis/ftse_realized_vol_gate_sweep.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from Strategy_Auto_Trader.allocation.intraday_engine import (
    ASSETS,
    DEFAULT_COST_BPS,
    _bounds,
    buy_and_hold,
    daily_realized_vol,
    load_inputs,
    simulate,
    tiers_vxn_deadband,
    tiers_vxn_deadband_realized_vol,
    window_stats,
)

WINDOWS_N = [10, 15, 20, 30, 45, 60, 90, 120]
PERCENTILES = [40, 50, 60, 70, 80, 90]
VXN_ENTER, VXN_EXIT = 23.0, 24.0
_REPORT_WINDOWS = [
    ("26yr", "all"),
    ("train 2007-2019", "train"),
    ("test  2020+", "test"),
]


def main() -> None:
    print("... loading dataset ...")
    inp = load_inputs()

    ref_tiers = tiers_vxn_deadband(inp.vxn, VXN_ENTER, VXN_EXIT)
    ref_run = simulate(inp, ref_tiers, cost_bps=DEFAULT_COST_BPS)
    ref_stats = {wk: window_stats(ref_run, wk) for _, wk in _REPORT_WINDOWS}
    ref_train_xsh = ref_stats["train"]["xsharpe"]
    ref_test_xsh = ref_stats["test"]["xsharpe"]

    bh_nasdaq = buy_and_hold(inp, "NASDAQ")
    bh_ftse = buy_and_hold(inp, "FTSE")

    print(f"\nReference (deployed): VXN {VXN_ENTER:.0f}/{VXN_EXIT:.0f}, Nasdaq/cash only, "
          f"{DEFAULT_COST_BPS:.0f}bps/sw")
    for wlabel, wk in _REPORT_WINDOWS:
        s = ref_stats[wk]
        print(f"  {wlabel:<16} xSh={s['xsharpe']:+.3f}  maxDD={s['max_dd_pct']:>6.1f}%  sw/yr={s['sw_per_yr']:.1f}")
    for name, bh in (("Nasdaq B&H", bh_nasdaq), ("FTSE B&H", bh_ftse)):
        s = window_stats(bh, "all")
        print(f"  {name:<16} xSh={s['xsharpe']:+.3f}  maxDD={s['max_dd_pct']:>6.1f}%")

    print("\n" + "=" * 100)
    print("FTSE REALIZED-VOL GATE SWEEP (replaces FTSE's VIX gate; Nasdaq's VXN deadband unchanged)")
    print("Threshold picked on TRAIN only (percentile of ISF.L's own train-window realized vol)")
    print("Selection criterion: both train_xsh AND test_xsh must EXCEED reference")
    print("=" * 100)

    hdr = (f"  {'N':>4} {'pct':>4} {'thr(ann)':>9}  {'26yr xSh':>9} {'train xSh':>10} {'test xSh':>9} "
           f"{'26yr DD%':>9} {'sw/yr(26)':>10}  {'passes?':>8}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    winners = []

    for window in WINDOWS_N:
        daily_log_ret = np.bincount(inp.day_codes, weights=inp.log_ret[:, ASSETS.index("FTSE")], minlength=len(inp.days))
        daily_vol = daily_realized_vol(daily_log_ret, window)
        ftse_vol = daily_vol[inp.day_codes]  # broadcast onto the hourly grid, for the gate

        train_day_sl = _bounds(inp.days, "train")
        train_daily_vol = daily_vol[train_day_sl]
        train_daily_vol = train_daily_vol[~np.isnan(train_daily_vol)]
        if len(train_daily_vol) == 0:
            print(f"  N={window}: no non-NaN train-window vol readings, skipping")
            continue

        for pct in PERCENTILES:
            thr = float(np.percentile(train_daily_vol, pct))
            tiers = tiers_vxn_deadband_realized_vol(inp.vxn, ftse_vol, VXN_ENTER, VXN_EXIT, thr)
            run = simulate(inp, tiers, cost_bps=DEFAULT_COST_BPS)
            stats = {wk: window_stats(run, wk) for _, wk in _REPORT_WINDOWS}
            xsh_26, xsh_tr, xsh_te = stats["all"]["xsharpe"], stats["train"]["xsharpe"], stats["test"]["xsharpe"]
            dd_26, sw_26 = stats["all"]["max_dd_pct"], stats["all"]["sw_per_yr"]

            beats_train = xsh_tr > ref_train_xsh
            beats_test = xsh_te > ref_test_xsh
            passes = beats_train and beats_test
            mark = " WINNER" if passes else ""

            print(f"  {window:>4} {pct:>4} {thr:>9.2%}  {xsh_26:>+9.3f} {xsh_tr:>+10.3f} {xsh_te:>+9.3f} "
                  f"{dd_26:>9.1f} {sw_26:>10.1f} {mark:>8}")

            if passes:
                winners.append((window, pct, thr, xsh_26, xsh_tr, xsh_te, dd_26, sw_26))

    print()
    print(f"  Reference (no FTSE tier): xSh 26yr={ref_stats['all']['xsharpe']:+.3f}  "
          f"train={ref_train_xsh:+.3f}  test={ref_test_xsh:+.3f}  "
          f"DD={ref_stats['all']['max_dd_pct']:.1f}%  sw/yr={ref_stats['all']['sw_per_yr']:.1f}")

    print()
    if winners:
        print(f"  {len(winners)} / {len(WINDOWS_N) * len(PERCENTILES)} config(s) beat reference on BOTH train AND test:")
        for w in winners:
            print(f"    N={w[0]:>3} pct={w[1]:>2} thr={w[2]:.2%}  26yr_xSh={w[3]:+.3f}  "
                  f"train={w[4]:+.3f}  test={w[5]:+.3f}  DD={w[6]:.1f}%  sw/yr={w[7]:.1f}")
    else:
        print("  No config satisfies both train AND test criterion.")


if __name__ == "__main__":
    main()
