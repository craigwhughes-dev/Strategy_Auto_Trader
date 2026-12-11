from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Strategy_Auto_Trader.allocation import intraday_engine as eng


def _inputs(log_ret: np.ndarray, day_codes: list[int], start: str = "2020-01-06") -> eng.Inputs:
    n = len(day_codes)
    days = pd.bdate_range(start, periods=max(day_codes) + 1)
    grid = pd.date_range(f"{start} 09:00", periods=n, freq="h", tz="UTC")
    return eng.Inputs(grid, log_ret, np.full(n, 15.0), np.full(n, 17.0), np.array(day_codes), days)


def _flat(n: int) -> np.ndarray:
    return np.zeros((n, 4))


class TestTiers:
    def test_vxn_vix_ladder(self):
        vix = np.array([14.0, 16.0, 18.0, 25.0])
        vxn = np.array([20.0, 20.0, 20.0, 20.0])
        assert eng.tiers_vxn_vix(vxn, vix, 18.0, 15.0, 17.5).tolist() == [1, 2, 3, 3]

    def test_low_vxn_overrides_vix_for_nasdaq(self):
        assert eng.tiers_vxn_vix(np.array([17.0]), np.array([30.0]), 18.0, 15.0, 17.5).tolist() == [0]

    def test_thresholds_are_inclusive(self):
        assert eng.tiers_vxn_vix(np.array([18.0, 99.0, 99.0]), np.array([99.0, 15.0, 17.5]), 18.0, 15.0, 17.5).tolist() == [0, 1, 2]

    def test_nan_vix_goes_to_cash_and_nan_vxn_skips_nasdaq(self):
        assert eng.tiers_vxn_vix(np.array([np.nan, np.nan]), np.array([np.nan, 14.0]), 18.0, 15.0, 17.5).tolist() == [3, 1]

    def test_vix_only_ladder(self):
        vix = np.array([12.0, 14.0, 16.0, 30.0])
        assert eng.tiers_vix_only(vix, 13.0, 15.0, 20.0).tolist() == [0, 1, 2, 3]


class TestDeadband:
    def test_width_zero_equals_the_plain_rule(self):
        vxn = np.array([30.0, 20.0, 24.0, 25.0, 23.0, 40.0, 10.0])
        plain = np.where(vxn <= 24.0, 0, 3)
        assert eng.tiers_vxn_deadband(vxn, 24.0, 24.0).tolist() == plain.tolist()

    def test_holds_position_while_inside_the_band(self):
        vxn = np.array([20.0, 23.0, 26.0, 27.0, 25.0, 22.0, 26.0])
        # enter <=22, exit >26: in at 20, still in at 23/26, out at 27, stays out at 25 (band), back at 22, then 26 stays in
        assert eng.tiers_vxn_deadband(vxn, 22.0, 26.0).tolist() == [0, 0, 0, 3, 3, 0, 0]

    def test_starts_in_cash_until_a_reading_qualifies(self):
        vxn = np.array([25.0, 25.0, 21.0])
        assert eng.tiers_vxn_deadband(vxn, 22.0, 26.0).tolist() == [3, 3, 0]

    def test_nan_reading_keeps_the_current_state(self):
        vxn = np.array([20.0, np.nan, np.nan, 30.0, np.nan])
        assert eng.tiers_vxn_deadband(vxn, 22.0, 26.0).tolist() == [0, 0, 0, 3, 3]

    def test_leading_nan_means_cash(self):
        assert eng.tiers_vxn_deadband(np.array([np.nan, 20.0]), 22.0, 26.0).tolist() == [3, 0]

    def test_wider_band_never_switches_more_often(self):
        rng = np.random.default_rng(0)
        vxn = 24 + np.cumsum(rng.normal(0, 0.6, 2000))
        flips = [int((np.diff(eng.tiers_vxn_deadband(vxn, 22.0, 22.0 + w)) != 0).sum()) for w in (0, 2, 4, 8)]
        assert flips == sorted(flips, reverse=True) and flips[0] > flips[-1]

    def test_inverted_band_rejected(self):
        with pytest.raises(ValueError):
            eng.tiers_vxn_deadband(np.array([20.0]), 26.0, 22.0)


class TestDeadbandRealizedVol:
    def test_reduces_to_nasdaq_deadband_when_ftse_vol_always_passes(self):
        vxn = np.array([20.0, 23.0, 26.0, 27.0, 25.0, 22.0, 26.0])
        ftse_vol = np.full(len(vxn), 0.01)
        out = eng.tiers_vxn_deadband_realized_vol(vxn, ftse_vol, 22.0, 26.0, 0.20)
        expected = np.where(eng.tiers_vxn_deadband(vxn, 22.0, 26.0) == 0, 0, 2)
        assert out.tolist() == expected.tolist()

    def test_falls_to_cash_when_nasdaq_out_and_ftse_vol_fails(self):
        vxn = np.array([30.0])
        ftse_vol = np.array([0.30])
        assert eng.tiers_vxn_deadband_realized_vol(vxn, ftse_vol, 22.0, 26.0, 0.20).tolist() == [3]

    def test_ftse_gate_only_consulted_when_nasdaq_deadband_is_out(self):
        vxn = np.array([20.0])  # inside Nasdaq deadband
        ftse_vol = np.array([0.30])  # would fail FTSE's own gate
        assert eng.tiers_vxn_deadband_realized_vol(vxn, ftse_vol, 22.0, 26.0, 0.20).tolist() == [0]

    def test_deadband_persistence_still_applies_to_the_nasdaq_leg(self):
        vxn = np.array([20.0, 27.0, 25.0])  # enter, exit (above 26), stays out (band) despite 25<=26
        ftse_vol = np.full(3, 0.30)  # FTSE gate fails throughout -> cash whenever Nasdaq is out
        assert eng.tiers_vxn_deadband_realized_vol(vxn, ftse_vol, 22.0, 26.0, 0.20).tolist() == [0, 3, 3]


class TestDeadbandRealizedVolDeadband:
    def test_width_zero_equals_the_single_threshold_version(self):
        vxn = np.array([30.0, 30.0, 30.0, 30.0, 30.0])
        ftse_vol = np.array([0.10, 0.25, 0.30, 0.19, 0.05])
        out = eng.tiers_vxn_deadband_realized_vol_deadband(vxn, ftse_vol, 22.0, 26.0, 0.20, 0.20)
        expected = eng.tiers_vxn_deadband_realized_vol(vxn, ftse_vol, 22.0, 26.0, 0.20)
        assert out.tolist() == expected.tolist()

    def test_holds_ftse_position_while_inside_its_band(self):
        vxn = np.full(7, 30.0)  # Nasdaq always out, so FTSE leg decides throughout
        ftse_vol = np.array([0.10, 0.22, 0.28, 0.32, 0.26, 0.18, 0.28])
        # enter <=0.20, exit >0.30: in at .10, still in at .22/.28 (band), out at .32, stays out
        # at .26 (band), back in at .18, then .28 stays in (band, state carries)
        out = eng.tiers_vxn_deadband_realized_vol_deadband(vxn, ftse_vol, 22.0, 26.0, 0.20, 0.30)
        assert out.tolist() == [2, 2, 2, 3, 3, 2, 2]

    def test_starts_in_cash_until_ftse_vol_first_qualifies(self):
        vxn = np.full(3, 30.0)
        ftse_vol = np.array([0.25, 0.25, 0.15])
        out = eng.tiers_vxn_deadband_realized_vol_deadband(vxn, ftse_vol, 22.0, 26.0, 0.20, 0.30)
        assert out.tolist() == [3, 3, 2]

    def test_nan_ftse_vol_keeps_current_ftse_state(self):
        vxn = np.full(5, 30.0)
        ftse_vol = np.array([0.10, np.nan, np.nan, 0.35, np.nan])
        out = eng.tiers_vxn_deadband_realized_vol_deadband(vxn, ftse_vol, 22.0, 26.0, 0.20, 0.30)
        assert out.tolist() == [2, 2, 2, 3, 3]

    def test_ftse_gate_only_consulted_when_nasdaq_deadband_is_out(self):
        vxn = np.array([20.0])  # inside Nasdaq deadband
        ftse_vol = np.array([0.90])  # would fail FTSE's own gate
        out = eng.tiers_vxn_deadband_realized_vol_deadband(vxn, ftse_vol, 22.0, 26.0, 0.20, 0.30)
        assert out.tolist() == [0]

    def test_nasdaq_deadband_persistence_unaffected_by_ftse_leg(self):
        vxn = np.array([20.0, 27.0, 25.0])  # enter, exit (above 26), stays out (band)
        ftse_vol = np.full(3, 0.90)  # FTSE gate fails throughout
        out = eng.tiers_vxn_deadband_realized_vol_deadband(vxn, ftse_vol, 22.0, 26.0, 0.20, 0.30)
        assert out.tolist() == [0, 3, 3]

    def test_inverted_ftse_band_rejected(self):
        with pytest.raises(ValueError):
            eng.tiers_vxn_deadband_realized_vol_deadband(
                np.array([30.0]), np.array([0.10]), 22.0, 26.0, 0.30, 0.20
            )


class TestVvixDeadband:
    def test_vvix_above_threshold_forces_cash_even_when_vxn_says_nasdaq(self):
        vxn = np.array([20.0, 20.0, 20.0])
        vvix = np.array([20.0, 70.0, 70.0])
        assert eng.tiers_vxn_vvix_deadband(vxn, vvix, 22.0, 26.0, 50.0).tolist() == [0, 3, 3]

    def test_vvix_below_threshold_reopens_gate_and_vxn_deadband_decides(self):
        vxn = np.array([20.0, 20.0, 20.0, 20.0])
        vvix = np.array([20.0, 70.0, 40.0, 40.0])
        assert eng.tiers_vxn_vvix_deadband(vxn, vvix, 22.0, 26.0, 50.0).tolist() == [0, 3, 0, 0]

    def test_nan_vvix_does_not_force_cash(self):
        vxn = np.array([20.0, 20.0])
        vvix = np.array([20.0, np.nan])
        assert eng.tiers_vxn_vvix_deadband(vxn, vvix, 22.0, 26.0, 50.0).tolist() == [0, 0]

    def test_nan_vvix_does_not_reopen_a_closed_gate(self):
        vxn = np.array([20.0, 20.0, 20.0])
        vvix = np.array([70.0, np.nan, np.nan])
        assert eng.tiers_vxn_vvix_deadband(vxn, vvix, 22.0, 26.0, 50.0).tolist() == [3, 3, 3]

    def test_leading_nan_vvix_leaves_gate_open_so_vxn_deadband_alone_decides(self):
        vxn = np.array([20.0, 30.0])
        vvix = np.array([np.nan, np.nan])
        assert eng.tiers_vxn_vvix_deadband(vxn, vvix, 22.0, 26.0, 50.0).tolist() == eng.tiers_vxn_deadband(vxn, 22.0, 26.0).tolist()


class TestVvixBanded:
    EDGES = (80.0, 102.0)
    CALM, BASE, STRESSED = (25.0, 26.0), (23.0, 24.0), (21.0, 22.0)
    PAIRS = (CALM, BASE, STRESSED)
    BASE_BAND = 1

    def test_band_selection_picks_the_right_pair_per_vvix_level(self):
        vxn = np.array([24.5])
        assert eng.tiers_vxn_vvix_banded(vxn, np.array([70.0]), self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == [0]  # calm: 24.5<=25 enters
        assert eng.tiers_vxn_vvix_banded(vxn, np.array([90.0]), self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == [3]  # base: 24.5>23, stays cash
        assert eng.tiers_vxn_vvix_banded(vxn, np.array([110.0]), self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == [3]  # stressed: 24.5>21, stays cash

    def test_nan_vvix_defaults_to_base_band(self):
        vxn = np.array([20.0, 23.0, 26.0, 27.0, 25.0, 22.0, 26.0])
        vvix = np.full(len(vxn), np.nan)
        assert eng.tiers_vxn_vvix_banded(vxn, vvix, self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == eng.tiers_vxn_deadband(vxn, 23.0, 24.0).tolist()

    def test_both_legs_move_together_in_the_calm_band_exit_leg_loosened(self):
        vxn = np.array([23.0, 25.0])
        vvix = np.full(2, 70.0)  # calm band throughout
        assert eng.tiers_vxn_vvix_banded(vxn, vvix, self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == [0, 0]
        assert eng.tiers_vxn_deadband(vxn, 23.0, 24.0).tolist() == [0, 3]  # base rule would have exited at bar 1

    def test_both_legs_move_together_in_the_stressed_band_entry_leg_tightened(self):
        vxn = np.array([22.0])
        vvix = np.array([110.0])  # stressed band
        assert eng.tiers_vxn_vvix_banded(vxn, vvix, self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == [3]
        assert eng.tiers_vxn_deadband(vxn, 23.0, 24.0).tolist() == [0]  # base rule would have entered

    def test_persistent_deadband_still_holds_within_a_single_band(self):
        vxn = np.array([19.0, 21.0, 22.0, 23.0, 21.5, 20.0, 23.0])
        vvix = np.full(len(vxn), 110.0)  # stressed band throughout
        assert eng.tiers_vxn_vvix_banded(vxn, vvix, self.EDGES, self.PAIRS, self.BASE_BAND).tolist() == eng.tiers_vxn_deadband(vxn, 21.0, 22.0).tolist()

    def test_trivial_config_recovers_deployed_rule_exactly(self):
        vxn = np.array([20.0, 25.0, 23.5, 26.0])
        vvix = np.array([50.0, 90.0, 150.0, np.nan])
        trivial_pairs = (self.BASE, self.BASE, self.BASE)
        assert eng.tiers_vxn_vvix_banded(vxn, vvix, self.EDGES, trivial_pairs, self.BASE_BAND).tolist() == eng.tiers_vxn_deadband(vxn, 23.0, 24.0).tolist()

    def test_mismatched_pairs_and_edges_length_rejected(self):
        with pytest.raises(ValueError):
            eng.tiers_vxn_vvix_banded(np.array([20.0]), np.array([90.0]), self.EDGES, (self.CALM, self.BASE), 0)

    def test_out_of_range_base_band_rejected(self):
        with pytest.raises(ValueError):
            eng.tiers_vxn_vvix_banded(np.array([20.0]), np.array([90.0]), self.EDGES, self.PAIRS, 3)

    def test_inverted_pair_in_any_band_rejected(self):
        bad_pairs = (self.CALM, self.BASE, (22.0, 21.0))
        with pytest.raises(ValueError):
            eng.tiers_vxn_vvix_banded(np.array([20.0]), np.array([90.0]), self.EDGES, bad_pairs, self.BASE_BAND)


class TestDailyRealizedVol:
    def test_first_window_days_are_nan_not_backfilled(self):
        rng = np.random.default_rng(0)
        daily = rng.normal(0, 0.01, 50)
        out = eng.daily_realized_vol(daily, window=20)
        assert np.isnan(out[:20]).all()
        assert not np.isnan(out[20:]).any()

    def test_lag_means_value_on_day_t_uses_only_returns_through_t_minus_1(self):
        daily = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])  # a spike on the LAST day only
        out = eng.daily_realized_vol(daily, window=3)
        # window=3 needs days 0..2 for a reading at index 2; the spike at index 5 must not
        # appear until index 6, which does not exist here, so every computed value is 0.
        assert np.nan_to_num(out, nan=0.0).tolist() == pytest.approx([0.0] * 6)

    def test_future_values_do_not_change_past_output(self):
        rng = np.random.default_rng(1)
        daily = rng.normal(0, 0.01, 30)
        out_full = eng.daily_realized_vol(daily, window=10)
        mutated = daily.copy()
        mutated[20:] = 5.0  # blow up everything from index 20 onward
        out_mutated = eng.daily_realized_vol(mutated, window=10)
        assert np.allclose(out_full[:20], out_mutated[:20], equal_nan=True)

    def test_annualisation_matches_hand_computed_value(self):
        daily = np.array([0.01, -0.01, 0.01, -0.01, 0.01])
        out = eng.daily_realized_vol(daily, window=4)
        expected = np.std(daily[:4], ddof=1) * np.sqrt(252)
        assert out[4] == pytest.approx(expected)


class TestRealizedVolForGrid:
    def test_broadcasts_daily_value_onto_every_bar_of_that_day(self):
        lr = _flat(6)
        lr[:, 2] = [0.0, 0.01, -0.02, 0.01, 0.0, 0.03]  # FTSE column
        inp = _inputs(lr, [0, 0, 1, 1, 2, 2])
        out = eng.realized_vol_for_grid(inp, "FTSE", window=2)
        day2 = out[4:6]
        assert day2[0] == day2[1] and not np.isnan(day2[0])
        assert np.isnan(out[0]) and np.isnan(out[1])  # day 0: no history yet


class TestTiersVxnRealizedVol:
    def test_nasdaq_wins_when_vxn_passes_regardless_of_ftse_vol(self):
        vxn = np.array([15.0])
        ftse_vol = np.array([99.0])
        assert eng.tiers_vxn_realized_vol(vxn, ftse_vol, 18.0, 0.20).tolist() == [0]

    def test_ftse_wins_when_vxn_fails_but_its_own_vol_passes(self):
        vxn = np.array([25.0])
        ftse_vol = np.array([0.10])
        assert eng.tiers_vxn_realized_vol(vxn, ftse_vol, 18.0, 0.20).tolist() == [2]

    def test_cash_when_neither_gate_passes(self):
        vxn = np.array([25.0])
        ftse_vol = np.array([0.30])
        assert eng.tiers_vxn_realized_vol(vxn, ftse_vol, 18.0, 0.20).tolist() == [3]

    def test_thresholds_are_inclusive(self):
        assert eng.tiers_vxn_realized_vol(np.array([18.0, 99.0]), np.array([99.0, 0.20]), 18.0, 0.20).tolist() == [0, 2]

    def test_nan_ftse_vol_never_qualifies(self):
        assert eng.tiers_vxn_realized_vol(np.array([25.0]), np.array([np.nan]), 18.0, 0.20).tolist() == [3]

    def test_nan_vxn_does_not_block_ftse_from_qualifying(self):
        assert eng.tiers_vxn_realized_vol(np.array([np.nan]), np.array([0.10]), 18.0, 0.20).tolist() == [2]


class TestTiersVxnDeadbandIvi:
    def test_reduces_to_nasdaq_deadband_when_ivi_always_passes(self):
        vxn = np.array([20.0, 23.0, 26.0, 27.0, 25.0, 22.0, 26.0])
        ivi = np.full(len(vxn), 5.0)
        out = eng.tiers_vxn_deadband_ivi(vxn, ivi, 22.0, 26.0, 20.0)
        expected = np.where(eng.tiers_vxn_deadband(vxn, 22.0, 26.0) == 0, 0, 2)
        assert out.tolist() == expected.tolist()

    def test_falls_to_cash_when_nasdaq_out_and_ivi_fails(self):
        vxn = np.array([30.0])
        ivi = np.array([30.0])
        assert eng.tiers_vxn_deadband_ivi(vxn, ivi, 22.0, 26.0, 20.0).tolist() == [3]

    def test_ivi_gate_only_consulted_when_nasdaq_deadband_is_out(self):
        vxn = np.array([20.0])  # inside Nasdaq deadband
        ivi = np.array([30.0])  # would fail the IVI gate
        assert eng.tiers_vxn_deadband_ivi(vxn, ivi, 22.0, 26.0, 20.0).tolist() == [0]

    def test_thresholds_are_inclusive(self):
        vxn = np.array([30.0])
        assert eng.tiers_vxn_deadband_ivi(vxn, np.array([20.0]), 22.0, 26.0, 20.0).tolist() == [2]

    def test_nan_ivi_never_qualifies(self):
        vxn = np.array([30.0])
        assert eng.tiers_vxn_deadband_ivi(vxn, np.array([np.nan]), 22.0, 26.0, 20.0).tolist() == [3]


class TestTiersVxnDeadbandIviDeadband:
    def test_width_zero_equals_the_single_threshold_version(self):
        vxn = np.array([30.0, 30.0, 30.0, 30.0, 30.0])
        ivi = np.array([10.0, 25.0, 30.0, 19.0, 5.0])
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 20.0)
        expected = eng.tiers_vxn_deadband_ivi(vxn, ivi, 22.0, 26.0, 20.0)
        assert out.tolist() == expected.tolist()

    def test_holds_ftse_position_while_inside_its_band(self):
        vxn = np.full(7, 30.0)  # Nasdaq always out, so FTSE leg decides throughout
        ivi = np.array([10.0, 22.0, 28.0, 32.0, 26.0, 18.0, 28.0])
        # enter <=20, exit >30: in at 10, still in at 22/28 (band), out at 32, stays out
        # at 26 (band), back in at 18, then 28 stays in (band, state carries)
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 30.0)
        assert out.tolist() == [2, 2, 2, 3, 3, 2, 2]

    def test_starts_in_cash_until_ivi_first_qualifies(self):
        vxn = np.full(3, 30.0)
        ivi = np.array([25.0, 25.0, 15.0])
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 30.0)
        assert out.tolist() == [3, 3, 2]

    def test_nan_ivi_forces_cash_not_held_state(self):
        # Differs from the realized-vol deadband's NaN-holds-state convention -- see docstring.
        vxn = np.full(5, 30.0)
        ivi = np.array([10.0, np.nan, np.nan, 35.0, np.nan])
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 30.0)
        assert out.tolist() == [2, 3, 3, 3, 3]

    def test_ivi_gate_only_consulted_when_nasdaq_deadband_is_out(self):
        vxn = np.array([20.0])  # inside Nasdaq deadband
        ivi = np.array([90.0])  # would fail IVI's own gate
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 30.0)
        assert out.tolist() == [0]

    def test_nasdaq_deadband_persistence_unaffected_by_ivi_leg(self):
        vxn = np.array([20.0, 27.0, 25.0])  # enter, exit (above 26), stays out (band)
        ivi = np.full(3, 90.0)  # IVI gate fails throughout
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 30.0)
        assert out.tolist() == [0, 3, 3]

    def test_inverted_ivi_band_rejected(self):
        with pytest.raises(ValueError):
            eng.tiers_vxn_deadband_ivi_deadband(
                np.array([30.0]), np.array([10.0]), 22.0, 26.0, 30.0, 20.0
            )

    def test_nan_forces_cash_even_after_ftse_was_held(self):
        # Unlike the realized-vol deadband, NaN here must NOT persist a held FTSE position --
        # ftse_ivi_for_grid uses NaN to mean "coverage ended", not "no update this bar".
        vxn = np.full(4, 30.0)
        ivi = np.array([10.0, 10.0, np.nan, np.nan])
        out = eng.tiers_vxn_deadband_ivi_deadband(vxn, ivi, 22.0, 26.0, 20.0, 30.0)
        assert out.tolist() == [2, 2, 3, 3]


class TestFtseIviForGrid:
    def test_broadcasts_and_nans_outside_series_coverage(self):
        daily = pd.Series([10.0, 20.0], index=pd.DatetimeIndex(["2020-06-30", "2020-07-01"]))
        grid = pd.DatetimeIndex(
            [
                "2020-06-29 12:00",  # before coverage
                "2020-06-30 20:00",  # after first stamp (16:35 UTC)
                "2020-07-01 10:00",  # before second stamp, holds first value
                "2020-07-01 20:00",  # after second stamp
                "2020-07-02 00:00",  # strictly after last real date -> NaN, not ffilled forever
            ],
            tz="UTC",
        )
        out = eng.ftse_ivi_for_grid(grid, daily)
        assert np.isnan(out[0])
        assert out[1] == 10.0
        assert out[2] == 10.0
        assert out[3] == 20.0
        assert np.isnan(out[4])

    def test_loads_real_replica_file_with_expected_coverage(self):
        daily = eng.load_ftse_ivi_replica_daily()
        assert daily.index.min() == pd.Timestamp("2020-06-30")
        assert daily.index.max() == pd.Timestamp("2026-06-30")
        assert daily.notna().all()


class TestSimulate:
    def _run(self, tiers, log_ret, day_codes, fill="same_bar", cost=0.0):
        return eng.simulate(_inputs(log_ret, day_codes), np.array(tiers), fill, cost)

    def test_same_bar_earns_the_next_intervals_return_of_the_tier_chosen_now(self):
        lr = _flat(4)
        lr[1, 0] = 0.01  # Nasdaq gains in the interval ending at bar 1
        lr[2, 0] = 0.02
        # chosen at bar 0 -> holds Nasdaq through bar 1 and 2 intervals; back to cash at bar 3
        run = self._run([0, 0, 0, 3], lr, [0, 0, 0, 0])
        assert run.daily[0] == pytest.approx(np.expm1(0.03))

    def test_signal_on_the_last_bar_does_not_earn_that_bars_own_return(self):
        lr = _flat(3)
        lr[2, 0] = 0.05  # interval ending at bar 2
        run = self._run([3, 3, 0], lr, [0, 0, 0])  # Nasdaq only chosen AT bar 2 -> cannot capture it
        assert run.daily[0] == pytest.approx(0.0)

    def test_next_bar_fill_delays_the_position_by_one_bar(self):
        lr = _flat(4)
        lr[1, 0] = 0.01
        lr[2, 0] = 0.02
        same = self._run([0, 0, 0, 3], lr, [0, 0, 0, 0], "same_bar")
        late = self._run([0, 0, 0, 3], lr, [0, 0, 0, 0], "next_bar")
        assert late.daily[0] == pytest.approx(np.expm1(0.02))  # misses the first interval
        assert same.daily[0] > late.daily[0]

    def test_cost_is_charged_once_per_switch(self):
        run = self._run([3, 0, 0, 3], _flat(4), [0, 0, 0, 0], cost=13.0)
        assert run.switches[0] == 2
        assert run.daily[0] == pytest.approx(np.expm1(2 * np.log1p(-13e-4)))

    def test_no_switch_no_cost(self):
        run = self._run([3, 3, 3, 3], _flat(4), [0, 0, 1, 1], cost=13.0)
        assert run.switches.sum() == 0 and np.allclose(run.daily, 0.0)

    def test_returns_are_grouped_by_london_day(self):
        lr = _flat(4)
        lr[:, 3] = [0.0, 0.01, 0.01, 0.01]
        run = self._run([3, 3, 3, 3], lr, [0, 0, 1, 1])
        assert run.daily[0] == pytest.approx(np.expm1(0.01)) and run.daily[1] == pytest.approx(np.expm1(0.02))

    def test_unknown_fill_mode_rejected(self):
        with pytest.raises(ValueError):
            self._run([3, 3], _flat(2), [0, 0], "instant")

    def test_overnight_gap_is_earned_by_the_asset_held_overnight(self):
        lr = _flat(3)
        lr[2, 1] = -0.04  # first bar next morning: S&P gaps down
        run = self._run([1, 1, 3], lr, [0, 0, 1])  # holding S&P into the close of day 0, exit chosen at bar 2
        assert run.daily[1] == pytest.approx(np.expm1(-0.04))


class TestStats:
    def test_window_bounds_and_stats(self):
        n_days = 30
        days = pd.bdate_range("2019-12-16", periods=n_days)
        run = eng.Run(np.full(n_days, 0.001), np.zeros(n_days), days)
        stats = eng.window_stats(run, "test")  # 2020-01-01 onward
        assert stats["n_days"] == int((days >= "2020-01-01").sum())
        assert stats["ret_pct"] == pytest.approx(((1.001 ** stats["n_days"]) - 1) * 100)

    def test_switches_per_year_annualises_on_252_days(self):
        days = pd.bdate_range("2021-01-04", periods=252)
        sw = np.zeros(252)
        sw[:10] = 1
        stats = eng.window_stats(eng.Run(np.full(252, 0.0005), sw, days), "test")
        assert stats["sw_per_yr"] == pytest.approx(10.0)

    def test_empty_window_returns_nan_not_error(self):
        days = pd.bdate_range("2010-01-04", periods=10)
        assert np.isnan(eng.window_stats(eng.Run(np.zeros(10), np.zeros(10), days), "test")["sharpe"])

    def test_annual_returns_compounds_within_each_year(self):
        days = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04"])
        out = eng.annual_returns(eng.Run(np.array([0.01, 0.01, 0.02]), np.zeros(3), days))
        assert out[2020] == pytest.approx(2.0, abs=0.05) and out[2021] == pytest.approx(2.0, abs=0.05)


def test_buy_and_hold_ignores_the_first_bar_and_tracks_the_asset():
    lr = _flat(3)
    lr[:, 0] = [0.5, 0.01, 0.01]  # bar 0 has no prior price, so its return must not count
    run = eng.buy_and_hold(_inputs(lr, [0, 0, 1]), "NASDAQ")
    assert run.daily[0] == pytest.approx(np.expm1(0.01)) and run.daily[1] == pytest.approx(np.expm1(0.01))
