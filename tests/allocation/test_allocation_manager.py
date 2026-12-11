"""Tests for allocation_manager.py — focused on the VVIX-banded tier 1 gate added 2026-09-30.

Does not attempt a full retrofit of the pre-existing untested signal()/rebalance() logic (no test
file existed for this module before this one) — scoped to the new behavior plus the regression
guard that the "base" band (the default) reproduces the original VXN-only rule exactly.
"""

from __future__ import annotations

from datetime import date

import pytest

from Strategy_Auto_Trader.allocation.allocation_manager import MultiTierAllocationManager, confirmed_vvix_band


def _mgr(**overrides) -> MultiTierAllocationManager:
    kwargs = dict(
        vxn_threshold=23.0,
        vxn_exit_threshold=24.0,
        lower_tiers_enabled=False,
        vvix_edge_low=76.0,
        vvix_edge_high=122.0,
        vxn_calm_enter=25.0,
        vxn_calm_exit=26.0,
        vxn_stressed_enter=21.0,
        vxn_stressed_exit=22.0,
    )
    kwargs.update(overrides)
    return MultiTierAllocationManager(**kwargs)


class TestNasdaqPair:
    def test_base_band_uses_the_plain_vxn_thresholds(self):
        m = _mgr()
        assert m._nasdaq_pair("base") == (23.0, 24.0)

    def test_calm_band_uses_the_wider_pair(self):
        m = _mgr()
        assert m._nasdaq_pair("calm") == (25.0, 26.0)

    def test_stressed_band_uses_the_narrower_pair(self):
        m = _mgr()
        assert m._nasdaq_pair("stressed") == (21.0, 22.0)

    def test_unknown_band_rejected(self):
        m = _mgr()
        with pytest.raises(ValueError):
            m._nasdaq_pair("panic")

    def test_unconfigured_calm_and_stressed_pairs_default_to_the_base_pair(self):
        """No vxn_calm_*/vxn_stressed_* configured at all -> every band is identical to base,
        i.e. a config with no VVIX keys behaves exactly like before this feature existed."""
        m = MultiTierAllocationManager(vxn_threshold=23.0, vxn_exit_threshold=24.0)
        assert m._nasdaq_pair("calm") == m._nasdaq_pair("base") == m._nasdaq_pair("stressed") == (23.0, 24.0)


class TestSignalBandAware:
    def test_default_vvix_band_is_base_and_matches_pre_vvix_behavior(self):
        m = _mgr()
        sig = m.signal(date(2026, 1, 5), vxn=24.5, vix=None, verbose=False)
        assert sig.vvix_band == "base"
        assert sig.tier == 4  # 24.5 > base enter 23 -> cash, unaffected by VVIX config present

    def test_calm_band_admits_a_vxn_reading_the_base_band_would_reject(self):
        m = _mgr()
        sig = m.signal(date(2026, 1, 5), vxn=24.5, vix=None, vvix_band="calm", verbose=False)
        assert sig.tier == 1
        assert sig.target_asset == "EQGB.L"
        assert sig.vvix_band == "calm"

    def test_stressed_band_rejects_a_vxn_reading_the_base_band_would_admit(self):
        m = _mgr()
        sig = m.signal(date(2026, 1, 5), vxn=22.0, vix=None, vvix_band="stressed", verbose=False)
        assert sig.tier == 4  # base would have admitted (22 <= 23); stressed enter is 21

    def test_deadband_persistence_holds_within_a_band(self):
        """Same mechanic as the plain VXN deadband: once held, stays held until VXN exceeds the
        band's own exit edge, not the entry edge."""
        m = _mgr()
        sig1 = m.signal(date(2026, 1, 5), vxn=20.0, vix=None, vvix_band="calm", verbose=False)
        assert sig1.target_asset == "EQGB.L"
        m.current_asset = "EQGB.L"
        sig2 = m.signal(date(2026, 1, 6), vxn=25.5, vix=None, vvix_band="calm", verbose=False)
        assert sig2.target_asset == "EQGB.L"  # 25.5 <= calm exit 26, still held
        sig3 = m.signal(date(2026, 1, 7), vxn=26.5, vix=None, vvix_band="calm", verbose=False)
        assert sig3.target_asset != "EQGB.L"  # 26.5 > calm exit 26, now exits


class TestWouldPickNasdaqAndForceTier1:
    """Seam for the crash-recovery override (allocation/crash_recovery_override.py) added
    2026-11-04 — would_pick_nasdaq() is a pure peek, force_tier1 overrides tier 1's gate."""

    def test_would_pick_nasdaq_true_when_vxn_within_gate(self):
        m = _mgr()
        assert m.would_pick_nasdaq(22.0, "base") is True

    def test_would_pick_nasdaq_false_when_vxn_beyond_gate(self):
        m = _mgr()
        assert m.would_pick_nasdaq(24.5, "base") is False

    def test_would_pick_nasdaq_false_when_vxn_none(self):
        m = _mgr()
        assert m.would_pick_nasdaq(None, "base") is False

    def test_would_pick_nasdaq_has_no_side_effects(self):
        """Unlike signal(), must not mutate _last_tier_num/_tier_active_since."""
        m = _mgr()
        before = (m._last_tier_num, m._tier_active_since)
        m.would_pick_nasdaq(22.0, "base")
        assert (m._last_tier_num, m._tier_active_since) == before

    def test_would_pick_nasdaq_assume_cash_uses_entry_gate_while_override_holds_nasdaq(self):
        """While the crash-recovery override holds EQGB.L, 'base caught up' must be judged at
        the counterfactual base book's ENTRY gate (base is notionally in cash), not the wider
        hold/exit deadband gate the override's own position would select."""
        m = _mgr()
        m.current_asset = "EQGB.L"  # the override's position
        vxn = 23.5  # between base enter (23) and base exit (24)
        assert m.would_pick_nasdaq(vxn, "base") is True  # actual book: hold gate 24
        assert m.would_pick_nasdaq(vxn, "base", assume_asset="CSH2.L") is False  # base book: enter gate 23

    def test_would_pick_nasdaq_assume_asset_none_matches_actual_book(self):
        m = _mgr()
        m.current_asset = "CSH2.L"
        assert m.would_pick_nasdaq(23.5, "base") is m.would_pick_nasdaq(23.5, "base", assume_asset="CSH2.L")

    def test_force_tier1_overrides_a_failing_vxn_gate(self):
        m = _mgr()
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, verbose=False, force_tier1=True)
        assert sig.tier == 1
        assert sig.target_asset == "EQGB.L"

    def test_force_tier1_false_is_a_no_op(self):
        m = _mgr()
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, verbose=False, force_tier1=False)
        assert sig.tier != 1


class TestConfirmedVvixBand:
    """The single streaks-to-band rule shared by update_vvix_band (decision) and
    _display_band (dashboard) — one implementation, so they cannot diverge."""

    def test_band_from_streaks(self):
        assert confirmed_vvix_band(3, 0, 3) == "calm"
        assert confirmed_vvix_band(0, 3, 3) == "stressed"
        assert confirmed_vvix_band(2, 2, 3) == "base"
        assert confirmed_vvix_band(0, 0, 3) == "base"

    def test_display_band_uses_the_shared_rule(self):
        m = _mgr(vvix_confirm_days=3)
        state = {"vvix_calm_streak_days": 3, "vvix_stressed_streak_days": 0}
        assert m._display_band(state) == "calm"
        state = {"vvix_calm_streak_days": 1, "vvix_stressed_streak_days": 0}
        assert m._display_band(state) == "base"


class TestFromConfigVvixKeys:
    def test_accepts_the_new_vvix_keys(self):
        m = MultiTierAllocationManager.from_config({
            "vxn_threshold": 23, "vxn_exit_threshold": 24, "lower_tiers_enabled": False,
            "vix_tier1": 15, "vix_tier2": 17.5, "commission_pct": 0.05,
            "index_refresh_seconds": 300, "index_max_outage_seconds": 14400,
            "vvix_edge_low": 76, "vvix_edge_high": 122, "vvix_confirm_days": 3,
            "vxn_calm_enter": 25, "vxn_calm_exit": 26,
            "vxn_stressed_enter": 21, "vxn_stressed_exit": 22,
        })
        assert (m.vvix_edge_low, m.vvix_edge_high, m.vvix_confirm_days) == (76.0, 122.0, 3.0)
        assert m._nasdaq_pair("calm") == (25.0, 26.0)

    def test_still_rejects_a_genuinely_unknown_key(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager.from_config({"vxn_threshold": 23, "vvix_typo_key": 1})

    def test_inverted_calm_pair_rejected(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager(vxn_calm_enter=26.0, vxn_calm_exit=25.0)


class TestAppStatusDictBandAware:
    """app_status_dict() must reflect the *active* confirmed band's enter/exit pair, not always
    the base pair — regression guard for a bug where tier 1's enter_gate_value/exit_gate_value
    were hardcoded to vxn_threshold/vxn_exit_threshold regardless of vvix_band."""

    def test_tier1_enter_exit_follow_the_confirmed_band(self):
        m = _mgr()
        m.signal(date(2026, 1, 5), vxn=24.5, vix=None, vvix_band="calm", verbose=False)
        tier1 = m.app_status_dict()["tier_allocation"]["tiers"][0]
        assert (tier1["enter_gate_value"], tier1["exit_gate_value"]) == (25.0, 26.0)

    def test_tier1_enter_exit_default_to_base_pair(self):
        m = _mgr()
        m.signal(date(2026, 1, 5), vxn=24.5, vix=None, verbose=False)
        tier1 = m.app_status_dict()["tier_allocation"]["tiers"][0]
        assert (tier1["enter_gate_value"], tier1["exit_gate_value"]) == (23.0, 24.0)

    def test_vvix_block_exposes_all_three_bands(self):
        m = _mgr()
        m.signal(date(2026, 1, 5), vxn=24.5, vix=None, verbose=False)
        thresholds = m.app_status_dict()["tier_allocation"]["vvix"]["vxn_thresholds"]
        assert thresholds == {
            "calm": {"enter": 25.0, "exit": 26.0},
            "base": {"enter": 23.0, "exit": 24.0},
            "stressed": {"enter": 21.0, "exit": 22.0},
        }

    def test_inverted_stressed_pair_rejected(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager(vxn_stressed_enter=22.0, vxn_stressed_exit=21.0)

    def test_inverted_vvix_edges_rejected(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager(vvix_edge_low=122.0, vvix_edge_high=76.0)

    def test_non_positive_confirm_days_rejected(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager(vvix_confirm_days=0)


class TestAppStatusLatestIndicators:
    """The dashboard follows the latest indicator readings (refreshed hourly outside the decision
    cycle), while the reading the last decision acted on stays under "decision"."""

    def test_display_uses_latest_readings_and_keeps_decision_readings(self):
        m = _mgr()
        m.signal(date(2026, 10, 30), vxn=30.02, vix=21.79, verbose=False)
        m.set_indicator_readings(vix=19.5, vxn=22.5, vvix=106.43)
        status = m.app_status_dict({"vvix_last_value": 98.01})["tier_allocation"]
        assert (status["vix_current"], status["vxn_current"]) == (19.5, 22.5)
        assert status["tiers"][0]["current_value"] == 22.5
        assert status["tiers"][0]["passes"] is True  # 22.5 <= base enter 23
        assert status["decision"] == {"vix": 21.79, "vxn": 30.02, "vvix_band": "base"}
        assert status["vvix"]["current"] == 106.43
        assert status["vvix"]["last_close"] == 98.01
        assert status["action"] == m._last_action  # still the last real decision
        assert status["indicators_as_of"] is not None

    def test_falls_back_to_decision_readings_before_first_refresh(self):
        m = _mgr()
        m.signal(date(2026, 10, 30), vxn=30.02, vix=21.79, verbose=False)
        status = m.app_status_dict({"vvix_last_value": 98.01})["tier_allocation"]
        assert (status["vix_current"], status["vxn_current"]) == (21.79, 30.02)
        assert status["vvix"]["current"] == 98.01

    def test_band_shown_is_the_one_the_next_decision_will_use(self):
        m = _mgr(vvix_confirm_days=3)
        m.signal(date(2026, 10, 30), vxn=24.5, vix=None, verbose=False)
        status = m.app_status_dict({"vvix_calm_streak_days": 0, "vvix_stressed_streak_days": 3})["tier_allocation"]
        assert status["vvix_band"] == "stressed"
        assert status["decision"]["vvix_band"] == "base"
        assert status["tiers"][0]["enter_gate_value"] == 21.0


class TestFtseVolGate:
    """Tier 3's alternative gate (researched 2026-12-08, BACKTEST_LOG.md): ISF.L's own realized
    vol, deadbanded, in place of VIX. Off by default (`ftse_vol_gate_enabled=False`) — these
    tests exercise both the disabled (unchanged) path and the enabled path explicitly."""

    def test_disabled_by_default_leaves_tier_3_on_vix(self):
        m = _mgr(lower_tiers_enabled=True)
        assert m.ftse_vol_gate_enabled is False
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=16.0, ftse_vol=0.10, verbose=False)
        assert sig.tier == 3  # VIX 16 is between vix_tier1=15 and vix_tier2=17.5
        assert sig.target_asset == "ISF.L"
        assert "VIX=" in sig.reason  # ftse_vol never consulted

    def test_lower_tiers_enabled_master_switch_still_wins_even_with_the_new_gate_on(self):
        m = _mgr(lower_tiers_enabled=False, ftse_vol_gate_enabled=True)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=0.10, verbose=False)
        assert sig.tier == 4

    def test_enabled_gate_enters_ftse_when_vol_at_or_below_enter(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=0.50, verbose=False)
        assert sig.tier == 3
        assert sig.target_asset == "ISF.L"
        assert "ftse_vol=" in sig.reason

    def test_enabled_gate_rejects_ftse_when_vol_above_enter_and_not_held(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=0.55, verbose=False)
        assert sig.tier == 4  # 0.55 > enter (0.50) and ISF.L not currently held

    def test_enabled_gate_holds_ftse_inside_the_deadband_once_held(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        m.current_asset = "ISF.L"
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=0.55, verbose=False)
        assert sig.tier == 3  # 0.55 is in the deadband (> enter, <= exit) but ISF.L is already held

    def test_enabled_gate_exits_ftse_once_vol_exceeds_exit(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        m.current_asset = "ISF.L"
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=0.65, verbose=False)
        assert sig.tier == 4
        assert sig.target_asset == "CSH2.L"

    def test_nasdaq_still_takes_priority_over_the_ftse_vol_gate(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        sig = m.signal(date(2026, 1, 5), vxn=20.0, vix=None, ftse_vol=0.10, verbose=False)
        assert sig.tier == 1  # VXN passes, cascade stops there regardless of the FTSE leg

    def test_missing_ftse_vol_reading_does_not_pass_the_gate(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=None, verbose=False)
        assert sig.tier == 4
        assert sig.target_asset == "CSH2.L"

    def test_inverted_ftse_vol_band_rejected(self):
        with pytest.raises(ValueError):
            _mgr(ftse_vol_enter=0.60, ftse_vol_exit=0.50)

    def test_thresholds_summary_reflects_the_enabled_gate(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_window=5.0,
                  ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        assert "realized-vol" in m.thresholds_summary()
        assert "5d" in m.thresholds_summary()

    def test_app_status_shows_the_realized_vol_tier_block_when_enabled(self):
        m = _mgr(lower_tiers_enabled=True, ftse_vol_gate_enabled=True, ftse_vol_enter=0.50, ftse_vol_exit=0.60)
        m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ftse_vol=0.45, verbose=False)
        status = m.app_status_dict()["tier_allocation"]
        tier3 = next(t for t in status["tiers"] if t["tier_num"] == 3)
        assert tier3["index"] == "FTSE_RV"
        assert tier3["current_value"] == 0.45
        assert tier3["passes"] is True

    def test_from_config_accepts_the_new_keys(self):
        m = MultiTierAllocationManager.from_config({
            "ftse_vol_gate_enabled": True,
            "ftse_vol_window": 5,
            "ftse_vol_enter": 0.50,
            "ftse_vol_exit": 0.60,
        })
        assert m.ftse_vol_gate_enabled is True
        assert m.ftse_vol_window == 5.0
        assert m.ftse_vol_enter == 0.50
        assert m.ftse_vol_exit == 0.60

    def test_from_config_rejects_wrong_type_for_the_new_bool_key(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager.from_config({"ftse_vol_gate_enabled": "yes"})


class TestFtseIviGate:
    """Tier 3's second alternative gate (researched 2026-12-10/11): FTSE's IVI, deadbanded like the
    realized-vol gate. Off by default (`ftse_ivi_gate_enabled=False`) and mutually exclusive with
    `ftse_vol_gate_enabled`. Mirrors TestFtseVolGate."""

    def test_disabled_by_default_leaves_tier_3_on_vix(self):
        m = _mgr(lower_tiers_enabled=True)
        assert m.ftse_ivi_gate_enabled is False
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=16.0, ivi=10.0, verbose=False)
        assert sig.tier == 3  # VIX 16 is between vix_tier1=15 and vix_tier2=17.5
        assert sig.target_asset == "ISF.L"
        assert "VIX=" in sig.reason  # ivi never consulted

    def test_lower_tiers_enabled_master_switch_still_wins_even_with_the_new_gate_on(self):
        m = _mgr(lower_tiers_enabled=False, ftse_ivi_gate_enabled=True)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=10.0, verbose=False)
        assert sig.tier == 4

    def test_enabled_gate_enters_ftse_when_ivi_at_or_below_enter(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=20.0, verbose=False)
        assert sig.tier == 3
        assert sig.target_asset == "ISF.L"
        assert "ivi=" in sig.reason

    def test_enabled_gate_rejects_ftse_when_ivi_above_enter_and_not_held(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=25.0, verbose=False)
        assert sig.tier == 4  # 25 > enter (20) and ISF.L not currently held

    def test_enabled_gate_holds_ftse_inside_the_deadband_once_held(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        m.current_asset = "ISF.L"
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=25.0, verbose=False)
        assert sig.tier == 3  # 25 is in the deadband (> enter, <= exit) but ISF.L is already held

    def test_enabled_gate_exits_ftse_once_ivi_exceeds_exit(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        m.current_asset = "ISF.L"
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=31.0, verbose=False)
        assert sig.tier == 4
        assert sig.target_asset == "CSH2.L"

    def test_nasdaq_still_takes_priority_over_the_ivi_gate(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        sig = m.signal(date(2026, 1, 5), vxn=20.0, vix=None, ivi=10.0, verbose=False)
        assert sig.tier == 1  # VXN passes, cascade stops there regardless of the FTSE leg

    def test_missing_ivi_reading_does_not_pass_the_gate(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        sig = m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=None, verbose=False)
        assert sig.tier == 4
        assert sig.target_asset == "CSH2.L"

    def test_inverted_ivi_band_rejected(self):
        with pytest.raises(ValueError):
            _mgr(ivi_enter=30.0, ivi_exit=20.0)

    def test_both_alternative_gates_enabled_rejected(self):
        with pytest.raises(ValueError):
            _mgr(ftse_vol_gate_enabled=True, ftse_ivi_gate_enabled=True)

    def test_thresholds_summary_reflects_the_enabled_gate(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        assert "FTSE IVI" in m.thresholds_summary()

    def test_app_status_shows_the_ivi_tier_block_when_enabled(self):
        m = _mgr(lower_tiers_enabled=True, ftse_ivi_gate_enabled=True, ivi_enter=20.0, ivi_exit=30.0)
        m.signal(date(2026, 1, 5), vxn=30.0, vix=None, ivi=15.0, verbose=False)
        status = m.app_status_dict()["tier_allocation"]
        tier3 = next(t for t in status["tiers"] if t["tier_num"] == 3)
        assert tier3["index"] == "FTSE_IVI"
        assert tier3["current_value"] == 15.0
        assert tier3["passes"] is True

    def test_ivi_current_shown_regardless_of_gate_state(self):
        """The dashboard shows today's IVI reading next to VIX/VXN even while the gate is off."""
        m = _mgr(lower_tiers_enabled=True)
        assert m.ftse_ivi_gate_enabled is False
        m.signal(date(2026, 1, 5), vxn=30.0, vix=16.0, verbose=False)
        m.set_indicator_readings(vix=16.0, vxn=30.0, vvix=90.0, ivi=13.85)
        status = m.app_status_dict()["tier_allocation"]
        assert status["ivi_current"] == 13.85

    def test_from_config_accepts_the_new_keys(self):
        m = MultiTierAllocationManager.from_config({
            "ftse_ivi_gate_enabled": True,
            "ivi_enter": 20.0,
            "ivi_exit": 30.0,
        })
        assert m.ftse_ivi_gate_enabled is True
        assert m.ivi_enter == 20.0
        assert m.ivi_exit == 30.0

    def test_from_config_rejects_wrong_type_for_the_new_bool_key(self):
        with pytest.raises(ValueError):
            MultiTierAllocationManager.from_config({"ftse_ivi_gate_enabled": "yes"})
