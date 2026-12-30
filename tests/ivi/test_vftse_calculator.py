import datetime
import math
from unittest.mock import MagicMock, patch

import pytest

from Strategy_Auto_Trader.ivi.vftse_calculator import (
    _req_tickers_resilient,
    bracket_30_days,
    calculate_single_term_variance,
    compute_vftse,
    connect,
    fetch_chain,
    integrate_unequal_simpson,
    ivi_correction_term,
    linear_interval,
    mid_or_fallback,
    pick_expiries,
    pick_nearest_ois_rate,
    pool_expiries_by_class,
    select_otm_prices,
    unequal_interval_simpson_triple,
)


class _FakeEvent:
    """Minimal stand-in for ib_async's eventkit Event: supports += / -= to
    register/unregister handlers, plus emit() for tests to fire one.
    """

    def __init__(self):
        self._handlers = []

    def __iadd__(self, handler):
        self._handlers.append(handler)
        return self

    def __isub__(self, handler):
        self._handlers.remove(handler)
        return self

    def emit(self, *args):
        for handler in list(self._handlers):
            handler(*args)


def _row(strike, call_bid=0, call_ask=0, call_close=0, put_bid=0, put_ask=0, put_close=0):
    return {
        "strike": strike,
        "call_bid": call_bid, "call_ask": call_ask, "call_close": call_close,
        "put_bid": put_bid, "put_ask": put_ask, "put_close": put_close,
    }


def symmetric_chain():
    """Hand-verifiable chain: flat ATM straddle at 100, symmetric wings."""
    return [
        _row(90, put_bid=1.5, put_ask=1.5),
        _row(95, put_bid=3, put_ask=3),
        _row(100, call_bid=5, call_ask=5, put_bid=5, put_ask=5),
        _row(105, call_bid=3, call_ask=3),
        _row(110, call_bid=1.5, call_ask=1.5),
    ]


class TestMidOrFallback:
    def test_uses_mid_when_bid_and_ask_positive(self):
        assert mid_or_fallback(bid=10, ask=12, close=0) == 11

    def test_falls_back_to_close_when_bid_zero(self):
        assert mid_or_fallback(bid=0, ask=12, close=9) == 9

    def test_falls_back_to_close_when_ask_zero(self):
        assert mid_or_fallback(bid=10, ask=0, close=9) == 9

    def test_returns_zero_when_everything_zero(self):
        assert mid_or_fallback(bid=0, ask=0, close=0) == 0


class TestCalculateSingleTermVariance:
    def test_matches_hand_calculated_value(self):
        # Hand-derived expected variance for the symmetric chain above,
        # at T=1, R=0, using the real FTSE IVI formula (Unequal-Interval
        # Simpson's Rule + exact log correction term, Ground Rules v2.6).
        rows = symmetric_chain()
        variance, F, K0, n = calculate_single_term_variance(rows, T=1.0, R=0.0)

        assert F == pytest.approx(100.0)
        assert K0 == pytest.approx(100.0)
        assert n == 5
        assert variance == pytest.approx(0.012424091302267605, rel=1e-9)

    def test_zero_price_strike_is_skipped_but_does_not_truncate_the_wing(self):
        # FTSE IVI has no "two consecutive zero-bid" cutoff: a zero-price
        # strike in the middle of a wing is simply skipped, and strikes
        # further out are still included.
        rows = [
            _row(60, put_bid=120, put_ask=130),
            _row(65, put_bid=80, put_ask=90),
            _row(70, put_bid=0, put_ask=0),
            _row(75, put_bid=0, put_ask=0),
            _row(80, put_bid=35, put_ask=40),
            _row(85, put_bid=20, put_ask=25),
            _row(90, put_bid=10, put_ask=12),
            _row(95, put_bid=5, put_ask=6),
            _row(100, call_bid=5, call_ask=5, put_bid=5, put_ask=5),
        ]
        variance, F, K0, n = calculate_single_term_variance(rows, T=1.0, R=0.0)

        # All non-zero strikes survive: 60,65,80,85,90,95,100 -> 7.
        assert n == 7
        assert K0 == pytest.approx(100.0)
        assert math.isfinite(variance)
        assert variance > 0

    def test_raises_exact_message_when_every_row_is_zero_priced(self):
        # Pins the message _fetch_live_ivi_once's stderr tail (and live_daemon's
        # failure-reason log) surfaces when the chain qualified but nothing is
        # quoted yet -- a refactor must not silently change this wording.
        rows = [_row(90), _row(95), _row(100), _row(105), _row(110)]

        with pytest.raises(ValueError, match=(
            r"no strike has both a non-zero call and put price -- "
            r"not enough quoted data to find the forward "
            r"\(check the fetched chain actually has live bids, or that the market is open\)"
        )):
            calculate_single_term_variance(rows, T=1.0, R=0.0)


def _priced_row(strike, call_price=0, put_price=0):
    return {"strike": strike, "call_price": call_price, "put_price": put_price}


class TestSelectOtmPrices:
    def test_zero_price_strikes_are_skipped_without_stopping_the_scan(self):
        rows = [
            _priced_row(85, put_price=20),
            _priced_row(90, put_price=0),
            _priced_row(95, put_price=5),
            _priced_row(100, call_price=5, put_price=5),
        ]
        selected = select_otm_prices(rows, K0=100)
        strikes = [k for k, _ in selected]
        # 90 (zero-price) is skipped, but 85 (further out) is still included.
        assert strikes == [85, 95, 100]


class TestIntegrationHelpers:
    def test_linear_interval_matches_ground_rules_worked_example(self):
        # Ground Rules v2.6 worked example: strikes 10500/11000, prices 1/3.
        f1 = 1.0 / 10500.0 ** 2
        f2 = 3.0 / 11000.0 ** 2
        assert linear_interval(10500, 11000, f1, f2) == pytest.approx(8.4659e-6, rel=1e-4)

    def test_simpson_triple_matches_ground_rules_worked_example(self):
        # Ground Rules v2.6 worked example: strikes 11000/11500/12000, prices 3/7/7.
        f0 = 3.0 / 11000.0 ** 2
        f1 = 7.0 / 11500.0 ** 2
        f2 = 7.0 / 12000.0 ** 2
        result = unequal_interval_simpson_triple(500, 500, f0, f1, f2)
        assert result == pytest.approx(4.7521e-5, rel=1e-4)

    def test_integrate_handles_odd_strike_count(self):
        strikes = [100, 105, 110]
        values = [1.0, 2.0, 1.5]
        expected = unequal_interval_simpson_triple(5, 5, 1.0, 2.0, 1.5)
        assert integrate_unequal_simpson(strikes, values) == pytest.approx(expected)

    def test_integrate_handles_even_strike_count_with_leading_linear_interval(self):
        # Ground Rules 5.4.2: even strike count -> linear fit over the
        # lowest two strikes, then Simpson's Rule over the remainder.
        strikes = [100, 105, 110, 115]
        values = [1.0, 2.0, 1.5, 1.0]
        expected = linear_interval(100, 105, 1.0, 2.0) + unequal_interval_simpson_triple(
            5, 5, 2.0, 1.5, 1.0
        )
        assert integrate_unequal_simpson(strikes, values) == pytest.approx(expected)


class TestIviCorrectionTerm:
    def test_matches_ground_rules_worked_example(self):
        assert ivi_correction_term(16558, 16500) == pytest.approx(-6.1637e-6, rel=1e-4)


class TestPickNearestOisRate:
    def test_picks_exact_tenor(self):
        curve = {7: 0.01, 30: 0.02, 90: 0.03}
        assert pick_nearest_ois_rate(curve, 30) == 0.02

    def test_picks_nearest_tenor(self):
        curve = {7: 0.01, 30: 0.02, 90: 0.03}
        assert pick_nearest_ois_rate(curve, 35) == 0.02

    def test_ties_keep_the_shorter_tenor(self):
        curve = {10: 0.01, 20: 0.02}
        assert pick_nearest_ois_rate(curve, 15) == 0.01


def scaled_chain(factor):
    """symmetric_chain() with every option price scaled by `factor`.

    The 100-strike straddle has call==put==5, so the call/put diff (and
    therefore F and K0) is exactly 0 and stays at strike 100 regardless
    of scale -- scaling only moves the variance's price terms.
    """
    rows = symmetric_chain()
    for r in rows:
        for key in ("call_bid", "call_ask", "put_bid", "put_ask"):
            r[key] *= factor
    return rows


class TestBracket30Days:
    TODAY = datetime.date(2026, 12, 10)

    def _exp(self, days_out):
        d = self.TODAY + datetime.timedelta(days=days_out)
        return d.strftime("%Y%m%d")

    def test_picks_nearest_below_and_nearest_above_30(self):
        expirations = [self._exp(d) for d in (8, 15, 36, 71)]
        near, next_, days_near, days_next = bracket_30_days(expirations, self.TODAY)
        assert days_near == 15
        assert days_next == 36

    def test_raises_when_both_legs_land_on_the_same_side_of_30(self):
        # Right after a rollover: nearest two eligible expiries are both
        # past 30 days out -- no valid near-term leg exists. Must fail
        # loudly, not silently extrapolate.
        expirations = [self._exp(d) for d in (35, 63)]
        with pytest.raises(ValueError):
            bracket_30_days(expirations, self.TODAY)

    def test_excludes_expiries_closer_than_min_days_out(self):
        # A 3-day expiry is too close to settlement (pricing noise) and
        # must be skipped even though it's technically <30 days.
        expirations = [self._exp(d) for d in (3, 22, 40)]
        near, next_, days_near, days_next = bracket_30_days(
            expirations, self.TODAY, min_days_out=8
        )
        assert days_near == 22
        assert days_next == 40

    def test_default_min_days_out_is_seven(self):
        # Ground Rules 6.2: roll when less than 7 days to expiry, so a
        # 7-day expiry is eligible as the near-term leg by default.
        expirations = [self._exp(d) for d in (7, 40)]
        near, next_, days_near, days_next = bracket_30_days(expirations, self.TODAY)
        assert days_near == 7
        assert days_next == 40

    def test_six_day_expiry_is_excluded_by_default(self):
        expirations = [self._exp(d) for d in (6, 40)]
        with pytest.raises(ValueError):
            bracket_30_days(expirations, self.TODAY)


class TestPoolExpiriesByClass:
    TODAY = datetime.date(2026, 12, 10)

    def _exp(self, days_out):
        d = self.TODAY + datetime.timedelta(days=days_out)
        return d.strftime("%Y%m%d")

    def test_single_class_behaves_like_bracket_30_days(self):
        expirations_by_class = {"ESX": [self._exp(d) for d in (8, 15, 36, 71)]}
        near_tc, near_exp, days_near, next_tc, next_exp, days_next = pool_expiries_by_class(
            expirations_by_class, ["ESX"], self.TODAY
        )
        assert (near_tc, days_near) == ("ESX", 15)
        assert (next_tc, days_next) == ("ESX", 36)

    def test_pooling_finds_a_bracket_monthly_alone_cannot(self):
        # Standard SPX monthlies land on the same side of 30 days right
        # after a rollover (the real bug this session hit live); SPXW
        # weeklies fill the near-term gap.
        expirations_by_class = {
            "SPX": [self._exp(d) for d in (35, 63)],
            "SPXW": [self._exp(d) for d in (4, 11, 18, 25)],
        }
        near_tc, near_exp, days_near, next_tc, next_exp, days_next = pool_expiries_by_class(
            expirations_by_class, ["SPX", "SPXW"], self.TODAY
        )
        assert (near_tc, days_near) == ("SPXW", 25)
        assert (next_tc, days_next) == ("SPX", 35)

    def test_esx_monthly_alone_raises_on_the_live_crash_shape(self):
        # 2026-12-14 production crash: ESX's nearest monthly expiry sat 33
        # days out with nothing nearer, so near_candidates was empty.
        # Locks that ESX-only still fails loudly (the bug), so a future
        # change can't silently "fix" this by weakening bracket_30_days
        # instead of pooling in a second class.
        expirations_by_class = {"ESX": [self._exp(33), self._exp(64)]}
        with pytest.raises(ValueError):
            pool_expiries_by_class(expirations_by_class, ["ESX"], self.TODAY)

    def test_esx_flx_pooling_closes_the_live_crash_gap(self):
        # Same ESX shape as above, but with FLX (FTSE's weekly series)
        # pooled in -- this is the actual fix: FLX's 26-day weekly fills
        # the near-term leg ESX alone couldn't.
        expirations_by_class = {
            "ESX": [self._exp(33), self._exp(64)],
            "FLX": [self._exp(11), self._exp(18), self._exp(26)],
        }
        near_tc, near_exp, days_near, next_tc, next_exp, days_next = pool_expiries_by_class(
            expirations_by_class, ["ESX", "FLX"], self.TODAY
        )
        assert (near_tc, days_near) == ("FLX", 26)
        assert (next_tc, days_next) == ("ESX", 33)

    def test_standard_series_wins_on_a_shared_expiration_date(self):
        # SPX monthly and SPXW weekly can both list the same third-Friday
        # date; the standard series (listed first) must take it, matching
        # Cboe's own rule.
        shared = self._exp(35)
        expirations_by_class = {
            "SPX": [shared],
            "SPXW": [self._exp(20), shared],
        }
        near_tc, near_exp, days_near, next_tc, next_exp, days_next = pool_expiries_by_class(
            expirations_by_class, ["SPX", "SPXW"], self.TODAY
        )
        assert next_exp == shared
        assert next_tc == "SPX"


class TestComputeVftse:
    def test_flat_term_structure_interpolates_to_itself(self):
        # calculate_single_term_variance annualizes by dividing by T, so
        # two expiries only share the same *annualized* variance if their
        # raw option prices scale by T2/T1 (longer-dated options cost
        # more for the same implied vol). Build near/next chains that
        # satisfy that, and confirm the 30-day interpolation (bracketing
        # both expiries) reproduces that shared variance exactly -- a
        # no-arbitrage check on the interpolation arithmetic itself.
        days_near, days_next = 15, 45
        T1 = (days_near * 1440.0) / (365.0 * 1440.0)
        T2 = (days_next * 1440.0) / (365.0 * 1440.0)

        near_rows = scaled_chain(1.0)
        next_rows = scaled_chain(T2 / T1)

        expected_variance, _, _, _ = calculate_single_term_variance(
            list(near_rows), T=T1, R=0.0
        )
        # Sanity: the next-term chain really does annualize to the same value.
        next_variance, _, _, _ = calculate_single_term_variance(
            list(next_rows), T=T2, R=0.0
        )
        assert next_variance == pytest.approx(expected_variance, rel=1e-9)

        result = compute_vftse(
            near_rows=near_rows,
            next_rows=next_rows,
            days_near=days_near,
            days_next=days_next,
            rate_curve={days_near: 0.0, days_next: 0.0},
        )

        expected_vftse = round(100.0 * math.sqrt(expected_variance), 2)
        assert result["vftse"] == pytest.approx(expected_vftse, abs=0.01)

    def test_output_has_both_term_diagnostics(self):
        result = compute_vftse(
            near_rows=symmetric_chain(),
            next_rows=symmetric_chain(),
            days_near=10,
            days_next=40,
            rate_curve={10: 0.0375, 40: 0.0375},
        )
        assert result["near_term"]["days"] == 10
        assert result["next_term"]["days"] == 40
        assert result["vftse"] > 0


class TestIbkrCallsRetryOnFailure:
    """Every IBKR network call goes through retry_with_backoff; these confirm
    the wrapping actually retries rather than just compiling. Backoff timing
    itself is covered once, generically, in test_retry.py.
    """

    def test_connect_retries_ib_connect(self):
        fake_ib = MagicMock()
        fake_ib.connect.side_effect = [ConnectionRefusedError("down"), None]
        with patch("Strategy_Auto_Trader.ivi.vftse_calculator.IB", return_value=fake_ib), \
             patch("Strategy_Auto_Trader.ivi.retry.time.sleep"):
            result = connect(client_id=999)
        assert result is fake_ib
        assert fake_ib.connect.call_count == 2

    def test_pick_expiries_retries_req_sec_def_opt_params(self):
        today = datetime.date.today()
        near_exp = (today + datetime.timedelta(days=20)).strftime("%Y%m%d")
        next_exp = (today + datetime.timedelta(days=35)).strftime("%Y%m%d")
        chain = MagicMock(tradingClass="ESX", expirations=[near_exp, next_exp], strikes=[10000.0])
        fake_ib = MagicMock()
        fake_ib.reqSecDefOptParams.side_effect = [ConnectionError("down"), [chain]]
        underlying = MagicMock(symbol="Z", secType="IND", conId=123)

        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep"):
            pick_expiries(fake_ib, underlying, trading_classes=["ESX"])

        assert fake_ib.reqSecDefOptParams.call_count == 2

    def test_fetch_chain_retries_qualify_contracts_and_req_tickers(self):
        qualified_contract = MagicMock(conId=1, strike=10000.0, right="C")
        fake_ib = MagicMock()
        fake_ib.qualifyContracts.side_effect = [
            ConnectionError("down"), [qualified_contract, qualified_contract],
        ]
        ticker = MagicMock(bid=10.0, ask=11.0, close=10.5)
        ticker.contract.strike = 10000.0
        ticker.contract.right = "C"
        fake_ib.reqTickers.side_effect = [TimeoutError("slow"), [ticker]]

        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep"):
            fetch_chain(fake_ib, [10000.0], "20261218", {"symbol": "Z"})

        assert fake_ib.qualifyContracts.call_count == 2
        assert fake_ib.reqTickers.call_count == 2


class TestFetchChainNormalizesQualifiedContractDate:
    """qualifyContracts rewrites lastTradeDateOrContractMonth in place to IB's
    full timestamp+tz form on some contract classes (early/weekly-settled
    ICEEU options, e.g. '20270115 10:15:00 GB'). reqTickers/reqMktData
    rejects anything but a plain yyyyMMdd date with error 10372 -- fetch_chain
    must strip the field back before reusing the same contract object there.
    """

    def test_mutated_date_stripped_before_req_tickers_reuse(self):
        class FakeContract:
            def __init__(self):
                self.conId = 1
                self.strike = 10000.0
                self.right = "C"
                self.lastTradeDateOrContractMonth = "20270115 10:15:00 GB"

        qualified_contract = FakeContract()
        fake_ib = MagicMock()
        fake_ib.qualifyContracts.return_value = [qualified_contract]

        captured = {}

        def req_tickers(*contracts):
            captured["contracts"] = contracts
            ticker = MagicMock(bid=10.0, ask=11.0, close=10.5)
            ticker.contract.strike = 10000.0
            ticker.contract.right = "C"
            return [ticker]

        fake_ib.reqTickers.side_effect = req_tickers

        fetch_chain(fake_ib, [10000.0], "20270115", {"symbol": "Z"})

        assert qualified_contract.lastTradeDateOrContractMonth == "20270115"
        assert captured["contracts"][0].lastTradeDateOrContractMonth == "20270115"


class TestReqTickersResilient:
    """10197 ("No market data during competing live session") and friends
    arrive async via ib.errorEvent, not as an exception reqTickers() raises
    -- retry_with_backoff can't see them. _req_tickers_resilient retries
    just the flagged contracts, and fails loud if they never clear.
    """

    def test_retries_only_the_contract_ib_flags_then_succeeds(self):
        good_contract = MagicMock(conId=1, localSymbol="GOOD")
        bad_contract = MagicMock(conId=2, localSymbol="BAD")
        good_ticker = MagicMock(contract=good_contract)
        retried_ticker = MagicMock(contract=bad_contract)

        fake_ib = MagicMock()
        fake_ib.errorEvent = _FakeEvent()
        calls = {"n": 0}

        def req_tickers(*contracts):
            calls["n"] += 1
            if calls["n"] == 1:
                fake_ib.errorEvent.emit(
                    1, 10197, "No market data during competing live session", bad_contract
                )
                return [good_ticker]
            return [retried_ticker]

        fake_ib.reqTickers.side_effect = req_tickers

        with patch("Strategy_Auto_Trader.ivi.vftse_calculator.time.sleep"):
            result = _req_tickers_resilient(fake_ib, [good_contract, bad_contract])

        assert fake_ib.reqTickers.call_count == 2
        by_conid = {t.contract.conId: t for t in result}
        assert by_conid[1] is good_ticker
        assert by_conid[2] is retried_ticker

    def test_raises_after_exhausting_retries(self):
        bad_contract = MagicMock(conId=2, localSymbol="BAD")
        fake_ib = MagicMock()
        fake_ib.errorEvent = _FakeEvent()

        def req_tickers(*contracts):
            fake_ib.errorEvent.emit(
                1, 10197, "No market data during competing live session", bad_contract
            )
            return []

        fake_ib.reqTickers.side_effect = req_tickers

        with patch("Strategy_Auto_Trader.ivi.vftse_calculator.time.sleep"):
            with pytest.raises(RuntimeError, match="10197"):
                _req_tickers_resilient(fake_ib, [bad_contract], retries=3)

        assert fake_ib.reqTickers.call_count == 3
