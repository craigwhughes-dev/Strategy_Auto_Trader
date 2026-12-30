"""
FTSE 100 Implied Volatility Index (IVI, formerly VFTSE) replica, built from
real FTSE 100 Index Option (ICE ticker ESX, IBKR trading class ESX under
underlying symbol "Z" on exchange ICEEU) prices pulled live via IBKR.

This implements FTSE Russell's own published methodology (FTSE Implied
Volatility Index Series, Ground Rules v2.6, August 2026 --
lseg.com/content/dam/ftse-russell/en_us/documents/ground-rules/
ftse-implied-volatility-index-series-ground-rules.pdf), not Cboe's VIX
formula. An earlier version of this project implemented the Cboe formula
instead, on the (reasonable but wrong) assumption that FTSE's "IVI" was a
rebadged VIX replica; it isn't. That Cboe-style version is preserved
separately at github.com/craigwhughes-dev/Build_VIX_Style_FTSE_Replica.
The two formulas agree to second order near the money and diverge further
from it -- see ivi_correction_term()'s docstring.

Three pieces of this implementation (the linear and Simpson's-rule
integration steps, and the near-term correction term) are checked in
test_vftse_calculator.py against numbers taken directly from the ground
rules' own worked example (FTSE MIB, Section 6) and match it exactly. A
full end-to-end golden-value test isn't possible: that worked example's
own tables omit most of its 30+22 strikes with a "..." (the document's own
elision, not a fetch/extraction gap), so the complete input data needed to
reproduce its final answer isn't publicly available.

Requires: ib_async==2.1.0 (newer ib_async 3.x drops support for older
TWS/Gateway server versions; this Gateway reports server version 225).
Connects to a running IB Gateway/TWS on 127.0.0.1:4002 (paper) by default.

Vendored into Strategy_Auto_Trader (this copy) from the standalone
Build_IVI_VFTSE_Replica checkout so live_daemon.py can call
fetch_and_compute_ftse() in-process for an intraday reading, instead of
only reading its daily history.csv. The two copies are not auto-synced --
a fix to the calculation logic needs porting to both by hand.
"""

import datetime
import logging
import math
import time

from ib_async import IB, Index, Option

from .ois_curve import fetch_boe_ois_curve
from .retry import retry_with_backoff

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 4002
CLIENT_ID = 779  # must be unused by any other running IBKR client

# IB error codes that mean "this contract's ticker came back incomplete",
# raised asynchronously via ib.errorEvent rather than as an exception from
# reqTickers() -- retry_with_backoff can't catch these since the call itself
# "succeeds". 10197 ("No market data during competing live session": another
# IBKR session already holds the live-data line on that contract) is the one
# we've actually hit in practice and is usually transient. 10372 ("invalid
# date format" on reqTickers) should never fire now that fetch_chain
# normalizes lastTradeDateOrContractMonth back to a plain date after
# qualifyContracts (which rewrites it to a timestamp+tz form on some
# contract classes) -- kept here as a safety net so a future format drift
# retries and raises loudly instead of silently dropping the strike.
MARKET_DATA_ERROR_CODES = {10197, 10372}

MINUTES_PER_DAY = 1440.0
MINUTES_PER_YEAR = 365.0 * MINUTES_PER_DAY
TARGET_MINUTES = 30.0 * MINUTES_PER_DAY

# Contract spec for FTSE 100 Index Options, passed to fetch_chain/pick_expiries.
FTSE_CONTRACT = {
    "symbol": "Z",
    "exchange": "ICEEU",
    "currency": "GBP",
    "tradingClass": "ESX",
    "multiplier": "1000",
}

# Ground rules v2.6 section 6.5.5: FTSE IVI prices each leg off the OIS
# term rate maturing closest to that leg's expiration. ois_curve.py fetches
# the real curve (free, daily, from the Bank of England) at run time; see
# that module's docstring for why there's no sub-1-month tenor.


def connect(client_id=CLIENT_ID):
    logger.info("Connecting to IB Gateway at %s:%s (clientId=%s)", HOST, PORT, client_id)
    ib = IB()
    retry_with_backoff(
        lambda: ib.connect(HOST, PORT, clientId=client_id, timeout=15),
        label="IB Gateway connect",
    )
    ib.reqMarketDataType(3)  # delayed data, no live subscription held
    logger.info("Connected to IB Gateway")
    return ib


def expiry_to_date(e):
    return datetime.date(int(e[:4]), int(e[4:6]), int(e[6:8]))


def bracket_30_days(expirations, today, min_days_out=7):
    """Pick the near/next expiry pair that brackets the 30-day target.

    Near-term must land <30 days out and next-term >=30 days out -- just
    picking "nearest eligible" and "next one after that" doesn't guarantee
    this: right after a rollover both legs can land on the same side of
    30, and the variance interpolation would then silently extrapolate
    instead of failing loudly.

    min_days_out=7 matches ground rules v2.6 section 6.2's roll cutoff:
    "when there is less than one week (7 days) to expiration of the
    near-term options FTSE IVI rolls to the second and third contract
    months" -- so a near-term expiry is eligible right down to 7 days,
    not 8.
    """
    eligible = sorted(
        e for e in expirations if (expiry_to_date(e) - today).days >= min_days_out
    )
    near_candidates = [e for e in eligible if (expiry_to_date(e) - today).days < 30]
    next_candidates = [e for e in eligible if (expiry_to_date(e) - today).days >= 30]
    if not near_candidates or not next_candidates:
        raise ValueError(
            "no pair of expiries brackets the 30-day target "
            f"(candidates: {eligible})"
        )
    near_exp = near_candidates[-1]  # closest to 30 from below
    next_exp = next_candidates[0]  # closest to 30 from above
    return (
        near_exp,
        next_exp,
        (expiry_to_date(near_exp) - today).days,
        (expiry_to_date(next_exp) - today).days,
    )


def pool_expiries_by_class(expirations_by_class, trading_classes, today):
    """Pick near/next expiries bracketing 30 days, pooled across one or
    more trading classes.

    A single monthly series (e.g. FTSE's ESX) is sometimes not enough:
    standard-monthly expiries alone can be ~30+ days apart, landing
    entirely on one side of the 30-day target for weeks at a stretch --
    the same failure bracket_30_days was built to reject. Pass more than
    one trading class (e.g. a monthly plus a weekly series) to pool their
    expirations and get a usable bracket more often. `trading_classes` is
    priority ordered: when two classes share an expiration date, the
    first one listed wins.

    expirations_by_class: {trading_class: [expiration strings]}.
    Returns (near_tc, near_exp, days_near, next_tc, next_exp, days_next).
    """
    expiry_to_class = {}
    for tc in reversed(trading_classes):  # first listed wins -> assign it last
        for e in expirations_by_class[tc]:
            expiry_to_class[e] = tc

    near_exp, next_exp, days_near, days_next = bracket_30_days(
        list(expiry_to_class), today
    )
    return (
        expiry_to_class[near_exp], near_exp, days_near,
        expiry_to_class[next_exp], next_exp, days_next,
    )


def pick_expiries(ib, underlying, trading_classes):
    chains = retry_with_backoff(
        lambda: ib.reqSecDefOptParams(
            underlying.symbol, "", underlying.secType, underlying.conId
        ),
        label="reqSecDefOptParams",
    )
    by_class = {tc: next(c for c in chains if c.tradingClass == tc) for tc in trading_classes}
    expirations_by_class = {tc: c.expirations for tc, c in by_class.items()}

    near_tc, near_exp, days_near, next_tc, next_exp, days_next = pool_expiries_by_class(
        expirations_by_class, trading_classes, datetime.date.today()
    )
    return (
        near_tc, sorted(by_class[near_tc].strikes), near_exp, days_near,
        next_tc, sorted(by_class[next_tc].strikes), next_exp, days_next,
    )


def _req_tickers_resilient(ib, contracts, retries=6, backoff=2.0):
    """reqTickers(*contracts), retrying only the contracts IB flags with a
    MARKET_DATA_ERROR_CODES error via errorEvent during the request.

    Default retries/backoff (2,4,8,16,32s, ~62s total) is sized to outlast
    another app on the same IBKR account holding the live-data line for one
    of its own request cycles, not to wait out a full hour -- that app's own
    hold is expected to be seconds-to-low-minutes, not an hour.

    Raises RuntimeError naming the still-failing contracts if any contract
    keeps failing after `retries` attempts -- this project fails loudly
    rather than silently zero-filling a quote IB never actually delivered.
    """
    failed = {}

    def on_error(reqId, errorCode, errorString, contract):
        if errorCode in MARKET_DATA_ERROR_CODES and contract is not None:
            failed[contract.conId] = (contract, errorCode, errorString)

    remaining = list(contracts)
    tickers_by_conid = {}
    for attempt in range(1, retries + 1):
        failed.clear()
        ib.errorEvent += on_error
        try:
            tickers = ib.reqTickers(*remaining)
        finally:
            ib.errorEvent -= on_error
        for t in tickers:
            tickers_by_conid[t.contract.conId] = t

        if not failed:
            return list(tickers_by_conid.values())

        remaining = [c for c, _code, _err in failed.values()]
        if attempt == retries:
            break
        wait = backoff * (2 ** (attempt - 1))
        logger.warning(
            "reqTickers: %d contract(s) failed with a market-data error, retrying in %.0fs (%s)",
            len(remaining), wait,
            "; ".join(f"{c.localSymbol}: {err} ({code})" for c, code, err in failed.values()),
        )
        time.sleep(wait)

    unresolved = "; ".join(f"{c.localSymbol}: {err} ({code})" for c, code, err in failed.values())
    logger.error(
        "reqTickers: %d contract(s) still failing with a market-data error after %d attempts: %s",
        len(failed), retries, unresolved,
    )
    raise RuntimeError(
        f"reqTickers: {len(failed)} contract(s) still failing with a market-data error "
        f"after {retries} attempts: {unresolved}"
    )


def fetch_chain(ib, strikes, expiry, contract_spec, band_lo=None, band_hi=None, chunk_size=150):
    """Fetch calls+puts for strikes in [band_lo, band_hi] at one expiry.

    band_lo/band_hi of None means no filtering (fetch every strike IBKR
    lists for this expiry).
    """
    candidates = [
        k for k in strikes
        if (band_lo is None or k >= band_lo) and (band_hi is None or k <= band_hi)
    ]
    contracts = [
        Option(
            **contract_spec,
            strike=float(k),
            right=r,
            lastTradeDateOrContractMonth=expiry,
        )
        for k in candidates
        for r in ("C", "P")
    ]

    logger.info(
        "Qualifying %d candidate contracts for expiry %s (%d strikes x C/P)",
        len(contracts), expiry, len(candidates),
    )
    qualified = []
    for i in range(0, len(contracts), chunk_size):
        chunk = contracts[i : i + chunk_size]
        batch = retry_with_backoff(lambda c=chunk: ib.qualifyContracts(*c), label="qualifyContracts")
        for c in batch:
            if c is None or not c.conId:
                continue
            # qualifyContracts rewrites this field in place to IB's full
            # canonical form (e.g. "20270115 10:15:00 GB" -- settlement
            # time + timezone -- for early/weekly-settled ICEEU contracts).
            # conId already resolves identity, so the date field is now
            # redundant for that; reqTickers/reqMktData rejects anything
            # but the plain yyyyMMdd form with error 10372, so strip back
            # to it before this contract is reused there.
            c.lastTradeDateOrContractMonth = c.lastTradeDateOrContractMonth[:8]
            qualified.append(c)
    logger.info("Qualified %d/%d contracts for expiry %s", len(qualified), len(contracts), expiry)

    logger.info("Requesting ticker snapshots for %d contracts (expiry %s)", len(qualified), expiry)
    rows = {}
    for i in range(0, len(qualified), chunk_size):
        batch = qualified[i : i + chunk_size]
        tickers = retry_with_backoff(
            lambda b=batch: _req_tickers_resilient(ib, b), label="reqTickers"
        )
        for t in tickers:
            k = t.contract.strike
            right = t.contract.right
            row = rows.setdefault(
                k, {"strike": k, "call_bid": 0, "call_ask": 0, "call_close": 0,
                    "put_bid": 0, "put_ask": 0, "put_close": 0}
            )
            bid = t.bid if t.bid and t.bid > 0 else 0.0
            ask = t.ask if t.ask and t.ask > 0 else 0.0
            close = t.close if t.close and t.close > 0 else 0.0
            prefix = "call_" if right == "C" else "put_"
            row[prefix + "bid"] = bid
            row[prefix + "ask"] = ask
            row[prefix + "close"] = close

    logger.info("Received %d ticker rows for expiry %s", len(rows), expiry)
    return sorted(rows.values(), key=lambda r: r["strike"])


def mid_or_fallback(bid, ask, close):
    """Ground rules v2.6 section 5.1.4 defines Q(K) generically as the
    bid-ask midpoint (the worked example instead uses the exchange's own
    published settlement price, which isn't available to us over IBKR's
    delayed data feed -- the midpoint is what that section's own general
    formula calls for when settlement price isn't the input).
    """
    if bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    return close


def select_otm_prices(rows, K0):
    """Select the strike/price pairs FTSE IVI integrates over.

    Ground rules v2.6 section 6.7.C: every strike below K0 contributes
    its put price, every strike above K0 its call price, and K0 itself
    the average of its put and call price -- any strike with a non-zero
    price. There is no "stop after two consecutive zero-price strikes"
    rule here: that's a Cboe VIX rule this project originally copied in
    by mistake. FTSE's own rule is simpler -- it just skips zero-price
    strikes wherever they fall and keeps going past them.
    """
    selected = []
    for r in rows:
        if r["strike"] < K0 and r["put_price"] > 0:
            selected.append((r["strike"], r["put_price"]))
        elif r["strike"] > K0 and r["call_price"] > 0:
            selected.append((r["strike"], r["call_price"]))
    k0_row = next(r for r in rows if r["strike"] == K0)
    selected.append((K0, (k0_row["call_price"] + k0_row["put_price"]) / 2.0))
    selected.sort()
    return selected


def linear_interval(k1, k2, f1, f2):
    """Ground rules v2.6 equation (4): trapezoidal integral of f over [k1, k2]."""
    return (k2 - k1) * (f2 + f1) / 2.0


def unequal_interval_simpson_triple(dk1, dk2, f0, f1, f2):
    """Ground rules v2.6 equation (3): the Unequal-Interval Simpson's Rule,
    a generalisation of Simpson's Rule to a 3-point window [k0, k0+dk1+dk2]
    that doesn't require dk1 == dk2.
    """
    return (dk1 + dk2) / (6.0 * dk1 * dk2) * (
        (2.0 * dk1 - dk2) * dk2 * f0
        + (dk1 + dk2) ** 2 * f1
        + (2.0 * dk2 - dk1) * dk1 * f2
    )


def integrate_unequal_simpson(strikes, values):
    """Ground rules v2.6 sections 5.2-5.4: integrate f(K) over the full
    strike range by tiling the Unequal-Interval Simpson's Rule over
    contiguous, non-overlapping groups of 3 strikes (sharing an endpoint
    between adjacent groups, like ordinary composite Simpson's Rule).

    When the strike count is even, one point can't be grouped into a
    clean triple; the ground rules handle that with a linear (trapezoidal)
    fit over the two *lowest* strikes specifically (section 5.4.2), not an
    arbitrary end of the range, with Simpson's Rule covering the rest.
    """
    n = len(strikes)
    if n < 2:
        raise ValueError(f"need at least 2 strikes to integrate, got {n}")

    total = 0.0
    i = 0
    if n % 2 == 0:
        total += linear_interval(strikes[0], strikes[1], values[0], values[1])
        i = 1

    while i + 2 < n:
        dk1 = strikes[i + 1] - strikes[i]
        dk2 = strikes[i + 2] - strikes[i + 1]
        total += unequal_interval_simpson_triple(dk1, dk2, values[i], values[i + 1], values[i + 2])
        i += 2

    return total


def ivi_correction_term(F, K0):
    """Ground rules v2.6 equation (2)'s exact correction term:
    1 + ln(F/K0) - F/K0.

    Cboe's VIX formula uses the quadratic approximation (F/K0-1)^2
    instead (with the opposite sign, since Cboe subtracts it where FTSE
    adds this one). A Taylor expansion of ln(x) around x=1 shows
    1+ln(x)-x = -(x-1)^2/2 + O((x-1)^3), so the two formulas agree to
    second order near the money and diverge from each other as F moves
    further from K0.
    """
    ratio = F / K0
    return 1.0 + math.log(ratio) - ratio


def pick_nearest_ois_rate(rate_curve, days_to_expiry):
    """Ground rules v2.6 section 6.5.5: use the OIS term rate maturing
    closest to the option's expiration. The ground rules don't specify a
    tie-break rule; min() keeps the first minimum it finds, which for a
    curve built from ascending tenor-in-days keys means the shorter of two
    equidistant tenors -- a deterministic, defensible default rather than
    an arbitrary one.
    """
    nearest_days = min(rate_curve, key=lambda d: abs(d - days_to_expiry))
    return rate_curve[nearest_days]


def calculate_single_term_variance(rows, T, R):
    """Ground rules v2.6 Section 5 (equation 2) + Section 6 (step-by-step
    guide): FTSE's own Implied Volatility Index formula.
    """
    for row in rows:
        row["call_price"] = mid_or_fallback(
            row["call_bid"], row["call_ask"], row["call_close"]
        )
        row["put_price"] = mid_or_fallback(
            row["put_bid"], row["put_ask"], row["put_close"]
        )

    both = [r for r in rows if r["call_price"] > 0 and r["put_price"] > 0]
    zero_priced = [r["strike"] for r in rows if r["call_price"] == 0 or r["put_price"] == 0]
    logger.debug(
        "calculate_single_term_variance: %d/%d rows have a zero call or put price "
        "(strikes: %s)",
        len(zero_priced), len(rows), zero_priced,
    )
    if not both:
        raise ValueError(
            "no strike has both a non-zero call and put price -- "
            "not enough quoted data to find the forward "
            "(check the fetched chain actually has live bids, or that the market is open)"
        )
    forward_row = min(both, key=lambda r: abs(r["call_price"] - r["put_price"]))
    F = forward_row["strike"] + math.exp(R * T) * (
        forward_row["call_price"] - forward_row["put_price"]
    )

    below_F = [r["strike"] for r in rows if r["strike"] <= F]
    K0 = max(below_F) if below_F else min(r["strike"] for r in rows)

    selected = select_otm_prices(rows, K0)
    n = len(selected)
    if n < 2:
        raise ValueError(
            f"only {n} strike(s) with a non-zero price around K0={K0} -- "
            "not enough quoted data to integrate "
            "(check the fetched chain actually has live bids near the money)"
        )

    strikes = [k for k, _ in selected]
    values = [price / (k ** 2) for k, price in selected]
    integral = integrate_unequal_simpson(strikes, values)

    variance = (2.0 / T) * (ivi_correction_term(F, K0) + math.exp(R * T) * integral)
    return variance, F, K0, n


def compute_vftse(near_rows, next_rows, days_near, days_next, rate_curve):
    T1 = (days_near * MINUTES_PER_DAY) / MINUTES_PER_YEAR
    T2 = (days_next * MINUTES_PER_DAY) / MINUTES_PER_YEAR

    r_near = pick_nearest_ois_rate(rate_curve, days_near)
    r_next = pick_nearest_ois_rate(rate_curve, days_next)

    var1, F1, K0_1, n1 = calculate_single_term_variance(near_rows, T1, r_near)
    var2, F2, K0_2, n2 = calculate_single_term_variance(next_rows, T2, r_next)

    N_T1 = days_near * MINUTES_PER_DAY
    N_T2 = days_next * MINUTES_PER_DAY
    w1 = (N_T2 - TARGET_MINUTES) / (N_T2 - N_T1)
    w2 = (TARGET_MINUTES - N_T1) / (N_T2 - N_T1)

    variance_30d = (T1 * var1 * w1 + T2 * var2 * w2) * (MINUTES_PER_YEAR / TARGET_MINUTES)
    vftse = 100.0 * math.sqrt(variance_30d)

    return {
        "vftse": round(vftse, 2),
        "near_term": {"days": days_near, "variance": var1, "F": F1, "K0": K0_1, "n_strikes": n1},
        "next_term": {"days": days_next, "variance": var2, "F": F2, "K0": K0_2, "n_strikes": n2},
    }


def fetch_and_compute_ftse(ib):
    """Run the full FTSE pipeline on an already-connected IB session and
    return compute_vftse's result dict. Shared by main() (interactive,
    prints progress) and nightly_run.py (unattended, logs to a file).
    """
    logger.info("Qualifying FTSE 100 index underlying (Z/ICEEU)")
    underlying = Index(symbol="Z", exchange="ICEEU", currency="GBP")
    retry_with_backoff(lambda: ib.qualifyContracts(underlying), label="qualifyContracts (underlying)")
    logger.info("Underlying qualified (conId=%s)", underlying.conId)

    logger.info("Resolving near/next expiries bracketing the 30-day target")
    near_tc, near_strikes, near_exp, days_near, next_tc, next_strikes, next_exp, days_next = (
        pick_expiries(ib, underlying, trading_classes=["ESX", "FLX"])
    )
    logger.info(
        "Near-term: %s expiry=%s (%d days). Next-term: %s expiry=%s (%d days)",
        near_tc, near_exp, days_near, next_tc, next_exp, days_next,
    )

    # Band wide enough to cover both OTM wings with real quoted prices;
    # ATM was observed ~10975-11000 in the initial probe.
    band_lo, band_hi = 9000, 13000

    near_contract = {**FTSE_CONTRACT, "tradingClass": near_tc}
    next_contract = {**FTSE_CONTRACT, "tradingClass": next_tc}
    near_rows = fetch_chain(ib, near_strikes, near_exp, near_contract, band_lo, band_hi)
    next_rows = fetch_chain(ib, next_strikes, next_exp, next_contract, band_lo, band_hi)

    logger.info("Fetching real GBP SONIA OIS curve from the Bank of England")
    rate_curve = fetch_boe_ois_curve()
    logger.info("OIS curve fetched: %d tenors", len(rate_curve))

    logger.info("Computing FTSE 100 IVI from near/next-term chains")
    result = compute_vftse(near_rows, next_rows, days_near, days_next, rate_curve)
    logger.info("FTSE 100 IVI computed: %s", result["vftse"])
    return result


def main():
    ib = connect()
    try:
        result = fetch_and_compute_ftse(ib)
        print(f"FTSE 100 IVI (30-day) = {result['vftse']}")
        print(f"  near-term: {result['near_term']}")
        print(f"  next-term: {result['next_term']}")
    finally:
        ib.disconnect()


if __name__ == "__main__":
    main()
