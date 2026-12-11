"""Fetch the real GBP SONIA OIS term-rate curve the Bank of England publishes
free, daily, no registration -- replaces vftse_calculator.py's old flat
PLACEHOLDER_OIS_CURVE.

Source: https://www.bankofengland.co.uk/statistics/yield-curves ("OIS daily
data current month.xlsx" inside the site's "latest yield curve data" zip).
No API is offered (BoE's own FAQ says so explicitly) -- this downloads the
same zip a human would, and reads its "3. spot, short end" sheet, which
gives the fitted OIS spot curve at 1-month steps from 1 month out to 60
months, updated by noon the next UK business day. There is no sub-1-month
point (no 1-week/2-week), so a near-term FTSE leg expiring sooner than a
month out falls back to the curve's shortest available point (1 month) via
pick_nearest_ois_rate's nearest-tenor lookup in vftse_calculator.py.
"""

import io
import urllib.error
import urllib.request
import zipfile

import openpyxl

from .retry import retry_with_backoff

LATEST_ZIP_URL = (
    "https://www.bankofengland.co.uk/-/media/boe/files/statistics/"
    "yield-curves/latest-yield-curve-data.zip"
)
OIS_WORKBOOK_NAME = "OIS daily data current month.xlsx"
SPOT_SHEET_NAME = "3. spot, short end"
DEFAULT_TARGET_MONTHS = range(1, 13)  # 1-12 months; covers every FTSE near/next leg

DOWNLOAD_RETRIES = 3  # total attempts; backoff 1s, 2s, 4s between them
DOWNLOAD_BACKOFF_SECONDS = 1.0


def download_boe_ois_zip(url=LATEST_ZIP_URL, timeout=15, retries=DOWNLOAD_RETRIES):
    # bankofengland.co.uk returns 403 Forbidden to urllib's default
    # (blank/library) User-Agent; any ordinary browser-style one works.
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    def _do():
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.read()

    return retry_with_backoff(
        _do, retries=retries, backoff=DOWNLOAD_BACKOFF_SECONDS,
        retry_on=(urllib.error.URLError, TimeoutError), label="BoE OIS curve download",
    )


def extract_ois_workbook_bytes(zip_bytes):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        return zf.read(OIS_WORKBOOK_NAME)


def parse_latest_ois_curve(xlsx_bytes, target_months=DEFAULT_TARGET_MONTHS):
    """Parse the OIS short-end spot sheet, return {days: rate} for the most
    recent dated row, at each whole-month tenor in target_months.

    The sheet's layout (fixed by BoE, same every month): row 3 holds month
    numbers, row 4 the equivalent year fractions, row 6 onward one row per
    business day (date in column A, that day's rate at each tenor column),
    blank rows after the last published date. Rates are quoted in percent.
    """
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=True, read_only=True)
    ws = wb[SPOT_SHEET_NAME]
    rows = list(ws.iter_rows(values_only=True))

    year_fractions = rows[3][1:]  # row 4 (0-indexed row 3): "years:" header row
    # +1 on each column index below because a data row's column 0 is the date,
    # whereas year_fractions was sliced to drop that leading column.
    month_to_col = {round(yf * 12): i + 1 for i, yf in enumerate(year_fractions)}

    dated_rows = [r for r in rows[5:] if r[0] is not None]
    if not dated_rows:
        raise ValueError("no dated rows found in BoE OIS spot curve sheet")
    latest = dated_rows[-1]

    curve = {}
    for months in target_months:
        col = month_to_col.get(months)
        if col is None or latest[col] is None:
            continue
        days = round(year_fractions[col - 1] * 365)
        curve[days] = latest[col] / 100.0

    if not curve:
        raise ValueError(f"none of target_months={list(target_months)} found in OIS curve sheet")
    return curve


def fetch_boe_ois_curve(target_months=DEFAULT_TARGET_MONTHS):
    zip_bytes = download_boe_ois_zip()
    xlsx_bytes = extract_ois_workbook_bytes(zip_bytes)
    return parse_latest_ois_curve(xlsx_bytes, target_months)
