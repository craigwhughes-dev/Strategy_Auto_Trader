import datetime
import io
import urllib.error
from unittest.mock import MagicMock, patch

import openpyxl
import pytest

from Strategy_Auto_Trader.ivi.ois_curve import SPOT_SHEET_NAME, download_boe_ois_zip, parse_latest_ois_curve


def _fake_ois_workbook(dated_rows, months=(1, 2, 3, 6, 12)):
    """Build a minimal workbook mimicking the real sheet's fixed layout:
    row 3 month numbers, row 4 year fractions, row 5 a junk "#VALUE!" row
    (the real file has one), then one row per business day from row 6.
    """
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet(SPOT_SHEET_NAME)

    ws.append([None, "UK OIS spot curve, short end"])
    ws.append(["Maturity"])
    ws.append(["months:", *months])
    ws.append(["years:", *(m / 12.0 for m in months)])
    ws.append(["#VALUE!"])
    for date, rates in dated_rows:
        ws.append([date, *rates])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class TestParseLatestOisCurve:
    def test_picks_the_most_recent_dated_row(self):
        xlsx = _fake_ois_workbook([
            (datetime.datetime(2026, 12, 8), [4.0, 4.1, 4.2, 4.4, 4.6]),
            (datetime.datetime(2026, 12, 9), [4.1, 4.2, 4.3, 4.5, 4.7]),
        ])
        curve = parse_latest_ois_curve(xlsx, target_months=[1, 2, 3, 6, 12])
        assert curve[30] == pytest.approx(0.041)
        assert curve[365] == pytest.approx(0.047)

    def test_converts_percent_to_decimal(self):
        xlsx = _fake_ois_workbook([(datetime.datetime(2026, 12, 9), [4.5, 4.6, 4.7, 4.8, 4.9])])
        curve = parse_latest_ois_curve(xlsx, target_months=[1])
        assert curve[30] == pytest.approx(0.045)

    def test_days_match_the_sheets_own_year_fraction_not_a_flat_30(self):
        # months header values aren't always exact integers in the real
        # file (floating-point noise from BoE's own Excel formulas); days
        # must come from the sheet's own year-fraction row, not month*30.
        xlsx = _fake_ois_workbook([(datetime.datetime(2026, 12, 9), [4.0, 4.1, 4.2, 4.4, 4.6])])
        curve = parse_latest_ois_curve(xlsx, target_months=[1, 2, 3, 6, 12])
        assert sorted(curve) == [30, 61, 91, 182, 365]

    def test_skips_target_months_not_present_in_the_sheet(self):
        xlsx = _fake_ois_workbook(
            [(datetime.datetime(2026, 12, 9), [4.0, 4.1])], months=(1, 2),
        )
        curve = parse_latest_ois_curve(xlsx, target_months=[1, 2, 9, 12])
        assert sorted(curve) == [30, 61]

    def test_raises_when_no_dated_rows_present(self):
        xlsx = _fake_ois_workbook([])
        with pytest.raises(ValueError):
            parse_latest_ois_curve(xlsx, target_months=[1])

    def test_raises_when_no_target_month_found(self):
        xlsx = _fake_ois_workbook(
            [(datetime.datetime(2026, 12, 9), [4.0, 4.1])], months=(1, 2),
        )
        with pytest.raises(ValueError):
            parse_latest_ois_curve(xlsx, target_months=[9, 12])


class TestDownloadBoeOisZipRetry:
    def _mock_response(self, body=b"zip-bytes"):
        resp = MagicMock()
        resp.read.return_value = body
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    def test_succeeds_without_retrying_on_first_try(self):
        with patch("Strategy_Auto_Trader.ivi.ois_curve.urllib.request.urlopen", return_value=self._mock_response()) as urlopen, \
             patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            result = download_boe_ois_zip(retries=3)
        assert result == b"zip-bytes"
        assert urlopen.call_count == 1
        sleep.assert_not_called()

    def test_retries_on_transient_failure_then_succeeds(self):
        with patch(
            "Strategy_Auto_Trader.ivi.ois_curve.urllib.request.urlopen",
            side_effect=[urllib.error.URLError("timed out"), self._mock_response()],
        ) as urlopen, patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            result = download_boe_ois_zip(retries=3)
        assert result == b"zip-bytes"
        assert urlopen.call_count == 2
        sleep.assert_called_once()

    def test_backoff_doubles_between_attempts(self):
        with patch(
            "Strategy_Auto_Trader.ivi.ois_curve.urllib.request.urlopen",
            side_effect=[
                urllib.error.URLError("e1"),
                urllib.error.URLError("e2"),
                self._mock_response(),
            ],
        ), patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            download_boe_ois_zip(retries=3)
        waits = [call.args[0] for call in sleep.call_args_list]
        assert waits == [1.0, 2.0]

    def test_reraises_after_exhausting_all_retries(self):
        with patch(
            "Strategy_Auto_Trader.ivi.ois_curve.urllib.request.urlopen",
            side_effect=urllib.error.URLError("still down"),
        ), patch("Strategy_Auto_Trader.ivi.retry.time.sleep"):
            with pytest.raises(urllib.error.URLError):
                download_boe_ois_zip(retries=3)
