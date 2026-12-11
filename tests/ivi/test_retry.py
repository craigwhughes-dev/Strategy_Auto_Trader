from unittest.mock import patch

import pytest

from Strategy_Auto_Trader.ivi.retry import retry_with_backoff


class TestRetryWithBackoff:
    def test_returns_result_on_first_success_without_sleeping(self):
        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            result = retry_with_backoff(lambda: 42, retries=3)
        assert result == 42
        sleep.assert_not_called()

    def test_retries_until_success(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionError("down")
            return "ok"

        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            result = retry_with_backoff(flaky, retries=5)
        assert result == "ok"
        assert calls["n"] == 3
        assert sleep.call_count == 2

    def test_backoff_doubles_each_attempt(self):
        def always_fails():
            raise ConnectionError("down")

        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            with pytest.raises(ConnectionError):
                retry_with_backoff(always_fails, retries=4, backoff=0.5)
        waits = [call.args[0] for call in sleep.call_args_list]
        assert waits == [0.5, 1.0, 2.0]

    def test_reraises_the_last_exception_after_exhausting_retries(self):
        def always_fails():
            raise ValueError("boom")

        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep"):
            with pytest.raises(ValueError, match="boom"):
                retry_with_backoff(always_fails, retries=3)

    def test_only_retries_exceptions_matching_retry_on(self):
        calls = {"n": 0}

        def raises_type_error():
            calls["n"] += 1
            raise TypeError("not retryable here")

        with patch("Strategy_Auto_Trader.ivi.retry.time.sleep") as sleep:
            with pytest.raises(TypeError):
                retry_with_backoff(raises_type_error, retries=3, retry_on=ConnectionError)
        assert calls["n"] == 1  # failed immediately, no retry attempted
        sleep.assert_not_called()
