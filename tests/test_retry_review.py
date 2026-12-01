"""Inconsistent totals are retried with feedback, then flagged for review instead of rejected."""

from unittest.mock import Mock, patch

import pytest

from src.models import InvoiceData, totals_mismatch
from src.parsers.dspy_extractor import DSPyExtractor
from tests.test_optional_dates import _result

CONSISTENT = dict(total_amount=119.0, subtotal="100.0", tax_amount="19.0", tax_rate="19.0")
INCONSISTENT = dict(total_amount=119.0, subtotal="120.0", tax_amount="19.0", tax_rate="19.0")


def _extractor(*results, retries=None):
    env = {} if retries is None else {"EXTRACTION_RETRIES": str(retries)}
    with patch("src.parsers.dspy_extractor.dspy"), patch.dict("os.environ", env):
        ext = DSPyExtractor(model="gemini/gemini-2.5-flash", api_key="k")
    ext.extractor = Mock(side_effect=[_result(**r) for r in results])
    return ext


class TestTotalsMismatch:
    def test_consistent(self):
        assert totals_mismatch(119.0, 100.0, 19.0) is None

    def test_within_rounding_tolerance(self):
        assert totals_mismatch(119.02, 100.0, 19.0) is None

    def test_mismatch_is_described(self):
        message = totals_mismatch(119.0, 120.0, 19.0)
        assert message is not None
        assert "119.0" in message and "120.0" in message and "139.0" in message

    @pytest.mark.parametrize("args", [(None, 1.0, 1.0), (1.0, None, 1.0), (1.0, 1.0, None)])
    def test_not_checkable_without_all_three(self, args):
        assert totals_mismatch(*args) is None


class TestInvoiceDataReviewFlag:
    def _fields(self, **overrides) -> dict:
        base: dict = dict(
            invoice_number="1",
            date="2024-01-01",
            vendor_name="V",
            total_amount=119.0,
            currency="EUR",
            subtotal=120.0,
            tax_amount=19.0,
        )
        base.update(overrides)
        return base

    def test_mismatch_still_rejected_without_flag(self):
        with pytest.raises(ValueError):
            InvoiceData(**self._fields())

    def test_mismatch_allowed_when_flagged(self):
        data = InvoiceData(**self._fields(), needs_review=True, review_reasons=["why"])
        assert data.needs_review and data.review_reasons == ["why"]

    def test_defaults(self):
        data = InvoiceData(**self._fields(subtotal=100.0))
        assert data.needs_review is False and data.review_reasons == []


class TestRetryThenReview:
    def test_consistent_first_try_calls_model_once(self):
        ext = _extractor(CONSISTENT)
        data = ext.extract("text")
        assert data.needs_review is False
        assert ext.extractor.call_count == 1

    def test_retry_fixes_totals(self):
        ext = _extractor(INCONSISTENT, CONSISTENT)
        data = ext.extract("ORIGINAL TEXT")
        assert data.needs_review is False
        assert data.subtotal == 100.0
        assert ext.extractor.call_count == 2

        retry_input = ext.extractor.call_args_list[1].kwargs["invoice_text"]
        assert retry_input.startswith("ORIGINAL TEXT")
        assert "Validation feedback" in retry_input and "120.0" in retry_input

    def test_flagged_after_all_retries_fail(self):
        ext = _extractor(INCONSISTENT, INCONSISTENT, INCONSISTENT)
        data = ext.extract("text")
        assert data.needs_review is True
        assert "does not match" in data.review_reasons[0]
        assert data.subtotal == 120.0
        assert ext.extractor.call_count == 3

    def test_retry_count_is_configurable(self):
        ext = _extractor(INCONSISTENT, retries=0)
        assert ext.extract("text").needs_review is True
        assert ext.extractor.call_count == 1

    @pytest.mark.parametrize("bad", ["-1", "two"])
    def test_invalid_retry_setting_uses_default(self, bad):
        ext = _extractor(INCONSISTENT, INCONSISTENT, CONSISTENT, retries=bad)
        assert ext.max_retries == 2
        assert ext.extract("text").needs_review is False

    def test_other_errors_still_fail(self):
        ext = _extractor(dict(CONSISTENT, currency="N/A"))
        with pytest.raises(RuntimeError, match="currency"):
            ext.extract("text")
