"""Optional date fields must never fail a whole document."""

from unittest.mock import Mock, patch

import pytest

from src.parsers.dspy_extractor import DSPyExtractor, _to_iso_date

OPTIONAL_DATES = ("service_date", "due_date", "delivery_date")


def _result(**overrides):
    fields: dict = dict(
        invoice_number="INV-1",
        date="2025-08-26",
        vendor_name="Acme GmbH",
        total_amount=119.0,
        currency="EUR",
        line_items_json="null",
        document_type="invoice",
        service_date="null",
        due_date="null",
        delivery_date="null",
        contact_person="null",
        customer_name="null",
        customer_address="null",
        vendor_address="null",
        vendor_tax_id="null",
        po_number="null",
        supplier_number="null",
        reference_number="null",
        subtotal="null",
        tax_rate="null",
        tax_amount="null",
        payment_terms="null",
        delivery_location="null",
    )
    fields.update(overrides)
    return Mock(**fields)


def _extract(**overrides):
    with patch("src.parsers.dspy_extractor.dspy"):
        ext = DSPyExtractor(model="gemini/gemini-2.5-flash", api_key="k")
    ext.extractor = Mock(return_value=_result(**overrides))
    return ext.extract("some invoice text")


class TestToIsoDate:
    @pytest.mark.parametrize("value", ["2025-08-26", " 2024-02-29 "])
    def test_valid(self, value):
        assert _to_iso_date(value) == value.strip()

    @pytest.mark.parametrize(
        "value",
        ["August 2025", "26.08.2025", "2025-13-01", "2023-02-29", "20250826", "2025-W01-1", ""],
    )
    def test_invalid_raises(self, value):
        with pytest.raises(ValueError):
            _to_iso_date(value)


class TestOptionalDatesInExtraction:
    @pytest.mark.parametrize("field", OPTIONAL_DATES)
    def test_free_text_date_is_dropped_not_fatal(self, field):
        data = _extract(**{field: "August 2025"})
        assert getattr(data, field) is None
        assert data.invoice_number == "INV-1"

    @pytest.mark.parametrize("field", OPTIONAL_DATES)
    def test_valid_date_is_kept(self, field):
        assert getattr(_extract(**{field: "2025-09-01"}), field) == "2025-09-01"

    def test_quoted_date_is_cleaned(self):
        assert _extract(due_date='"2025-09-01"').due_date == "2025-09-01"

    def test_all_three_invalid_at_once(self):
        data = _extract(service_date="Q3", due_date="soon", delivery_date="n/a")
        assert (data.service_date, data.due_date, data.delivery_date) == (None, None, None)

    def test_swapped_dates_are_fixed_from_document_evidence(self):
        with patch("src.parsers.dspy_extractor.dspy"):
            ext = DSPyExtractor(model="gemini/gemini-2.5-flash", api_key="k")
        ext.extractor = Mock(return_value=_result(date="2022-12-02", due_date="2022-03-11"))
        data = ext.extract("Date: 12/02/2022 Due: 03/11/2022 Line 23/02/2022")
        assert data.date == "2022-02-12"
        assert data.due_date == "2022-11-03"

    def test_required_date_still_validated(self):
        with pytest.raises(RuntimeError):
            _extract(date="August 2025")
