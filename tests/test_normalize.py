"""Tests for deterministic date-order normalization."""

import pytest

from src.parsers.normalize import infer_date_order, numeric_dates, resolve_date_order

INOVICE2_TEXT = """
Invoice # 897312
Date: 12/02/2022
Due On: 01/01/2023
TER 12/02/2022 Preparing a response
TER 23/02/2022 Submitting a response
"""

US_TEXT = """
Invoice Date: 03/05/2024
Line 1 shipped 03/21/2024
"""


class TestNumericDates:
    def test_finds_slash_dot_and_dash_dates(self):
        assert numeric_dates("a 12/02/2022 b 23.02.22 c 1-3-2024") == [
            (12, 2, 2022),
            (23, 2, 2022),
            (1, 3, 2024),
        ]

    def test_ignores_iso_dates_and_longer_numbers(self):
        assert numeric_dates("2024-03-15 and 1.234.567,89 and 32/159,753") == []


class TestInferDateOrder:
    def test_day_first_evidence(self):
        assert infer_date_order(INOVICE2_TEXT) == "DMY"

    def test_month_first_evidence(self):
        assert infer_date_order(US_TEXT) == "MDY"

    def test_no_evidence(self):
        assert infer_date_order("Date: 03/05/2024") is None

    def test_conflicting_evidence_is_undecided(self):
        assert infer_date_order("13/01/2024 and 01/13/2024") is None


class TestResolveDateOrder:
    def test_fixes_month_first_misread_on_day_first_document(self):
        assert resolve_date_order("2022-12-02", INOVICE2_TEXT) == "2022-02-12"

    def test_keeps_correct_reading(self):
        assert resolve_date_order("2022-02-12", INOVICE2_TEXT) == "2022-02-12"

    def test_fixes_day_first_misread_on_month_first_document(self):
        assert resolve_date_order("2024-05-03", US_TEXT) == "2024-03-05"

    def test_no_evidence_leaves_model_answer(self):
        assert resolve_date_order("2024-03-05", "Date: 03/05/2024") == "2024-03-05"

    def test_unambiguous_day_is_never_changed(self):
        assert resolve_date_order("2022-02-23", INOVICE2_TEXT) == "2022-02-23"

    def test_date_not_in_text_is_unchanged(self):
        assert resolve_date_order("2022-11-04", INOVICE2_TEXT) == "2022-11-04"

    def test_other_year_is_unchanged(self):
        assert resolve_date_order("2021-12-02", INOVICE2_TEXT) == "2021-12-02"

    def test_same_day_and_month_is_unchanged(self):
        assert resolve_date_order("2023-01-01", INOVICE2_TEXT) == "2023-01-01"

    @pytest.mark.parametrize("value", [None, "", "not a date"])
    def test_invalid_input_passes_through(self, value):
        assert resolve_date_order(value, INOVICE2_TEXT) == value
