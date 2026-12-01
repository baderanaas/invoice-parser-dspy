"""Tests for the evaluation harness (no LLM calls)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.metrics import (
    aggregate,
    field_matches,
    flatten_prediction,
    score_document,
)
from src.evaluation.runner import (
    build_pipeline_predictor,
    format_markdown,
    format_run_summary,
    load_ground_truth,
    run_evaluation,
    summarize_runs,
)

GT_DIR = Path(__file__).parent.parent / "eval" / "ground_truth"
ROOT = Path(__file__).parent.parent


class TestFieldMatches:
    def test_numeric_tolerance(self):
        assert field_matches("total_amount", 271.92, 271.925)
        assert not field_matches("total_amount", 271.92, 272.0)

    def test_numeric_non_numeric_actual(self):
        assert not field_matches("total_amount", 10.0, "abc")

    def test_identifier_ignores_case_and_whitespace(self):
        assert field_matches("invoice_number", "INV-2024-001", "inv-2024-001 ")
        assert not field_matches("invoice_number", "INV-2024-001", "INV-2024-002")

    def test_fuzzy_name(self):
        assert field_matches("vendor_name", "Tech Supplies GmbH", "Tech Supplies GmbH.")
        assert field_matches("vendor_name", "Tech Supplies GmbH", "tech supplies  gmbh")
        assert not field_matches("vendor_name", "Tech Supplies GmbH", "Other Corp")

    def test_expected_none_requires_none(self):
        assert field_matches("due_date", None, None)
        assert not field_matches("due_date", None, "2024-01-01")

    def test_missing_actual_fails(self):
        assert not field_matches("currency", "EUR", None)

    def test_line_item_count(self):
        assert field_matches("line_item_count", 3, 3)
        assert not field_matches("line_item_count", 3, 2)


class TestScoring:
    def test_flatten_counts_line_items(self):
        assert flatten_prediction({"a": 1, "line_items": [{}, {}]})["line_item_count"] == 2
        assert flatten_prediction({"a": 1, "line_items": None})["line_item_count"] == 0
        assert flatten_prediction(None) == {}

    def test_failed_pipeline_scores_zero(self):
        s = score_document("x", {"invoice_number": "1", "currency": "EUR"}, None)
        assert s.n_correct == 0 and s.n_scored == 2
        assert not s.exact_match and not s.required_ok

    def test_partial_match(self):
        s = score_document(
            "x",
            {"invoice_number": "1", "currency": "EUR", "total_amount": 5.0},
            {"invoice_number": "1", "currency": "USD", "total_amount": 5.0},
        )
        assert s.n_correct == 2
        assert s.errors == {"currency": ("EUR", "USD")}
        assert not s.exact_match

    def test_unlabeled_fields_not_scored(self):
        s = score_document("x", {"currency": "EUR"}, {"currency": "EUR", "po_number": "9"})
        assert s.exact_match and s.n_scored == 1

    def test_aggregate(self):
        good = score_document("a", {"currency": "EUR"}, {"currency": "EUR"})
        bad = score_document("b", {"currency": "EUR"}, {"currency": "USD"})
        agg = aggregate([good, bad])
        assert agg["field_accuracy"] == 0.5
        assert agg["document_exact_match"] == 0.5
        assert agg["per_field"]["currency"] == {"accuracy": 0.5, "n": 2}

    def test_aggregate_empty(self):
        assert aggregate([])["field_accuracy"] == 0.0


class TestGroundTruthFiles:
    def test_all_samples_labeled_and_exist(self):
        labels = load_ground_truth(GT_DIR)
        assert len(labels) == 12
        for label in labels:
            assert (ROOT / label["file"]).exists(), label["file"]

    def test_every_sample_file_has_a_label(self):
        labeled = {Path(x["file"]).name for x in load_ground_truth(GT_DIR)}
        on_disk = {p.name for p in (ROOT / "samples").iterdir()}
        assert labeled == on_disk

    def test_labels_are_valid_values(self):
        for label in load_ground_truth(GT_DIR):
            exp = label["expected"]
            assert {"invoice_number", "date", "vendor_name", "currency"} <= exp.keys()
            assert len(exp["currency"]) == 3


class TestRunEvaluation:
    def test_end_to_end_with_fake_predictor(self):
        labels = load_ground_truth(GT_DIR)

        def perfect(path: Path):
            label = next(x for x in labels if x["file"].endswith(path.name))
            pred = dict(label["expected"])
            pred["line_items"] = [{}] * pred.pop("line_item_count")
            return pred, None, {"ocr_s": 0.1, "extract_s": 0.2}

        _, report = run_evaluation(labels, perfect, ROOT)
        assert report["field_accuracy"] == 1.0
        assert report["document_exact_match"] == 1.0
        assert report["pipeline_failures"] == 0

    def test_failures_are_recorded_not_raised(self):
        labels = load_ground_truth(GT_DIR)[:2]
        _, report = run_evaluation(labels, lambda p: (None, "boom", {}), ROOT)
        assert report["pipeline_failures"] == 2
        assert report["field_accuracy"] == 0.0
        assert report["documents_detail"][0]["error"] == "boom"

    def test_markdown_contains_summary(self):
        labels = load_ground_truth(GT_DIR)[:1]
        _, report = run_evaluation(labels, lambda p: (None, "x", {}), ROOT)
        md = format_markdown(report)
        assert "Field accuracy" in md and "| `invoice_number` |" in md
        assert "Flagged for review" in md

    def test_flagged_documents_are_counted(self):
        labels = load_ground_truth(GT_DIR)[:3]
        flags = iter([True, False, True])
        _, report = run_evaluation(
            labels, lambda p: ({"needs_review": next(flags)}, None, {}), ROOT
        )
        assert report["flagged_for_review"] == 2
        assert report["pipeline_failures"] == 0
        assert [d["needs_review"] for d in report["documents_detail"]] == [True, False, True]


class TestRepeatedRuns:
    def _report(self, accuracy, mismatches=(), failed=()):
        details = [
            {"file": "a.png", "failed": False, "mismatches": {m: {} for m in mismatches}},
            {
                "file": "b.png",
                "failed": "b.png" in failed,
                "error": "boom" if "b.png" in failed else None,
                "mismatches": {},
            },
        ]
        return {
            "field_accuracy": accuracy,
            "document_exact_match": 0.5,
            "pipeline_failures": len(failed),
            "documents_detail": details,
        }

    def test_summarize_counts_unstable_errors(self):
        reports = [
            self._report(0.9, mismatches=["date"]),
            self._report(1.0),
            self._report(0.8, mismatches=["date", "currency"], failed=["b.png"]),
        ]
        s = summarize_runs(reports)
        assert s["runs"] == 3
        assert s["accuracy_mean"] == pytest.approx(0.9)
        assert (s["accuracy_min"], s["accuracy_max"]) == (0.8, 1.0)
        assert s["failures_mean"] == pytest.approx(1 / 3)
        assert s["unstable_errors"]["a.png: date"] == 2
        assert s["unstable_errors"]["a.png: currency"] == 1
        assert s["unstable_errors"]["b.png: PIPELINE FAILURE"] == 1
        assert s["failure_messages"]["b.png: PIPELINE FAILURE"] == "boom"

    def test_summarize_counts_flagged_documents(self):
        flagged = self._report(1.0)
        flagged["flagged_for_review"] = 1
        flagged["documents_detail"][0]["needs_review"] = True
        s = summarize_runs([flagged, self._report(1.0)])
        assert s["flagged_mean"] == pytest.approx(0.5)
        assert s["unstable_errors"]["a.png: FLAGGED FOR REVIEW"] == 1

    def test_errors_sorted_most_frequent_first(self):
        reports = [self._report(0.9, ["x"]), self._report(0.9, ["x", "y"])]
        assert list(summarize_runs(reports)["unstable_errors"])[0] == "a.png: x"

    def test_format_mentions_run_counts(self):
        text = format_run_summary(summarize_runs([self._report(0.9, ["date"]), self._report(1.0)]))
        assert "runs=2" in text and "wrong in 1/2 runs: a.png: date" in text


class TestPipelinePredictor:
    def _parser(self, text="OCR TEXT"):
        parser = MagicMock()
        parser.ocr.extract_text.return_value = text
        parser.extractor.extract.return_value.model_dump.return_value = {"currency": "EUR"}
        return parser

    def test_caches_ocr_text(self, tmp_path):
        sample = tmp_path / "a.png"
        sample.write_bytes(b"img")
        parser = self._parser()
        with patch("src.parsers.InvoiceParser", return_value=parser):
            predict = build_pipeline_predictor(tmp_path / "cache")
            first = predict(sample)
            second = predict(sample)

        assert first[0] == {"currency": "EUR"} and first[1] is None
        assert parser.ocr.extract_text.call_count == 1  # second call served from cache
        assert second[2]["ocr_s"] == 0.0
        parser.extractor.extract.assert_called_with("OCR TEXT")

    def test_stage_failure_returns_error(self, tmp_path):
        sample = tmp_path / "a.png"
        sample.write_bytes(b"img")
        parser = self._parser()
        parser.ocr.extract_text.side_effect = ValueError("no ocr")
        with patch("src.parsers.InvoiceParser", return_value=parser):
            pred, err, _ = build_pipeline_predictor(None)(sample)
        assert pred is None and "no ocr" in err
