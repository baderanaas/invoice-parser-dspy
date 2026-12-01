"""Tests for the DSPy optimization pipeline (no LLM calls)."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import dspy
import pytest

from src.optimization.optimize import (
    build_examples,
    extraction_metric,
    get_ocr_text,
    load_ground_truth,
    split_examples,
)

ROOT = Path(__file__).parent.parent
GT_DIR = ROOT / "eval" / "ground_truth"


def _pred(**fields):
    return dspy.Prediction(**fields)


def _example(expected):
    return dspy.Example(invoice_text="t", expected=expected).with_inputs("invoice_text")


class TestMetric:
    def test_perfect_prediction(self):
        ex = _example({"invoice_number": "A1", "total_amount": 10.0, "line_item_count": 2})
        pred = _pred(
            invoice_number="A1", total_amount="10.00", line_items_json=json.dumps([{}, {}])
        )
        assert extraction_metric(ex, pred) == 1.0

    def test_partial_prediction(self):
        ex = _example({"invoice_number": "A1", "currency": "EUR"})
        pred = _pred(invoice_number="A1", currency="USD", line_items_json="null")
        assert extraction_metric(ex, pred) == 0.5

    def test_null_strings_count_as_none(self):
        ex = _example({"due_date": None})
        assert extraction_metric(ex, _pred(due_date="null", line_items_json="null")) == 1.0

    def test_bad_line_items_json_counts_as_zero_items(self):
        ex = _example({"line_item_count": 0})
        assert extraction_metric(ex, _pred(line_items_json="not json")) == 1.0

    def test_bootstrap_trace_returns_pass_fail(self):
        ex = _example({"invoice_number": "A1", "currency": "EUR"})
        pred = _pred(invoice_number="A1", currency="USD", line_items_json="null")
        assert extraction_metric(ex, pred, trace=[]) is False

    def test_empty_expected_scores_zero(self):
        assert extraction_metric(_example({}), _pred(line_items_json="null")) == 0.0


class TestDataset:
    def test_ocr_text_is_cached(self, tmp_path):
        sample = tmp_path / "doc.png"
        sample.write_bytes(b"fake")
        ocr = Mock()
        ocr.extract_text.return_value = "hello"
        cache = tmp_path / "cache"

        assert get_ocr_text(sample, cache, ocr) == "hello"
        assert get_ocr_text(sample, cache, ocr) == "hello"
        assert ocr.extract_text.call_count == 1

    def test_build_examples_from_ground_truth(self, tmp_path):
        ocr = Mock()
        ocr.extract_text.return_value = "text"
        examples = build_examples(load_ground_truth(GT_DIR), ROOT, tmp_path, ocr)
        assert len(examples) == 12
        assert set(examples[0].inputs().keys()) == {"invoice_text", "extract_line_items"}
        assert "invoice_number" in examples[0].expected

    def test_ocr_failure_skips_document(self, tmp_path):
        ocr = Mock()
        ocr.extract_text.side_effect = [ValueError("boom")] + ["text"] * 20
        examples = build_examples(load_ground_truth(GT_DIR), ROOT, tmp_path, ocr)
        assert len(examples) == 11

    def test_split_is_deterministic_and_disjoint(self):
        examples = [_example({"a": i}) for i in range(10)]
        t1, v1 = split_examples(examples, 3, seed=1)
        t2, v2 = split_examples(examples, 3, seed=1)
        assert [e.expected for e in v1] == [e.expected for e in v2]
        assert len(t1) == 7 and len(v1) == 3
        assert not {id(e) for e in t1} & {id(e) for e in v1}

    @pytest.mark.parametrize("val_size", [0, 10])
    def test_split_rejects_bad_val_size(self, val_size):
        with pytest.raises(ValueError):
            split_examples([_example({"a": i}) for i in range(10)], val_size)


class TestMainGuard:
    def test_refuses_to_run_with_too_few_documents(self, tmp_path, capsys):
        from src.optimization import optimize as opt

        out = tmp_path / "prog.json"
        with (
            patch("src.parsers.dspy_extractor.dspy"),
            patch.object(opt, "build_examples", return_value=[_example({"a": 1})] * 3),
        ):
            code = opt.main(
                ["--ground-truth", str(GT_DIR), "--output", str(out), "--val-size", "2"]
            )
        assert code == 1
        assert not out.exists()
        assert "usable document" in capsys.readouterr().out

    @pytest.mark.parametrize("extra_args", [[], ["--cv", "4"]])
    def test_unreachable_model_stops_before_scoring(self, tmp_path, capsys, extra_args):
        from src.optimization import optimize as opt

        out = tmp_path / "prog.json"
        with (
            patch("src.parsers.dspy_extractor.dspy") as mock_dspy,
            patch.object(opt, "build_examples", return_value=[_example({"a": 1})] * 12),
            patch.object(opt, "run_cross_validation") as cv,
            patch.object(opt, "optimize") as compile_program,
        ):
            mock_dspy.ChainOfThought.return_value.side_effect = RuntimeError(
                "404 model is no longer available"
            )
            code = opt.main(["--ground-truth", str(GT_DIR), "--output", str(out), *extra_args])

        assert code == 1
        assert not out.exists()
        cv.assert_not_called()
        compile_program.assert_not_called()
        assert "404 model is no longer available" in capsys.readouterr().out

    @pytest.mark.parametrize("extra_args", [[], ["--cv", "4"]])
    def test_no_usable_documents_exits_without_crashing(self, tmp_path, extra_args):
        from src.optimization import optimize as opt

        with (
            patch("src.parsers.dspy_extractor.dspy"),
            patch.object(opt, "build_examples", return_value=[]),
        ):
            code = opt.main(
                ["--ground-truth", str(GT_DIR), "--output", str(tmp_path / "p.json"), *extra_args]
            )
        assert code == 1


class TestLoadOptimizedProgram:
    def _make(self):
        from src.parsers.dspy_extractor import DSPyExtractor

        with patch("src.parsers.dspy_extractor.dspy"):
            return DSPyExtractor(model="gemini/gemini-2.5-flash", api_key="k")

    def test_no_env_var_does_not_load(self, monkeypatch):
        monkeypatch.delenv("DSPY_PROGRAM_PATH", raising=False)
        ext = self._make()
        ext.extractor.load.assert_not_called()

    def test_loads_when_path_exists(self, monkeypatch, tmp_path):
        prog = tmp_path / "p.json"
        prog.write_text("{}")
        monkeypatch.setenv("DSPY_PROGRAM_PATH", str(prog))
        ext = self._make()
        ext.extractor.load.assert_called_once_with(str(prog))

    def test_missing_file_falls_back(self, monkeypatch, tmp_path):
        monkeypatch.setenv("DSPY_PROGRAM_PATH", str(tmp_path / "nope.json"))
        ext = self._make()
        ext.extractor.load.assert_not_called()

    def test_load_error_falls_back(self, monkeypatch, tmp_path):
        prog = tmp_path / "p.json"
        prog.write_text("{}")
        monkeypatch.setenv("DSPY_PROGRAM_PATH", str(prog))
        from src.parsers.dspy_extractor import DSPyExtractor

        with patch("src.parsers.dspy_extractor.dspy") as d:
            d.ChainOfThought.return_value.load.side_effect = ValueError("bad")
            ext = DSPyExtractor(model="gemini/gemini-2.5-flash", api_key="k")
        assert ext.extractor is d.ChainOfThought.return_value
