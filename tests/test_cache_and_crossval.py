"""Tests for the shared OCR cache and k-fold cross-validation."""

from unittest.mock import Mock

import dspy
import pytest

from src.evaluation.cache import get_ocr_text, model_slug, ocr_cache_file
from src.optimization.crossval import cross_validate, kfold_splits, summarize


def _ocr(model="gemini/gemini-2.5-flash", text="hello"):
    ocr = Mock()
    ocr.primary_model = model
    ocr.extract_text.return_value = text
    return ocr


def _ex(name):
    return dspy.Example(invoice_text=name, file=name).with_inputs("invoice_text")


class TestOcrCache:
    def test_model_slug_is_filesystem_safe(self):
        assert model_slug("gemini/gemini-2.5-flash") == "gemini-gemini-2.5-flash"
        assert model_slug("ollama_chat/llama3.2:vision") == "ollama_chat-llama3.2-vision"

    def test_cache_is_keyed_by_model(self, tmp_path):
        sample = tmp_path / "doc.png"
        sample.write_bytes(b"img")
        cache = tmp_path / "cache"

        flash, pro = _ocr("gemini/gemini-2.5-flash", "flash text"), _ocr("gemini/pro", "pro text")
        assert get_ocr_text(sample, cache, flash) == "flash text"
        assert get_ocr_text(sample, cache, pro) == "pro text"  # not served from flash's cache
        assert get_ocr_text(sample, cache, flash) == "flash text"
        assert flash.extract_text.call_count == 1
        assert pro.extract_text.call_count == 1

    def test_cache_is_keyed_by_content(self, tmp_path):
        sample = tmp_path / "doc.png"
        cache = tmp_path / "cache"
        ocr = _ocr()
        sample.write_bytes(b"v1")
        first = ocr_cache_file(sample, cache, ocr)
        sample.write_bytes(b"v2")
        assert ocr_cache_file(sample, cache, ocr) != first


class TestKFold:
    def test_every_example_held_out_exactly_once(self):
        examples = [_ex(f"d{i}") for i in range(10)]
        splits = kfold_splits(examples, 4, seed=1)
        held = [ex.file for _, val in splits for ex in val]
        assert sorted(held) == sorted(e.file for e in examples)
        for train, val in splits:
            assert not {e.file for e in train} & {e.file for e in val}
            assert len(train) + len(val) == 10

    def test_deterministic_for_seed(self):
        examples = [_ex(f"d{i}") for i in range(8)]
        a = [[e.file for e in v] for _, v in kfold_splits(examples, 4, seed=3)]
        b = [[e.file for e in v] for _, v in kfold_splits(examples, 4, seed=3)]
        assert a == b

    @pytest.mark.parametrize("k", [1, 0, 11])
    def test_rejects_bad_k(self, k):
        with pytest.raises(ValueError):
            kfold_splits([_ex(f"d{i}") for i in range(10)], k)


class TestCrossValidate:
    def test_optimized_scores_come_from_program_that_did_not_train_on_doc(self):
        examples = [_ex(f"d{i}") for i in range(6)]
        compiled_with = []

        def compile_fn(baseline, train):
            names = {e.file for e in train}
            compiled_with.append(names)
            return names  # the "program" is just its training set

        def score_fn(program, ex):
            if isinstance(program, set):  # optimized
                assert ex.file not in program, "leak: scored a document it trained on"
                return 1.0
            return 0.5

        rows = cross_validate("base", examples, compile_fn, score_fn, k=3, seed=0)
        assert len(rows) == 6 and len(compiled_with) == 3
        assert all(r["baseline"] == 0.5 and r["optimized"] == 1.0 for r in rows)

    def test_summarize_counts(self):
        rows = [
            {"file": "a", "baseline": 0.5, "optimized": 0.9},
            {"file": "b", "baseline": 0.9, "optimized": 0.5},
            {"file": "c", "baseline": 0.8, "optimized": 0.8},
            {"file": "d", "baseline": 0.7, "optimized": 0.9},
        ]
        s = summarize(rows)
        assert (s["wins"], s["losses"], s["ties"]) == (2, 1, 1)
        assert s["baseline_mean"] == pytest.approx(0.725)
        assert s["optimized_mean"] == pytest.approx(0.775)
        assert s["mean_diff"] == pytest.approx(0.05)

    def test_summarize_empty_raises(self):
        with pytest.raises(ValueError):
            summarize([])
