"""
Optimize the DSPy extraction program with BootstrapFewShot.

The labeled samples are split into a train and a held-out validation set. The
optimizer bootstraps few-shot demonstrations from the train split; the held-out
split is scored before and after so the gain is measured on unseen documents.

Usage:
    uv run python -m src.optimization --help
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Optional

import dspy

from src.evaluation.cache import disable_lm_cache, get_ocr_text
from src.evaluation.metrics import field_matches

logger = logging.getLogger(__name__)

DEFAULT_PROGRAM_PATH = Path("artifacts/optimized_extractor.json")
MIN_TRAIN_EXAMPLES = 4
BOOTSTRAP_PASS_SCORE = 0.9
_NULL_STRINGS = {"", "null", "none", "n/a", "na"}


def load_ground_truth(gt_dir: Path) -> list[dict]:
    """Load every ``*.json`` label file in ``gt_dir``."""
    labels = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(gt_dir.glob("*.json"))
    ]
    if not labels:
        raise FileNotFoundError(f"No ground-truth JSON files in {gt_dir}")
    return labels


def _clean(value: Any) -> Any:
    """Map LLM 'null'-like strings to None."""
    if isinstance(value, str) and value.strip().strip("\"'").lower() in _NULL_STRINGS:
        return None
    return value


def _prediction_to_flat(pred: Any) -> dict:
    """Read the scored fields off a DSPy prediction."""
    flat = {}
    for name in pred.keys():
        flat[name] = _clean(getattr(pred, name, None))

    count = 0
    raw = _clean(getattr(pred, "line_items_json", None))
    if raw:
        try:
            items = json.loads(raw)
            count = len(items) if isinstance(items, list) else 0
        except (TypeError, ValueError):
            count = 0
    flat["line_item_count"] = count
    return flat


def extraction_metric(example: dspy.Example, pred: Any, trace: Any = None) -> float:
    """Fraction of labeled fields the prediction gets right (0.0 - 1.0)."""
    expected: dict = example.expected
    if not expected:
        return 0.0
    flat = _prediction_to_flat(pred)
    correct = sum(field_matches(k, v, flat.get(k)) for k, v in expected.items())
    score = correct / len(expected)
    is_bootstrapping = trace is not None
    return score >= BOOTSTRAP_PASS_SCORE if is_bootstrapping else score


def build_examples(
    labels: list[dict], root: Path, cache_dir: Path, ocr: Any = None
) -> list[dspy.Example]:
    """Turn labeled documents into DSPy examples (OCR text in, labels attached)."""
    examples = []
    for label in labels:
        try:
            text = get_ocr_text(root / label["file"], cache_dir, ocr)
        except Exception as e:
            logger.warning("Skipping %s: OCR failed: %s", label["file"], str(e)[:200])
            continue
        ex = dspy.Example(
            invoice_text=text,
            extract_line_items=True,
            expected=label["expected"],
            file=label["file"],
        ).with_inputs("invoice_text", "extract_line_items")
        examples.append(ex)
    return examples


def split_examples(
    examples: list[dspy.Example], val_size: int, seed: int = 0
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Deterministic train/validation split."""
    if not 0 < val_size < len(examples):
        raise ValueError(f"val_size must be in (0, {len(examples)}), got {val_size}")
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    return shuffled[val_size:], shuffled[:val_size]


def score_example(program: Any, ex: dspy.Example) -> float:
    """Metric score of ``program`` on one example (a failed call scores 0)."""
    try:
        return extraction_metric(ex, program(**ex.inputs()))
    except Exception:
        return 0.0


def score_program(program: Any, devset: list[dspy.Example]) -> float:
    """Mean metric score of ``program`` over ``devset`` (failures score 0)."""
    return sum(score_example(program, ex) for ex in devset) / len(devset) if devset else 0.0


def optimize(
    program: Any,
    trainset: list[dspy.Example],
    max_demos: int = 3,
) -> Any:
    """Compile ``program`` with BootstrapFewShot (bootstrapped demos only)."""
    from dspy.teleprompt import BootstrapFewShot

    teleprompter = BootstrapFewShot(
        metric=extraction_metric,
        max_bootstrapped_demos=max_demos,
        max_labeled_demos=0,
    )
    return teleprompter.compile(program, trainset=trainset)


def run_cross_validation(baseline: Any, examples: list, args: argparse.Namespace) -> int:
    """Print paired baseline-vs-optimized scores from K-fold cross-validation."""
    from src.optimization.crossval import cross_validate, summarize

    if len(examples) < args.cv * 2:
        print(f"error: {len(examples)} usable document(s) is too few for {args.cv}-fold CV")
        return 1
    rows = cross_validate(
        baseline,
        examples,
        compile_fn=lambda prog, train: optimize(prog, train, args.max_demos),
        score_fn=score_example,
        k=args.cv,
        seed=args.seed,
    )
    for r in sorted(rows, key=lambda r: r["file"]):
        flag = "+" if r["optimized"] > r["baseline"] else "-" if r["optimized"] < r["baseline"] else " "
        print(f"{flag} fold{r['fold']} {r['file']:<32} baseline={r['baseline']:.3f} optimized={r['optimized']:.3f}")
    s = summarize(rows)
    print(
        f"\n{args.cv}-fold CV over {s['documents']} documents: "
        f"baseline={s['baseline_mean']:.3f} optimized={s['optimized_mean']:.3f} "
        f"diff={s['mean_diff']:+.3f} (sd {s['diff_stdev']:.3f}); "
        f"wins={s['wins']} losses={s['losses']} ties={s['ties']}"
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Optimize the DSPy extraction program")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--ground-truth", type=Path, default=Path("eval/ground_truth"))
    ap.add_argument("--ocr-cache", type=Path, default=Path("eval/.ocr_cache"))
    ap.add_argument("--output", type=Path, default=DEFAULT_PROGRAM_PATH)
    ap.add_argument("--val-size", type=int, default=4, help="Held-out documents")
    ap.add_argument("--max-demos", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--cv",
        type=int,
        default=0,
        metavar="K",
        help="Run K-fold cross-validation (baseline vs optimized, every document held out "
        "once) instead of a single split; nothing is saved",
    )
    ap.add_argument(
        "--no-lm-cache",
        action="store_true",
        help="Disable DSPy's LM response cache so repeated runs are independent",
    )
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    from src.parsers.dspy_extractor import DSPyExtractor

    extractor = DSPyExtractor()
    if args.no_lm_cache:
        disable_lm_cache()
    baseline = extractor.extractor

    labels = load_ground_truth(args.ground_truth)
    examples = build_examples(labels, args.root, args.ocr_cache)
    if len(examples) < len(labels):
        print(f"warning: {len(labels) - len(examples)} document(s) skipped (OCR failed)")
    if examples:
        try:
            baseline(**examples[0].inputs())
        except Exception as e:
            print(f"error: the extraction model {extractor.model} failed on a test call: {e}")
            return 1
    if args.cv:
        return run_cross_validation(baseline, examples, args)
    if len(examples) < args.val_size + MIN_TRAIN_EXAMPLES:
        print(
            f"error: only {len(examples)} usable document(s); need at least "
            f"{args.val_size + MIN_TRAIN_EXAMPLES} ({MIN_TRAIN_EXAMPLES} train + "
            f"{args.val_size} validation). Fix the OCR errors above and re-run."
        )
        return 1
    trainset, valset = split_examples(examples, args.val_size, args.seed)
    print(f"train={len(trainset)} val={len(valset)}")

    before = score_program(baseline, valset)
    optimized = optimize(baseline, trainset, args.max_demos)
    after = score_program(optimized, valset)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    optimized.save(str(args.output))
    print(f"held-out score: baseline={before:.3f} optimized={after:.3f}")
    print(f"saved optimized program to {args.output}")
    return 0
