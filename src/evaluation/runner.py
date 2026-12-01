"""
Run the invoice pipeline over labeled samples and report accuracy and latency.

Usage:
    uv run python -m src.evaluation --help
"""

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional

from src.evaluation.cache import disable_lm_cache, get_ocr_text, ocr_cache_file
from src.evaluation.metrics import DocumentScore, aggregate, score_document

# file path -> (predicted dict or None, error message, stage timings)
PredictFn = Callable[[Path], tuple[Optional[dict], Optional[str], dict]]


def load_ground_truth(gt_dir: Path) -> list[dict]:
    """Load every ``*.json`` label file in ``gt_dir``."""
    labels = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(gt_dir.glob("*.json"))
    ]
    if not labels:
        raise FileNotFoundError(f"No ground-truth JSON files in {gt_dir}")
    return labels


def build_pipeline_predictor(ocr_cache: Optional[Path] = None) -> PredictFn:
    """Build a predictor backed by the real OCR + DSPy pipeline.

    OCR text is cached on disk (keyed by OCR model and file content) so repeated runs
    only pay for the extraction stage.
    """
    from src.parsers import InvoiceParser

    parser = InvoiceParser()

    def predict(path: Path):
        timings: dict[str, float] = {}
        try:
            if ocr_cache and ocr_cache_file(path, ocr_cache, parser.ocr).exists():
                text = get_ocr_text(path, ocr_cache, parser.ocr)
                timings["ocr_s"] = 0.0
            else:
                t0 = time.perf_counter()
                if ocr_cache:
                    text = get_ocr_text(path, ocr_cache, parser.ocr)
                else:
                    text = parser.ocr.extract_text(path)
                timings["ocr_s"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            data = parser.extractor.extract(text)
            timings["extract_s"] = time.perf_counter() - t0
            return data.model_dump(), None, timings
        except Exception as e:  # a failed document is a result, not a crash
            return None, f"{type(e).__name__}: {e}", timings

    return predict


def _mean_latency(documents: list[dict]) -> dict:
    """Mean seconds per stage over documents that reached that stage.

    OCR cache hits report 0.0 and are excluded so they do not skew the mean.
    """
    out = {}
    for stage in ("ocr_s", "extract_s"):
        vals = [d["timings"][stage] for d in documents if d["timings"].get(stage)]
        if vals:
            out[stage] = sum(vals) / len(vals)
    return out


def run_evaluation(
    labels: list[dict], predict: PredictFn, root: Path
) -> tuple[list[DocumentScore], dict]:
    """Score every labeled document and return (scores, report)."""
    scores: list[DocumentScore] = []
    documents = []
    for label in labels:
        predicted, error, timings = predict(root / label["file"])
        score = score_document(label["file"], label["expected"], predicted)
        scores.append(score)
        documents.append(
            {
                "file": label["file"],
                "failed": predicted is None,
                "needs_review": bool(predicted and predicted.get("needs_review")),
                "error": error,
                "correct": score.n_correct,
                "scored": score.n_scored,
                "mismatches": {
                    k: {"expected": e, "actual": a} for k, (e, a) in score.errors.items()
                },
                "timings": timings,
            }
        )
    report = aggregate(scores)
    report["pipeline_failures"] = sum(d["failed"] for d in documents)
    report["flagged_for_review"] = sum(d["needs_review"] for d in documents)
    report["mean_latency_s"] = _mean_latency(documents)
    report["documents_detail"] = documents
    return scores, report


def format_markdown(report: dict) -> str:
    """Render a report as a Markdown summary."""
    lines = [
        f"**Documents:** {report['documents']}  ",
        f"**Field accuracy:** {report['field_accuracy']:.1%}  ",
        f"**Document exact match:** {report['document_exact_match']:.1%}  ",
        f"**Required fields all correct:** {report['required_fields_ok']:.1%}  ",
        f"**Pipeline failures:** {report['pipeline_failures']}  ",
        f"**Flagged for review:** {report['flagged_for_review']}  ",
        "**Mean latency:** "
        + (
            ", ".join(f"{k.removesuffix('_s')} {v:.1f}s" for k, v in report["mean_latency_s"].items())
            or "n/a"
        ),
        "",
        "| Field | Accuracy | n |",
        "|---|---|---|",
    ]
    for key, v in report["per_field"].items():
        lines.append(f"| `{key}` | {v['accuracy']:.0%} | {v['n']} |")
    return "\n".join(lines)


def summarize_runs(reports: list[dict]) -> dict:
    """Aggregate several evaluation runs of the same program.

    ``unstable_errors`` maps ``file: field`` to the number of runs it was wrong in,
    so a field that fails every time is distinguishable from one that fails by chance.
    """
    accuracies = [r["field_accuracy"] for r in reports]
    error_counts: dict[str, int] = {}
    failure_messages: dict[str, str] = {}
    for report in reports:
        for doc in report["documents_detail"]:
            if doc["failed"]:
                key = f"{doc['file']}: PIPELINE FAILURE"
                error_counts[key] = error_counts.get(key, 0) + 1
                failure_messages.setdefault(key, " ".join((doc["error"] or "").split())[:300])
            if doc.get("needs_review"):
                key = f"{doc['file']}: FLAGGED FOR REVIEW"
                error_counts[key] = error_counts.get(key, 0) + 1
            for field_name in doc["mismatches"]:
                key = f"{doc['file']}: {field_name}"
                error_counts[key] = error_counts.get(key, 0) + 1
    return {
        "runs": len(reports),
        "accuracy_mean": sum(accuracies) / len(accuracies),
        "accuracy_min": min(accuracies),
        "accuracy_max": max(accuracies),
        "failures_mean": sum(r["pipeline_failures"] for r in reports) / len(reports),
        "flagged_mean": sum(r.get("flagged_for_review", 0) for r in reports) / len(reports),
        "exact_match_mean": sum(r["document_exact_match"] for r in reports) / len(reports),
        "unstable_errors": dict(sorted(error_counts.items(), key=lambda kv: -kv[1])),
        "failure_messages": failure_messages,
    }


def format_run_summary(summary: dict) -> str:
    """Render a ``summarize_runs`` result as text."""
    lines = [
        f"runs={summary['runs']} "
        f"accuracy mean={summary['accuracy_mean']:.3f} "
        f"(min {summary['accuracy_min']:.3f}, max {summary['accuracy_max']:.3f}) "
        f"exact-match mean={summary['exact_match_mean']:.3f} "
        f"pipeline failures/run={summary['failures_mean']:.2f} "
        f"flagged for review/run={summary['flagged_mean']:.2f}"
    ]
    for key, count in summary["unstable_errors"].items():
        lines.append(f"  wrong in {count}/{summary['runs']} runs: {key}")
    for key, message in summary["failure_messages"].items():
        lines.append(f"  {key} -> {message}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate the invoice pipeline on labeled samples"
    )
    ap.add_argument("--root", type=Path, default=Path("."), help="Base dir for label file paths")
    ap.add_argument("--ground-truth", type=Path, default=Path("eval/ground_truth"))
    ap.add_argument("--ocr-cache", type=Path, default=Path("eval/.ocr_cache"))
    ap.add_argument("--output", type=Path, default=None, help="Write full JSON report here")
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N documents")
    ap.add_argument(
        "--no-lm-cache",
        action="store_true",
        help="Disable DSPy's LM response cache so repeated runs are independent",
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Run the evaluation N times and report the spread (use with --no-lm-cache)",
    )
    args = ap.parse_args(argv)

    labels = load_ground_truth(args.ground_truth)[: args.limit]
    predict = build_pipeline_predictor(args.ocr_cache)
    if args.no_lm_cache:
        disable_lm_cache()

    if args.repeats > 1:
        reports = [run_evaluation(labels, predict, args.root)[1] for _ in range(args.repeats)]
        print(format_run_summary(summarize_runs(reports)))
        return 0

    _, report = run_evaluation(labels, predict, args.root)

    print(format_markdown(report))
    for d in report["documents_detail"]:
        if d["failed"]:
            print(f"\nFAILED {d['file']}: {d['error']}")
        for k, m in d["mismatches"].items():
            print(f"  {d['file']}: {k}: expected {m['expected']!r}, got {m['actual']!r}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0
