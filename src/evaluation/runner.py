"""
Run the invoice pipeline over labeled samples and report accuracy and latency.

Usage:
    uv run python -m src.evaluation --help
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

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

    OCR text is cached on disk (keyed by file content hash) so repeated runs only
    pay for the extraction stage.
    """
    from src.parsers import InvoiceParser

    parser = InvoiceParser()
    if ocr_cache:
        ocr_cache.mkdir(parents=True, exist_ok=True)

    def predict(path: Path):
        timings: dict[str, float] = {}
        try:
            cache_file = None
            text = None
            if ocr_cache:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
                cache_file = ocr_cache / f"{path.stem}-{digest}.txt"
                if cache_file.exists():
                    text = cache_file.read_text(encoding="utf-8")
                    timings["ocr_s"] = 0.0
            if text is None:
                t0 = time.perf_counter()
                text = parser.ocr.extract_text(path)
                timings["ocr_s"] = time.perf_counter() - t0
                if cache_file:
                    cache_file.write_text(text, encoding="utf-8")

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


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate the invoice pipeline on labeled samples"
    )
    ap.add_argument("--root", type=Path, default=Path("."), help="Base dir for label file paths")
    ap.add_argument("--ground-truth", type=Path, default=Path("eval/ground_truth"))
    ap.add_argument("--ocr-cache", type=Path, default=Path("eval/.ocr_cache"))
    ap.add_argument("--output", type=Path, default=None, help="Write full JSON report here")
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N documents")
    args = ap.parse_args(argv)

    labels = load_ground_truth(args.ground_truth)[: args.limit]
    _, report = run_evaluation(labels, build_pipeline_predictor(args.ocr_cache), args.root)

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
