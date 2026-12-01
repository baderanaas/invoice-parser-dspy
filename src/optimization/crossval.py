"""
K-fold cross-validation for comparing the baseline and an optimized program.

With ~12 labeled documents a single train/validation split is too noisy to trust.
Here every document is held out exactly once, so each document gets a *paired*
(baseline, optimized) score from a program that never trained on it.
"""

import random
import statistics
from typing import Any, Callable

import dspy

ScoreFn = Callable[[Any, dspy.Example], float]
CompileFn = Callable[[Any, list], Any]


def kfold_splits(
    examples: list[dspy.Example], k: int, seed: int = 0
) -> list[tuple[list[dspy.Example], list[dspy.Example]]]:
    """Deterministic k-fold split: ``k`` (train, held-out) pairs; each example held out once."""
    if not 2 <= k <= len(examples):
        raise ValueError(f"k must be in [2, {len(examples)}], got {k}")
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    folds = [shuffled[i::k] for i in range(k)]
    splits = []
    for i, held_out in enumerate(folds):
        train = [ex for j, fold in enumerate(folds) if j != i for ex in fold]
        splits.append((train, held_out))
    return splits


def cross_validate(
    baseline: Any,
    examples: list[dspy.Example],
    compile_fn: CompileFn,
    score_fn: ScoreFn,
    k: int = 4,
    seed: int = 0,
) -> list[dict]:
    """Return one ``{file, baseline, optimized, fold}`` row per document.

    The baseline is scored once per document; the optimized score always comes from
    the program compiled on the folds that exclude that document.
    """
    rows = []
    for fold, (train, held_out) in enumerate(kfold_splits(examples, k, seed)):
        optimized = compile_fn(baseline, train)
        for ex in held_out:
            rows.append(
                {
                    "file": ex.file,
                    "fold": fold,
                    "baseline": score_fn(baseline, ex),
                    "optimized": score_fn(optimized, ex),
                }
            )
    return rows


def summarize(rows: list[dict], tie_tolerance: float = 1e-9) -> dict:
    """Aggregate paired scores into mean scores and win/loss/tie counts."""
    if not rows:
        raise ValueError("no rows to summarize")
    diffs = [r["optimized"] - r["baseline"] for r in rows]
    return {
        "documents": len(rows),
        "baseline_mean": statistics.fmean(r["baseline"] for r in rows),
        "optimized_mean": statistics.fmean(r["optimized"] for r in rows),
        "mean_diff": statistics.fmean(diffs),
        "diff_stdev": statistics.stdev(diffs) if len(diffs) > 1 else 0.0,
        "wins": sum(d > tie_tolerance for d in diffs),
        "losses": sum(d < -tie_tolerance for d in diffs),
        "ties": sum(abs(d) <= tie_tolerance for d in diffs),
    }
