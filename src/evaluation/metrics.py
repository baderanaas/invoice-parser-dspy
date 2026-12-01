"""
Field-level comparison between extracted invoice data and ground truth.

Ground-truth semantics:
  - key absent  -> field is not scored
  - key = None  -> the field is expected to be empty
  - ``line_item_count`` is a synthetic key compared with ``len(line_items)``
"""

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional

NUMERIC_FIELDS = {"total_amount", "subtotal", "tax_rate", "tax_amount"}
FUZZY_FIELDS = {
    "vendor_name",
    "customer_name",
    "contact_person",
    "payment_terms",
    "delivery_location",
}
INTEGER_FIELDS = {"line_item_count"}
REQUIRED_FIELDS = ("invoice_number", "date", "vendor_name", "total_amount", "currency")

NUMERIC_TOLERANCE = 0.01
FUZZY_THRESHOLD = 0.85


def _norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", text).strip(" .,;:")


def _norm_id(value: Any) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value))).casefold()


def field_matches(name: str, expected: Any, actual: Any) -> bool:
    """Return True if ``actual`` is an acceptable value for ``expected``."""
    if expected is None:
        return actual is None
    if actual is None:
        return False
    if name in INTEGER_FIELDS:
        return int(expected) == int(actual)
    if name in NUMERIC_FIELDS:
        try:
            return abs(float(expected) - float(actual)) <= NUMERIC_TOLERANCE
        except (TypeError, ValueError):
            return False
    if name in FUZZY_FIELDS:
        a, b = _norm_text(expected), _norm_text(actual)
        return a == b or SequenceMatcher(None, a, b).ratio() >= FUZZY_THRESHOLD
    return _norm_id(expected) == _norm_id(actual)


def flatten_prediction(data: Optional[dict]) -> dict:
    """Turn an ``InvoiceData.model_dump()`` into the comparable flat dict."""
    if data is None:
        return {}
    flat = dict(data)
    items = flat.pop("line_items", None)
    flat["line_item_count"] = len(items) if items else 0
    return flat


@dataclass
class DocumentScore:
    """Per-document comparison result."""

    name: str
    fields: dict[str, bool] = field(default_factory=dict)
    errors: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def n_scored(self) -> int:
        return len(self.fields)

    @property
    def n_correct(self) -> int:
        return sum(self.fields.values())

    @property
    def exact_match(self) -> bool:
        return bool(self.fields) and all(self.fields.values())

    @property
    def required_ok(self) -> bool:
        req = [self.fields[f] for f in REQUIRED_FIELDS if f in self.fields]
        return bool(req) and all(req)


def score_document(
    name: str, expected: dict, predicted: Optional[dict]
) -> DocumentScore:
    """Compare one prediction (``None`` if the pipeline failed) with its labels."""
    flat = flatten_prediction(predicted)
    score = DocumentScore(name=name)
    for key, exp in expected.items():
        act = flat.get(key)
        ok = predicted is not None and field_matches(key, exp, act)
        score.fields[key] = ok
        if not ok:
            score.errors[key] = (exp, act)
    return score


def aggregate(scores: list[DocumentScore]) -> dict:
    """Aggregate document scores into a summary report."""
    per_field: dict[str, list[bool]] = {}
    for s in scores:
        for key, ok in s.fields.items():
            per_field.setdefault(key, []).append(ok)

    total_scored = sum(s.n_scored for s in scores)
    total_correct = sum(s.n_correct for s in scores)
    n = len(scores)
    return {
        "documents": n,
        "field_accuracy": (total_correct / total_scored) if total_scored else 0.0,
        "document_exact_match": sum(s.exact_match for s in scores) / n if n else 0.0,
        "required_fields_ok": sum(s.required_ok for s in scores) / n if n else 0.0,
        "per_field": {
            key: {"accuracy": sum(v) / len(v), "n": len(v)}
            for key, v in sorted(per_field.items())
        },
    }
