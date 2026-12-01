"""Caching helpers shared by the evaluation and optimization CLIs."""

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def model_slug(model: str) -> str:
    """Filesystem-safe name for a model id, e.g. 'gemini/gemini-2.5-flash' -> 'gemini-gemini-2.5-flash'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(model)).strip("-")


def ocr_cache_file(path: Path, cache_root: Path, ocr: Any) -> Path:
    """Cache file for ``path``, keyed by OCR model AND file content.

    Switching ``OCR_MODEL`` therefore never serves text produced by another model.
    """
    cache_dir = cache_root / model_slug(ocr.primary_model)
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return cache_dir / f"{path.stem}-{digest}.txt"


def get_ocr_text(path: Path, cache_root: Path, ocr: Any = None) -> str:
    """Return OCR text for ``path`` from the on-disk cache, running OCR on a miss."""
    if ocr is None:
        from src.parsers.ocr import VisionOCR

        ocr = VisionOCR()
    cache_file = ocr_cache_file(path, cache_root, ocr)
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    text = ocr.extract_text(path)
    if getattr(ocr, "fallback_used", False) is True:
        logger.warning(
            "Not caching OCR text for %s: it came from the fallback model, not %s",
            path.name,
            ocr.primary_model,
        )
        return text
    cache_file.write_text(text, encoding="utf-8")
    return text


def disable_lm_cache() -> None:
    """Turn off DSPy's LM response cache so repeated runs are independent samples."""
    import dspy

    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
