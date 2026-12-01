"""
Vision-based OCR for invoice text extraction.

Uses a configurable primary vision model with an optional fallback.
Set OCR_MODEL and OCR_FALLBACK_MODEL environment variables to control which models are used.
Defaults: primary=gemini/gemini-2.5-flash, fallback=gemini/gemini-3.5-flash.
"""

import base64
import logging
import os
import tempfile
from pathlib import Path

import litellm

logger = logging.getLogger(__name__)

# Phrases that indicate the vision model refused to extract text rather than transcribing it
_REFUSAL_PATTERNS = (
    "i'm unable to",
    "i am unable to",
    "i cannot",
    "i can't",
    "unable to transcribe",
    "unable to extract",
    "unable to read",
    "i'm not able to",
    "i am not able to",
)

# OCR prompt for invoice text extraction
OCR_PROMPT = (
    "Extract ALL text from this invoice document exactly as it appears. "
    "Preserve the layout, numbers, dates, amounts, and line items. "
    "Do not summarize or interpret — just transcribe the text faithfully."
)


def _is_refusal(text: str) -> bool:
    """Return True if the model response looks like a refusal rather than extracted text."""
    sample = text[:300].lower()
    return any(pattern in sample for pattern in _REFUSAL_PATTERNS)


def _get_api_key(model: str) -> str | None:
    """Resolve the appropriate API key env var for the given model."""
    model_lower = model.lower()
    if "gemini" in model_lower:
        return os.getenv("GEMINI_API_KEY")
    if "openai" in model_lower:
        return os.getenv("OPENAI_API_KEY")
    if "anthropic" in model_lower or "claude" in model_lower:
        return os.getenv("ANTHROPIC_API_KEY")
    return None


class VisionOCR:
    """
    Vision-based OCR with a primary model and an optional fallback.

    Configure via environment variables:
        OCR_MODEL          Primary vision model (default: gemini/gemini-2.5-flash)
        OCR_FALLBACK_MODEL Fallback if primary refuses (default: gemini/gemini-3.5-flash)
    """

    def __init__(self):
        self.primary_model = os.getenv("OCR_MODEL", "gemini/gemini-2.5-flash")
        self.fallback_model = os.getenv("OCR_FALLBACK_MODEL", "gemini/gemini-3.5-flash")
        self.fallback_used = False

    def extract_text(self, file_path: Path) -> str:
        """
        Extract text from an invoice file.

        Supports images (PNG, JPG, etc.) and PDFs.
        PDFs are converted to images first.

        Args:
            file_path: Path to the invoice file

        Returns:
            Extracted text string

        Raises:
            ValueError: If text extraction fails on all available models

        After the call, ``fallback_used`` is True if any page was read by the
        fallback model instead of the primary one.
        """
        self.fallback_used = False
        if file_path.suffix.lower() == ".pdf":
            return self._extract_from_pdf(file_path)

        return self._extract_from_image(file_path)

    def _call_vision_model(self, model: str, data_uri: str, image_name: str) -> str:
        """
        Call a single vision model and return extracted text.

        Raises:
            ValueError: If the model refuses or the API call fails
        """
        kwargs = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "max_tokens": 4096,
        }
        api_key = _get_api_key(model)
        if api_key:
            kwargs["api_key"] = api_key

        response = litellm.completion(**kwargs)
        extracted = response.choices[0].message.content

        if _is_refusal(extracted):
            raise ValueError(
                f"Vision model '{model}' refused to extract text from {image_name!r}. "
                f"Response: {extracted[:200]!r}"
            )

        return extracted

    def _extract_from_image(self, image_path: Path) -> str:
        """
        Extract text from an invoice image using the configured vision model(s).

        Tries the primary model first. If it refuses, falls back to the fallback model.

        Args:
            image_path: Path to the invoice image

        Returns:
            Raw text extracted from the image

        Raises:
            ValueError: If all models fail or refuse
        """
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        ext = image_path.suffix.lower()
        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime_type = mime_types.get(ext, "image/png")
        data_uri = f"data:{mime_type};base64,{image_data}"

        try:
            logger.info(f"OCR: trying primary model '{self.primary_model}' for {image_path.name}")
            return self._call_vision_model(self.primary_model, data_uri, image_path.name)
        except Exception as primary_error:
            if not self.fallback_model:
                raise ValueError(f"Vision OCR failed for {image_path}: {primary_error}") from primary_error

            logger.warning(
                f"Primary OCR model '{self.primary_model}' failed for {image_path.name}: {primary_error}. "
                f"Trying fallback model '{self.fallback_model}'..."
            )
            try:
                text = self._call_vision_model(self.fallback_model, data_uri, image_path.name)
                self.fallback_used = True
                return text
            except Exception as fallback_error:
                raise ValueError(
                    f"All OCR models failed for {image_path.name}. "
                    f"Primary ({self.primary_model}): {primary_error}. "
                    f"Fallback ({self.fallback_model}): {fallback_error}."
                ) from fallback_error

    def _extract_from_pdf(self, pdf_path: Path) -> str:
        """
        Extract text from a PDF by converting pages to images first.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text from all pages
        """
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(pdf_path, dpi=200)

            all_text = []
            for page_num, page_img in enumerate(images, 1):
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
                    page_img.save(tmp_file.name, "PNG")
                    temp_path = Path(tmp_file.name)

                try:
                    page_text = self._extract_from_image(temp_path)
                    all_text.append(f"--- Page {page_num} ---\n{page_text}")
                finally:
                    if temp_path.exists():
                        temp_path.unlink()

            return "\n\n".join(all_text)

        except Exception as e:
            raise ValueError(f"Failed to extract text from PDF {pdf_path}: {e}") from e
