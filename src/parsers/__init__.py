"""
Invoice parser - main entry point.

Two-stage pipeline:
  1. Vision OCR extracts raw text from invoice images/PDFs
  2. DSPy extractor performs structured extraction on the text
"""

import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.models import InvoiceData
from src.parsers.dspy_extractor import DSPyExtractor
from src.parsers.ocr import VisionOCR

load_dotenv()

logger = logging.getLogger(__name__)


class InvoiceParser:
    """
    Main invoice parser combining OCR and structured extraction.

    Architecture:
      1. VisionOCR extracts text from images/PDFs
      2. DSPyExtractor performs structured data extraction
    """

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        """
        Initialize the invoice parser.

        Args:
            model: LLM model identifier for DSPy extraction (e.g., "gemini/gemini-2.5-flash")
            api_key: API key for the LLM provider
        """
        self.ocr = VisionOCR()
        self.extractor = DSPyExtractor(model=model, api_key=api_key)

        # Expose extractor attributes for backward compatibility with tests
        self.model = self.extractor.model
        self.api_key = self.extractor.api_key

    def parse_invoice(
        self, image_path: Path, extract_line_items: bool = True
    ) -> InvoiceData:
        """
        Parse an invoice file and extract structured data.

        Steps:
            1. Extract text from the file using Vision OCR
            2. Extract structured data using DSPy

        Args:
            image_path: Path to the invoice file (image or PDF)
            extract_line_items: Whether to extract individual line items

        Returns:
            InvoiceData object with extracted information

        Raises:
            ValueError: If OCR fails or no text extracted
            RuntimeError: If structured extraction fails
        """
        # Step 1: OCR - Extract text from the invoice
        invoice_text = self.ocr.extract_text(image_path)

        logger.info(
            "OCR extracted %d characters from %s",
            len(invoice_text),
            image_path.name,
        )

        if not invoice_text.strip():
            raise ValueError(
                f"Could not extract any text from {image_path.name}. "
                "Ensure the file is legible and contains text."
            )

        # Step 2: Structured extraction using DSPy
        try:
            invoice_data = self.extractor.extract(invoice_text, extract_line_items)
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to extract invoice data: {e}") from e

        return invoice_data

    # Expose internal methods for testing
    def _extract_text_with_vision(self, image_path: Path) -> str:
        """Forward to OCR for testing purposes."""
        return self.ocr._extract_from_image(image_path)

    def _parse_line_items(self, line_items_json: str):
        """Forward to extractor for testing purposes."""
        return self.extractor._parse_line_items(line_items_json)


# Expose main class at package level
__all__ = ["InvoiceParser"]
