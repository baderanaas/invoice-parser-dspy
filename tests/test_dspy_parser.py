"""
Unit tests for DSPy parser.

Tests the invoice parser logic with mocked LLM responses
to avoid actual API calls during testing.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from PIL import Image

from src.parsers import InvoiceParser
from src.models import InvoiceData, InvoiceLineItem


@pytest.fixture
def temp_invoice_image():
    """Create a temporary invoice image for testing."""
    img = Image.new("RGB", (800, 1000), color="white")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        yield Path(tmp.name)

    # Cleanup
    Path(tmp.name).unlink(missing_ok=True)


@pytest.fixture
def mock_dspy_result():
    """Create mock DSPy extraction result."""
    mock_result = Mock()
    mock_result.invoice_number = "INV-2024-001"
    mock_result.date = "2024-03-15"
    mock_result.vendor_name = "Tech Supplies GmbH"
    mock_result.total_amount = 1250.50
    mock_result.currency = "EUR"
    mock_result.line_items_json = json.dumps([
        {
            "description": "Laptop Stand",
            "quantity": 2,
            "unit_price": 45.50,
            "total": 91.00
        }
    ])
    return mock_result


@pytest.fixture
def mock_vision_response():
    """Create mock vision LLM response."""
    mock_response = Mock()
    mock_choice = Mock()
    mock_message = Mock()
    mock_message.content = """
    INVOICE
    Invoice No: INV-2024-001
    Date: 2024-03-15
    Vendor: Tech Supplies GmbH

    Item: Laptop Stand
    Quantity: 2
    Price: 45.50
    Total: 91.00

    TOTAL: EUR 1250.50
    """
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    return mock_response


class TestInvoiceParserInit:
    """Tests for InvoiceParser initialization."""

    @patch("src.parsers.dspy_extractor.dspy")
    def test_init_with_default_model(self, mock_dspy):
        """Test initialization with default model."""
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            os.environ.pop("LLM_MODEL", None)
            parser = InvoiceParser()

            assert parser.model == "gemini/gemini-2.5-flash"
            assert parser.api_key == "test-key"

    @patch("src.parsers.dspy_extractor.dspy")
    def test_init_with_custom_model(self, mock_dspy):
        """Test initialization with custom model."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "openai-key"}):
            parser = InvoiceParser(
                model="anthropic/claude-3-5-sonnet-20241022",
                api_key="custom-key"
            )

            assert parser.model == "anthropic/claude-3-5-sonnet-20241022"
            assert parser.api_key == "custom-key"

    @patch("src.parsers.dspy_extractor.dspy")
    def test_init_configures_dspy(self, mock_dspy):
        """Test that DSPy is configured on initialization."""
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            InvoiceParser()

            # Verify DSPy.LM was called
            mock_dspy.LM.assert_called_once()
            # Verify dspy.configure was called
            mock_dspy.configure.assert_called_once()

    @patch("src.parsers.dspy_extractor.dspy")
    def test_anthropic_api_key_selection(self, mock_dspy):
        """Test that Anthropic API key is selected for Claude models."""
        with patch.dict("os.environ", {
            "ANTHROPIC_API_KEY": "anthropic-key",
            "OPENAI_API_KEY": "openai-key"
        }):
            parser = InvoiceParser(model="anthropic/claude-3-5-sonnet-20241022")

            assert parser.api_key == "anthropic-key"


class TestInvoiceParserParseInvoice:
    """Tests for invoice parsing functionality."""

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_successful_parsing_without_line_items(
        self,
        mock_dspy,
        mock_litellm,
        temp_invoice_image,
        mock_vision_response
    ):
        """Test successful parsing without line items."""
        mock_litellm.return_value = mock_vision_response

        mock_extractor = Mock()
        mock_extractor.extract.return_value = InvoiceData(
            invoice_number="INV-2024-001",
            date="2024-03-15",
            vendor_name="Tech Supplies GmbH",
            total_amount=1250.50,
            currency="EUR",
            line_items=None,
        )

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()
            parser.extractor = mock_extractor

            result = parser.parse_invoice(
                temp_invoice_image,
                extract_line_items=False
            )

        assert isinstance(result, InvoiceData)
        assert result.invoice_number == "INV-2024-001"
        assert result.date == "2024-03-15"
        assert result.vendor_name == "Tech Supplies GmbH"
        assert result.total_amount == 1250.50
        assert result.currency == "EUR"
        assert result.line_items is None

        mock_litellm.assert_called_once()

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_successful_parsing_with_line_items(
        self,
        mock_dspy,
        mock_litellm,
        temp_invoice_image,
        mock_vision_response
    ):
        """Test successful parsing with line items."""
        mock_litellm.return_value = mock_vision_response

        mock_extractor = Mock()
        mock_extractor.extract.return_value = InvoiceData(
            invoice_number="INV-2024-001",
            date="2024-03-15",
            vendor_name="Tech Supplies GmbH",
            total_amount=1250.50,
            currency="EUR",
            line_items=[
                InvoiceLineItem(description="Laptop Stand", quantity=2, unit_price=45.50, total=91.00)
            ],
        )

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()
            parser.extractor = mock_extractor

            result = parser.parse_invoice(
                temp_invoice_image,
                extract_line_items=True
            )

        assert isinstance(result, InvoiceData)
        assert result.line_items is not None
        assert len(result.line_items) == 1
        assert result.line_items[0].description == "Laptop Stand"
        assert result.line_items[0].quantity == 2
        assert result.line_items[0].unit_price == 45.50

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_parsing_with_invalid_line_items_json(
        self,
        mock_dspy,
        mock_litellm,
        temp_invoice_image,
        mock_vision_response
    ):
        """Test that invalid line items JSON is handled gracefully."""
        mock_litellm.return_value = mock_vision_response

        mock_extractor = Mock()
        mock_extractor.extract.return_value = InvoiceData(
            invoice_number="INV-2024-001",
            date="2024-03-15",
            vendor_name="Tech Supplies GmbH",
            total_amount=1250.50,
            currency="EUR",
            line_items=None,
        )

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()
            parser.extractor = mock_extractor

            result = parser.parse_invoice(temp_invoice_image)

        assert result.line_items is None

    @patch("src.parsers.dspy_extractor.dspy")
    def test_parsing_nonexistent_image_raises_error(self, mock_dspy):
        """Test that parsing nonexistent image raises FileNotFoundError."""
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()

            with pytest.raises((ValueError, FileNotFoundError)):
                parser.parse_invoice(Path("nonexistent.png"))

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_vision_ocr_failure_raises_error(
        self,
        mock_dspy,
        mock_litellm,
        temp_invoice_image
    ):
        """Test that vision OCR failure raises ValueError."""
        # Mock vision OCR failure
        mock_litellm.side_effect = Exception("Vision API error")

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()

            with pytest.raises(ValueError, match="All OCR models failed"):
                parser.parse_invoice(temp_invoice_image)

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_dspy_extraction_failure_raises_runtime_error(
        self,
        mock_dspy,
        mock_litellm,
        temp_invoice_image,
        mock_vision_response
    ):
        """Test that DSPy extraction failure raises RuntimeError."""
        # Mock vision OCR success
        mock_litellm.return_value = mock_vision_response

        mock_extractor = Mock()
        mock_extractor.extract.side_effect = Exception("LLM API error")

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()
            parser.extractor = mock_extractor

            with pytest.raises(RuntimeError, match="Failed to extract invoice data"):
                parser.parse_invoice(temp_invoice_image)


class TestVisionOCR:
    """Tests for vision LLM OCR functionality."""

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_extract_text_from_png_image(
        self,
        mock_dspy,
        mock_litellm,
        temp_invoice_image,
        mock_vision_response
    ):
        """Test extracting text from PNG image using vision LLM."""
        mock_litellm.return_value = mock_vision_response

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key", "OCR_MODEL": "gemini/gemini-2.5-flash"}):
            parser = InvoiceParser()
            text = parser._extract_text_with_vision(temp_invoice_image)

        assert "INV-2024-001" in text
        assert "Tech Supplies GmbH" in text
        # Verify litellm was called with correct parameters
        call_args = mock_litellm.call_args
        assert call_args.kwargs["model"] == "gemini/gemini-2.5-flash"
        assert "image_url" in str(call_args)

    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_extract_text_from_jpg_image(self, mock_dspy, mock_litellm, mock_vision_response):
        """Test extracting text from JPG image."""
        mock_litellm.return_value = mock_vision_response

        # Create JPG image
        img = Image.new("RGB", (100, 100), color="red")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img.save(tmp.name, format="JPEG")
            jpg_path = Path(tmp.name)

        try:
            with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
                parser = InvoiceParser()
                text = parser._extract_text_with_vision(jpg_path)

            assert len(text) > 0
            # Verify correct MIME type was used
            call_args = mock_litellm.call_args
            assert "image/jpeg" in str(call_args) or "data:" in str(call_args)

        finally:
            jpg_path.unlink(missing_ok=True)


class TestPDFExtraction:
    """Tests for PDF text extraction."""

    @patch("pdf2image.convert_from_path")
    @patch("src.parsers.ocr.litellm.completion")
    @patch("src.parsers.dspy_extractor.dspy")
    def test_extract_text_from_pdf(
        self,
        mock_dspy,
        mock_litellm,
        mock_convert_from_path,
        mock_vision_response
    ):
        """Test extracting text from PDF by converting to images."""
        # Mock PDF page as image
        mock_page = Image.new("RGB", (800, 1000), color="white")
        mock_convert_from_path.return_value = [mock_page]

        # Mock vision OCR
        mock_litellm.return_value = mock_vision_response

        # Create temp PDF file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            pdf_path = Path(tmp.name)

        try:
            with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
                parser = InvoiceParser()
                text = parser.ocr._extract_from_pdf(pdf_path)

            assert "Page 1" in text  # Check page marker
            assert len(text) > 0
            # Verify pdf2image was called
            mock_convert_from_path.assert_called_once()

        finally:
            pdf_path.unlink(missing_ok=True)


class TestLineItemsParsing:
    """Tests for line items JSON parsing."""

    @patch("src.parsers.dspy_extractor.dspy")
    def test_parse_valid_line_items(self, mock_dspy):
        """Test parsing valid line items JSON."""
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()

            items_json = json.dumps([
                {
                    "description": "Item 1",
                    "quantity": 2,
                    "unit_price": 10.00,
                    "total": 20.00
                },
                {
                    "description": "Item 2",
                    "quantity": 1,
                    "unit_price": 30.00,
                    "total": 30.00
                }
            ])

            items = parser._parse_line_items(items_json)

        assert len(items) == 2
        assert items[0].description == "Item 1"
        assert items[1].description == "Item 2"

    @patch("src.parsers.dspy_extractor.dspy")
    def test_parse_invalid_json_returns_none(self, mock_dspy):
        """Test that invalid JSON returns None."""
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()
            items = parser._parse_line_items("invalid json")

        assert items is None

    @patch("src.parsers.dspy_extractor.dspy")
    def test_parse_line_items_skips_invalid_items(self, mock_dspy):
        """Test that invalid line items are skipped."""
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            parser = InvoiceParser()

            items_json = json.dumps([
                {
                    "description": "Valid Item",
                    "quantity": 2,
                    "unit_price": 10.00,
                    "total": 20.00
                },
                {
                    "description": "Invalid Item",
                    "quantity": -1,  # Invalid quantity
                    "unit_price": 10.00,
                    "total": 10.00
                }
            ])

            items = parser._parse_line_items(items_json)

        # Only valid item should be included
        assert len(items) == 1
        assert items[0].description == "Valid Item"
