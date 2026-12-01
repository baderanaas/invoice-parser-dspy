"""
DSPy-based structured extraction from invoice text.

Uses DSPy Signatures and ChainOfThought for extracting structured data.
"""

import json
import logging
import os
import re
from datetime import date
from typing import Literal, Optional

import dspy

from src.models import InvoiceData, InvoiceLineItem, totals_mismatch
from src.parsers.normalize import resolve_date_order

logger = logging.getLogger(__name__)

DocumentType = Literal[
    "invoice", "order_confirmation", "delivery_note", "credit_note", "other"
]


def _env_int(name: str, default: int, minimum: int) -> int:
    """Integer setting from the environment; invalid or too-small values fall back to ``default``."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(f"{name}={raw!r} is not an integer; using {default}")
        return default
    if value < minimum:
        logger.warning(f"{name}={value} is below {minimum}; using {default}")
        return default
    return value


def _to_iso_date(value: str) -> str:
    """Return ``value`` if it is a valid YYYY-MM-DD date, else raise ValueError.

    Used for OPTIONAL date fields: ``parse_optional`` turns the error into ``None`` so a
    free-text date like 'August 2025' drops that one field instead of failing the document.
    """
    text = str(value).strip()
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            raise ValueError("not YYYY-MM-DD")
        date.fromisoformat(text)
    except ValueError:
        logger.warning(f"Dropping optional date that is not YYYY-MM-DD: {value!r}")
        raise ValueError(f"invalid ISO date: {value!r}") from None
    return text


class InvoiceExtraction(dspy.Signature):
    """
    Extract structured invoice information from OCR-extracted invoice text.

    This is a DSPy Signature - a declarative specification of the task.
    DSPy will automatically generate appropriate prompts based on this signature.

    CRITICAL REQUIREMENTS:
    - All required fields (invoice_number, date, vendor_name, total_amount, currency) MUST be extracted
    - NEVER return: empty strings, 'null', 'N/A', 'n/a', 'NA', 'Unknown', 'UNKNOWN', or placeholder text
    - If a value is unclear or ambiguous, make your best interpretation from the available text
    - Every invoice/document HAS these required fields - find them in the text
    - For document numbers: extract the alphanumeric identifier that appears after document type labels
    - For dates: convert any date format to YYYY-MM-DD
    - For currency: identify from symbols (€=EUR, $=USD, £=GBP) or explicit codes
    """

    invoice_text: str = dspy.InputField(
        desc="OCR-extracted text from an invoice document"
    )
    extract_line_items: bool = dspy.InputField(
        desc="Whether to extract individual line items from the invoice"
    )

    # Core required fields
    invoice_number: str = dspy.OutputField(
        desc="REQUIRED: The unique document number (alphanumeric, may include dashes/slashes). Look in the document header/top section. Extract ONLY the identifier, NOT the label text. Examples: 'Auftragsbestätigung VKAU10-2434' → extract 'VKAU10-2434' | 'Invoice #697312' → extract '697312' | 'Rechnung Nr. 12345' → extract '12345' | 'Order Confirmation AU312' → extract 'AU312'. CRITICAL: You MUST extract a valid document number from the text. DO NOT return 'N/A', 'null', 'Unknown', or empty string. Every document has a number - find it!"
    )
    date: str = dspy.OutputField(
        desc="Invoice/document date in YYYY-MM-DD format. Look for 'Date', 'Datum', 'Rechnungsdatum', 'Invoice Date'. Convert any date format to YYYY-MM-DD. For numeric dates like 12/02/2022 decide the order from the whole document: if any date in it has a first part above 12 (e.g. 23/02/2022) the order is day/month/year, and if any has a second part above 12 it is month/day/year. If nothing in the document settles it, assume day/month/year. This is REQUIRED - do NOT return N/A or null. Every invoice has a date."
    )
    vendor_name: str = dspy.OutputField(
        desc="Full name of the vendor or supplier company: the party that issued the document, identified by the letterhead, sender line, bank details and tax ID. It is never the recipient. This is REQUIRED - do NOT return empty or N/A."
    )
    total_amount: float = dspy.OutputField(
        desc="Total amount of the invoice as a number (use the final/gross total, not subtotals). Look for 'Total', 'Gesamtbetrag', 'Rechnungsbetrag'. This is REQUIRED - do NOT return N/A or 0."
    )
    currency: str = dspy.OutputField(
        desc="Three-letter currency code (e.g., EUR, USD, GBP). Look for currency symbols (€, $, £) or explicit codes. If you see € or EUR anywhere, return 'EUR'. If you see $ or USD, return 'USD'. This is REQUIRED - do NOT return N/A."
    )
    line_items_json: Optional[str] = dspy.OutputField(
        desc="JSON array of line items with fields: description, quantity, unit_price, total, item_code (SKU/material number), unit (unit of measure like 'Stk', 'STD', 'pieces'). Return 'null' if not requested or unavailable."
    )

    # Document metadata (optional)
    document_type: DocumentType = dspy.OutputField(
        desc="Type of document, always in English: 'invoice' (Rechnung), 'order_confirmation' (Auftragsbestätigung), 'delivery_note' (Lieferschein), 'credit_note' (Gutschrift), or 'other' if it is none of these."
    )
    service_date: Optional[str] = dspy.OutputField(
        desc="Service or performance date in YYYY-MM-DD format (look for 'Leistungsdatum', 'Service Date', 'Performance Date'). Often different from invoice date. Return 'null' if not found."
    )
    due_date: Optional[str] = dspy.OutputField(
        desc="Payment due date in YYYY-MM-DD format (look for 'Fälligkeitsdatum', 'Due Date', 'Zahlbar bis'). Return 'null' if not found."
    )
    delivery_date: Optional[str] = dspy.OutputField(
        desc="Delivery date in YYYY-MM-DD format (look for 'Lieferdatum', 'Liefertermin', 'Delivery Date'). When goods/services will be delivered. Return 'null' if not found."
    )
    contact_person: Optional[str] = dspy.OutputField(
        desc="Contact person name and details (look for 'Ansprechpartner', 'Sachbearbeiter', 'Contact'). Return 'null' if not found."
    )

    # Customer/Recipient information (optional)
    customer_name: Optional[str] = dspy.OutputField(
        desc="Name of the customer: the party the document is addressed to (the recipient address block, 'Bill To', 'Kunde', 'Lieferanschrift'). It is never the issuer. Return 'null' if not found."
    )
    customer_address: Optional[str] = dspy.OutputField(
        desc="Full address of the customer or bill-to party. Return 'null' if not found."
    )

    # Vendor details (optional)
    vendor_address: Optional[str] = dspy.OutputField(
        desc="Full address of the vendor/supplier. Return 'null' if not found."
    )
    vendor_tax_id: Optional[str] = dspy.OutputField(
        desc="Vendor's tax ID, VAT number, or tax identification number. Return 'null' if not found."
    )

    # Purchase order and reference numbers (optional)
    po_number: Optional[str] = dspy.OutputField(
        desc="Purchase order number (look for 'PO', 'PO Number', 'Bestellnummer', etc.). Return 'null' if not found."
    )
    supplier_number: Optional[str] = dspy.OutputField(
        desc="Supplier or vendor number in the customer's system (look for 'Supplier Number', 'Lieferantennummer', etc.). Return 'null' if not found."
    )
    reference_number: Optional[str] = dspy.OutputField(
        desc="Additional reference number like project code, matter number, or client reference (look for 'Reference', 'Ref', 'TREF', 'Client Reference', etc.). Different from invoice number and PO number. Return 'null' if not found."
    )

    # Tax breakdown (optional)
    subtotal: Optional[float] = dspy.OutputField(
        desc="Pre-tax net amount: the total before tax is added (look for 'Subtotal', 'Nettobetrag', 'Net Amount', 'Zwischensumme', 'Gesamtbetrag ohne MwSt', 'excl. VAT'). Return 'null' if the document shows no pre-tax total."
    )
    tax_rate: Optional[float] = dspy.OutputField(
        desc="Tax/VAT rate as a percentage number (e.g., 19.0 for 19%, NOT 0.19). Return 'null' if not found."
    )
    tax_amount: Optional[float] = dspy.OutputField(
        desc="Tax/VAT amount in currency (look for 'Tax', 'VAT', 'MwSt', etc.). Return 'null' if not found."
    )

    # Payment and delivery terms (optional)
    payment_terms: Optional[str] = dspy.OutputField(
        desc="Payment terms or due date information (e.g., '30 days', 'net 14 days', 'Due: 2023-01-01'). Return 'null' if not found."
    )
    delivery_location: Optional[str] = dspy.OutputField(
        desc="Delivery or service location (look for 'Delivery Location', 'Ship To', 'Abladestelle', etc.). Return 'null' if not found."
    )


class InvoiceNumberExtraction(dspy.Signature):
    """
    Focused extraction: find ONLY the document/invoice number from the given text.

    The document number is the unique alphanumeric identifier assigned to this document.
    Look for patterns like: "Nr.", "No.", "Number", "#", "Nummer", "Rechnungsnummer",
    "Invoice No.", "Auftragsnummer", or any sequence that looks like a document identifier.

    Return ONLY the identifier value (e.g., '12345' or 'VKAU10-2434'), NOT the label.
    If no document number exists anywhere in the text, return 'NONE_FOUND'.
    """

    invoice_text: str = dspy.InputField(
        desc="Full text of the invoice document to search for a document number"
    )
    invoice_number: str = dspy.OutputField(
        desc=(
            "The unique document/invoice number. Extract ONLY the identifier value, not the label. "
            "Examples: 'Rechnung Nr. 12345' → '12345' | 'Invoice #INV-2024-001' → 'INV-2024-001' | "
            "'Auftragsbestätigung VKAU10-2434' → 'VKAU10-2434'. "
            "If genuinely no document number appears anywhere in the text, return 'NONE_FOUND'."
        )
    )


class DSPyExtractor:
    """
    DSPy-based structured data extractor.

    Uses ChainOfThought reasoning to extract structured invoice data from text.
    """

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        """
        Initialize the DSPy extractor.

        Args:
            model: LLM model identifier (e.g., "gemini/gemini-2.5-flash")
            api_key: API key for the LLM provider
        """
        self.model = model or os.getenv("LLM_MODEL", "gemini/gemini-3.5-flash-lite")
        self.api_key = self._get_api_key(api_key)
        self.max_retries = _env_int("EXTRACTION_RETRIES", default=2, minimum=0)

        self._configure_dspy()
        self.extractor = dspy.ChainOfThought(InvoiceExtraction)
        self._load_optimized_program()
        self._number_extractor = dspy.ChainOfThought(InvoiceNumberExtraction)

    def _load_optimized_program(self) -> None:
        """Load optimized demos/instructions if DSPY_PROGRAM_PATH points to a saved program."""
        path = os.getenv("DSPY_PROGRAM_PATH")
        if not path:
            return
        if not os.path.exists(path):
            logger.warning(f"DSPY_PROGRAM_PATH={path!r} not found; using unoptimized program")
            return
        try:
            self.extractor.load(path)
            logger.info(f"Loaded optimized DSPy program from {path}")
        except Exception as e:
            logger.warning(f"Failed to load optimized program {path!r}: {e}; using unoptimized program")

    def _get_api_key(self, api_key: Optional[str]) -> Optional[str]:
        """Get API key based on model type."""
        if api_key:
            return api_key

        if "gemini" in self.model.lower():
            return os.getenv("GEMINI_API_KEY")
        elif "openai" in self.model.lower():
            return os.getenv("OPENAI_API_KEY")
        elif "anthropic" in self.model.lower() or "claude" in self.model.lower():
            return os.getenv("ANTHROPIC_API_KEY")

        return None

    def _configure_dspy(self) -> None:
        """Configure DSPy with the specified language model."""
        try:
            lm_kwargs = {"model": self.model}

            if self.api_key:
                lm_kwargs["api_key"] = self.api_key

            if "ollama" in self.model.lower():
                ollama_base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
                lm_kwargs["api_base"] = ollama_base

            lm = dspy.LM(**lm_kwargs)
            dspy.configure(lm=lm)

        except Exception as e:
            raise RuntimeError(
                f"Failed to configure DSPy with model {self.model}: {e}"
            ) from e

    def _extract_invoice_number_fallback(self, invoice_text: str) -> str | None:
        """
        Focused retry for document number extraction when the primary extraction returns N/A.

        Uses a narrowed DSPy signature that concentrates solely on finding the document number.

        Returns:
            Cleaned document number string, or None if still undetectable.
        """
        _invalid = {"N/A", "n/a", "NA", "na", "null", "None", "NONE", "UNKNOWN", "unknown",
                    "Unknown", "NONE_FOUND", "", "N/A."}
        try:
            logger.info("Retrying invoice_number extraction with focused prompt...")
            result = self._number_extractor(invoice_text=invoice_text)
            number = result.invoice_number
            if isinstance(number, str):
                number = number.strip('"\'').strip()
            if not number or number in _invalid:
                logger.warning(f"Focused retry also returned invalid invoice_number: {repr(number)}")
                return None
            logger.info(f"Focused retry found invoice_number: {repr(number)}")
            return number
        except Exception as e:
            logger.warning(f"Focused invoice_number retry failed: {e}")
            return None

    def extract(self, invoice_text: str, extract_line_items: bool = True) -> InvoiceData:
        """
        Extract structured data from invoice text.

        If the extracted totals are inconsistent (total != subtotal + tax), the
        extraction is retried up to ``max_retries`` times with the problem fed back
        to the model. If it is still inconsistent, the data is returned with
        ``needs_review=True`` instead of being rejected.

        Args:
            invoice_text: Raw text from invoice (OCR output)
            extract_line_items: Whether to extract line items

        Returns:
            InvoiceData object with extracted information

        Raises:
            RuntimeError: If extraction fails
        """
        try:
            fields = self._extract_once(invoice_text, extract_line_items)
            problem = self._totals_problem(fields)
            for retry in range(1, self.max_retries + 1):
                if problem is None:
                    break
                logger.warning(f"Inconsistent totals, retry {retry}/{self.max_retries}: {problem}")
                fields = self._extract_once(invoice_text, extract_line_items, feedback=problem)
                problem = self._totals_problem(fields)

            if problem is None:
                return InvoiceData(**fields)
            logger.warning(f"Flagging document for review: {problem}")
            return InvoiceData(**fields, needs_review=True, review_reasons=[problem])
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to extract invoice data: {e}") from e

    @staticmethod
    def _totals_problem(fields: dict) -> Optional[str]:
        return totals_mismatch(fields["total_amount"], fields["subtotal"], fields["tax_amount"])

    def _extract_once(
        self, invoice_text: str, extract_line_items: bool, feedback: Optional[str] = None
    ) -> dict:
        """Run one extraction and return the parsed field values (not yet validated)."""
        try:
            logger.info(f"Extracting from text (length: {len(invoice_text)} chars)")
            logger.info(f"Invoice text preview (first 800 chars):\n{invoice_text[:800]}")

            model_input = invoice_text
            if feedback:
                model_input = (
                    f"{invoice_text}\n\n[Validation feedback on the previous extraction: "
                    f"{feedback}. Re-read the totals section and correct the amounts.]"
                )

            # Use DSPy to extract structured data
            result = self.extractor(
                invoice_text=model_input, extract_line_items=extract_line_items
            )

            # Debug logging for LLM response - log ALL required fields
            logger.info("LLM extraction results:")
            logger.info(f"  invoice_number: {repr(result.invoice_number)}")
            logger.info(f"  date: {repr(result.date)}")
            logger.info(f"  vendor_name: {repr(result.vendor_name)}")
            logger.info(f"  total_amount: {repr(result.total_amount)}")
            logger.info(f"  currency: {repr(result.currency)}")

            # Parse line items if provided
            line_items = None
            if (
                extract_line_items
                and result.line_items_json
                and result.line_items_json != "null"
            ):
                line_items = self._parse_line_items(result.line_items_json)

            # Helper function to handle "null" strings from LLM
            def parse_optional(value, convert_fn=None):
                """Convert LLM output to Python None if 'null' or empty."""
                if value is None or value == "null" or value == "" or value == '""':
                    return None
                # Strip quotes if LLM wrapped value in quotes
                if isinstance(value, str):
                    value = value.strip('"').strip("'").strip()
                    if value == "" or value == "null":
                        return None
                if convert_fn:
                    try:
                        return convert_fn(value)
                    except (ValueError, TypeError):
                        return None
                return value

            def parse_required(value, field_name="field", convert_fn=None):
                """Parse required field and raise error if missing/invalid."""
                original_value = value
                # Check for various forms of "not available" or empty values
                invalid_values = [
                    None, "null", "", '""',
                    "N/A", "n/a", "NA", "na", "N/A.",
                    "None", "NONE",
                    "UNKNOWN", "unknown", "Unknown",
                    "NOT_FOUND", "not_found", "Not Found", "NOT FOUND",
                    "Unavailable", "unavailable", "UNAVAILABLE",
                    "TBD", "tbd",
                    "NONE_FOUND",
                    "XXX",  # ISO 4217 "no currency" code
                ]
                if value in invalid_values:
                    raise ValueError(
                        f"Required field '{field_name}' is missing or invalid. "
                        f"LLM returned: {repr(original_value)}. "
                        f"This field is REQUIRED and must have a valid value from the document."
                    )
                # Strip quotes if LLM wrapped value in quotes
                if isinstance(value, str):
                    value = value.strip('"').strip("'").strip()
                    if value in invalid_values or value == "":
                        raise ValueError(
                            f"Required field '{field_name}' is missing or invalid after cleaning. "
                            f"LLM returned: {repr(original_value)}. "
                            f"This field is REQUIRED and must have a valid value from the document."
                        )
                if convert_fn:
                    try:
                        return convert_fn(value)
                    except (ValueError, TypeError) as e:
                        raise ValueError(
                            f"Invalid value for '{field_name}': {e}. "
                            f"LLM returned: {repr(original_value)}. "
                            f"Expected valid {field_name} from the document."
                        )
                return value

            # Attempt fallback for invoice_number before validation
            _invalid_set = {
                None, "null", "", '""',
                "N/A", "n/a", "NA", "na", "N/A.",
                "None", "NONE",
                "UNKNOWN", "unknown", "Unknown",
                "NOT_FOUND", "not_found", "Not Found", "NOT FOUND",
                "Unavailable", "unavailable", "UNAVAILABLE",
                "TBD", "tbd",
                "NONE_FOUND",
            }
            raw_number = result.invoice_number
            if not raw_number or (isinstance(raw_number, str) and raw_number.strip('"\'').strip() in _invalid_set):
                fallback = self._extract_invoice_number_fallback(invoice_text)
                if fallback:
                    raw_number = fallback

            # Validate total_amount before constructing the model
            total_amount = parse_required(result.total_amount, "total_amount", float)
            if total_amount <= 0:
                raise ValueError(
                    f"Required field 'total_amount' has invalid value: {total_amount}. "
                    f"LLM returned: {repr(result.total_amount)}. Must be > 0."
                )

            # Construct the validated Pydantic model with all fields
            return dict(
                # Core required fields
                invoice_number=parse_required(raw_number, "invoice_number"),
                date=resolve_date_order(parse_required(result.date, "date"), invoice_text),
                vendor_name=parse_required(result.vendor_name, "vendor_name"),
                total_amount=total_amount,
                currency=parse_required(result.currency, "currency"),
                line_items=line_items,
                # Document metadata
                document_type=parse_optional(result.document_type),
                service_date=resolve_date_order(
                    parse_optional(result.service_date, _to_iso_date), invoice_text
                ),
                due_date=resolve_date_order(
                    parse_optional(result.due_date, _to_iso_date), invoice_text
                ),
                delivery_date=resolve_date_order(
                    parse_optional(result.delivery_date, _to_iso_date), invoice_text
                ),
                contact_person=parse_optional(result.contact_person),
                # Customer information
                customer_name=parse_optional(result.customer_name),
                customer_address=parse_optional(result.customer_address),
                # Vendor details
                vendor_address=parse_optional(result.vendor_address),
                vendor_tax_id=parse_optional(result.vendor_tax_id),
                # Purchase order and reference numbers
                po_number=parse_optional(result.po_number),
                supplier_number=parse_optional(result.supplier_number),
                reference_number=parse_optional(result.reference_number),
                # Tax breakdown
                subtotal=parse_optional(result.subtotal, float),
                tax_rate=parse_optional(result.tax_rate, float),
                tax_amount=parse_optional(result.tax_amount, float),
                # Payment and delivery terms
                payment_terms=parse_optional(result.payment_terms),
                delivery_location=parse_optional(result.delivery_location),
            )

        except Exception as e:
            raise RuntimeError(f"Failed to extract invoice data: {e}") from e

    def _parse_line_items(self, line_items_json: str) -> list[InvoiceLineItem] | None:
        """
        Parse line items from JSON string to Pydantic models.

        Args:
            line_items_json: JSON string containing line items

        Returns:
            List of validated InvoiceLineItem objects, or None if parsing fails
        """
        try:
            items_data = json.loads(line_items_json)

            if not isinstance(items_data, list):
                return None

            # Validate each item with Pydantic
            line_items = []
            for item in items_data:
                try:
                    line_item = InvoiceLineItem(**item)
                    line_items.append(line_item)
                except Exception:
                    continue

            return line_items if line_items else None

        except json.JSONDecodeError:
            return None
