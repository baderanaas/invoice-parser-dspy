"""
Pydantic models for invoice data validation.

These models define the strict schema for invoice parsing results,
ensuring deterministic output from the LLM-based extraction.
"""

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

TOTALS_ROUNDING_TOLERANCE = 0.02


def totals_mismatch(
    total_amount: Optional[float],
    subtotal: Optional[float],
    tax_amount: Optional[float],
) -> Optional[str]:
    """Describe why ``total_amount != subtotal + tax_amount``, or None if consistent or not checkable."""
    if total_amount is None or subtotal is None or tax_amount is None:
        return None
    expected = subtotal + tax_amount
    if abs(total_amount - expected) <= TOTALS_ROUNDING_TOLERANCE:
        return None
    return (
        f"total_amount ({total_amount}) does not match "
        f"subtotal ({subtotal}) + tax_amount ({tax_amount}) = {round(expected, 2)}"
    )


class InvoiceLineItem(BaseModel):
    """A single line item from an invoice."""

    description: str = Field(
        ...,
        description="Description of the product or service",
        min_length=1,
    )
    quantity: float = Field(
        ...,
        description="Quantity of items",
        gt=0,
    )
    unit_price: float = Field(
        ...,
        description="Price per unit",
        ge=0,
    )
    total: float = Field(
        ...,
        description="Total price for this line item",
        ge=0,
    )
    item_code: Optional[str] = Field(
        default=None,
        description="SKU, material number, or product code",
    )
    unit: Optional[str] = Field(
        default=None,
        description="Unit of measure (e.g., 'Stk', 'STD', 'kg', 'pieces')",
    )

    @field_validator("total")
    @classmethod
    def validate_total(cls, v: float, info) -> float:
        """Validate that total matches quantity * unit_price (with tolerance)."""
        if "quantity" in info.data and "unit_price" in info.data:
            expected = info.data["quantity"] * info.data["unit_price"]
            if abs(v - expected) > 0.01:
                return round(expected, 2)
        return v


class InvoiceData(BaseModel):
    """Complete structured invoice data."""

    invoice_number: str = Field(
        ...,
        description="Unique invoice identifier",
        min_length=1,
    )
    date: str = Field(
        ...,
        description="Invoice date in YYYY-MM-DD format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    vendor_name: str = Field(
        ...,
        description="Name of the vendor/supplier",
        min_length=1,
    )
    total_amount: float = Field(
        ...,
        description="Total invoice amount",
        ge=0,
    )
    currency: str = Field(
        default="EUR",
        description="Currency code (ISO 4217)",
        pattern=r"^[A-Z]{3}$",
    )
    line_items: Optional[list[InvoiceLineItem]] = Field(
        default=None,
        description="Individual line items (optional)",
    )

    # Document metadata
    document_type: Optional[str] = Field(
        default=None,
        description="Type of document (e.g., 'invoice', 'order_confirmation', 'delivery_note', 'credit_note')",
    )
    service_date: Optional[str] = Field(
        default=None,
        description="Service or performance date in YYYY-MM-DD format (often different from invoice date)",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    due_date: Optional[str] = Field(
        default=None,
        description="Payment due date in YYYY-MM-DD format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    delivery_date: Optional[str] = Field(
        default=None,
        description="Delivery date in YYYY-MM-DD format (when goods/services will be delivered)",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    contact_person: Optional[str] = Field(
        default=None,
        description="Contact person name and details for questions about this document",
    )

    # Customer/Recipient information
    customer_name: Optional[str] = Field(
        default=None,
        description="Name of the customer/recipient",
    )
    customer_address: Optional[str] = Field(
        default=None,
        description="Full address of the customer/recipient",
    )

    # Vendor details
    vendor_address: Optional[str] = Field(
        default=None,
        description="Full address of the vendor/supplier",
    )
    vendor_tax_id: Optional[str] = Field(
        default=None,
        description="Vendor's tax ID or VAT number",
    )

    # Purchase order and reference numbers
    po_number: Optional[str] = Field(
        default=None,
        description="Purchase order number for matching to procurement systems",
    )
    supplier_number: Optional[str] = Field(
        default=None,
        description="Supplier/vendor number in customer's system",
    )
    reference_number: Optional[str] = Field(
        default=None,
        description="Additional reference number (e.g., project code, matter number, client reference)",
    )

    # Tax breakdown
    subtotal: Optional[float] = Field(
        default=None,
        description="Pre-tax subtotal amount",
        ge=0,
    )
    tax_rate: Optional[float] = Field(
        default=None,
        description="Tax/VAT rate as percentage (e.g., 19.0 for 19%)",
        ge=0,
        le=100,
    )
    tax_amount: Optional[float] = Field(
        default=None,
        description="Tax/VAT amount in currency",
        ge=0,
    )

    # Payment and delivery terms
    payment_terms: Optional[str] = Field(
        default=None,
        description="Payment terms (e.g., '30 days', 'net 14 days')",
    )
    delivery_location: Optional[str] = Field(
        default=None,
        description="Delivery or service location",
    )

    @field_validator("date", "service_date", "due_date", "delivery_date")
    @classmethod
    def validate_date_format(cls, v: str | None) -> str | None:
        """Ensure date is valid and properly formatted."""
        if v is None:
            return None
        try:
            # Parse to validate, then return original string
            date.fromisoformat(v)
            return v
        except ValueError as e:
            raise ValueError(f"Invalid date format: {v}. Expected YYYY-MM-DD") from e

    needs_review: bool = Field(
        default=False,
        description="True if the data failed a consistency check after all retries and must be checked by a person",
    )
    review_reasons: list[str] = Field(
        default_factory=list,
        description="Why the document was flagged for review",
    )

    @model_validator(mode="after")
    def validate_total_with_tax(self) -> "InvoiceData":
        """Validate that total_amount matches subtotal + tax_amount (with tolerance).

        A document already flagged with ``needs_review`` is allowed through so the
        caller receives the data together with the reason it is inconsistent.
        """
        problem = totals_mismatch(self.total_amount, self.subtotal, self.tax_amount)
        if problem and not self.needs_review:
            raise ValueError(problem)
        return self


class ParseInvoiceRequest(BaseModel):
    """Request model for invoice parsing endpoint."""

    extract_line_items: bool = Field(
        default=True,
        description="Whether to extract individual line items",
    )


class ParseInvoiceResponse(BaseModel):
    """Response model for invoice parsing endpoint."""

    success: bool = Field(
        ...,
        description="Whether parsing was successful",
    )
    data: Optional[InvoiceData] = Field(
        default=None,
        description="Extracted invoice data (null if parsing failed)",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if parsing failed",
    )


class BatchInvoiceResult(BaseModel):
    """Result for a single invoice in batch processing."""

    filename: str = Field(
        ...,
        description="Original filename",
    )
    success: bool = Field(
        ...,
        description="Whether parsing was successful",
    )
    data: Optional[InvoiceData] = Field(
        default=None,
        description="Extracted invoice data (null if parsing failed)",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if parsing failed",
    )


class BatchParseResponse(BaseModel):
    """Response model for batch invoice parsing."""

    total_files: int = Field(
        ...,
        description="Total number of files processed",
    )
    successful: int = Field(
        ...,
        description="Number of successfully parsed invoices",
    )
    failed: int = Field(
        ...,
        description="Number of failed parses",
    )
    results: list[BatchInvoiceResult] = Field(
        ...,
        description="Individual results for each file",
    )


class ErrorResponse(BaseModel):
    """Standard error response model."""

    detail: str = Field(
        ...,
        description="Human-readable error message",
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Machine-readable error code",
    )
