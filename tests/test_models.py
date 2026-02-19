"""
Unit tests for Pydantic models.

Tests validation logic, field constraints, and edge cases.
"""

import pytest
from pydantic import ValidationError

from src.models import (
    ErrorResponse,
    InvoiceData,
    InvoiceLineItem,
    ParseInvoiceRequest,
    ParseInvoiceResponse,
)


class TestInvoiceLineItem:
    """Tests for InvoiceLineItem model."""

    def test_valid_line_item(self):
        """Test creating a valid line item."""
        item = InvoiceLineItem(
            description="Laptop Stand",
            quantity=2,
            unit_price=45.50,
            total=91.00
        )

        assert item.description == "Laptop Stand"
        assert item.quantity == 2
        assert item.unit_price == 45.50
        assert item.total == 91.00

    def test_total_validation_rounds_correctly(self):
        """Test that total is auto-calculated if mismatch is small."""
        item = InvoiceLineItem(
            description="Item",
            quantity=3,
            unit_price=10.50,
            total=31.49  # Slightly off, should be 31.50
        )

        # Should auto-correct to calculated value
        assert item.total == 31.50

    def test_negative_quantity_rejected(self):
        """Test that negative quantity is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceLineItem(
                description="Item",
                quantity=-1,
                unit_price=10,
                total=10
            )

        assert "greater than 0" in str(exc_info.value).lower()

    def test_negative_unit_price_rejected(self):
        """Test that negative unit price is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceLineItem(
                description="Item",
                quantity=1,
                unit_price=-10,
                total=10
            )

        assert "greater than or equal to 0" in str(exc_info.value).lower()

    def test_empty_description_rejected(self):
        """Test that empty description is rejected."""
        with pytest.raises(ValidationError):
            InvoiceLineItem(
                description="",
                quantity=1,
                unit_price=10,
                total=10
            )

    def test_zero_quantity_rejected(self):
        """Test that zero quantity is rejected."""
        with pytest.raises(ValidationError):
            InvoiceLineItem(
                description="Item",
                quantity=0,
                unit_price=10,
                total=0
            )

    def test_line_item_with_item_code_and_unit(self):
        """Test line item with optional item_code and unit fields."""
        item = InvoiceLineItem(
            description="Ventilblock, hydraulisch, Typ HV-4",
            quantity=150,
            unit_price=185.50,
            total=27825.00,
            item_code="A 005 431 98 76",
            unit="Stk."
        )

        assert item.item_code == "A 005 431 98 76"
        assert item.unit == "Stk."

    def test_line_item_optional_fields_default_none(self):
        """Test that optional fields default to None."""
        item = InvoiceLineItem(
            description="Service",
            quantity=1,
            unit_price=100.00,
            total=100.00
        )

        assert item.item_code is None
        assert item.unit is None


class TestInvoiceData:
    """Tests for InvoiceData model."""

    def test_valid_invoice_minimal(self):
        """Test creating a valid invoice with minimal fields."""
        invoice = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test Vendor",
            total_amount=100.50,
        )

        assert invoice.invoice_number == "INV-001"
        assert invoice.date == "2024-03-15"
        assert invoice.vendor_name == "Test Vendor"
        assert invoice.total_amount == 100.50
        assert invoice.currency == "EUR"  # Default
        assert invoice.line_items is None

    def test_valid_invoice_with_line_items(self):
        """Test creating invoice with line items."""
        invoice = InvoiceData(
            invoice_number="INV-002",
            date="2024-03-16",
            vendor_name="Tech Supplies",
            total_amount=200.00,
            currency="USD",
            line_items=[
                InvoiceLineItem(
                    description="Mouse",
                    quantity=2,
                    unit_price=50.00,
                    total=100.00
                ),
                InvoiceLineItem(
                    description="Keyboard",
                    quantity=1,
                    unit_price=100.00,
                    total=100.00
                ),
            ]
        )

        assert invoice.currency == "USD"
        assert len(invoice.line_items) == 2
        assert invoice.line_items[0].description == "Mouse"

    def test_invalid_date_format_rejected(self):
        """Test that invalid date format is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceData(
                invoice_number="INV-001",
                date="15/03/2024",  # Wrong format
                vendor_name="Test",
                total_amount=100
            )

        assert "date" in str(exc_info.value).lower()

    def test_invalid_date_value_rejected(self):
        """Test that invalid date value is rejected."""
        with pytest.raises(ValidationError):
            InvoiceData(
                invoice_number="INV-001",
                date="2024-13-45",  # Invalid month/day
                vendor_name="Test",
                total_amount=100
            )

    def test_invalid_currency_code_rejected(self):
        """Test that invalid currency code is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100,
                currency="EURO"  # Should be 3 letters
            )

        assert "currency" in str(exc_info.value).lower()

    def test_negative_total_amount_rejected(self):
        """Test that negative total amount is rejected."""
        with pytest.raises(ValidationError):
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=-100
            )

    def test_empty_invoice_number_rejected(self):
        """Test that empty invoice number is rejected."""
        with pytest.raises(ValidationError):
            InvoiceData(
                invoice_number="",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100
            )

    def test_empty_vendor_name_rejected(self):
        """Test that empty vendor name is rejected."""
        with pytest.raises(ValidationError):
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="",
                total_amount=100
            )

    def test_invoice_with_full_b2b_fields(self):
        """Test invoice with complete B2B fields (customer, vendor, PO, tax)."""
        invoice = InvoiceData(
            invoice_number="RE-2025-08-451",
            date="2025-08-26",
            vendor_name="Präzisionstechnik Schmitt GmbH",
            vendor_address="Daimlerstraße 12, 73734 Esslingen",
            vendor_tax_id="DE812345678",
            customer_name="Daimler Truck AG",
            customer_address="Kreditorenbuchhaltung, Fasanenweg 10, 70771 Leinfelden-Echterdingen",
            po_number="4500123456",
            supplier_number="L-78910",
            subtotal=29745.00,
            tax_rate=19.0,
            tax_amount=5651.55,
            total_amount=35396.55,
            currency="EUR",
            payment_terms="30 Tage nach Rechnungseingang ohne Abzug",
            delivery_location="Werk Wörth, Tor 5"
        )

        assert invoice.vendor_address == "Daimlerstraße 12, 73734 Esslingen"
        assert invoice.customer_name == "Daimler Truck AG"
        assert invoice.po_number == "4500123456"
        assert invoice.supplier_number == "L-78910"
        assert invoice.subtotal == 29745.00
        assert invoice.tax_rate == 19.0
        assert invoice.tax_amount == 5651.55
        assert invoice.payment_terms == "30 Tage nach Rechnungseingang ohne Abzug"
        assert invoice.delivery_location == "Werk Wörth, Tor 5"

    def test_tax_calculation_validation_passes(self):
        """Test that valid tax calculation passes validation."""
        invoice = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test Vendor",
            subtotal=100.00,
            tax_rate=19.0,
            tax_amount=19.00,
            total_amount=119.00
        )

        assert invoice.total_amount == 119.00

    def test_tax_calculation_validation_fails(self):
        """Test that invalid tax calculation raises error."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="Test Vendor",
                subtotal=100.00,
                tax_amount=19.00,
                total_amount=200.00  # Wrong! Should be 119.00
            )

        error_msg = str(exc_info.value).lower()
        assert "total_amount" in error_msg

    def test_tax_calculation_with_rounding_tolerance(self):
        """Test that small rounding differences are tolerated."""
        # This should pass even though 100 + 19 = 119, not 119.01
        invoice = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test Vendor",
            subtotal=100.00,
            tax_amount=19.00,
            total_amount=119.01  # Within 0.02 tolerance
        )

        assert invoice.total_amount == 119.01

    def test_tax_rate_boundaries(self):
        """Test tax rate validation boundaries."""
        # Valid: 0%
        invoice1 = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test",
            total_amount=100.00,
            tax_rate=0.0
        )
        assert invoice1.tax_rate == 0.0

        # Valid: 100%
        invoice2 = InvoiceData(
            invoice_number="INV-002",
            date="2024-03-15",
            vendor_name="Test",
            total_amount=100.00,
            tax_rate=100.0
        )
        assert invoice2.tax_rate == 100.0

        # Invalid: > 100%
        with pytest.raises(ValidationError):
            InvoiceData(
                invoice_number="INV-003",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100.00,
                tax_rate=101.0
            )

        # Invalid: negative
        with pytest.raises(ValidationError):
            InvoiceData(
                invoice_number="INV-004",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100.00,
                tax_rate=-5.0
            )

    def test_optional_fields_default_none(self):
        """Test that all new optional fields default to None."""
        invoice = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test Vendor",
            total_amount=100.00
        )

        assert invoice.document_type is None
        assert invoice.service_date is None
        assert invoice.due_date is None
        assert invoice.delivery_date is None
        assert invoice.contact_person is None
        assert invoice.customer_name is None
        assert invoice.customer_address is None
        assert invoice.vendor_address is None
        assert invoice.vendor_tax_id is None
        assert invoice.po_number is None
        assert invoice.supplier_number is None
        assert invoice.reference_number is None
        assert invoice.subtotal is None
        assert invoice.tax_rate is None
        assert invoice.tax_amount is None
        assert invoice.payment_terms is None
        assert invoice.delivery_location is None

    def test_real_world_invoice_sample1(self):
        """Test with data extracted from actual Invoice1.png sample."""
        invoice = InvoiceData(
            invoice_number="RE-2025-08-451",
            date="2025-08-26",
            vendor_name="Präzisionstechnik Schmitt GmbH",
            vendor_address="Daimlerstraße 12, 73734 Esslingen",
            vendor_tax_id="DE812345678",
            customer_name="Daimler Truck AG",
            customer_address="Kreditorenbuchhaltung / Accounts Payable, Fasanenweg 10, 70771 Leinfelden-Echterdingen",
            po_number="4500123456",
            supplier_number="L-78910",
            subtotal=29745.00,
            tax_rate=19.0,
            tax_amount=5651.55,
            total_amount=35396.55,
            currency="EUR",
            payment_terms="30 Tage nach Rechnungseingang ohne Abzug",
            delivery_location="Werk Wörth, Tor 5",
            line_items=[
                InvoiceLineItem(
                    description="Ventilblock, hydraulisch, Typ HV-4 für Actros-Baureihe",
                    quantity=150,
                    unit_price=185.50,
                    total=27825.00,
                    item_code="A 005 431 98 76",
                    unit="Stk."
                ),
                InvoiceLineItem(
                    description="Dichtungssatz, hochdruckfest, für Ventilblock HV-4",
                    quantity=150,
                    unit_price=12.80,
                    total=1920.00,
                    item_code="A 651 200 10 56",
                    unit="Stk."
                ),
            ]
        )

        # Verify all fields are captured correctly
        assert invoice.invoice_number == "RE-2025-08-451"
        assert invoice.po_number == "4500123456"
        assert invoice.supplier_number == "L-78910"
        assert len(invoice.line_items) == 2
        assert invoice.line_items[0].item_code == "A 005 431 98 76"
        assert invoice.line_items[0].unit == "Stk."
        # Verify tax calculation passes validation
        assert invoice.subtotal + invoice.tax_amount == invoice.total_amount

    def test_real_world_order_confirmation_sample2(self):
        """Test with data extracted from actual AB2.png sample (order confirmation)."""
        invoice = InvoiceData(
            invoice_number="VKAU10-2434",
            date="2021-07-18",
            vendor_name="Versuch GmbH",
            vendor_address="Versuchstraße 12, 12345 Versuchort",
            customer_name="Customer D187",
            subtotal=7800.00,
            tax_rate=19.0,
            tax_amount=1482.00,
            total_amount=9282.00,
            currency="EUR",
            payment_terms="netto 14 Tage",
            line_items=[
                InvoiceLineItem(
                    description="Erweiterung und Redesign Programm um zusätzliche Funktionalität und Optik",
                    quantity=3,
                    unit_price=1000.00,
                    total=3000.00,
                    item_code="ST1100002",
                    unit="Stück"
                ),
                InvoiceLineItem(
                    description="Erweiterung der Lösung",
                    quantity=40,
                    unit_price=120.00,
                    total=4800.00,
                    unit="STD"
                ),
            ]
        )

        # Verify all fields are captured
        assert invoice.invoice_number == "VKAU10-2434"
        assert invoice.payment_terms == "netto 14 Tage"
        assert invoice.line_items[0].item_code == "ST1100002"
        assert invoice.line_items[0].unit == "Stück"
        assert invoice.line_items[1].unit == "STD"
        # Verify tax calculation
        assert invoice.subtotal + invoice.tax_amount == invoice.total_amount

    def test_invoice_with_reference_number(self):
        """Test invoice with separate invoice number and reference number (like Invoice2.png)."""
        invoice = InvoiceData(
            invoice_number="697312",  # Actual invoice number
            reference_number="TREF-45895-HG",  # Separate reference/matter number
            date="2022-12-02",
            vendor_name="Testfirma GmbH",
            vendor_address="Teststraße 154, Teststadt 54321, Germany",
            customer_name="Theo Test - Teststadt",
            customer_address="Teststraße 2, D-54321 Teststadt, Germany",
            subtotal=3300.00,
            tax_rate=0.0,
            tax_amount=0.0,
            total_amount=3300.00,
            currency="USD",
            payment_terms="Due On: 01/01/2023"
        )

        # Verify invoice number is correct, not the reference
        assert invoice.invoice_number == "697312"
        assert invoice.reference_number == "TREF-45895-HG"
        assert invoice.customer_name == "Theo Test - Teststadt"
        assert invoice.vendor_address == "Teststraße 154, Teststadt 54321, Germany"

    def test_invoice_with_document_metadata(self):
        """Test invoice with document type, service date, due date, and contact person."""
        invoice = InvoiceData(
            invoice_number="1234",
            date="2021-08-23",
            vendor_name="Beispiel Firma",
            total_amount=1606.50,
            currency="EUR",
            document_type="invoice",
            service_date="2021-07-07",
            due_date="2021-09-06",  # 14 days after invoice date
            contact_person="Max Mustermann"
        )

        assert invoice.document_type == "invoice"
        assert invoice.service_date == "2021-07-07"
        assert invoice.due_date == "2021-09-06"
        assert invoice.contact_person == "Max Mustermann"

    def test_order_confirmation_with_metadata(self):
        """Test order confirmation document (like AB1.png)."""
        invoice = InvoiceData(
            invoice_number="AB-2025-07-042",
            date="2025-07-25",
            vendor_name="Präzisionsfertigung GmbH",
            vendor_address="Musterstraße 123, 12345 Musterstadt, Deutschland",
            customer_name="Mustermann & Söhne Metallverarbeitung KG",
            customer_address="Industrieweg 7, 54321 Fertighausen, Deutschland",
            total_amount=14949.38,
            currency="EUR",
            document_type="order_confirmation",
            contact_person="Max Mustermann, Sachbearbeiter",
            reference_number="PA-2025-07-001",
            supplier_number="K-10023",
            subtotal=12562.50,
            tax_rate=19.0,
            tax_amount=2386.88,
            payment_terms="8 Wochen ab Auftragsbestätigung"
        )

        assert invoice.document_type == "order_confirmation"
        assert invoice.contact_person == "Max Mustermann, Sachbearbeiter"
        assert invoice.reference_number == "PA-2025-07-001"

    def test_invalid_service_date_rejected(self):
        """Test that invalid service_date format is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100,
                service_date="07/07/2021"  # Wrong format
            )

        assert "service_date" in str(exc_info.value).lower()

    def test_invalid_due_date_rejected(self):
        """Test that invalid due_date format is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100,
                due_date="2024-13-45"  # Invalid month/day
            )

        assert "due_date" in str(exc_info.value).lower()

    def test_valid_date_fields_all_formats(self):
        """Test that all date fields accept valid YYYY-MM-DD format."""
        invoice = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test",
            total_amount=100,
            service_date="2024-03-10",
            due_date="2024-04-15",
            delivery_date="2024-03-20"
        )

        assert invoice.date == "2024-03-15"
        assert invoice.service_date == "2024-03-10"
        assert invoice.due_date == "2024-04-15"
        assert invoice.delivery_date == "2024-03-20"

    def test_order_confirmation_with_delivery_date(self):
        """Test order confirmation with delivery date (like AB3.png)."""
        invoice = InvoiceData(
            invoice_number="AU312",
            date="2022-07-05",  # Auftragsdatum
            vendor_name="Service GmbH",
            total_amount=3400.00,
            currency="EUR",
            document_type="order_confirmation",
            delivery_date="2022-12-25",  # Lieferdatum
            contact_person="Herr Max Muster",
            supplier_number="18596"
        )

        assert invoice.document_type == "order_confirmation"
        assert invoice.date == "2022-07-05"
        assert invoice.delivery_date == "2022-12-25"
        assert invoice.service_date is None
        assert invoice.supplier_number == "18596"

    def test_invalid_delivery_date_rejected(self):
        """Test that invalid delivery_date format is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            InvoiceData(
                invoice_number="INV-001",
                date="2024-03-15",
                vendor_name="Test",
                total_amount=100,
                delivery_date="25.12.2022"  # Wrong format
            )

        assert "delivery_date" in str(exc_info.value).lower()


class TestParseInvoiceRequest:
    """Tests for ParseInvoiceRequest model."""

    def test_default_extract_line_items(self):
        """Test default value for extract_line_items."""
        request = ParseInvoiceRequest()
        assert request.extract_line_items is True

    def test_custom_extract_line_items(self):
        """Test setting extract_line_items to False."""
        request = ParseInvoiceRequest(extract_line_items=False)
        assert request.extract_line_items is False


class TestParseInvoiceResponse:
    """Tests for ParseInvoiceResponse model."""

    def test_successful_response(self):
        """Test creating a successful response."""
        invoice_data = InvoiceData(
            invoice_number="INV-001",
            date="2024-03-15",
            vendor_name="Test",
            total_amount=100
        )

        response = ParseInvoiceResponse(
            success=True,
            data=invoice_data,
            error=None
        )

        assert response.success is True
        assert response.data == invoice_data
        assert response.error is None

    def test_error_response(self):
        """Test creating an error response."""
        response = ParseInvoiceResponse(
            success=False,
            data=None,
            error="Failed to parse invoice"
        )

        assert response.success is False
        assert response.data is None
        assert response.error == "Failed to parse invoice"


class TestErrorResponse:
    """Tests for ErrorResponse model."""

    def test_error_response_minimal(self):
        """Test creating error response with minimal fields."""
        error = ErrorResponse(detail="Something went wrong")

        assert error.detail == "Something went wrong"
        assert error.error_code is None

    def test_error_response_with_code(self):
        """Test creating error response with error code."""
        error = ErrorResponse(
            detail="Invalid file",
            error_code="INVALID_FILE"
        )

        assert error.detail == "Invalid file"
        assert error.error_code == "INVALID_FILE"
