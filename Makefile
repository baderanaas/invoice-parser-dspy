.PHONY: eval optimize help install dev test test-models test-coverage lint format clean run-api run-frontend run-both generate-samples docker-build docker-run show-fields validate-samples

# Default target
help:
	@echo "Invoice Parser - DSPy AI"
	@echo ""
	@echo "Available commands:"
	@echo ""
	@echo "Setup:"
	@echo "  make install          - Install dependencies"
	@echo "  make dev              - Install dev dependencies"
	@echo "  make dev-setup        - Complete dev setup with instructions"
	@echo ""
	@echo "Testing:"
	@echo "  make test             - Run all tests"
	@echo "  make test-models      - Run model tests only"
	@echo "  make test-coverage    - Run tests with coverage report"
	@echo ""
	@echo "  make eval             - Evaluate pipeline vs ground truth (calls LLM APIs)"
	@echo "  make optimize         - Optimize DSPy program (BootstrapFewShot, calls LLM APIs)"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint             - Run linter (ruff)"
	@echo "  make format           - Format code (ruff)"
	@echo "  make clean            - Clean temporary files"
	@echo ""
	@echo "Running:"
	@echo "  make run-api          - Start FastAPI server"
	@echo "  make run-frontend     - Start Streamlit frontend"
	@echo "  make run-both         - Run API and frontend together"
	@echo ""
	@echo "Utilities:"
	@echo "  make show-fields      - Show all invoice data model fields"
	@echo "  make validate-samples - Validate sample invoice files"
	@echo "  make generate-samples - Generate sample invoice PDFs"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     - Build Docker image"
	@echo "  make docker-run       - Run Docker container"
	@echo "  make docker-stop      - Stop Docker container"
	@echo ""

# Installation
install:
	@echo "Installing dependencies..."
	uv sync

dev:
	@echo "Installing dev dependencies..."
	uv sync --all-extras

# Testing
test:
	@echo "Running tests..."
	uv run pytest -v

test-models:
	@echo "Running model tests only..."
	uv run pytest tests/test_models.py -v

test-coverage:
	@echo "Running tests with coverage..."
	uv run pytest --cov=src --cov-report=html --cov-report=term
	@echo ""
	@echo "Coverage report generated in htmlcov/index.html"

# Evaluation (hits the real LLM APIs; OCR text is cached in eval/.ocr_cache)
eval:
	@echo "Evaluating pipeline on labeled samples..."
	uv run python -m src.evaluation --output eval/results/latest.json

# DSPy optimization (hits the real LLM APIs; saves artifacts/optimized_extractor.json)
optimize:
	uv run python -m src.optimization

# Code quality
lint:
	@echo "Running linter..."
	uv run ruff check src/ tests/ streamlit_app.py

format:
	@echo "Formatting code..."
	uv run ruff format src/ tests/ streamlit_app.py
	uv run ruff check --fix src/ tests/ streamlit_app.py

# Cleanup
clean:
	@echo "Cleaning temporary files..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".coverage" -delete 2>/dev/null || true
	@echo "Cleanup complete!"

# Running
run-api:
	@echo "Starting Invoice Parser API..."
	@echo "API will be available at http://localhost:8000"
	@echo "API docs at http://localhost:8000/docs"
	@echo ""
	uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	@echo "Starting Streamlit frontend..."
	@echo "Make sure the API is running at http://localhost:8000"
	@echo ""
	uv run streamlit run streamlit_app.py

run-both:
	@echo "Starting Invoice Parser (API + Frontend)..."
	@echo ""
	@echo "Starting API in background..."
	@uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000 > api.log 2>&1 &
	@echo "Waiting for API to start..."
	@sleep 3
	@echo ""
	@echo "Starting Streamlit frontend..."
	@echo "Press Ctrl+C to stop both services"
	@uv run streamlit run streamlit_app.py

# Utilities
show-fields:
	@echo "Invoice Data Model Fields (28 total):"
	@echo ""
	@echo "Core Required Fields (5):"
	@echo "  • invoice_number      - Unique invoice identifier"
	@echo "  • date                - Invoice date (YYYY-MM-DD)"
	@echo "  • vendor_name         - Vendor/supplier name"
	@echo "  • total_amount        - Total invoice amount"
	@echo "  • currency            - Currency code (ISO 4217)"
	@echo ""
	@echo "Document Metadata (5):"
	@echo "  • document_type       - invoice, order_confirmation, delivery_note, credit_note"
	@echo "  • service_date        - Service/performance date (YYYY-MM-DD)"
	@echo "  • due_date            - Payment due date (YYYY-MM-DD)"
	@echo "  • delivery_date       - Delivery date (YYYY-MM-DD)"
	@echo "  • contact_person      - Contact name and details"
	@echo ""
	@echo "Customer Information (2):"
	@echo "  • customer_name       - Bill-to party name"
	@echo "  • customer_address    - Bill-to address"
	@echo ""
	@echo "Vendor Details (2):"
	@echo "  • vendor_address      - Vendor's full address"
	@echo "  • vendor_tax_id       - VAT number, tax ID"
	@echo ""
	@echo "Reference Numbers (3):"
	@echo "  • po_number           - Purchase order number"
	@echo "  • supplier_number     - Vendor number in customer's system"
	@echo "  • reference_number    - Additional reference (project code, matter number)"
	@echo ""
	@echo "Tax Breakdown (3):"
	@echo "  • subtotal            - Pre-tax amount"
	@echo "  • tax_rate            - VAT percentage (e.g., 19.0 for 19%)"
	@echo "  • tax_amount          - Tax in currency"
	@echo ""
	@echo "Terms (2):"
	@echo "  • payment_terms       - Payment terms or due date text"
	@echo "  • delivery_location   - Delivery/service location"
	@echo ""
	@echo "Line Items (optional array):"
	@echo "  • description         - Product/service description"
	@echo "  • quantity            - Quantity of items"
	@echo "  • unit_price          - Price per unit"
	@echo "  • total               - Total for line item"
	@echo "  • item_code           - SKU, material number, product code"
	@echo "  • unit                - Unit of measure (Stk, STD, kg, pieces)"
	@echo ""

validate-samples:
	@echo "Validating sample invoice files..."
	@echo ""
	@ls -lh samples/*.png 2>/dev/null | wc -l | xargs -I {} echo "PNG files: {}"
	@ls -lh samples/*.pdf 2>/dev/null | wc -l | xargs -I {} echo "PDF files: {}"
	@echo ""
	@echo "Sample files:"
	@ls -lh samples/ | grep -E '\.(png|pdf)' || echo "No invoice files found"

generate-samples:
	@echo "Generating sample invoice PDFs..."
	uv run python generate_sample_invoices.py
	uv run python generate_more_invoices.py
	@echo "Sample invoices generated in samples/"

# Docker
docker-build:
	@echo "Building Docker image..."
	docker build -t invoice-parser:latest .

docker-run:
	@echo "Running Docker container..."
	docker-compose up

docker-stop:
	@echo "Stopping Docker container..."
	docker-compose down

# Combined commands
all: install test lint

dev-setup: install dev
	@echo "Development environment ready!"
	@echo ""
	@echo "Next steps:"
	@echo "  1. Copy .env.example to .env and add your API key"
	@echo "  2. Run 'make run-api' to start the API"
	@echo "  3. Run 'make run-frontend' to start the UI"

# Quick test - run API and open browser
demo: generate-samples
	@echo "Starting demo..."
	@echo "1. Starting API server..."
	@make run-api &
	@sleep 3
	@echo "2. Opening frontend..."
	@make run-frontend
