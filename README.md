# Invoice Parser API

[![CI](https://github.com/baderanaas/invoice-parser-dspy/actions/workflows/ci.yml/badge.svg)](https://github.com/baderanaas/invoice-parser-dspy/actions/workflows/ci.yml)

An AI pipeline that converts unstructured invoice images and PDFs into structured JSON. Built with DSPy for declarative LLM programming, FastAPI for serving, and Pydantic for schema validation.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Extracted Fields](#extracted-fields)
- [Quick Start](#quick-start)
- [Docker](#docker)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Streamlit UI](#streamlit-ui)
- [Development](#development)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [DSPy Optimization](#dspy-optimization)
- [Project Structure](#project-structure)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)

---

## Overview

The system processes invoice images and PDFs through a two-stage pipeline:

1. **Vision OCR** — A vision-capable LLM reads the document and transcribes all text
2. **DSPy Extraction** — A second LLM pass uses `dspy.ChainOfThought` to extract structured fields from the transcribed text

This separation of concerns (transcribe → reason) is more robust than a single end-to-end extraction pass. The OCR stage handles layout and formatting; the extraction stage handles semantics and normalization.

**Supported document types:** Invoice, Order Confirmation, Delivery Note, Credit Note

**Supported languages:** English, German (and anything the underlying vision model can read)

**Supported file formats:** PNG, JPG, JPEG, GIF, WebP, PDF (multi-page)

---

## Architecture

```
Invoice Image / PDF
        │
        ▼
┌───────────────────┐
│  File Validation  │  (format, size, corruption check)
└────────┬──────────┘
         │
         ▼
┌───────────────────────────────────┐
│  Stage 1: VisionOCR               │
│                                   │
│  Primary model (e.g. Gemini 2.5)  │
│    │ fails or refuses?            │
│    ▼                              │
│  Fallback model (e.g. GPT-4o)     │
└────────┬──────────────────────────┘
         │  raw transcribed text
         ▼
┌───────────────────────────────────┐
│  Stage 2: DSPy Extractor          │
│                                   │
│  InvoiceExtraction (Signature)    │
│    │                              │
│    ▼                              │
│  ChainOfThought (reasoning)       │
│    │                              │
│    ▼                              │
│  Fallback number extraction       │  (if invoice_number is missing)
└────────┬──────────────────────────┘
         │  structured data
         ▼
┌───────────────────┐
│ Pydantic          │  (validation, cross-field checks)
│ InvoiceData model │
└────────┬──────────┘
         │
         ▼
    JSON Response
```

**Batch processing:** Multiple files are processed concurrently via `asyncio.gather`, so a 5-file batch takes roughly the same time as a single file rather than 5× longer.

**PDF support:** Each page is converted to an image via `pdf2image` (requires `poppler-utils`) and passed through the OCR pipeline individually. All pages are concatenated before the DSPy extraction step.

---

## Extracted Fields

The parser extracts up to 28 fields per document.

### Required (always present on success)

| Field | Description | Example |
|---|---|---|
| `invoice_number` | Unique document identifier | `INV-2024-001` |
| `date` | Document date (YYYY-MM-DD) | `2024-03-15` |
| `vendor_name` | Vendor / supplier name | `Tech Supplies GmbH` |
| `total_amount` | Final gross total | `1606.50` |
| `currency` | ISO 4217 currency code | `EUR` |

### Document Metadata

| Field | Description |
|---|---|
| `document_type` | `invoice`, `order_confirmation`, `delivery_note`, `credit_note` |
| `service_date` | Service / performance date (YYYY-MM-DD) |
| `due_date` | Payment due date (YYYY-MM-DD) |
| `delivery_date` | Scheduled delivery date (YYYY-MM-DD) |
| `contact_person` | Contact name listed on the document |

### Parties

| Field | Description |
|---|---|
| `customer_name` | Bill-to party name |
| `customer_address` | Bill-to full address |
| `vendor_address` | Vendor full address |
| `vendor_tax_id` | VAT number / tax ID |

### Reference Numbers

| Field | Description |
|---|---|
| `po_number` | Purchase order number |
| `supplier_number` | Vendor number in customer's system |
| `reference_number` | Project code, matter number, client reference |

### Tax Breakdown

| Field | Description |
|---|---|
| `subtotal` | Pre-tax net amount |
| `tax_rate` | VAT/tax rate as percentage (e.g. `19.0`) |
| `tax_amount` | Tax in currency |

### Terms

| Field | Description |
|---|---|
| `payment_terms` | Payment terms text (e.g. `30 Tage netto`) |
| `delivery_location` | Delivery or service location |

### Line Items (optional array)

| Field | Description |
|---|---|
| `description` | Product / service description |
| `quantity` | Quantity |
| `unit_price` | Price per unit |
| `total` | Line total (`quantity × unit_price`) |
| `item_code` | SKU, material number, product code |
| `unit` | Unit of measure (`Stk`, `hours`, `kg`, etc.) |

---

## Quick Start

> **The API backend runs in Docker.** The Streamlit UI runs locally and connects to it.

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- Python 3.12+ (for the Streamlit UI)
- API key for at least one LLM provider (OpenAI, Gemini, or Anthropic)

### 1. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```env
GEMINI_API_KEY=your-gemini-api-key
OPENAI_API_KEY=your-openai-api-key
```

### 2. Start the API (Docker)

```bash
docker-compose up --build
```

API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### 3. Start the UI (local)

In a separate terminal:

```bash
uv sync
uv run streamlit run streamlit_app.py
```

UI will be available at `http://localhost:8501`.

---

## Docker

The backend API runs exclusively in Docker. This handles all dependencies including `poppler-utils` for PDF conversion.

### Start

```bash
docker-compose up --build
```

### Stop

```bash
docker-compose down
```

The container reads all configuration from `.env` via `env_file`. The `samples/` directory is mounted read-only at `/app/samples`.

---

## Configuration

All configuration is via environment variables. Copy `.env.example` to `.env` to get started.

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `openai/gpt-4o-mini` | DSPy extraction model (`provider/model-name`) |
| `OCR_MODEL` | `gemini/gemini-2.5-pro` | Primary vision model for OCR |
| `OCR_FALLBACK_MODEL` | `openai/gpt-4o-mini` | Fallback vision model if primary fails or refuses |
| `OPENAI_API_KEY` | — | Required for OpenAI models |
| `GEMINI_API_KEY` | — | Required for Gemini models |
| `ANTHROPIC_API_KEY` | — | Required for Anthropic/Claude models |
| `OLLAMA_API_BASE` | `http://localhost:11434` | Ollama server URL (local models) |
| `MAX_FILE_SIZE_MB` | `10` | Maximum upload size in MB |
| `API_TIMEOUT_SECONDS` | `60` | LLM call timeout in seconds |

### Recommended Model Combinations

| Use case | `OCR_MODEL` | `LLM_MODEL` |
|---|---|---|
| Best quality | `gemini/gemini-2.5-pro` | `openai/gpt-4o` |
| Cost-efficient | `gemini/gemini-2.5-pro` | `openai/gpt-4o-mini` |
| OpenAI only | `openai/gpt-4o` | `openai/gpt-4o-mini` |
| Local / free | `ollama_chat/llama3.2-vision` | `ollama_chat/llama3.2` |

> **Note:** `gpt-4o-mini` occasionally refuses OCR tasks on certain document types. Use `gpt-4o` as the fallback if you see refusal errors.

---

## API Reference

### `POST /parse`

Parse a single invoice. Returns a flat response.

**Request:** `multipart/form-data`
- `file` — invoice image or PDF
- `extract_line_items` — boolean (default: `true`)

**Response:**
```json
{
  "success": true,
  "data": {
    "invoice_number": "INV-2024-001",
    "date": "2024-03-15",
    "vendor_name": "Tech Supplies GmbH",
    "total_amount": 271.92,
    "currency": "EUR",
    "subtotal": 228.50,
    "tax_rate": 19.0,
    "tax_amount": 43.42,
    "due_date": "2024-04-15",
    "line_items": [
      {
        "description": "Laptop Stand (Aluminum)",
        "quantity": 2,
        "unit_price": 45.50,
        "total": 91.00,
        "item_code": null,
        "unit": "pieces"
      }
    ]
  },
  "error": null
}
```

**curl example:**
```bash
curl -X POST http://localhost:8000/parse \
  -F "file=@invoice.png" \
  -F "extract_line_items=true"
```

---

### `POST /parse-invoice`

Parse one or more invoices in a single request. Files are processed concurrently.

**Request:** `multipart/form-data`
- `files` — one or more invoice files
- `extract_line_items` — boolean (default: `true`)

**Response:**
```json
{
  "total_files": 2,
  "successful": 2,
  "failed": 0,
  "results": [
    {
      "filename": "invoice1.png",
      "success": true,
      "data": { ... },
      "error": null
    },
    {
      "filename": "invoice2.pdf",
      "success": true,
      "data": { ... },
      "error": null
    }
  ]
}
```

**curl example:**
```bash
curl -X POST http://localhost:8000/parse-invoice \
  -F "files=@invoice1.png" \
  -F "files=@invoice2.pdf" \
  -F "extract_line_items=true"
```

---

### `GET /health`

```json
{
  "status": "healthy",
  "parser": "ready",
  "model": "openai/gpt-4o-mini"
}
```

Interactive docs: `http://localhost:8000/docs`

---

## Streamlit UI

A browser-based interface for uploading and previewing parsed invoices.

```bash
make run-frontend
```

Open `http://localhost:8501`. The UI connects to the API at `http://localhost:8000` by default (configurable in the sidebar).

**Features:**
- Single invoice tab with image preview and parsed field display
- Batch tab for uploading multiple files with a per-file results summary
- Raw JSON view for each result
- Configurable API URL and line item extraction toggle

---

## Development

### Available `make` commands

```
Setup:
  make install          Install dependencies
  make dev              Install dev dependencies
  make dev-setup        Complete dev setup with instructions

Testing:
  make test             Run all tests
  make test-models      Run model tests only
  make test-coverage    Run tests with coverage report

Code Quality:
  make lint             Run linter (ruff)
  make format           Format code (ruff)
  make clean            Clean temporary files

Running:
  make run-api          Start FastAPI server
  make run-frontend     Start Streamlit frontend
  make run-both         Run API and frontend together

Docker:
  make docker-build     Build Docker image
  make docker-run       Run with docker-compose
  make docker-stop      Stop docker-compose

Utilities:
  make show-fields      Print all 28 invoice model fields
  make generate-samples Generate sample invoice PDFs
  make validate-samples List sample files
```

---

## Testing

```bash
# All tests
make test

# With coverage
make test-coverage

# Specific file
uv run pytest tests/test_models.py -v
```

| File | What it covers |
|---|---|
| `tests/test_models.py` | Pydantic model validation, edge cases, cross-field checks |
| `tests/test_utils.py` | File validation, size limits, config helpers |
| `tests/test_dspy_parser.py` | DSPy extractor with mocked LLM responses |
| `tests/test_api.py` | FastAPI endpoints, file upload, error handling |

---

## Evaluation

`eval/ground_truth/` holds hand-labeled expected values for every file in `samples/` (one JSON per sample; fields not listed are not scored, `null` means "expected empty").

```bash
make eval        # or: uv run python -m src.evaluation --output eval/results/latest.json
```

The harness runs the real OCR + DSPy pipeline and reports:

- **Field accuracy** - correct fields / labeled fields (numbers within 0.01, names fuzzy-matched at 0.85, IDs/dates/currency exact after normalization)
- **Document exact match** and **required fields all correct** (invoice_number, date, vendor_name, total_amount, currency)
- **Per-field accuracy**, per-document mismatches, pipeline failures, and per-stage latency (`ocr_s`, `extract_s`)

OCR text is cached in `eval/.ocr_cache/` (keyed by file hash), so re-runs only pay for the extraction stage. A document that fails in the pipeline counts as all-fields-wrong rather than aborting the run.

The eval calls the configured LLM APIs and needs valid keys in `.env`; PDF samples need poppler (use Docker).

## DSPy Optimization

The extraction program can be compiled against the labeled samples in `eval/ground_truth/` using DSPy's `BootstrapFewShot`:

```bash
make optimize    # or: uv run python -m src.optimization --val-size 4
```

1. OCR text for each labeled sample is produced once and cached in `eval/.ocr_cache/`.
2. Documents are split deterministically into train / held-out validation (`--val-size`, `--seed`).
3. The optimizer bootstraps few-shot demonstrations from the train split; a trace is kept only if >= 90% of its labeled fields are correct.
4. The un-optimized and optimized programs are both scored on the **held-out** documents, and the optimized program is saved to `artifacts/optimized_extractor.json`.

To serve the optimized program, set `DSPY_PROGRAM_PATH=artifacts/optimized_extractor.json`. If the file is missing or fails to load, the extractor logs a warning and falls back to the un-optimized program.

With only 12 labeled documents a single split is noisy, so compare programs with cross-validation instead:

```bash
uv run python -m src.optimization --cv 4 --no-lm-cache
```

Every document is held out exactly once and gets a paired baseline / optimized score from a program that never trained on it; the summary reports mean scores plus wins, losses and ties. `--no-lm-cache` disables DSPy's response cache so repeated runs are independent. Cross-validation does not save a program.

OCR text is cached per OCR model under `eval/.ocr_cache/<model>/`, so changing `OCR_MODEL` never reuses text from another model.

## Project Structure

```
invoice-parser-dspy/
├── src/
│   ├── main.py                 # FastAPI app and endpoints
│   ├── models.py               # Pydantic models (InvoiceData, responses)
│   ├── utils.py                # File validation and config helpers
│   └── parsers/
│       ├── __init__.py         # InvoiceParser (pipeline entry point)
│       ├── ocr.py              # VisionOCR (image → raw text, with fallback)
│       └── dspy_extractor.py   # DSPyExtractor (text → structured fields)
├── tests/
│   ├── test_api.py
│   ├── test_dspy_parser.py
│   ├── test_models.py
│   └── test_utils.py
├── samples/                    # Sample invoice files
├── streamlit_app.py            # Browser UI
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── .env.example
└── pytest.ini
```

---

## Design Decisions

**Two stages (vision OCR, then text extraction) instead of one multimodal call.**
Transcription and interpretation fail in different ways. Splitting them means each stage can use a different model, the OCR text can be cached and inspected, and extraction errors can be debugged (and evaluated) without paying for the vision call again. The trade-off is two LLM calls per document, so higher latency and cost than a single pass.

**DSPy instead of hand-written prompts.**
The task is declared as a `Signature` (typed inputs/outputs plus field descriptions), so the prompt can be re-compiled against labeled data rather than hand-tuned, and the model can be swapped without rewriting prompts. `ChainOfThought` adds a reasoning step for normalization (dates, tax rates, currency).

**Fallback OCR model.**
The primary vision model occasionally refuses or fails on a document. Refusals are detected by phrase matching and trigger the fallback model, so a single provider's behavior does not take the endpoint down. Phrase matching is a heuristic and can miss novel refusal wording.

**Pydantic as the contract, with business-rule validation.**
`InvoiceData` enforces date formats and `total = subtotal + tax` (0.02 tolerance); line-item totals are recomputed from `quantity * unit_price`. Invalid LLM output fails loudly instead of returning plausible but wrong numbers. The cost is that a document with an inconsistent printed total is rejected rather than returned with a warning.

**Focused retry for the invoice number.**
`invoice_number` is the field most often returned as `N/A`, so a second, narrower signature retries only that field before the document is failed.

**Vision LLM instead of Tesseract or a layout model.**
No per-template tuning, handles German and English and mixed layouts out of the box. A layout-aware model (e.g. LayoutLM) would be cheaper and more predictable at high volume but needs labeled training data; the labeled set in `eval/ground_truth/` is a starting point for that comparison.

## Known Limitations

- **No authentication** — the API is open; add auth before exposing publicly
- **No persistence** — parsed results are returned but not stored
- **OCR quality** — very low-resolution or heavily stylized invoices may extract poorly
- **Cost** — each invoice incurs LLM API costs (~$0.01–0.05 depending on model and document length)
- **Unbounded batch concurrency** — `/parse-invoice` runs all files with `asyncio.gather`, so large batches can hit provider rate limits; add a semaphore or queue before heavy use
- **Small labeled set** — only 12 hand-labeled documents exist, so accuracy figures are indicative, not statistically meaningful
