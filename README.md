# Invoice Parser API

[![CI](https://github.com/baderanaas/invoice-parser-dspy/actions/workflows/ci.yml/badge.svg)](https://github.com/baderanaas/invoice-parser-dspy/actions/workflows/ci.yml)

An AI pipeline that converts unstructured invoice images and PDFs into structured JSON. Built with DSPy for declarative LLM programming, FastAPI for serving, and Pydantic for schema validation.

![Demo: a German invoice is uploaded in the Streamlit UI and parsed into structured fields and line items](docs/demo.gif)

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
│  Primary: Gemini 2.5 Flash        │
│    │ fails or refuses?            │
│    ▼                              │
│  Fallback: Gemini 3.5 Flash       │
└────────┬──────────────────────────┘
         │  raw transcribed text
         ▼
┌───────────────────────────────────┐
│  Stage 2: DSPy Extractor          │
│                                   │
│  InvoiceExtraction (Signature)    │
│    │                              │
│    ▼                              │
│  ChainOfThought, Gemini Flash-Lite│
│    │                              │
│    ▼                              │
│  Fallback number extraction       │  (if invoice_number is missing)
│    │                              │
│    ▼                              │
│  Deterministic normalization      │  (day/month order, optional dates)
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

Edit `.env` and add your Gemini API key (every stage runs on Gemini):

```env
GEMINI_API_KEY=your-gemini-api-key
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
| `GEMINI_API_KEY` | — | Required; every stage runs on Gemini |
| `LLM_MODEL` | `gemini/gemini-3.5-flash-lite` | DSPy extraction model (`provider/model-name`) |
| `OCR_MODEL` | `gemini/gemini-2.5-flash` | Primary vision model for OCR |
| `OCR_FALLBACK_MODEL` | `gemini/gemini-3.5-flash` | Fallback vision model if primary fails or refuses |
| `MAX_FILE_SIZE_MB` | `10` | Maximum upload size in MB |
| `API_TIMEOUT_SECONDS` | `60` | LLM call timeout in seconds |
| `EXTRACTION_RETRIES` | `2` | Re-extractions with error feedback when totals do not add up, before flagging for review |

Models are called through LiteLLM, so another provider can be swapped in by changing the `provider/model-name` values and adding that provider's API key, but the defaults and the evaluation results assume Gemini.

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
    ],
    "needs_review": false,
    "review_reasons": []
  },
  "error": null
}
```

If the extracted totals do not add up (`total != subtotal + tax`) even after retries, the response still succeeds but `needs_review` is `true` and `review_reasons` says why, so the document can be routed to a person instead of being silently trusted or rejected.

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
  "model": "gemini/gemini-3.5-flash-lite"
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

OCR text is cached in `eval/.ocr_cache/<ocr-model>/` (keyed by OCR model and file content), so re-runs only pay for the extraction stage and switching `OCR_MODEL` never reuses another model's text. Text produced by the fallback OCR model is never cached. A document that fails in the pipeline counts as all-fields-wrong rather than aborting the run.

LLM output varies between calls, so compare configurations over several runs with DSPy's response cache off:

```bash
uv run python -m src.evaluation --no-lm-cache --repeats 6
```

This prints the mean and range of field accuracy and lists each error with how many runs it occurred in, which separates consistent failures from chance.

The eval calls the configured LLM APIs and needs valid keys in `.env`; PDF samples need poppler (use Docker).

### Results

All runs on the 12 labeled samples, on the same cached `gemini-2.5-flash` OCR text unless noted, with the LM cache off.

| Configuration | Runs | Field accuracy | Pipeline failures / run |
|---|---|---|---|
| Extraction `gpt-4o-mini`, original signature | 3 | 0.966 (0.961–0.969) | 0 |
| Extraction `gpt-4o-mini`, typed `document_type` + sharper field rules | 6 | 0.971 (0.961–0.984) | 0 |
| Same, but OCR by `gemini-3.5-flash` | 3 | 0.885 (0.787–0.969) | 1.0 |
| **Extraction `gemini-2.5-flash`** | 3 | **1.000** | 0 |
| Extraction `gemini-2.5-flash` + deterministic date-order fix | 3 | 0.997 (0.992–1.000) | 0 |
| **Extraction `gemini-3.5-flash-lite`** (default) | 4 | **0.995–1.000** | 0 |

What the runs showed:

- **Extraction was the bottleneck, not OCR.** With `gpt-4o-mini`, three errors repeated in every run: vendor and customer swapped, a subtotal missed, and `12/02/2022` read month-first although the same document contains `23/02/2022`. The OCR text held the right values each time. Switching the extraction model to `gemini-2.5-flash` fixed all three.
- **A stronger OCR model did not help.** `gemini-3.5-flash` transcribed the values correctly but emits markdown tables, which `gpt-4o-mini` misread (subtotals 8,000 and 29,445 instead of 7,800 and 29,745). The `total = subtotal + tax` validator rejected both documents instead of returning wrong numbers.
- **Prompt rules had little effect on a weak model.** Typing `document_type` as a `Literal` stopped German labels from leaking through; the other rules did not change `gpt-4o-mini`'s output.
- **DSPy few-shot optimization gave no measurable gain.** In 4-fold cross-validation (`gpt-4o-mini`), `BootstrapFewShot` scored 0.977 against the baseline's 0.966 with 2 wins, 2 losses and 8 ties, and a single-split program copied a customer name from one of its demos into another document. No optimized program is shipped.
- **A cheaper model matches without optimization.** `gemini-3.5-flash-lite` scored 1.000 in one run and 0.995 over three (the only miss: the line-item count on `sample_invoice_3.pdf`, which has no quantity column, in 2 of 3 runs). In 4-fold cross-validation, `BootstrapFewShot` left it at 1.000, so there was nothing for optimization to recover. It is the default because it extracts about 3x faster than `gemini-2.5-flash`.

Mean extraction time per document: `gemini-3.5-flash-lite` 2.9 s, `gemini-2.5-flash` 5.8–8.2 s, `gpt-4o-mini` about 4 s. OCR with `gemini-2.5-flash` adds about 7 s per document.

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
│   ├── parsers/
│   │   ├── __init__.py         # InvoiceParser (pipeline entry point)
│   │   ├── ocr.py              # VisionOCR (image → raw text, with fallback)
│   │   ├── dspy_extractor.py   # DSPyExtractor (text → structured fields)
│   │   └── normalize.py        # Deterministic fixes (day/month order)
│   ├── evaluation/             # Metrics, eval runner, OCR cache
│   └── optimization/           # DSPy BootstrapFewShot and k-fold CV
├── eval/ground_truth/          # Hand-labeled expected values per sample
├── tests/                      # Unit tests (no LLM calls)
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

**Gemini for every stage, chosen by measurement.**
The extraction model was swapped from `gpt-4o-mini` to `gemini-2.5-flash` after the eval harness showed that the remaining errors came from extraction, not OCR, and then to the cheaper `gemini-3.5-flash-lite`, which matched it at about a third of the extraction time (see [Results](#results)). One provider also means one API key and one billing account.

**Fallback OCR model.**
The primary vision model occasionally refuses or fails on a document. Refusals and errors trigger a second model (`gemini-3.5-flash`), so one model's behavior does not take the endpoint down. Both are Gemini models, so this does not protect against a Gemini-wide outage. Refusals are detected by phrase matching, which can miss novel wording.

**Deterministic fixes in code, not prompt rules.**
Day/month order is decided from the document itself: if any numeric date has a part above 12, the order is proven and any extracted date read the wrong way round is corrected. Without that evidence the model's answer is kept. Code applies the rule every time; a prompt rule is applied only as reliably as the model follows it.

**Optional fields degrade, required fields fail.**
An optional date that is not valid `YYYY-MM-DD` (e.g. `August 2025` as a service period) is dropped instead of rejecting the whole document. A missing or invalid required field still fails the request; inconsistent totals are retried and then flagged for review (see below).

**Measure before optimizing.**
Every change was compared on fixed OCR text over repeated runs, and DSPy optimization over cross-validation. Few-shot optimization did not beat the baseline on this data, so it is available (`make optimize`) but not used by default.

**Pydantic as the contract, with business-rule validation.**
`InvoiceData` enforces date formats and `total = subtotal + tax` (0.02 tolerance); line-item totals are recomputed from `quantity * unit_price`. Invalid LLM output is never returned as if it were trustworthy.

**Retry with feedback, then flag for review.**
When `total != subtotal + tax`, the extraction is re-run with the mismatch fed back to the model (`EXTRACTION_RETRIES`, default 2). If the totals still do not add up, the data is returned with `needs_review: true` and the reason, instead of being rejected. A misread amount and an invoice whose printed totals really are inconsistent look the same to the pipeline, so a person decides.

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
- **Small labeled set** — only 12 hand-labeled documents exist, so accuracy figures are indicative, not statistically meaningful; at 1.000 the set can no longer show whether a further change helps
- **Single provider** — every stage runs on Gemini, so a Gemini outage stops the pipeline
