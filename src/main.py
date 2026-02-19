"""
FastAPI application for invoice parsing.

Provides a RESTful API endpoint for extracting structured data from invoice images
using DSPy-powered LLM parsing.
"""

import asyncio
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.parsers import InvoiceParser
from src.models import (
    BatchInvoiceResult,
    BatchParseResponse,
    ErrorResponse,
    ParseInvoiceResponse,
)
from src.utils import (
    ValidationError,
    get_max_file_size_mb,
    save_upload_file,
    validate_image_file,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global invoice parser instance
invoice_parser: InvoiceParser = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown."""
    # Startup: Initialize DSPy parser
    global invoice_parser
    try:
        invoice_parser = InvoiceParser()
        logger.info("Invoice parser initialized successfully")
    except Exception as e:
        logger.warning(f"Failed to initialize invoice parser: {e}")
        logger.info("Parser will be initialized on first request")

    yield

    # Shutdown: Cleanup if needed
    logger.info("Shutting down invoice parser API")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="Invoice Parser API",
    description="An agentic AI pipeline for extracting structured data from invoices using DSPy",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - health check."""
    return {
        "status": "healthy",
        "service": "Invoice Parser API",
        "version": "0.1.0",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check endpoint."""
    parser_status = "ready" if invoice_parser else "not initialized"

    return {
        "status": "healthy",
        "parser": parser_status,
        "model": invoice_parser.model if invoice_parser else "unknown",
    }


@app.post(
    "/parse-invoice",
    response_model=BatchParseResponse,
    status_code=status.HTTP_200_OK,
    tags=["Invoice"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def parse_invoice(
    files: list[UploadFile] = File(
        ..., description="One or more invoice files (PNG, JPG, PDF, etc.)"
    ),
    extract_line_items: bool = Form(
        default=True, description="Whether to extract individual line items"
    ),
):
    """
    Parse one or more invoice files and extract structured data.

    Accepts single or multiple invoice files (PNG, JPG, PDF, etc.) and returns
    structured JSON with:
    - Invoice number
    - Date
    - Vendor name
    - Total amount
    - Currency
    - Line items (optional)

    **Single file**: Upload one file, get one result
    **Multiple files**: Upload multiple files (same or mixed types), get individual results for each

    Files are processed independently - if some fail, others may still succeed.
    The parsing is powered by DSPy with vision-capable LLMs for robust extraction.
    """
    global invoice_parser

    # Lazy initialization if parser wasn't ready at startup
    if invoice_parser is None:
        try:
            invoice_parser = InvoiceParser()
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to initialize parser: {str(e)}",
            ) from e

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided",
        )

    temp_files = []

    async def process_file(uploaded_file: UploadFile) -> BatchInvoiceResult:
        result = BatchInvoiceResult(
            filename=uploaded_file.filename or "unknown",
            success=False,
            data=None,
            error=None,
        )
        temp_file = None
        try:
            max_size_mb = get_max_file_size_mb()
            validate_image_file(uploaded_file, max_size_mb=max_size_mb)

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(uploaded_file.filename).suffix
            ) as tmp:
                temp_file = Path(tmp.name)
                temp_files.append(temp_file)

            await save_upload_file(uploaded_file, temp_file)

            invoice_data = await asyncio.to_thread(
                invoice_parser.parse_invoice, temp_file, extract_line_items=extract_line_items
            )

            result.success = True
            result.data = invoice_data

        except ValidationError as e:
            result.error = f"Validation error: {str(e)}"
        except ValueError as e:
            result.error = f"Parse error: {str(e)}"
        except RuntimeError as e:
            result.error = f"Extraction failed: {str(e)}"
        except Exception as e:
            result.error = f"Unexpected error: {str(e)}"

        return result

    try:
        results = await asyncio.gather(*[process_file(f) for f in files])

        successful = sum(1 for r in results if r.success)
        failed = len(results) - successful

        return BatchParseResponse(
            total_files=len(results),
            successful=successful,
            failed=failed,
            results=list(results),
        )

    finally:
        for temp_file in temp_files:
            if temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass


@app.post(
    "/parse",
    response_model=ParseInvoiceResponse,
    status_code=status.HTTP_200_OK,
    tags=["Invoice"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def parse(
    file: UploadFile = File(..., description="A single invoice file (PNG, JPG, PDF, etc.)"),
    extract_line_items: bool = Form(
        default=True, description="Whether to extract individual line items"
    ),
):
    """
    Parse a single invoice file and return structured data.

    Returns a flat response with:
    - `success`: whether extraction succeeded
    - `data`: structured invoice fields (null on failure)
    - `error`: error message (null on success)
    """
    global invoice_parser

    if invoice_parser is None:
        try:
            invoice_parser = InvoiceParser()
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to initialize parser: {str(e)}",
            ) from e

    temp_file = None
    try:
        max_size_mb = get_max_file_size_mb()
        validate_image_file(file, max_size_mb=max_size_mb)

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(file.filename).suffix
        ) as tmp:
            temp_file = Path(tmp.name)

        await save_upload_file(file, temp_file)

        invoice_data = await asyncio.to_thread(
            invoice_parser.parse_invoice, temp_file, extract_line_items=extract_line_items
        )
        return ParseInvoiceResponse(success=True, data=invoice_data, error=None)

    except ValidationError as e:
        return ParseInvoiceResponse(success=False, data=None, error=f"Validation error: {e}")
    except ValueError as e:
        return ParseInvoiceResponse(success=False, data=None, error=f"Parse error: {e}")
    except RuntimeError as e:
        return ParseInvoiceResponse(success=False, data=None, error=f"Extraction failed: {e}")
    except Exception as e:
        return ParseInvoiceResponse(success=False, data=None, error=f"Unexpected error: {e}")
    finally:
        if temp_file and temp_file.exists():
            try:
                temp_file.unlink()
            except Exception:
                pass


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Custom handler for HTTP exceptions to ensure consistent error format."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            detail=exc.detail, error_code=f"HTTP_{exc.status_code}"
        ).model_dump(),
    )


# Entry point for running with uvicorn directly
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
