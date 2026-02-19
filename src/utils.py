"""
Utility functions for invoice parsing.

Includes image validation, file handling, and configuration helpers.
"""

import os
from pathlib import Path
from typing import Optional

from PIL import Image
from fastapi import UploadFile


class ValidationError(Exception):
    """Custom exception for validation errors."""

    pass


def validate_image_file(file: UploadFile, max_size_mb: Optional[float] = None) -> None:
    """
    Validate uploaded image file.

    Args:
        file: Uploaded file from FastAPI
        max_size_mb: Maximum file size in megabytes

    Raises:
        ValidationError: If validation fails
    """
    # Check if file is provided
    if not file:
        raise ValidationError("No file provided")

    # Check filename
    if not file.filename:
        raise ValidationError("File must have a filename")

    # Check file extension
    allowed_extensions = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf"}
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise ValidationError(
            f"Invalid file type: {file_ext}. Allowed types: {', '.join(allowed_extensions)}"
        )

    # Check content type
    allowed_content_types = ["image/", "application/pdf"]
    if file.content_type:
        if not any(file.content_type.startswith(ct) for ct in allowed_content_types):
            raise ValidationError(f"Invalid content type: {file.content_type}")

    if max_size_mb:
        max_bytes = max_size_mb * 1024 * 1024
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        if file_size > max_bytes:
            raise ValidationError(
                f"File size ({file_size / 1024 / 1024:.2f} MB) exceeds "
                f"maximum allowed size ({max_size_mb} MB)"
            )

    if file_ext != ".pdf":
        try:
            file.file.seek(0)
            image = Image.open(file.file)
            image.verify()
            file.file.seek(0)
        except Exception as e:
            raise ValidationError(f"Invalid or corrupted image file: {e}") from e
    else:
        file.file.seek(0)


async def save_upload_file(upload_file: UploadFile, destination: Path) -> None:
    """
    Save uploaded file to disk.

    Args:
        upload_file: File from FastAPI upload
        destination: Path where file should be saved
    """
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)

        with open(destination, "wb") as buffer:
            content = await upload_file.read()
            buffer.write(content)

        await upload_file.seek(0)

    except Exception as e:
        raise IOError(f"Failed to save file to {destination}: {e}") from e


def get_config(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    Get configuration value from environment.

    Args:
        key: Configuration key
        default: Default value if key not found

    Returns:
        Configuration value or default
    """
    return os.getenv(key, default)


def get_max_file_size_mb() -> float:
    """
    Get maximum file size in MB from configuration.

    Returns:
        Maximum file size in megabytes
    """
    try:
        return float(get_config("MAX_FILE_SIZE_MB", "10"))
    except ValueError:
        return 10.0


def get_api_timeout() -> int:
    """
    Get API timeout in seconds from configuration.

    Returns:
        Timeout in seconds
    """
    try:
        return int(get_config("API_TIMEOUT_SECONDS", "60"))
    except ValueError:
        return 60
