"""
Unit tests for utility functions.

Tests image validation, file handling, and configuration helpers.
"""

import io
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image
from fastapi import UploadFile

from src.utils import (
    ValidationError,
    get_api_timeout,
    get_config,
    get_max_file_size_mb,
    validate_image_file,
)


class TestValidateImageFile:
    """Tests for image file validation."""

    def create_mock_upload_file(
        self,
        filename: str = "test.png",
        content_type: str = "image/png",
        file_size: int = 1024,
        valid_image: bool = True
    ) -> UploadFile:
        """Helper to create mock UploadFile."""
        if valid_image:
            # Create a valid PNG image
            img = Image.new("RGB", (100, 100), color="white")
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            img_bytes.seek(0)
            file_content = img_bytes
        else:
            # Create invalid content
            file_content = io.BytesIO(b"invalid image data")

        mock_file = Mock(spec=UploadFile)
        mock_file.filename = filename
        mock_file.content_type = content_type
        mock_file.file = file_content

        return mock_file

    def test_valid_png_file(self):
        """Test validation passes for valid PNG."""
        file = self.create_mock_upload_file(filename="test.png")
        validate_image_file(file)  # Should not raise

    def test_valid_jpg_file(self):
        """Test validation passes for valid JPG."""
        file = self.create_mock_upload_file(
            filename="test.jpg",
            content_type="image/jpeg"
        )
        validate_image_file(file)  # Should not raise

    def test_no_file_provided(self):
        """Test validation fails when no file provided."""
        with pytest.raises(ValidationError, match="No file provided"):
            validate_image_file(None)

    def test_no_filename(self):
        """Test validation fails when filename is missing."""
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = None

        with pytest.raises(ValidationError, match="must have a filename"):
            validate_image_file(mock_file)

    def test_invalid_extension(self):
        """Test validation fails for invalid file extension."""
        file = self.create_mock_upload_file(filename="test.txt")

        with pytest.raises(ValidationError, match="Invalid file type"):
            validate_image_file(file)

    def test_invalid_content_type(self):
        """Test validation fails for non-image/pdf content type."""
        file = self.create_mock_upload_file(
            filename="test.png",
            content_type="text/plain"
        )

        with pytest.raises(ValidationError, match="Invalid content type"):
            validate_image_file(file)

    def test_file_too_large(self):
        """Test validation fails when file exceeds size limit."""
        file = self.create_mock_upload_file()

        with pytest.raises(ValidationError, match="exceeds maximum"):
            validate_image_file(file, max_size_mb=0.0001)  # Very small limit

    def test_corrupted_image(self):
        """Test validation fails for corrupted image."""
        file = self.create_mock_upload_file(valid_image=False)

        with pytest.raises(ValidationError, match="Invalid or corrupted"):
            validate_image_file(file)

    def test_allowed_extensions(self):
        """Test all allowed extensions pass validation."""
        allowed = ["test.png", "test.jpg", "test.jpeg", "test.gif", "test.webp"]

        for filename in allowed:
            file = self.create_mock_upload_file(filename=filename)
            validate_image_file(file)  # Should not raise


class TestGetConfig:
    """Tests for configuration helpers."""

    @patch.dict("os.environ", {"TEST_KEY": "test_value"})
    def test_get_existing_config(self):
        """Test getting existing environment variable."""
        assert get_config("TEST_KEY") == "test_value"

    @patch.dict("os.environ", {}, clear=True)
    def test_get_missing_config_with_default(self):
        """Test getting missing config returns default."""
        assert get_config("MISSING_KEY", "default") == "default"

    @patch.dict("os.environ", {}, clear=True)
    def test_get_missing_config_no_default(self):
        """Test getting missing config without default returns None."""
        assert get_config("MISSING_KEY") is None


class TestGetMaxFileSizeMb:
    """Tests for max file size configuration."""

    @patch.dict("os.environ", {"MAX_FILE_SIZE_MB": "20"})
    def test_get_configured_size(self):
        """Test getting configured max file size."""
        assert get_max_file_size_mb() == 20.0

    @patch.dict("os.environ", {}, clear=True)
    def test_get_default_size(self):
        """Test getting default max file size."""
        assert get_max_file_size_mb() == 10.0

    @patch.dict("os.environ", {"MAX_FILE_SIZE_MB": "invalid"})
    def test_get_invalid_size_returns_default(self):
        """Test invalid value returns default."""
        assert get_max_file_size_mb() == 10.0


class TestGetApiTimeout:
    """Tests for API timeout configuration."""

    @patch.dict("os.environ", {"API_TIMEOUT_SECONDS": "120"})
    def test_get_configured_timeout(self):
        """Test getting configured timeout."""
        assert get_api_timeout() == 120

    @patch.dict("os.environ", {}, clear=True)
    def test_get_default_timeout(self):
        """Test getting default timeout."""
        assert get_api_timeout() == 60

    @patch.dict("os.environ", {"API_TIMEOUT_SECONDS": "invalid"})
    def test_get_invalid_timeout_returns_default(self):
        """Test invalid value returns default."""
        assert get_api_timeout() == 60
