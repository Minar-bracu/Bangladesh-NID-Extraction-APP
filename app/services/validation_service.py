"""
Validation service.

Responsible for everything in Functional Requirement 5 (Error Handling)
that relates to the *input* side: missing files, unsupported formats, and
unreadable/corrupted images. Extraction-side partial failures are handled
separately in parser_service.py.
"""

import io
from PIL import Image, UnidentifiedImageError
from fastapi import UploadFile

from app.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_CONTENT_TYPES,
    MAX_UPLOAD_SIZE_BYTES,
)


class ImageValidationError(Exception):
    """Raised when an uploaded file fails validation. Carries a
    human-readable message that is safe to return directly to the caller."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _has_allowed_extension(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in ALLOWED_EXTENSIONS


async def validate_and_decode(upload: UploadFile, side_label: str) -> Image.Image:
    """
    Validate a single uploaded NID image and decode it into a PIL Image.

    Raises ImageValidationError with a message describing exactly what
    went wrong, so the API layer can return a meaningful error (Functional
    Requirement 5) instead of a generic 500.
    """
    if upload is None:
        raise ImageValidationError(f"{side_label} image is missing. Both NID front and back images are required.")

    if not upload.filename or not _has_allowed_extension(upload.filename):
        raise ImageValidationError(
            f"{side_label} image has an unsupported file extension. "
            f"Allowed formats: JPG, JPEG, PNG."
        )

    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            f"{side_label} image has an unsupported content type '{upload.content_type}'. "
            f"Allowed formats: JPG, JPEG, PNG."
        )

    raw_bytes = await upload.read()

    if not raw_bytes:
        raise ImageValidationError(f"{side_label} image is empty.")

    if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ImageValidationError(
            f"{side_label} image exceeds the maximum allowed size of "
            f"{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB."
        )

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()  # Force a full decode now, so corrupt files fail here, not later.
    except UnidentifiedImageError:
        raise ImageValidationError(
            f"{side_label} image could not be read. The file may be corrupted "
            f"or is not a valid image."
        )
    except Exception:
        raise ImageValidationError(f"{side_label} image could not be processed due to an unexpected error.")

    # Normalize to RGB so downstream OCR/preprocessing always sees a
    # consistent 3-channel image, regardless of source format (e.g. a
    # PNG with an alpha channel or a grayscale JPEG).
    return image.convert("RGB")
