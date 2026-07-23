"""
NID Extraction API - main application.

Endpoint flow for POST /api/v1/nid/extract:

  1. Validate both uploaded images (validation_service).
  2. Send both images to Gemini in a single call, which reads, structures,
     and translates the data all at once (extraction_service).
  3. Assemble the JSON response, noting any fields the model could not
     read as warnings rather than failing the whole request.

Design choice: validation failures (missing/corrupt/wrong-format images)
return HTTP 400 - the request itself was invalid. A missing API key is a
deployment problem, not a request problem, so it returns HTTP 500 with a
clear message rather than a generic error. Everything downstream of a
valid pair of images and a working extraction call returns HTTP 200,
even if some fields came back empty, per Functional Requirement 5
("handle partial extraction gracefully").
"""

import logging

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

from app.schemas import NIDExtractionResponse, NIDData, HealthResponse
from app.services.validation_service import validate_and_decode, ImageValidationError
from app.services.extraction_service import (
    extract_nid_data,
    ExtractionConfigError,
    ExtractionCallError,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nid-extraction-api")

app = FastAPI(
    title="Bangladesh NID Extraction API",
    description=(
        "Extracts structured, English-language data from photos of a "
        "Bangladesh National ID card (front + back), using Google's "
        "Gemini vision model."
    ),
    version="2.0.0",
)

REQUIRED_FIELDS = [
    "name", "fatherName", "motherName", "dateOfBirth",
    "nidNumber", "presentAddress", "permanentAddress",
]


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Simple liveness check; also reports whether GEMINI_API_KEY is set,
    since a missing key is the most common deployment misconfiguration."""
    import os
    from app.config import GEMINI_API_KEY_ENV_VAR
    api_key_configured = bool(os.environ.get(GEMINI_API_KEY_ENV_VAR))
    return HealthResponse(status="ok", gemini_api_key_configured=api_key_configured)


@app.post("/api/v1/nid/extract", response_model=NIDExtractionResponse, tags=["NID"])
async def extract_nid(
    front_image: UploadFile = File(..., description="Photo of the NID front side"),
    back_image: UploadFile = File(..., description="Photo of the NID back side"),
):
    warnings = []

    # --- Step 1: validate + decode both images ---
    try:
        front_pil = await validate_and_decode(front_image, "Front")
        back_pil = await validate_and_decode(back_image, "Back")
    except ImageValidationError as exc:
        return JSONResponse(
            status_code=400,
            content=NIDExtractionResponse(success=False, errors=[exc.message]).model_dump(),
        )

    # --- Step 2: extract via Gemini (OCR + structuring + translation in one call) ---
    try:
        fields = extract_nid_data(front_pil, back_pil)
    except ExtractionConfigError as exc:
        # Deployment misconfiguration (missing API key) - not the caller's fault.
        return JSONResponse(
            status_code=500,
            content=NIDExtractionResponse(success=False, errors=[str(exc)]).model_dump(),
        )
    except ExtractionCallError as exc:
        # The request itself was fine; the extraction call failed (network,
        # quota, malformed model output). Report as a warning with no data,
        # rather than a hard failure, since the images were valid.
        warnings.append(str(exc))
        fields = {field: None for field in REQUIRED_FIELDS}

    # --- Step 3: note any individual fields that came back empty ---
    for field_name in REQUIRED_FIELDS:
        if not fields.get(field_name):
            warnings.append(f"Could not extract '{field_name}' from the provided images.")

    data = NIDData(**fields)

    return NIDExtractionResponse(success=True, data=data, warnings=warnings)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    """Catch-all so an unexpected internal error never leaks a raw stack
    trace to the caller - returns a clean, generic 500 instead."""
    logger.exception("Unhandled error while processing request")
    return JSONResponse(
        status_code=500,
        content=NIDExtractionResponse(
            success=False, errors=["An unexpected internal error occurred."]
        ).model_dump(),
    )
