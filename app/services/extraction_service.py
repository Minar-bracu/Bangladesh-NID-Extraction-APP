"""
Extraction service (Gemini vision backend).

Replaces the earlier Tesseract/EasyOCR + regex + machine-translation
pipeline with a single call to Google's Gemini API. Both NID images are
sent directly to the model along with instructions to read, structure,
and translate the data in one pass.

Why this replaced classical OCR: real-world testing (see README "Why
Gemini instead of Tesseract/EasyOCR") found that label-anchored regex
over OCR text broke down on small/low-contrast text regions regardless
of preprocessing - a hard resolution/script-complexity ceiling that
generic OCR engines hit but a vision-capable LLM does not, because it
reads text using contextual understanding rather than raw pixel-template
matching.

Trade-off, stated plainly: this needs an API key and outbound internet
access at request time, and is not literally free at unlimited volume -
though Gemini's free tier (no credit card required) comfortably covers
development, testing, and a live demo. See README for the exact
rate limits and the data-privacy note for the free tier.
"""

import os
import json
import logging

from PIL import Image
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config import GEMINI_MODEL, GEMINI_API_KEY_ENV_VAR, MAX_MODEL_OUTPUT_TOKENS
from app.schemas import NIDData

logger = logging.getLogger("nid-extraction-api")


class ExtractionConfigError(Exception):
    """Raised when the service is misconfigured (e.g. missing API key) -
    distinct from a per-request failure, since this needs a deployment
    fix, not a different image."""


class ExtractionCallError(Exception):
    """Raised when the Gemini API call itself fails (network, quota,
    invalid key, etc). Carries a message safe to surface as a warning."""


_PROMPT = """You are reading a Bangladesh National ID (NID) card. You are given two \
images: the FRONT of the card and the BACK of the card.

Extract the following fields and return them as JSON matching the given \
schema:
- name: the person's full name, in English. If the card only prints the \
name in Bengali script, translate it to English (a natural romanization, \
not a literal word-for-word gloss).
- fatherName: the father's name, in English (translate from Bengali if \
needed, following the same rule as above). This field may be printed on \
either the FRONT or the BACK of the card depending on the card's design - \
check both images.
- motherName: same as fatherName, but for the mother.
- dateOfBirth: normalize to YYYY-MM-DD format.
- nidNumber: the National ID number (digits only, no spaces).
- presentAddress: the present/current address, translated to English. \
Preserve the actual meaning and place names (use standard English \
spellings for Bangladeshi place names, e.g. "Dhaka", "Cumilla", "Chittagong") \
rather than a literal word-for-word translation. If the card only prints \
a single general "Address" field rather than separate present/permanent \
addresses, use that same value for both fields.
- permanentAddress: same rule as presentAddress.

If a field is genuinely not present or not legible on either image, set \
it to null rather than guessing. Do not fabricate any value."""


def _image_to_part(image: Image.Image) -> types.Part:
    """Convert a PIL Image to a Gemini `Part` the API can read."""
    import io
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")


def _get_client() -> genai.Client:
    api_key = os.environ.get(GEMINI_API_KEY_ENV_VAR)
    if not api_key:
        raise ExtractionConfigError(
            f"{GEMINI_API_KEY_ENV_VAR} environment variable is not set. "
            f"Get a free key at https://aistudio.google.com/apikey and set "
            f"it before starting the container (see README)."
        )
    return genai.Client(api_key=api_key)


def extract_nid_data(front_image: Image.Image, back_image: Image.Image) -> dict:
    """
    Send both NID images to Gemini and return a dict of the seven fields
    defined in NIDData, with any field the model couldn't read set to
    None rather than raising.

    Raises ExtractionConfigError if the API key is missing (a deployment
    problem) or ExtractionCallError if the API call itself fails (a
    per-request problem the caller should surface as a warning, per
    Functional Requirement 5's "handle partial extraction gracefully").
    """
    client = _get_client()

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                _PROMPT,
                "FRONT of the NID card:",
                _image_to_part(front_image),
                "BACK of the NID card:",
                _image_to_part(back_image),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=NIDData,
                temperature=0,
                max_output_tokens=MAX_MODEL_OUTPUT_TOKENS,
            ),
        )
    except APIError as exc:
        logger.exception("Gemini API call failed")
        raise ExtractionCallError(f"The extraction model could not be reached: {exc}")
    except Exception as exc:
        logger.exception("Unexpected error calling Gemini")
        raise ExtractionCallError(f"Unexpected error during extraction: {exc}")

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise ExtractionCallError("The extraction model returned an empty response.")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error("Gemini response was not valid JSON: %r", raw_text)
        raise ExtractionCallError("The extraction model returned a malformed response.")

    # Ensure every expected key is present (missing -> None) rather than
    # trusting the model's output shape blindly.
    expected_fields = NIDData.model_fields.keys()
    return {field: data.get(field) for field in expected_fields}
