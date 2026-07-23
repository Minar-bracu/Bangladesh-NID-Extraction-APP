# -*- coding: utf-8 -*-
"""
Standalone debugging tool - run this against your own NID photos to see
the raw Gemini response before it's wrapped into the API's response
envelope. Useful for checking exactly what the model read/returned when
a field comes back null or wrong.

Requires GEMINI_API_KEY to be set in your environment (or in a .env file
you've loaded) - this makes a REAL API call, unlike the automated tests.

Usage:
    python debug_extract.py path/to/front.jpg path/to/back.jpg
"""
import sys
import json
from PIL import Image

from app.services.extraction_service import extract_nid_data, ExtractionConfigError, ExtractionCallError


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python debug_extract.py <front_image> <back_image>")
        sys.exit(1)

    front = Image.open(sys.argv[1]).convert("RGB")
    back = Image.open(sys.argv[2]).convert("RGB")

    try:
        result = extract_nid_data(front, back)
    except ExtractionConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        sys.exit(1)
    except ExtractionCallError as exc:
        print(f"CALL ERROR: {exc}")
        sys.exit(1)

    print(json.dumps(result, indent=2, ensure_ascii=False))

    empty_fields = [k for k, v in result.items() if not v]
    if empty_fields:
        print(f"\nFields the model could not read: {empty_fields}")
        print(
            "Check that this field is actually visible/legible in the source "
            "image at full resolution. If it clearly is, try re-running - "
            "vision model output can vary slightly between calls."
        )
