"""
Central configuration for the NID Extraction API.
"""

# --- Upload validation ---
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per image

# --- Extraction model ---
# Uses Google's Gemini API (free tier, no credit card required) instead of
# a local OCR engine. See README "Why Gemini instead of Tesseract/EasyOCR"
# for the reasoning behind this choice.
#
# "gemini-flash-latest" is an ALIAS, not a pinned model version - Google
# auto-swaps it to whatever their current stable Flash-tier model is
# (confirmed via ai.google.dev/gemini-api/docs/models). This is
# deliberate: a hardcoded model string like "gemini-2.5-flash" can (and,
# during this project's own development, did) get retired for new API
# keys with no warning. The alias exists specifically to avoid that
# failure mode - Google commits to a 2-week email notice before ever
# changing what a "latest" alias points to.
#
# If you hit free-tier rate limits during heavy testing, a Flash-Lite
# model (check current options at ai.google.dev/gemini-api/docs/models)
# trades some accuracy for a higher daily request quota.
GEMINI_MODEL = "gemini-flash-latest"

# Name of the environment variable holding the API key. Never hardcode
# the key itself - it's read from the environment at request time.
GEMINI_API_KEY_ENV_VAR = "GEMINI_API_KEY"

# Safety cap: if the model ever returns something unexpectedly large,
# don't let it balloon the response indefinitely.
MAX_MODEL_OUTPUT_TOKENS = 2000