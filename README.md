# Bangladesh NID Extraction API

An AI-powered REST API that extracts structured, English-language data from
photos of a Bangladesh National ID (NID) card — front and back — using
Google's Gemini vision model.

---

## 1. Project Overview

The API accepts two images (NID front + back), sends them to Gemini with
instructions to read, structure, and translate the data, and returns
everything as structured JSON: name, father's/mother's name, date of
birth, NID number, present/permanent address.

**This project went through two architectures during development** (see
section 12, AI Usage, for the full story): it started as a fully offline
Tesseract OCR pipeline with regex field extraction and a separate
translation step, and was rebuilt around a single Gemini vision call
after real-world testing found a hard resolution/script-complexity
ceiling that classical OCR could not get past on this card's smaller
text fields. That earlier pipeline is a legitimate, defensible approach
and is described in section 12 for context — this README documents the
current, working architecture.

## 2. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| API framework | **FastAPI** (Python 3.11) | Async, automatic request/response validation via Pydantic, free auto-generated Swagger docs at `/docs`. |
| Extraction + OCR + translation | **Google Gemini API** (`latest`) | A single vision-capable LLM call reads both images and returns structured JSON directly - it handles OCR, field identification, and Bengali→English translation all at once, because it reads text contextually rather than matching pixel templates the way classical OCR engines do. |
| SDK | **google-genai** | Official Python SDK for the Gemini API. |
| Image handling | **Pillow** | Decoding/validating uploaded images. |
| Containerization | **Docker / docker-compose** | One-command startup for the evaluator. |

## 3. AI/OCR Libraries Used

- **Google Gemini API** (`latest`) - does the actual reading, structuring, and translation of the NID card content. This is the only AI component in the current architecture; there is no separate OCR engine or translation library.
- No local OCR (Tesseract, EasyOCR) is used in the current version - see section 12 for why an earlier version used Tesseract, and why it was replaced.

## 4. Architecture

```
Client
  │  multipart/form-data: front_image, back_image
  ▼
FastAPI endpoint (app/main.py)
  │
  ├─► validation_service.py    → format/size checks, safe image decoding
  │
  ├─► extraction_service.py    → single Gemini API call with both images:
  │                               reads + structures + translates in one pass
  │
  ▼
JSON response: { success, data, warnings, errors }
```

Two modules, two responsibilities: `validation_service.py` only ever
deals with "is this a well-formed image file", and `extraction_service.py`
only ever deals with "ask the model to read it and get back a validated
shape". Nothing in between to debug.

### Why a single Gemini call instead of a classical OCR pipeline

Bengali script (conjunct consonants, above/below/before/after vowel
signs) is inherently harder for pixel-template OCR (Tesseract, EasyOCR)
to segment correctly than Latin script, and this gets much worse on
small or lower-resolution text. Real testing against an actual NID card
during development traced a specific failure (Father's/Mother's Name
coming back null) all the way down to a hard resolution floor: a text
region rendered at ~60px tall could not be reliably read by Tesseract no
matter how it was preprocessed, and upscaling only introduced blur that
the model then confidently misread as plausible-but-wrong characters.

A vision-capable LLM does not have this failure mode in the same way,
because it identifies characters using learned visual-and-linguistic
context rather than matching isolated pixel shapes against a fixed set
of character templates. It also collapses three separate pipeline
stages (OCR → regex field extraction → machine translation) into one
call, which is both more robust (no brittle label-matching regex to
maintain) and simpler to explain.

### The real trade-off, stated plainly

This is not free at unlimited volume, and it requires outbound internet
access and a valid API key at request time - unlike the earlier
Tesseract version, which ran fully offline with zero configuration.
Google's Gemini API free tier (no credit card required) is generous
enough for development, testing, and a live demo - see section 6 and
section 10 for the specific numbers and caveats.

## 5. Build Instructions

```bash
git clone <this-repo-url>
cd nid-extraction-api
cp .env.example .env
# edit .env and paste in your own GEMINI_API_KEY (see section 6)
docker compose build
```

## 6. Run Instructions

### Get a free Gemini API key (one-time, ~2 minutes)

1. Go to **https://aistudio.google.com/apikey**
2. Sign in with a Google account (no credit card required).
3. Click "Create API key".
4. Copy the key into your `.env` file:
   ```
   GEMINI_API_KEY=your-actual-key-here
   ```

### Run

**Option A — docker compose (preferred):**
```bash
docker compose up
```

**Option B — plain Docker:**
```bash
docker build -t nid-extraction-api .
docker run -p 8000:8000 -e GEMINI_API_KEY=your-actual-key-here nid-extraction-api
```

Once running, the API is available at `http://localhost:8000`, with
interactive Swagger docs at:

```
http://localhost:8000/docs
```

### Free tier limits (as of this writing - verify current numbers at ai.google.dev, since these change)

`latest` on the free tier: roughly 10 requests/minute and
250 requests/day, more than sufficient for development and a live demo.
If you hit a rate limit during heavy testing, `latest-lite`
(configurable in `app/config.py`) has a higher daily quota at some cost
to extraction accuracy.

## 7. API Endpoints

### `POST /api/v1/nid/extract`

Accepts two image files as `multipart/form-data`.

| Field | Type | Required |
|---|---|---|
| `front_image` | file (JPG/JPEG/PNG) | Yes |
| `back_image` | file (JPG/JPEG/PNG) | Yes |

**Example request (curl):**
```bash
curl -X POST http://localhost:8000/api/v1/nid/extract \
  -F "front_image=@/path/to/nid_front.jpg" \
  -F "back_image=@/path/to/nid_back.jpg"
```

**Example response:**
```json
{
  "success": true,
  "data": {
    "name": "Md. Rahim",
    "fatherName": "Abdul Karim",
    "motherName": "Amena Begum",
    "dateOfBirth": "1998-01-15",
    "nidNumber": "1234567890123",
    "presentAddress": "Dhaka, Bangladesh",
    "permanentAddress": "Cumilla, Bangladesh"
  },
  "warnings": [],
  "errors": []
}
```

If a field can't be read, `data` still returns with that field as
`null`, and a corresponding message is added to `warnings` — the request
does not fail outright (Functional Requirement 5).

### `GET /health`

```json
{ "status": "ok", "gemini_api_key_configured": true }
```

Reports whether `GEMINI_API_KEY` is set - this is the most common
deployment misconfiguration, so it's checked directly rather than only
surfacing as a failure on the first real request.

## 8. Error Handling Behavior

| Scenario | HTTP status | Response |
|---|---|---|
| Missing front or back image | 422 | FastAPI's standard validation error |
| Unsupported file extension/content-type | 400 | `{"success": false, "errors": ["... unsupported ..."]}` |
| Corrupted / unreadable image file | 400 | `{"success": false, "errors": ["... could not be read ..."]}` |
| `GEMINI_API_KEY` not set | **500** | Deployment problem, not a bad request - clear message pointing to the fix |
| Gemini API unreachable / rate-limited / malformed response | **200** | `{"success": true, "data": {...all null...}, "warnings": [...]}` - the images were valid, so this is reported as a warning, not a failure |
| Valid images, but some fields not legible | **200** | `{"success": true, "data": {...with some nulls...}, "warnings": [...]}` |
| Unexpected internal error | 500 | Generic message; details logged server-side |

## 9. Assumptions

- The uploaded images are photos or scans of an actual Bangladesh NID card, correctly oriented.
- Front and back images are supplied separately.
- Father's/Mother's Name may appear on either side of the card depending on the NID generation (older laminated cards: front; newer Smart NID cards: back) - the model is shown both images together so this doesn't need to be hardcoded to one side.
- Where a card prints only one general "Address" field rather than separate present/permanent addresses, the same value is used for both.

## 10. Limitations

- **Requires internet access and a valid API key at request time.** Unlike a local OCR engine, there's no fully-offline fallback in the current architecture.
- **Not unlimited-free.** The Gemini free tier covers development/testing/demo comfortably (see section 6), but has a daily request quota; a production deployment at real volume would need a paid tier.
- **Free tier data privacy.** Google's free tier terms allow submitted content to be used to improve their models (this is documented on Google's own pricing/terms pages - verify current wording before using this with real people's ID documents). For a real production KYC system handling actual customer PII, a paid tier with different data-handling terms (or an on-premise model) would be the appropriate choice - this matters specifically because NID cards are sensitive personal documents, not because of anything specific to this project's code.
- **Model output can vary slightly between calls**, as with any LLM. `temperature=0` is set to minimize this, but it isn't a hard guarantee of byte-identical output every time the way a deterministic regex pipeline is.
- **No confidence scores per field** the way some OCR pipelines expose - the model either returns a value or `null`; there isn't a "70% confident" middle state to surface to the caller.

## 11. Testing

```bash
pip install -r requirements.txt
pip install pytest
python -m pytest tests/ -v
```

All automated tests mock the Gemini client - they run with **no network
access and no real API key required**, and test our own error-handling
and response-shaping logic, not the model's extraction accuracy. Model
accuracy against real cards has to be verified by hand:

```bash
export GEMINI_API_KEY=your-actual-key-here   # or source your .env file
python debug_extract.py path/to/front.jpg path/to/back.jpg
```

This prints the raw structured result and flags any fields that came
back empty, for troubleshooting a specific image.

## 12. AI Usage

This project was built with assistance from **Claude (Anthropic)**, and
went through two full architectures.

### Version 1: Tesseract OCR + regex + machine translation

**Initial approach:** local Tesseract OCR (Bengali + English language
packs) with image preprocessing, label-anchored regex field extraction,
and a two-step Bengali→English translation (gazetteer substitution +
`deep-translator`). This ran fully offline with zero API keys.

**How it was verified:** the full pipeline was tested end-to-end against
both synthetic images (rendered with real Bengali text) and a real NID
photo. This caught and fixed three real defects:
1. Image preprocessing was distorting a Bengali label and causing a
   misread field - fixed by running OCR twice (raw + enhanced) and
   taking whichever pass succeeded per field.
2. Translation failures (no network access) were silently swallowed -
   fixed by surfacing them as explicit warnings.
3. Father's/Mother's Name extraction assumed a fixed card side (front),
   which broke on a real Smart NID card that prints those fields on the
   back - fixed by searching both images for these two fields.

**Why it was replaced:** further real-image testing traced a remaining
failure (Father's/Mother's Name still null after the fix above) down to
a genuine resolution ceiling - the printed text was only ~60px tall in
the source image, below what Tesseract's Bengali model could reliably
read regardless of preprocessing, page-segmentation mode, or upscaling.
This was confirmed methodically: a cropped, isolated test of just that
line still produced garbled output, ruling out layout/segmentation as
the cause.

### Version 2 (current): Gemini vision API

**Why this replaced Version 1:** a vision-capable LLM reads text using
contextual/linguistic understanding rather than pixel-template matching,
which does not hit the same resolution/script-complexity wall. It also
collapses OCR, field extraction, and translation into a single call.

**Example prompts used during development:**
- *"The father's/mother's name field is coming back null even on a real card where I can see the text is legible - help me debug why."*
- *"Switch the OCR backend to Gemini's vision API instead of Tesseract/EasyOCR - give me the current free tier and pricing details first."*

**How this version was verified:** the SDK's `Part.from_bytes` and
`GenerateContentConfig` interfaces were checked directly against the
installed `google-genai` package (not assumed from memory) before
writing the extraction service, since this is a fast-moving API surface.
All 14 automated tests (mocking the Gemini client) pass. **What could
NOT be verified in the development environment: an actual live call to
Gemini with a real API key and a real NID photo** - there was no API key
available in that environment. This must be verified by the person
running this project before presenting or submitting it - see section 11.

