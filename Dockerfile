# Bangladesh NID Extraction API - Docker image
#
# Base: python:3.11-slim. No system OCR engine is needed anymore -
# extraction happens via the Gemini API, so this image is much smaller
# and simpler than the earlier Tesseract-based version.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

# GEMINI_API_KEY must be provided at runtime (see docker-compose.yml and
# README) - it is intentionally NOT baked into the image.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
