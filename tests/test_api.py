"""
API-level tests using FastAPI's TestClient.

Upload validation and error-handling tests don't need any mocking (they
fail before the extraction call happens). Tests that exercise a
successful/failed extraction mock app.main.extract_nid_data directly, so
these tests run with no network access and no real API key.
"""

import sys
import os
import io

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main_module
from app.main import app
from app.services.extraction_service import ExtractionConfigError, ExtractionCallError

client = TestClient(app)


def _fake_image_bytes(fmt="PNG", size=(300, 200), color=(255, 255, 255)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    buf.seek(0)
    return buf


FULL_FIELDS = {
    "name": "Md. Rahim",
    "fatherName": "Abdul Karim",
    "motherName": "Amena Begum",
    "dateOfBirth": "1998-01-15",
    "nidNumber": "1234567890123",
    "presentAddress": "Dhaka, Bangladesh",
    "permanentAddress": "Cumilla, Bangladesh",
}


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "gemini_api_key_configured" in body


def test_missing_back_image_returns_422():
    files = {
        "front_image": ("front.png", _fake_image_bytes(), "image/png"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 422  # FastAPI rejects missing required part


def test_unsupported_file_extension_returns_400():
    files = {
        "front_image": ("front.png", _fake_image_bytes(), "image/png"),
        "back_image": ("back.gif", _fake_image_bytes(fmt="GIF"), "image/gif"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 400
    body = resp.json()
    assert body["success"] is False
    assert any("unsupported" in e.lower() for e in body["errors"])


def test_corrupted_image_returns_400():
    files = {
        "front_image": ("front.png", io.BytesIO(b"not a real image"), "image/png"),
        "back_image": ("back.png", _fake_image_bytes(), "image/png"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 400
    body = resp.json()
    assert body["success"] is False
    assert any("could not be read" in e.lower() for e in body["errors"])


def test_missing_api_key_returns_500(monkeypatch):
    def fake_extract(*args, **kwargs):
        raise ExtractionConfigError("GEMINI_API_KEY environment variable is not set.")

    monkeypatch.setattr(main_module, "extract_nid_data", fake_extract)

    files = {
        "front_image": ("front.png", _fake_image_bytes(), "image/png"),
        "back_image": ("back.png", _fake_image_bytes(), "image/png"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 500
    body = resp.json()
    assert body["success"] is False
    assert any("GEMINI_API_KEY" in e for e in body["errors"])


def test_extraction_call_failure_returns_200_with_warning(monkeypatch):
    def fake_extract(*args, **kwargs):
        raise ExtractionCallError("The extraction model could not be reached: simulated failure")

    monkeypatch.setattr(main_module, "extract_nid_data", fake_extract)

    files = {
        "front_image": ("front.png", _fake_image_bytes(), "image/png"),
        "back_image": ("back.png", _fake_image_bytes(), "image/png"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert any("could not be reached" in w for w in body["warnings"])
    assert body["data"]["name"] is None


def test_successful_extraction_returns_full_data(monkeypatch):
    monkeypatch.setattr(main_module, "extract_nid_data", lambda *a, **k: dict(FULL_FIELDS))

    files = {
        "front_image": ("front.png", _fake_image_bytes(), "image/png"),
        "back_image": ("back.png", _fake_image_bytes(), "image/png"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["data"]["name"] == "Md. Rahim"
    assert body["data"]["nidNumber"] == "1234567890123"
    assert body["warnings"] == []


def test_partial_extraction_adds_field_warnings(monkeypatch):
    partial = dict(FULL_FIELDS)
    partial["fatherName"] = None
    partial["motherName"] = None
    monkeypatch.setattr(main_module, "extract_nid_data", lambda *a, **k: partial)

    files = {
        "front_image": ("front.png", _fake_image_bytes(), "image/png"),
        "back_image": ("back.png", _fake_image_bytes(), "image/png"),
    }
    resp = client.post("/api/v1/nid/extract", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert any("fatherName" in w for w in body["warnings"])
    assert any("motherName" in w for w in body["warnings"])
