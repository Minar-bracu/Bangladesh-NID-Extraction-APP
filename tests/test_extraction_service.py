# -*- coding: utf-8 -*-
"""
Unit tests for extraction_service.py.

These tests mock the Gemini client entirely - they do NOT make real API
calls (no network, no API key needed to run these). This tests our
error-handling and response-parsing logic in isolation from Google's
actual model behavior, which is exactly the layer we're responsible for
getting right; the model's own accuracy has to be verified separately,
by hand, against a real key and real NID photos (see README).
"""

import sys
import os
import json
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image

from app.services import extraction_service
from app.services.extraction_service import (
    extract_nid_data,
    ExtractionConfigError,
    ExtractionCallError,
)


def _blank_image():
    return Image.new("RGB", (100, 100), "white")


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    def __init__(self, response=None, exception=None):
        self._response = response
        self._exception = exception

    def generate_content(self, **kwargs):
        if self._exception:
            raise self._exception
        return self._response


class _FakeClient:
    def __init__(self, response=None, exception=None):
        self.models = _FakeModels(response=response, exception=exception)


VALID_JSON = json.dumps({
    "name": "Md. Rahim",
    "fatherName": "Abdul Karim",
    "motherName": "Amena Begum",
    "dateOfBirth": "1998-01-15",
    "nidNumber": "1234567890123",
    "presentAddress": "Dhaka, Bangladesh",
    "permanentAddress": "Cumilla, Bangladesh",
})


def test_missing_api_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ExtractionConfigError):
        extract_nid_data(_blank_image(), _blank_image())


def test_successful_extraction_returns_all_fields(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")
    monkeypatch.setattr(
        extraction_service.genai, "Client",
        lambda api_key: _FakeClient(response=_FakeResponse(VALID_JSON)),
    )

    result = extract_nid_data(_blank_image(), _blank_image())

    assert result["name"] == "Md. Rahim"
    assert result["fatherName"] == "Abdul Karim"
    assert result["nidNumber"] == "1234567890123"
    assert result["presentAddress"] == "Dhaka, Bangladesh"


def test_partial_extraction_missing_fields_become_none(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")
    partial_json = json.dumps({"name": "Md. Rahim", "nidNumber": "1234567890123"})
    monkeypatch.setattr(
        extraction_service.genai, "Client",
        lambda api_key: _FakeClient(response=_FakeResponse(partial_json)),
    )

    result = extract_nid_data(_blank_image(), _blank_image())

    assert result["name"] == "Md. Rahim"
    assert result["fatherName"] is None
    assert result["motherName"] is None


def test_malformed_json_raises_call_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")
    monkeypatch.setattr(
        extraction_service.genai, "Client",
        lambda api_key: _FakeClient(response=_FakeResponse("not valid json {{{")),
    )

    with pytest.raises(ExtractionCallError):
        extract_nid_data(_blank_image(), _blank_image())


def test_empty_response_raises_call_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")
    monkeypatch.setattr(
        extraction_service.genai, "Client",
        lambda api_key: _FakeClient(response=_FakeResponse("")),
    )

    with pytest.raises(ExtractionCallError):
        extract_nid_data(_blank_image(), _blank_image())


def test_network_failure_raises_call_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-testing")
    monkeypatch.setattr(
        extraction_service.genai, "Client",
        lambda api_key: _FakeClient(exception=ConnectionError("simulated network failure")),
    )

    with pytest.raises(ExtractionCallError):
        extract_nid_data(_blank_image(), _blank_image())
