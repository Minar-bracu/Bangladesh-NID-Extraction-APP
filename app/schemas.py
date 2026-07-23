"""
Pydantic models defining the API's response shape.

Using explicit schemas (instead of returning raw dicts) gives us automatic
request/response validation and auto-generated Swagger documentation for
free, courtesy of FastAPI.
"""

from typing import Optional, List
from pydantic import BaseModel, Field


class NIDData(BaseModel):
    """Structured fields extracted from a Bangladesh NID card."""

    name: Optional[str] = Field(None, description="Full name in English")
    fatherName: Optional[str] = Field(None, description="Father's name, translated to English")
    motherName: Optional[str] = Field(None, description="Mother's name, translated to English")
    dateOfBirth: Optional[str] = Field(None, description="Date of birth, normalized to YYYY-MM-DD")
    nidNumber: Optional[str] = Field(None, description="National ID number")
    presentAddress: Optional[str] = Field(None, description="Present address, translated to English")
    permanentAddress: Optional[str] = Field(None, description="Permanent address, translated to English")


class NIDExtractionResponse(BaseModel):
    """Top-level API response envelope."""

    success: bool
    data: Optional[NIDData] = None
    warnings: List[str] = Field(
        default_factory=list,
        description="Non-fatal issues, e.g. a field that could not be confidently extracted.",
    )
    errors: List[str] = Field(
        default_factory=list,
        description="Fatal issues that prevented the request from being processed.",
    )


class HealthResponse(BaseModel):
    status: str
    gemini_api_key_configured: bool
