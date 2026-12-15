from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=30000)
    model: Literal["ml", "bilstm", "transformer", "hybrid"] = "ml"
    mode: Literal["document", "learn", "dataset"] = "document"
    style: Literal["default", "comment"] = "default"  # comment: giữ chữ đầu, dấu cuối, biểu cảm như bản gốc
    preserve_style: bool = True
    normalize_abbrev: bool = False
    protected_terms: list[str] = Field(default_factory=list, max_length=100)


class Change(BaseModel):
    id: str
    start: int
    end: int
    source: str
    replacement: str
    kind: str
    explanation: str
    accepted: bool
    reason: str
    lesson_id: str | None = None


class CheckResponse(BaseModel):
    input: str
    output: str
    edits: list[Change]
    model: str
    model_revision: str = "unknown"
    mode: str
    seconds: float
    chunks: int
    offset_unit: str = "unicode_code_point"
    version: str = "1.0.0"


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=30000)
    preserve_style: bool = True
    normalize_abbrev: bool = True
    protected_terms: list[str] = Field(default_factory=list, max_length=100)


class CompareItem(BaseModel):
    model: str
    label: str
    output: str
    edits: list[Change]
    seconds: float


class CompareResponse(BaseModel):
    input: str
    results: list[CompareItem]
