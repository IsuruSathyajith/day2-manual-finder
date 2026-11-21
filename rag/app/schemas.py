"""Data shapes: the Unit (search_text vs artefact, tied by provenance) and API types."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

UnitType = Literal["text", "figure", "table"]


class Provenance(BaseModel):
    document: str
    page: Optional[int] = None
    unit_id: str
    bbox: Optional[list[float]] = None
    source_path: Optional[str] = None

    def is_sourced(self) -> bool:
        """document > page > unit id must all resolve. No page = not a sourced answer."""
        return bool(self.document) and bool(self.unit_id) and isinstance(self.page, int) and self.page >= 1

    def citation(self) -> str:
        return f"{self.document} › p.{self.page} › {self.unit_id}"


class Unit(BaseModel):
    """Every stored thing. ``search_text`` is what we EMBED, ``artefact`` is what we RETURN.

    artefact by type:
      text:   {"text": str}
      figure: {"image_path": str (relative to data dir), "caption_source": str}
      table:  {"columns": [str], "rows": [[str]], "image_path": optional str}
    """

    type: UnitType
    search_text: str = ""
    artefact: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def unit_id(self) -> str:
        return self.provenance.unit_id


class Rejection(BaseModel):
    unit_id: str
    stage: str
    reason: str


# ---------------------------------------------------------------- API types
class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    type_filter: Optional[UnitType] = None
    generate: bool = True


class Source(BaseModel):
    rank: int
    unit_id: str
    type: UnitType
    score: float
    document: str
    page: Optional[int]
    citation: Optional[str]
    sourced: bool
    cited: bool = False
    snippet: str = ""
    artefact_url: Optional[str] = None


class Artefact(BaseModel):
    type: UnitType
    unit_id: str
    url: Optional[str] = None  # figure image URL
    text: Optional[str] = None  # text span
    columns: Optional[list[str]] = None  # table
    rows: Optional[list[list[str]]] = None
    highlight_rows: list[int] = Field(default_factory=list)
    image_url: Optional[str] = None  # table image (if any)


class QueryResponse(BaseModel):
    question: str
    status: Literal["answered", "abstained", "retrieval_only", "generation_failed"]
    answer: str
    answer_type: Optional[UnitType] = None
    artefact: Optional[Artefact] = None
    citation: Optional[str] = None
    sources: list[Source] = Field(default_factory=list)
    abstain_reason: Optional[str] = None
    error: Optional[dict[str, Any]] = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    calls: dict[str, int] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
