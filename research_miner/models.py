"""Pydantic schemas. The LLM returns JSON; these validate it, never trust it.

These mirror the prompt output shapes in spec sections 6, 7, and 8.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

Provenance = Literal["stated", "inferred"]
Status = Literal["open", "partial", "done", "pending", "skipped_taste"]
Verdict = Literal["addresses", "partial", "unrelated"]
Feasibility = Literal["single PhD 6mo", "team 1yr", "needs lab compute", "infeasible"]
Risk = Literal["low", "medium", "high"]
DisruptExtend = Literal["disrupt", "extend", "ambiguous"]
CandidateSource = Literal["citation", "semantic", "web"]


class ExtractedIdea(BaseModel):
    """One extension lifted (or inferred) from a paper (spec section 7)."""

    text: str
    source_quote: Optional[str] = None
    mechanism: Optional[str] = None
    proposed_change: Optional[str] = None
    expected_outcome: Optional[str] = None
    why_open: Optional[str] = None  # only meaningful for inferred ideas; a guess


class TasteJudgment(BaseModel):
    """Meta-science scoring of one idea (spec section 8)."""

    atypicality: float = Field(ge=0.0, le=1.0)
    atypicality_reason: str
    feasibility: Feasibility
    bitter_lesson_risk: Risk
    disrupt_or_extend: DisruptExtend
    importance: float = Field(ge=0.0, le=1.0)
    diversity_cluster: str


class CandidateVerdict(BaseModel):
    """LLM judgment of one candidate paper against one idea (spec section 6).

    Tolerant of common LLM slips: a missing confidence (models often omit it
    on a decisive verdict), a 0-100 scale, or an out-of-range number.
    """

    verdict: Verdict
    confidence: float = 0.7  # default when the model omits it on a clear call
    reason: str = ""

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, v):
        if v is None:
            return 0.7
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.7
        if v > 1.0:
            v = 1.0 if v <= 2.0 else v / 100.0  # small overflow vs 0-100 scale
        return max(0.0, min(1.0, v))


class Candidate(BaseModel):
    """A paper considered as possibly addressing an idea, with its verdict."""

    paper_id: str
    source: CandidateSource
    relevance: float = 0.0
    title: str = ""
    abstract: str = ""
    verdict: Optional[Verdict] = None
    confidence: Optional[float] = None
    reason: Optional[str] = None
    judged_by: Optional[str] = None


class IdeaVerdict(BaseModel):
    """Aggregated verdict for an idea across all its candidates (spec section 6)."""

    status: Status
    confidence: float
    needs_review: bool = False
    # The candidate papers that drove a `done` verdict become new frontier nodes.
    addressing_paper_ids: list[str] = Field(default_factory=list)
