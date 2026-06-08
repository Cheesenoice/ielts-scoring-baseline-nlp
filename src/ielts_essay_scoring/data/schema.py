from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    band: float = Field(ge=0.0, le=9.0)
    comment: Optional[str] = None
    mistakes: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)


class EssayRecord(BaseModel):
    id: Optional[str] = None
    prompt: str
    essay: str
    band: Optional[float] = Field(default=None, ge=0.0, le=9.0)
    source: Optional[str] = None


class AnalyticEssayRecord(EssayRecord):
    task_response: Optional[CriterionScore] = None
    coherence_cohesion: Optional[CriterionScore] = None
    lexical_resource: Optional[CriterionScore] = None
    grammar: Optional[CriterionScore] = None
    overall_band: Optional[float] = Field(default=None, ge=0.0, le=9.0)
    general_feedback: Optional[str] = None
    label_origin: Optional[str] = None
