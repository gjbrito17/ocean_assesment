"""Presentation-layer schemas for displaying assessment results."""

from pydantic import BaseModel


class DimensionScoreSchema(BaseModel, frozen=True):
    """Display schema for a single OCEAN dimension score."""

    dimension: str
    score: float
    reasoning: str


class PersonalityProfileSchema(BaseModel, frozen=True):
    """Display schema for the full Big Five personality profile."""

    scores: list[DimensionScoreSchema]
    insight: str
