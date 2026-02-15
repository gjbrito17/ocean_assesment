"""Domain entities for Big Five (OCEAN) personality dimensions."""

from enum import StrEnum

from pydantic import BaseModel, Field


class BigFiveDimension(StrEnum):
    """The five personality dimensions in the OCEAN model."""

    OPENNESS = "openness"
    CONSCIENTIOUSNESS = "conscientiousness"
    EXTRAVERSION = "extraversion"
    AGREEABLENESS = "agreeableness"
    NEUROTICISM = "neuroticism"


class DimensionScore(BaseModel, frozen=True):
    """A scored assessment for a single Big Five dimension."""

    dimension: BigFiveDimension
    score: float = Field(ge=1.0, le=5.0, description="Score on a 1-5 scale")
    reasoning: str = Field(
        description="Evidence-based explanation for this score",
    )
