"""Domain entity for a complete Big Five personality profile."""

from pydantic import BaseModel, Field, model_validator

from domain.entities.dimension import BigFiveDimension, DimensionScore


class PersonalityProfile(BaseModel, frozen=True):
    """Complete OCEAN personality assessment result."""

    scores: list[DimensionScore] = Field(
        description="One score per Big Five dimension",
    )
    insight: str = Field(
        description="Overall personality insight synthesising all dimensions",
    )

    @model_validator(mode="after")
    def _all_dimensions_present(self) -> "PersonalityProfile":
        """Ensure every Big Five dimension has exactly one score."""
        found = {s.dimension for s in self.scores}
        expected = set(BigFiveDimension)
        missing = expected - found
        if missing:
            labels = ", ".join(sorted(d.value for d in missing))
            raise ValueError(f"Missing dimension scores: {labels}")
        return self
