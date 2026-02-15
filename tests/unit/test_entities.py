"""Unit tests for domain entities."""

import pytest
from pydantic import ValidationError

from domain.entities.conversation import ConversationState, Message
from domain.entities.dimension import BigFiveDimension, DimensionScore
from domain.entities.personality import PersonalityProfile


class TestMessage:
    def test_create_user_message(self) -> None:
        msg = Message(role="user", content="hello")
        assert msg.role == "user"
        assert msg.content == "hello"

    def test_create_assistant_message(self) -> None:
        msg = Message(role="assistant", content="hi there")
        assert msg.role == "assistant"

    def test_message_is_frozen(self) -> None:
        msg = Message(role="user", content="hello")
        with pytest.raises(ValidationError):
            msg.content = "changed"  # type: ignore[misc]


class TestConversationState:
    def test_empty_state_defaults(self) -> None:
        state = ConversationState()
        assert state.messages == []
        assert state.turn_count == 0
        assert state.assessment_ready is False

    def test_add_message_returns_new_state(self) -> None:
        state = ConversationState()
        new_state = state.add_message("user", "hello")
        assert len(new_state.messages) == 1
        assert len(state.messages) == 0

    def test_turn_count_counts_user_messages_only(self) -> None:
        state = ConversationState()
        state = state.add_message("user", "q1")
        state = state.add_message("assistant", "a1")
        state = state.add_message("user", "q2")
        assert state.turn_count == 2

    def test_mark_assessment_ready(self) -> None:
        state = ConversationState()
        state = state.add_message("user", "q1")
        ready = state.mark_assessment_ready()
        assert ready.assessment_ready is True
        assert state.assessment_ready is False

    def test_add_message_preserves_assessment_ready(self) -> None:
        state = ConversationState().mark_assessment_ready()
        new_state = state.add_message("user", "q")
        assert new_state.assessment_ready is True

    def test_add_message_preserves_created_at(self) -> None:
        state = ConversationState()
        new_state = state.add_message("user", "q")
        assert new_state.created_at == state.created_at


class TestDimensionScore:
    def test_valid_score(self) -> None:
        ds = DimensionScore(
            dimension=BigFiveDimension.OPENNESS,
            score=3.5,
            reasoning="Curious about new ideas",
        )
        assert ds.score == 3.5

    def test_score_at_minimum_boundary(self) -> None:
        ds = DimensionScore(
            dimension=BigFiveDimension.OPENNESS,
            score=1.0,
            reasoning="Low openness",
        )
        assert ds.score == 1.0

    def test_score_at_maximum_boundary(self) -> None:
        ds = DimensionScore(
            dimension=BigFiveDimension.OPENNESS,
            score=5.0,
            reasoning="High openness",
        )
        assert ds.score == 5.0

    def test_score_below_minimum_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            DimensionScore(
                dimension=BigFiveDimension.OPENNESS,
                score=0.5,
                reasoning="Too low",
            )

    def test_score_above_maximum_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            DimensionScore(
                dimension=BigFiveDimension.OPENNESS,
                score=5.5,
                reasoning="Too high",
            )

    def test_dimension_score_is_frozen(self) -> None:
        ds = DimensionScore(
            dimension=BigFiveDimension.OPENNESS,
            score=3.0,
            reasoning="Test",
        )
        with pytest.raises(ValidationError):
            ds.score = 4.0  # type: ignore[misc]


def _make_scores(
    overrides: dict[BigFiveDimension, float] | None = None,
) -> list[DimensionScore]:
    """Build a complete set of dimension scores for testing."""
    defaults = {dim: 3.0 for dim in BigFiveDimension}
    if overrides:
        defaults.update(overrides)
    return [
        DimensionScore(
            dimension=dim,
            score=score,
            reasoning=f"Reasoning for {dim.value}",
        )
        for dim, score in defaults.items()
    ]


class TestPersonalityProfile:
    def test_valid_profile_has_five_scores(self) -> None:
        profile = PersonalityProfile(
            scores=_make_scores(),
            insight="Balanced personality",
        )
        assert len(profile.scores) == 5

    def test_missing_dimension_raises_value_error(self) -> None:
        incomplete = _make_scores()[:4]
        with pytest.raises(ValueError, match="Missing dimension"):
            PersonalityProfile(scores=incomplete, insight="Incomplete")

    def test_duplicate_dimension_detected_as_missing(self) -> None:
        scores = _make_scores()
        scores[0] = DimensionScore(
            dimension=scores[1].dimension,
            score=3.0,
            reasoning="Duplicate",
        )
        with pytest.raises(ValueError, match="Missing dimension"):
            PersonalityProfile(scores=scores, insight="Has duplicate")

    def test_profile_is_frozen(self) -> None:
        profile = PersonalityProfile(
            scores=_make_scores(),
            insight="Test",
        )
        with pytest.raises(ValidationError):
            profile.insight = "Changed"  # type: ignore[misc]
