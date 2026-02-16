"""Unit tests for domain entities."""

import pytest
from pydantic import ValidationError

from domain.entities.conversation import ConversationState, Message
from domain.entities.dimension import BigFiveDimension, DimensionScore


class TestMessage:
    def test_create_user_message(self) -> None:
        msg = Message(role="user", content="hello")
        assert msg.role == "user"
        assert msg.content == "hello"

    def test_create_assistant_message(self) -> None:
        msg = Message(role="assistant", content="hi there")
        assert msg.role == "assistant"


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


class TestDimensionScore:
    def test_valid_score(self) -> None:
        ds = DimensionScore(
            dimension=BigFiveDimension.OPENNESS,
            score=3.5,
            reasoning="Curious about new ideas",
        )
        assert ds.score == 3.5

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
