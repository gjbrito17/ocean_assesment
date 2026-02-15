"""Unit tests for AssessmentService."""

from collections.abc import AsyncIterator

import pytest

from application.ports.llm_repository import LLMRepository
from application.services.assessment_service import AssessmentService
from domain.entities.conversation import ConversationState
from domain.entities.dimension import BigFiveDimension
from domain.entities.personality import PersonalityProfile


def _state_with_messages(count: int = 2) -> ConversationState:
    """Build a ConversationState with alternating user/assistant messages."""
    state = ConversationState()
    for i in range(count):
        role = "user" if i % 2 == 0 else "assistant"
        state = state.add_message(role, f"Message {i}")
    return state


class TestAssess:
    async def test_returns_personality_profile(self, fake_llm) -> None:
        svc = AssessmentService(fake_llm)
        profile = await svc.assess(_state_with_messages())
        assert len(profile.scores) == 5
        dimensions = {s.dimension for s in profile.scores}
        assert dimensions == set(BigFiveDimension)

    async def test_empty_conversation_raises_value_error(
        self, fake_llm
    ) -> None:
        svc = AssessmentService(fake_llm)
        with pytest.raises(ValueError, match="empty conversation"):
            await svc.assess(ConversationState())

    async def test_llm_failure_raises_runtime_error(self) -> None:
        """Infrastructure failures are wrapped in RuntimeError."""

        class FailingLLM(LLMRepository):
            @property
            def assessment_ready(self) -> bool:
                return False

            async def chat_stream(
                self, conversation: ConversationState
            ) -> AsyncIterator[str]:
                yield ""

            async def analyze_personality(
                self, conversation: ConversationState
            ) -> PersonalityProfile:
                raise ConnectionError("LLM unreachable")

        svc = AssessmentService(FailingLLM())
        with pytest.raises(RuntimeError, match="Failed to generate"):
            await svc.assess(_state_with_messages())
