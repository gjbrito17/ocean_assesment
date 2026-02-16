"""Shared test fixtures — fake repositories with scripted responses."""

from collections.abc import AsyncIterator

import pytest

from application.ports.llm_repository import LLMRepository
from domain.entities.conversation import ConversationState
from domain.entities.dimension import BigFiveDimension, DimensionScore
from domain.entities.personality import PersonalityProfile

FAKE_RESPONSES = [
    "Tell me about a time you tried something new.",
    "How do you organize your daily tasks?",
    "Do you prefer working alone or in groups?",
    "How do you handle disagreements with others?",
    "What happens when things don't go as planned?",
    "Thank you, I have enough information now.",
]

FAKE_PROFILE = PersonalityProfile(
    scores=[
        DimensionScore(
            dimension=BigFiveDimension.OPENNESS,
            score=4.0,
            reasoning="Shows curiosity and willingness to try new things",
        ),
        DimensionScore(
            dimension=BigFiveDimension.CONSCIENTIOUSNESS,
            score=3.5,
            reasoning="Moderately organized with some flexibility",
        ),
        DimensionScore(
            dimension=BigFiveDimension.EXTRAVERSION,
            score=3.0,
            reasoning="Balanced between social and solitary activities",
        ),
        DimensionScore(
            dimension=BigFiveDimension.AGREEABLENESS,
            score=4.0,
            reasoning="Cooperative and empathetic in interactions",
        ),
        DimensionScore(
            dimension=BigFiveDimension.NEUROTICISM,
            score=2.0,
            reasoning="Emotionally stable under pressure",
        ),
    ],
    insight="A curious and cooperative individual with emotional stability.",
)

FAKE_GREETING = """Hi! I'm going to ask you a few questions to get to know your personality. \
    There are no right or wrong answers — just share whatever comes naturally.\n\nLet's start: \
    What do you enjoy doing in your free time, and how do you usually decide what to do?"""


class FakeLLMRepository(LLMRepository):
    """Deterministic LLM repository for testing.

    Args:
        responses: Scripted assistant replies (cycles through the list).
        ready_after: Number of chat_stream calls before signalling
            assessment readiness.
        profile: Pre-built profile returned by analyze_personality.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        ready_after: int = 999,
        profile: PersonalityProfile | None = None,
    ) -> None:
        self._responses = responses or FAKE_RESPONSES
        self._call_count = 0
        self._ready_after = ready_after
        self._profile = profile or FAKE_PROFILE

    @property
    def assessment_ready(self) -> bool:
        """Signal readiness after the configured number of calls."""
        return self._call_count >= self._ready_after

    async def chat_stream(self, conversation: ConversationState) -> AsyncIterator[str]:
        """Yield scripted response tokens word-by-word."""
        idx = min(self._call_count, len(self._responses) - 1)
        response = self._responses[idx]
        self._call_count += 1
        for word in response.split():
            yield word + " "

    async def analyze_personality(
        self, conversation: ConversationState
    ) -> PersonalityProfile:
        """Return the pre-configured personality profile."""
        return self._profile


@pytest.fixture()
def fake_llm() -> FakeLLMRepository:
    """LLM that never signals assessment readiness."""
    return FakeLLMRepository()


@pytest.fixture()
def fake_llm_ready() -> FakeLLMRepository:
    """LLM that signals readiness after the first call."""
    return FakeLLMRepository(ready_after=1)
