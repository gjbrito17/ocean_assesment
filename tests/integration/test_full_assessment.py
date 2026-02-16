"""Integration test — full interview loop followed by personality assessment."""

from conftest import FAKE_GREETING, FakeLLMRepository

from application.services.assessment_service import AssessmentService
from application.services.conversation_service import (
    MIN_TURNS,
    ConversationService,
)
from domain.entities.dimension import BigFiveDimension


async def test_full_interview_then_assessment() -> None:
    """Simulate a complete interview and verify the final profile."""
    llm = FakeLLMRepository(ready_after=MIN_TURNS)
    conversation_svc = ConversationService(llm)
    assessment_svc = AssessmentService(llm)

    # Greeting adds an assistant message but no user turn
    conversation_svc.record_greeting(FAKE_GREETING)
    assert conversation_svc.turn_count == 0

    # Send MIN_TURNS user messages
    for i in range(MIN_TURNS):
        async for _ in conversation_svc.send_message(f"My answer {i}"):
            pass

    assert conversation_svc.turn_count == MIN_TURNS
    assert conversation_svc.assessment_ready

    # Personality assessment
    profile = await assessment_svc.assess(conversation_svc.state)

    assert len(profile.scores) == 5
    dimensions = {s.dimension for s in profile.scores}
    assert dimensions == set(BigFiveDimension)
    assert all(1.0 <= s.score <= 5.0 for s in profile.scores)
    assert profile.insight


async def test_early_exit_skips_assessment() -> None:
    """User quits before enough turns — assessment_ready stays False."""
    llm = FakeLLMRepository(ready_after=MIN_TURNS)
    conversation_svc = ConversationService(llm)

    conversation_svc.record_greeting(FAKE_GREETING)

    # Only one user turn — not enough
    async for _ in conversation_svc.send_message("Just one answer"):
        pass

    assert conversation_svc.turn_count == 1
    assert not conversation_svc.assessment_ready
