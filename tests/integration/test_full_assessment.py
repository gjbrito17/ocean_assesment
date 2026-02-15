"""Integration test — full interview loop followed by personality assessment."""

from conftest import FakeLLMRepository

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

    # Phase 1 — greeting (counts as one turn)
    greeting_tokens: list[str] = []
    async for token in conversation_svc.start_interview():
        greeting_tokens.append(token)

    assert len(greeting_tokens) > 0
    assert conversation_svc.turn_count == 1

    # Phase 2 — remaining interview turns
    for i in range(MIN_TURNS - 1):
        async for _ in conversation_svc.send_message(f"My answer {i}"):
            pass

    assert conversation_svc.turn_count == MIN_TURNS
    assert conversation_svc.assessment_ready

    # Phase 3 — personality assessment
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

    async for _ in conversation_svc.start_interview():
        pass

    # Only 2 turns (greeting + one answer) — not enough
    async for _ in conversation_svc.send_message("Just one answer"):
        pass

    assert conversation_svc.turn_count == 2
    assert not conversation_svc.assessment_ready
