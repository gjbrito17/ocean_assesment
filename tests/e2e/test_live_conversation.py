"""End-to-end test — real LLM interviews a simulated user.

Requires a running LLM server (LM Studio or compatible).
Skips automatically if the server is unreachable.

Run explicitly:
    uv run pytest tests/e2e/ -v
"""

import socket
import urllib.parse
from pathlib import Path

import dspy
import pytest

from application.services.assessment_service import AssessmentService
from application.services.conversation_service import (
    MIN_TURNS,
    ConversationService,
)
from domain.entities.dimension import BigFiveDimension
from infrastructure.config.settings import get_settings
from infrastructure.repositories.dspy_repository import DspyRepository

MAX_TURNS = 20  # safety cap to prevent infinite loops
TRANSCRIPT_PATH = Path.cwd() / "e2e_test_transcript.txt"


# ------------------------------------------------------------------
# LLM reachability check
# ------------------------------------------------------------------


def _llm_is_reachable() -> bool:
    """Return True if the LLM server accepts TCP connections."""
    settings = get_settings()
    parsed = urllib.parse.urlparse(settings.llm_base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 80
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _llm_is_reachable(),
    reason="LLM server is not reachable",
)


class UserResponse(dspy.Signature):
    """You are a friendly, reflective person being interviewed about
    your personality. Answer the interviewer's question naturally and
    authentically in 2-3 sentences. Be conversational — share concrete
    examples from your life when possible. Do NOT ask questions back."""

    question: str = dspy.InputField(
        desc="the interviewer's latest question or message",
    )
    answer: str = dspy.OutputField(
        desc="your natural, conversational response",
    )


# ------------------------------------------------------------------
# Test
# ------------------------------------------------------------------


async def test_live_interview_and_assessment() -> None:
    """Full conversation: real LLM interviews a simulated user."""
    settings = get_settings()
    llm = DspyRepository(settings)

    # Disable DSPy cache so responses stream live (cached responses
    # bypass the StreamListener and produce 0 tokens).
    llm._lm.cache = False
    dspy.configure(lm=llm._lm)

    conversation_svc = ConversationService(llm)
    assessment_svc = AssessmentService(llm)
    user_sim = dspy.Predict(UserResponse)

    transcript_lines: list[str] = []

    # Phase 1 — assistant greeting
    greeting_tokens: list[str] = []
    async for token in conversation_svc.start_interview():
        greeting_tokens.append(token)

    assistant_text = "".join(greeting_tokens)
    assert len(assistant_text) > 0, "Assistant should produce a greeting"
    transcript_lines.append(f"Assistant: {assistant_text}")

    # Phase 2 — interview loop
    turns = 0
    while not conversation_svc.assessment_ready and turns < MAX_TURNS:
        # Simulated user answers the interviewer's question
        result = user_sim(question=assistant_text)
        user_answer = result.answer
        transcript_lines.append(f"User: {user_answer}")

        # Feed the answer back into the interview
        response_tokens: list[str] = []
        async for token in conversation_svc.send_message(user_answer):
            response_tokens.append(token)

        assistant_text = "".join(response_tokens)
        transcript_lines.append(f"Assistant: {assistant_text}")
        turns += 1

    assert conversation_svc.turn_count >= MIN_TURNS, (
        f"Interview should last at least {MIN_TURNS} turns, "
        f"got {conversation_svc.turn_count}"
    )
    assert conversation_svc.assessment_ready, (
        f"LLM should signal readiness within {MAX_TURNS} turns"
    )

    # Phase 3 — personality assessment
    profile = await assessment_svc.assess(conversation_svc.state)

    assert len(profile.scores) == 5
    dimensions = {s.dimension for s in profile.scores}
    assert dimensions == set(BigFiveDimension)
    assert all(1.0 <= s.score <= 5.0 for s in profile.scores)
    assert all(len(s.reasoning) > 0 for s in profile.scores)
    assert len(profile.insight) > 0

    # Save transcript to file
    transcript_lines.append("")
    transcript_lines.append("=" * 60)
    transcript_lines.append("PERSONALITY PROFILE")
    transcript_lines.append("=" * 60)
    for ds in profile.scores:
        transcript_lines.append(
            f"  {ds.dimension.value.capitalize()}: {ds.score:.1f}/5 — {ds.reasoning}"
        )
    transcript_lines.append(f"\nInsight: {profile.insight}")

    TRANSCRIPT_PATH.write_text("\n\n".join(transcript_lines), encoding="utf-8")
