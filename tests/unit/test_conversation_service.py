"""Unit tests for ConversationService."""

from conftest import FAKE_GREETING

from application.services.conversation_service import (
    MIN_TURNS,
    ConversationService,
)


class TestSendMessage:
    async def test_streams_response_tokens(self, fake_llm) -> None:
        svc = ConversationService(fake_llm)
        tokens = [t async for t in svc.send_message("Hello")]
        assert len(tokens) > 0
        assert "".join(tokens).strip() != ""

    async def test_increments_turn_count(self, fake_llm) -> None:
        svc = ConversationService(fake_llm)
        async for _ in svc.send_message("Hello"):
            pass
        assert svc.turn_count == 1

    async def test_records_both_user_and_assistant_messages(self, fake_llm) -> None:
        svc = ConversationService(fake_llm)
        async for _ in svc.send_message("Hello"):
            pass
        assert len(svc.state.messages) == 2
        assert svc.state.messages[0].role == "user"
        assert svc.state.messages[1].role == "assistant"


class TestAssessmentReadiness:
    async def test_not_ready_before_min_turns(self, fake_llm_ready) -> None:
        """LLM signals ready but service enforces MIN_TURNS."""
        svc = ConversationService(fake_llm_ready)
        for i in range(MIN_TURNS - 1):
            async for _ in svc.send_message(f"answer {i}"):
                pass
        assert not svc.assessment_ready

    async def test_ready_after_min_turns_and_llm_signal(self, fake_llm_ready) -> None:
        svc = ConversationService(fake_llm_ready)
        for i in range(MIN_TURNS):
            async for _ in svc.send_message(f"answer {i}"):
                pass
        assert svc.assessment_ready

    async def test_not_ready_without_llm_signal(self, fake_llm) -> None:
        """Enough turns but LLM never signals readiness."""
        svc = ConversationService(fake_llm)
        for i in range(MIN_TURNS + 5):
            async for _ in svc.send_message(f"answer {i}"):
                pass
        assert not svc.assessment_ready


class TestRecordGreeting:
    def test_adds_assistant_message(self, fake_llm) -> None:
        svc = ConversationService(fake_llm)
        svc.record_greeting(FAKE_GREETING)
        assert len(svc.state.messages) == 1
        assert svc.state.messages[0].role == "assistant"

    def test_does_not_increment_turn_count(self, fake_llm) -> None:
        """Greeting is an assistant message — turn_count only counts user turns."""
        svc = ConversationService(fake_llm)
        svc.record_greeting(FAKE_GREETING)
        assert svc.turn_count == 0

    async def test_greeting_then_send_produces_three_messages(self, fake_llm) -> None:
        svc = ConversationService(fake_llm)
        svc.record_greeting(FAKE_GREETING)
        async for _ in svc.send_message("Hello"):
            pass
        # greeting (assistant) + user message + assistant response
        assert len(svc.state.messages) == 3
        assert svc.state.messages[0].role == "assistant"
        assert svc.state.messages[1].role == "user"
        assert svc.state.messages[2].role == "assistant"
