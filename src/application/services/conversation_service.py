"""Service that orchestrates the conversational interview loop."""

import logging
import time
from collections.abc import AsyncGenerator

from application.ports.llm_repository import LLMRepository
from domain.entities.conversation import ConversationState

logger = logging.getLogger(__name__)

MIN_TURNS = 10


class ConversationService:
    """Coordinates user messages, LLM streaming, and internal state."""

    def __init__(self, llm: LLMRepository) -> None:
        self._llm = llm
        self._state = ConversationState()

    # -- Read-only properties for the presentation layer ---------------

    @property
    def assessment_ready(self) -> bool:
        """Whether the interview has gathered enough data."""
        return self._state.assessment_ready

    @property
    def turn_count(self) -> int:
        """Number of completed user turns so far."""
        return self._state.turn_count

    @property
    def state(self) -> ConversationState:
        """Current conversation state (for assessment service)."""
        return self._state

    # -- Core interview loop -------------------------------------------

    def record_greeting(self, greeting: str) -> None:
        """Record a fixed assistant greeting into the conversation state."""
        self._state = self._state.add_message("assistant", greeting)
        logger.info("Greeting recorded in conversation state")

    async def send_message(
        self,
        user_text: str,
    ) -> AsyncGenerator[str, None]:
        """Process a user message and stream the assistant's response.

        After streaming, checks whether the LLM signalled assessment
        readiness *and* the minimum turn count has been reached.

        Yields:
            str: Individual response tokens as they arrive.
        """
        logger.info("Processing user message: '%.80s...'", user_text)

        self._state = self._state.add_message("user", user_text)

        logger.info("Calling LLM repository for response")
        start = time.perf_counter()
        full_response: list[str] = []

        try:
            async for token in self._llm.chat_stream(self._state):
                full_response.append(token)
                yield token
        except Exception:
            logger.exception("LLM streaming failed")
            raise

        elapsed = time.perf_counter() - start
        response_text = "".join(full_response)

        logger.info(
            "Response complete: %d chars, %d tokens, %.2fs",
            len(response_text),
            len(full_response),
            elapsed,
        )
        logger.debug("Full response: '%.200s...'", response_text)

        self._state = self._state.add_message("assistant", response_text)

        # Mark assessment-ready when the LLM signals it AND we have
        # enough turns for a quality assessment.
        if self._llm.assessment_ready and self._state.turn_count >= MIN_TURNS:
            self._state = self._state.mark_assessment_ready()
            logger.info(
                "Assessment ready after %d turns",
                self._state.turn_count,
            )
