"""Service that orchestrates the conversational chat loop."""

import logging
import time
from collections.abc import AsyncGenerator

from application.ports.llm_repository import LLMRepository
from domain.entities.conversation import ConversationState

logger = logging.getLogger(__name__)


class ConversationService:
    """Coordinates user messages, LLM streaming, and state updates."""

    def __init__(self, llm: LLMRepository) -> None:
        self._llm = llm

    async def send_message(
        self,
        state: ConversationState,
        user_text: str,
    ) -> AsyncGenerator[str | ConversationState, None]:
        """Process a user message and stream the assistant's response.

        Yields:
            str: Individual response tokens as they arrive.
            ConversationState: Final yield — the updated state with both
                the user and assistant messages appended.
        """
        logger.info("Processing user message: '%.80s...'", user_text)

        state = state.add_message("user", user_text)

        logger.info("Calling LLM repository for response")
        start = time.perf_counter()
        full_response: list[str] = []

        try:
            async for token in self._llm.chat_stream(state):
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

        state = state.add_message("assistant", response_text)
        yield state
