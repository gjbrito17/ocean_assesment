"""LM Studio repository — DSPy-based LLM interaction with streaming."""

import logging
import time
from collections.abc import AsyncIterator

import dspy

from application.ports.llm_repository import LLMRepository
from domain.entities.conversation import ConversationState
from infrastructure.config.settings import Settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DSPy Signature (private to this module)
# ---------------------------------------------------------------------------


class _Chat(dspy.Signature):
    """You are a helpful conversational assistant.
    Respond naturally and helpfully to the user's message."""

    message: str = dspy.InputField(desc="user's current message")
    history: dspy.History = dspy.InputField(desc="prior conversation turns")
    response: str = dspy.OutputField(desc="assistant's response to the user")


# ---------------------------------------------------------------------------
# Repository implementation
# ---------------------------------------------------------------------------


class LmStudioRepository(LLMRepository):
    """Streams chat responses from LM Studio via DSPy."""

    def __init__(self, settings: Settings) -> None:
        model_id = f"openai/{settings.llm_model}"

        self._lm = dspy.LM(
            model=model_id,
            api_base=settings.llm_base_url,
            api_key=settings.llm_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        dspy.configure(lm=self._lm)

        self._predict = dspy.ChainOfThought(_Chat)
        self._stream = dspy.streamify(
            self._predict,
            stream_listeners=[
                dspy.streaming.StreamListener(
                    signature_field_name="response",
                    allow_reuse=True,
                ),
            ],
        )

        # Incrementally-built conversation history (captures all signature
        # fields including ChainOfThought reasoning per DSPy docs).
        self._history: dspy.History = dspy.History(messages=[])

        logger.info(
            "LmStudioRepository initialized (model=%s, base=%s)",
            model_id,
            settings.llm_base_url,
        )

    def reset_history(self) -> None:
        """Clear conversation history for a new session."""
        self._history = dspy.History(messages=[])
        logger.debug("Conversation history reset")

    async def chat_stream(
        self,
        conversation: ConversationState,
    ) -> AsyncIterator[str]:
        """Yield response tokens from LM Studio via DSPy streaming."""
        last_message = conversation.messages[-1].content

        logger.debug(
            "Streaming request: message='%.80s...', history_turns=%d",
            last_message,
            len(self._history.messages),
        )

        start = time.perf_counter()
        token_count = 0

        try:
            async for chunk in self._stream(
                message=last_message,
                history=self._history,
            ):
                if isinstance(chunk, dspy.streaming.StreamResponse):
                    token_count += 1
                    yield chunk.chunk

                elif isinstance(chunk, dspy.Prediction):
                    # Append full turn (message + reasoning + response) so
                    # future turns see complete ChainOfThought history.
                    self._history.messages.append(
                        {
                            "message": last_message,
                            **chunk,
                        }
                    )
                    logger.debug(
                        "History updated (%d turns)",
                        len(self._history.messages),
                    )

        except Exception:
            logger.exception("LLM stream error")
            raise

        elapsed = time.perf_counter() - start
        logger.info(
            "Stream complete: %d tokens in %.2fs (%.1f tok/s)",
            token_count,
            elapsed,
            token_count / elapsed if elapsed > 0 else 0,
        )
