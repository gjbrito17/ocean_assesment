"""Service that orchestrates the final personality assessment."""

import logging

from application.ports.llm_repository import LLMRepository
from domain.entities.conversation import ConversationState
from domain.entities.personality import PersonalityProfile

logger = logging.getLogger(__name__)


class AssessmentService:
    """Produces a Big Five personality profile from a completed interview."""

    def __init__(self, llm: LLMRepository) -> None:
        self._llm = llm

    async def assess(
        self,
        state: ConversationState,
    ) -> PersonalityProfile:
        """Generate a structured OCEAN profile from the conversation.

        Args:
            state: The completed interview conversation state.

        Raises:
            ValueError: If the conversation has no messages.
            RuntimeError: If the LLM fails to produce a valid profile.
        """
        if not state.messages:
            raise ValueError("Cannot assess an empty conversation")

        logger.info(
            "Running personality assessment (%d turns)",
            state.turn_count,
        )

        try:
            profile = await self._llm.analyze_personality(state)
        except Exception as exc:
            logger.exception("Personality assessment failed")
            raise RuntimeError(
                "Failed to generate personality profile",
            ) from exc

        logger.info("Assessment produced successfully")
        return profile
