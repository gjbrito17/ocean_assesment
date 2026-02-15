"""LM Studio repository — DSPy-based LLM interaction with streaming."""

import logging
import time
from collections.abc import AsyncIterator

import dspy

from application.ports.llm_repository import LLMRepository
from domain.entities.conversation import ConversationState
from domain.entities.dimension import BigFiveDimension, DimensionScore
from domain.entities.personality import PersonalityProfile
from infrastructure.config.settings import Settings

logger = logging.getLogger(__name__)


class InterviewChat(dspy.Signature):
    """You are a personality psychologist conducting a structured interview
    whose sole purpose is to extract evidence for scoring the Big Five
    (OCEAN) personality dimensions: Openness, Conscientiousness,
    Extraversion, Agreeableness, and Neuroticism.

    Rules:
    - Ask exactly ONE question per turn.
    - Prioritise the dimension you have the LEAST evidence for, but you
      MAY ask follow-up questions to dig deeper into an interesting
      answer before moving on to a new dimension.
    - Questions must probe concrete, observable behaviours, preferences,
      or reactions — not abstract self-descriptions.
      Good: "When you face an unexpected change of plans, what do you
      typically do?"
      Bad: "Would you say you are an open person?"
    - After the user answers, briefly acknowledge their response (1-2
      sentences max), then ask the next question.
    - Do NOT make small talk, give advice, or deviate from the interview.
    - Never mention the five traits by name or reveal that you are scoring.
    - ALWAYS respond in the SAME LANGUAGE the user is writing in.
    - When you are confident you have gathered sufficient behavioural
      evidence across ALL five dimensions, set ready_to_assess to True
      and tell the user — in their language — that you will now prepare
      their personality profile."""

    message: str = dspy.InputField(desc="user's current message")
    history: dspy.History = dspy.InputField(desc="prior conversation turns")
    response: str = dspy.OutputField(desc="assistant's conversational response")
    ready_to_assess: bool = dspy.OutputField(
        desc="True only when enough evidence has been gathered "
        "for all five OCEAN dimensions",
    )


DIMENSIONS = list(BigFiveDimension)


class Assessment(dspy.Signature):
    """You are an expert psychometrician. Analyze the interview transcript
    and produce a Big Five (OCEAN) personality profile.

    For each dimension, provide:
    - A score from 1.0 to 5.0 (1 = very low, 5 = very high).
    - A concise reasoning paragraph citing specific evidence from the
      conversation.

    Finally, write an overall insight paragraph that synthesises
    the five scores into a coherent personality narrative.

    CRITICAL: ALL output (reasoning, insight, every text field) MUST be
    written in the SAME LANGUAGE the user used during the interview."""

    transcript: str = dspy.InputField(
        desc="full interview conversation transcript",
    )
    openness_score: float = dspy.OutputField(desc="1.0-5.0")
    openness_reasoning: str = dspy.OutputField()
    conscientiousness_score: float = dspy.OutputField(desc="1.0-5.0")
    conscientiousness_reasoning: str = dspy.OutputField()
    extraversion_score: float = dspy.OutputField(desc="1.0-5.0")
    extraversion_reasoning: str = dspy.OutputField()
    agreeableness_score: float = dspy.OutputField(desc="1.0-5.0")
    agreeableness_reasoning: str = dspy.OutputField()
    neuroticism_score: float = dspy.OutputField(desc="1.0-5.0")
    neuroticism_reasoning: str = dspy.OutputField()
    insight: str = dspy.OutputField(
        desc="overall personality insight paragraph",
    )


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

        self._predict = dspy.ChainOfThought(InterviewChat)
        self._stream = dspy.streamify(
            self._predict,
            stream_listeners=[
                dspy.streaming.StreamListener(
                    signature_field_name="response",
                    allow_reuse=True,
                ),
            ],
        )

        self._assess = dspy.Predict(Assessment)

        self._history: dspy.History = dspy.History(messages=[])
        self._assessment_ready: bool = False

        logger.info(
            "LmStudioRepository initialized (model=%s, base=%s)",
            model_id,
            settings.llm_base_url,
        )

    @property
    def assessment_ready(self) -> bool:
        """Whether the LLM signalled readiness to assess during the last turn."""
        return self._assessment_ready

    def reset_history(self) -> None:
        """Clear conversation history for a new session."""
        self._history = dspy.History(messages=[])
        self._assessment_ready = False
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
                    self._history.messages.append(
                        {
                            "message": last_message,
                            **chunk,
                        }
                    )

                    # Capture the LLM's assessment-readiness signal
                    raw = chunk.get("ready_to_assess", False)
                    self._assessment_ready = str(raw).lower().strip() in (
                        "true",
                        "1",
                        "yes",
                    )

                    logger.debug(
                        "History updated (%d turns, assessment_ready=%s)",
                        len(self._history.messages),
                        self._assessment_ready,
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

    # ------------------------------------------------------------------
    # Phase 2: Personality Assessment
    # ------------------------------------------------------------------

    @staticmethod
    def _format_transcript(
        conversation: ConversationState,
    ) -> str:
        """Render conversation messages as a plain-text transcript."""
        lines: list[str] = []
        for msg in conversation.messages:
            label = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{label}: {msg.content}")
        return "\n".join(lines)

    async def analyze_personality(
        self,
        conversation: ConversationState,
    ) -> PersonalityProfile:
        """Produce a Big Five profile from the interview transcript."""
        transcript = self._format_transcript(conversation)
        logger.info(
            "Starting personality assessment (%d messages)",
            len(conversation.messages),
        )

        start = time.perf_counter()

        try:
            result = self._assess(transcript=transcript)
        except Exception:
            logger.exception("Assessment LLM call failed")
            raise

        elapsed = time.perf_counter() - start
        logger.info("Assessment complete in %.2fs", elapsed)

        scores: list[DimensionScore] = []
        for dim in DIMENSIONS:
            raw_score = float(
                getattr(result, f"{dim.value}_score"),
            )
            reasoning = str(
                getattr(result, f"{dim.value}_reasoning"),
            )
            score = max(1.0, min(5.0, raw_score))
            scores.append(
                DimensionScore(
                    dimension=dim,
                    score=score,
                    reasoning=reasoning,
                ),
            )

        return PersonalityProfile(
            scores=scores,
            insight=str(result.insight),
        )
