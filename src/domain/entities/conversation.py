"""Domain entities for tracking multi-turn conversations."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel, frozen=True):
    """A single message in a conversation."""

    role: Literal["user", "assistant"]
    content: str


class ConversationState(BaseModel, frozen=True):
    """Immutable snapshot of a conversation's full history."""

    messages: list[Message] = Field(default_factory=list)
    assessment_ready: bool = Field(
        default=False,
        description="Whether the interview has gathered enough data for assessment",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
    )

    @property
    def turn_count(self) -> int:
        """Number of completed user-assistant turn pairs."""
        return sum(1 for m in self.messages if m.role == "user")

    def add_message(
        self, role: Literal["user", "assistant"], content: str
    ) -> "ConversationState":
        """Return a new state with the given message appended."""
        new_message = Message(role=role, content=content)
        return ConversationState(
            messages=[*self.messages, new_message],
            assessment_ready=self.assessment_ready,
            created_at=self.created_at,
        )

    def mark_assessment_ready(self) -> "ConversationState":
        """Return a new state flagged as ready for personality assessment."""
        return ConversationState(
            messages=list(self.messages),
            assessment_ready=True,
            created_at=self.created_at,
        )
