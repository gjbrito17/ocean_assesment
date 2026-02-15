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
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
    )

    def add_message(
        self, role: Literal["user", "assistant"], content: str
    ) -> "ConversationState":
        """Return a new state with the given message appended."""
        new_message = Message(role=role, content=content)
        return ConversationState(
            messages=[*self.messages, new_message],
            created_at=self.created_at,
        )
