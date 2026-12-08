
from datetime import datetime
from typing import Any


class ConversationMemory:
    """Manage conversation history for a DocuMind session."""

    def __init__(self, max_messages: int = 30):
        self.max_messages = max_messages
        self.messages: list[dict[str, Any]] = []

    def add_message(
        self,
        role: str,
        content: str,
        citations: list[str] | None = None
    ) -> None:
        """Add a user or assistant message."""

        if role not in {"user", "assistant"}:
            raise ValueError(
                "Role must be 'user' or 'assistant'."
            )

        if not content or not content.strip():
            return

        self.messages.append({
            "role": role,
            "content": content.strip(),
            "citations": citations or [],
            "timestamp": datetime.now().isoformat(
                timespec="seconds"
            )
        })

        # Keep only the latest messages.
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def add_exchange(
        self,
        question: str,
        answer: str,
        citations: list[str] | None = None
    ) -> None:
        """Store a complete question-answer exchange."""

        self.add_message("user", question)

        self.add_message(
            "assistant",
            answer,
            citations
        )

    def get_history(self) -> list[dict[str, Any]]:
        """Return a copy of the conversation history."""
        return self.messages.copy()

    def get_recent_context(
        self,
        last_n: int = 6
    ) -> list[dict[str, Any]]:
        """Return recent messages for conversational context."""

        return self.messages[-last_n:]

    def clear(self) -> None:
        """Clear the conversation."""
        self.messages.clear()

    def get_statistics(self) -> dict[str, int]:
        """Return conversation statistics."""

        return {
            "total_messages": len(self.messages),
            "user_messages": sum(
                message["role"] == "user"
                for message in self.messages
            ),
            "assistant_messages": sum(
                message["role"] == "assistant"
                for message in self.messages
            ),
            "max_messages": self.max_messages
        }
