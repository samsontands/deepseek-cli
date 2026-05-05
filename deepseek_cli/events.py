"""Event-driven architecture for DeepSeek CLI.

Inspired by Codex CLI's event processor pattern.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


class CodexStatus(enum.Enum):
    Running = "running"
    InitiateShutdown = "shutdown"


@dataclass
class Event:
    """Base event type."""

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemStartedEvent(Event):
    """A tool/item execution has started."""

    kind: str = "item_started"
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemCompletedEvent(Event):
    """A tool/item execution has completed."""

    kind: str = "item_completed"
    name: str = ""
    result: str = ""
    status: str = "completed"  # completed | failed | declined


@dataclass
class AgentMessageEvent(Event):
    """A message from the agent."""

    kind: str = "agent_message"
    text: str = ""


@dataclass
class ReasoningEvent(Event):
    """Reasoning/thinking content from the model."""

    kind: str = "reasoning"
    summary: str = ""
    raw_content: str = ""


@dataclass
class TurnStartedEvent(Event):
    """A new turn has started."""

    kind: str = "turn_started"


@dataclass
class TurnCompletedEvent(Event):
    """The current turn has completed."""

    kind: str = "turn_completed"
    status: str = "completed"  # completed | failed | interrupted
    error: str | None = None


@dataclass
class ErrorEvent(Event):
    """An error occurred."""

    kind: str = "error"
    message: str = ""

    def __post_init__(self) -> None:
        if self.kind != "error" and not self.message:
            self.message = self.kind
            self.kind = "error"


@dataclass
class WarningEvent(Event):
    """A warning notification."""

    kind: str = "warning"
    message: str = ""

    def __post_init__(self) -> None:
        if self.kind != "warning" and not self.message:
            self.message = self.kind
            self.kind = "warning"


@dataclass
class TokenUsageEvent(Event):
    """Token usage update."""

    kind: str = "token_usage"
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


class EventProcessor:
    """Abstract base for event processors (human, jsonl, etc.)."""

    def process(self, event: Event) -> CodexStatus:
        raise NotImplementedError

    def print_config_summary(self, config: Any, prompt: str) -> None:
        pass

    def print_final_output(self) -> None:
        pass

    def process_warning(self, message: str) -> CodexStatus:
        return CodexStatus.Running
