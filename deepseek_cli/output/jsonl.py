"""JSONL event processor for programmatic use.

Outputs one JSON object per line to stdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ..config import Config
from ..events import (
    AgentMessageEvent,
    CodexStatus,
    ErrorEvent,
    Event,
    EventProcessor,
    ItemCompletedEvent,
    ItemStartedEvent,
    ReasoningEvent,
    TokenUsageEvent,
    TurnCompletedEvent,
    TurnStartedEvent,
    WarningEvent,
)


class JsonlOutputProcessor(EventProcessor):
    def __init__(self, config: Config, last_message_path: Path | None = None) -> None:
        self.config = config
        self.last_message_path = last_message_path
        self.final_message: str | None = None
        self._events: list[dict[str, Any]] = []

    def _emit(self, obj: dict[str, Any]) -> None:
        print(json.dumps(obj, ensure_ascii=False))
        sys.stdout.flush()

    def print_config_summary(self, config: Config, prompt: str) -> None:
        self._emit({
            "type": "config_summary",
            "workdir": str(config.cwd),
            "model": config.model,
            "sandbox": config.sandbox,
            "approval": config.approval_policy,
            "prompt": prompt,
        })

    def process(self, event: Event) -> CodexStatus:
        match event:
            case TurnStartedEvent():
                self._emit({"type": "turn_started"})

            case AgentMessageEvent(text=text):
                self._emit({"type": "agent_message", "text": text})
                self.final_message = text

            case ReasoningEvent(summary=summary, raw_content=raw):
                self._emit({
                    "type": "reasoning",
                    "summary": summary,
                    "raw_content": raw,
                })

            case ItemStartedEvent(name=name, arguments=args):
                self._emit({
                    "type": "item_started",
                    "name": name,
                    "arguments": args,
                })

            case ItemCompletedEvent(name=name, result=result, status=status):
                self._emit({
                    "type": "item_completed",
                    "name": name,
                    "result": result,
                    "status": status,
                })

            case TurnCompletedEvent(status=status, error=error):
                self._emit({
                    "type": "turn_completed",
                    "status": status,
                    "error": error,
                })
                return CodexStatus.InitiateShutdown

            case ErrorEvent(message=msg):
                self._emit({"type": "error", "message": msg})

            case WarningEvent(message=msg):
                self._emit({"type": "warning", "message": msg})

            case TokenUsageEvent(input_tokens=inp, output_tokens=out, reasoning_tokens=reason):
                self._emit({
                    "type": "token_usage",
                    "input_tokens": inp,
                    "output_tokens": out,
                    "reasoning_tokens": reason,
                })

            case _:
                pass

        return CodexStatus.Running

    def process_warning(self, message: str) -> CodexStatus:
        self._emit({"type": "warning", "message": message})
        return CodexStatus.Running

    def print_final_output(self) -> None:
        if self.last_message_path and self.final_message is not None:
            try:
                self.last_message_path.write_text(self.final_message, encoding="utf-8")
            except Exception:
                pass
        self._emit({"type": "final_output", "message": self.final_message})
