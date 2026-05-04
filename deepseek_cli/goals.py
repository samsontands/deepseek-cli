"""Goal management system for DeepSeek CLI.

Inspired by Codex CLI's thread goals:
- Users set goals via /goal command
- Goals are persisted per session
- Token and time budgets are tracked
- Goals steer the model toward autonomous completion
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any


class GoalStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETE = "complete"
    BUDGET_LIMITED = "budget_limited"


@dataclass
class Goal:
    objective: str = ""
    status: GoalStatus = GoalStatus.ACTIVE
    token_budget: int | None = None
    tokens_used: int = 0
    time_used_seconds: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "status": self.status.value,
            "token_budget": self.token_budget,
            "tokens_used": self.tokens_used,
            "time_used_seconds": self.time_used_seconds,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Goal:
        return cls(
            objective=data.get("objective", ""),
            status=GoalStatus(data.get("status", "active")),
            token_budget=data.get("token_budget"),
            tokens_used=data.get("tokens_used", 0),
            time_used_seconds=data.get("time_used_seconds", 0),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
        )

    def format_for_prompt(self) -> str:
        lines = [f"Current Goal: {self.objective}"]
        lines.append(f"Status: {self.status.value}")
        if self.token_budget:
            remaining = max(0, self.token_budget - self.tokens_used)
            lines.append(f"Token Budget: {self.tokens_used:,} / {self.token_budget:,} used ({remaining:,} remaining)")
        lines.append(f"Elapsed: {self.time_used_seconds}s")
        return "\n".join(lines)


class GoalManager:
    """Manages session goals with optional persistence."""

    def __init__(self, session_id: str, persist_dir: Path | None = None) -> None:
        self.session_id = session_id
        self.goal: Goal | None = None
        self._persist_dir = persist_dir
        self._last_accounted_at = time.time()
        self._load()

    def _goal_path(self) -> Path | None:
        if not self._persist_dir:
            return None
        return self._persist_dir / f"goal-{self.session_id}.json"

    def _load(self) -> None:
        path = self._goal_path()
        if path and path.exists():
            try:
                self.goal = Goal.from_dict(json.loads(path.read_text()))
            except Exception:
                pass

    def _save(self) -> None:
        path = self._goal_path()
        if path and self.goal:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.goal.to_dict(), indent=2), encoding="utf-8")

    def set_goal(self, objective: str, token_budget: int | None = None) -> Goal:
        self.goal = Goal(
            objective=objective,
            status=GoalStatus.ACTIVE,
            token_budget=token_budget,
        )
        self._last_accounted_at = time.time()
        self._save()
        return self.goal

    def update_status(self, status: GoalStatus) -> Goal | None:
        if self.goal:
            self.goal.status = status
            self.goal.updated_at = time.time()
            self._save()
        return self.goal

    def account_usage(self, tokens: int) -> Goal | None:
        if not self.goal:
            return None
        now = time.time()
        elapsed = int(now - self._last_accounted_at)
        self._last_accounted_at = now
        self.goal.tokens_used += tokens
        self.goal.time_used_seconds += elapsed
        self.goal.updated_at = now

        if self.goal.token_budget and self.goal.tokens_used >= self.goal.token_budget:
            self.goal.status = GoalStatus.BUDGET_LIMITED

        self._save()
        return self.goal

    def get_goal(self) -> Goal | None:
        return self.goal

    def clear(self) -> None:
        self.goal = None
        path = self._goal_path()
        if path and path.exists():
            path.unlink()

    def format_for_system_prompt(self) -> str:
        if not self.goal:
            return ""
        text = self.goal.format_for_prompt()
        return f"\n\n=== ACTIVE GOAL ===\n{text}\n==================="
