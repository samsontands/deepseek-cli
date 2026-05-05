"""Tool registry and execution for DeepSeek CLI.

Includes filesystem tools, goal tools, and agent tools.
"""

from __future__ import annotations

import json
import os
import subprocess
import inspect
from pathlib import Path
from typing import Any, Callable

from ..config import Config
from ..goals import GoalManager, GoalStatus


def _resolve_path(config: Config, path: str, *, allow_outside: bool = False) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = config.cwd / p
    p = p.resolve()
    if (
        not allow_outside
        and config.sandbox in ("read-only", "workspace-write")
        and not _is_relative_to(p, config.cwd)
    ):
        raise PermissionError(
            f"sandbox '{config.sandbox}' forbids access outside {config.cwd}: {p}"
        )
    return p


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def tool_read_file(config: Config, path: str) -> str:
    try:
        target = _resolve_path(config, path)
        if not target.exists():
            return f"Error: File not found: {target}"
        if target.is_dir():
            return f"Error: {target} is a directory, not a file."
        return target.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return f"Error: reading file: {e}"


def tool_write_file(config: Config, path: str, content: str) -> str:
    try:
        target = _resolve_path(config, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote to {target}"
    except Exception as e:
        return f"Error: writing file: {e}"


def tool_list_files(config: Config, path: str = ".") -> str:
    try:
        target = _resolve_path(config, path)
        if not target.exists():
            return f"Error: Path not found: {target}"
        if target.is_file():
            return f"Error: {target} is a file, not a directory."
        entries = []
        for entry in sorted(target.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
            prefix = "📁 " if entry.is_dir() else "📄 "
            entries.append(f"{prefix}{entry.name}")
        return "\n".join(entries) if entries else "(empty directory)"
    except Exception as e:
        return f"Error: listing files: {e}"


def tool_run_command(command: str, timeout: int = 30) -> str:
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(Path.cwd()),
        )
        output = []
        if result.stdout:
            output.append(result.stdout)
        if result.stderr:
            output.append(f"[stderr]\n{result.stderr}")
        if result.returncode != 0:
            output.append(f"[exit code: {result.returncode}]")
        return "\n".join(output) if output else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout} seconds"
    except Exception as e:
        return f"Error: running command: {e}"


def tool_grep_search(config: Config, pattern: str, path: str = ".") -> str:
    try:
        target = _resolve_path(config, path)
        if not target.exists():
            return f"Error: Path not found: {target}"

        rg = subprocess.run(
            ["which", "rg"], capture_output=True, text=True
        )
        if rg.returncode == 0:
            cmd = ["rg", "-n", "-C", "2", "--color=never", pattern]
            if target.is_file():
                cmd.append(str(target))
            else:
                cmd.extend(["-r", str(target)])
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
        else:
            cmd = ["grep", "-rn", "-C", "2", pattern]
            if target.is_file():
                cmd.append(str(target))
            else:
                cmd.extend(["-r", str(target)])
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )

        if result.returncode not in (0, 1):
            return f"Error: {result.stderr}"

        lines = result.stdout.strip()
        if not lines:
            return "No matches found."
        lines_split = lines.split("\n")
        if len(lines_split) > 200:
            lines = "\n".join(lines_split[:200]) + "\n... (truncated)"
        return lines
    except Exception as e:
        return f"Error: searching: {e}"


# ===== Goal Tools =====

def tool_create_goal(objective: str, token_budget: int | None = None) -> str:
    """Create a goal. Simplified: returns instructions for the user."""
    budget_text = f" with token budget {token_budget}" if token_budget else ""
    return (
        f"Goal created: {objective}{budget_text}\n"
        "The goal is now active. Work toward completing it. "
        "Use update_goal(status='complete') when finished."
    )


def tool_update_goal(status: str) -> str:
    """Update goal status."""
    return f"Goal status updated to: {status}"


def tool_get_goal() -> str:
    """Get current goal. Placeholder - actual goal is injected in system prompt."""
    return "See the active goal in the system prompt context."


# ===== Agent Tools =====

def tool_spawn_agent(
    task_name: str,
    message: str,
    model: str | None = None,
) -> str:
    return (
        f"Agent '{task_name}' would be spawned with task: {message}\n"
        "Note: Subagent spawning requires interactive mode. "
        "In exec mode, handle tasks sequentially."
    )


def tool_send_message(target: str, message: str) -> str:
    return f"Message sent to {target}: {message}"


def tool_wait_agent(targets: list[str], timeout_ms: int = 60000) -> str:
    return f"Waiting for agents: {', '.join(targets)}..."


def tool_list_agents() -> str:
    return "No active subagents in current context."


def tool_close_agent(target: str) -> str:
    return f"Agent {target} closed."


_TOOL_MAP: dict[str, Callable[..., str]] = {
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "list_files": tool_list_files,
    "run_command": tool_run_command,
    "grep_search": tool_grep_search,
    "create_goal": tool_create_goal,
    "update_goal": tool_update_goal,
    "get_goal": tool_get_goal,
    "spawn_agent": tool_spawn_agent,
    "send_message": tool_send_message,
    "wait_agent": tool_wait_agent,
    "list_agents": tool_list_agents,
    "close_agent": tool_close_agent,
}

_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a pattern in files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern"},
                    "path": {"type": "string", "description": "Directory or file"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_goal",
            "description": "Create a goal only when explicitly requested by the user. Set an objective and optional token budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "objective": {"type": "string", "description": "The concrete objective to pursue"},
                    "token_budget": {"type": "integer", "description": "Optional positive token budget"},
                },
                "required": ["objective"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_goal",
            "description": "Update the existing goal. Use only to mark the goal achieved (status='complete').",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["complete"], "description": "Set to complete when achieved"},
                },
                "required": ["status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_goal",
            "description": "Get the current goal status, budget, and usage.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_agent",
            "description": "Spawn a sub-agent for a well-scoped parallel task. Only use when explicitly asked for delegation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_name": {"type": "string", "description": "Task name for the agent"},
                    "message": {"type": "string", "description": "Initial task description"},
                    "model": {"type": "string", "description": "Optional model override"},
                },
                "required": ["task_name", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": "Send a message to an existing agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Agent ID or task name"},
                    "message": {"type": "string", "description": "Message text"},
                },
                "required": ["target", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_agent",
            "description": "Wait for agents to reach a final status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "targets": {"type": "array", "items": {"type": "string"}, "description": "Agent IDs to wait on"},
                    "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds (default 60000)"},
                },
                "required": ["targets"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_agents",
            "description": "List live agents in the current session.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_agent",
            "description": "Close an agent when no longer needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Agent ID to close"},
                },
                "required": ["target"],
            },
        },
    },
]


def get_tools_schema() -> list[dict[str, Any]]:
    return list(_TOOL_SCHEMA)


class ToolRegistry:
    def __init__(self, config: Config, goal_manager: GoalManager | None = None, agent_manager: Any | None = None) -> None:
        self.config = config
        self.goal_manager = goal_manager
        self.agent_manager = agent_manager

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in _TOOL_MAP:
            return f"Error: Unknown tool '{name}'"

        # Sandbox checks
        if self.config.sandbox == "read-only" and name in ("write_file", "run_command"):
            return f"Error: sandbox 'read-only' forbids {name}"

        # Goal tools integration
        if name == "create_goal" and self.goal_manager:
            objective = arguments.get("objective", "")
            budget = arguments.get("token_budget")
            self.goal_manager.set_goal(objective, budget)
            return (
                f"Goal created: {objective}\n"
                f"Status: active\n"
                f"Token Budget: {budget or 'unlimited'}\n"
                "Work toward completing this objective. Use update_goal(status='complete') when done."
            )

        if name == "update_goal" and self.goal_manager:
            status_str = arguments.get("status", "")
            try:
                status = GoalStatus(status_str)
            except ValueError:
                return f"Error: Invalid status '{status_str}'. Use 'complete'."
            self.goal_manager.update_status(status)
            return f"Goal status updated to: {status.value}"

        if name == "get_goal" and self.goal_manager:
            goal = self.goal_manager.get_goal()
            if not goal:
                return "No active goal."
            return goal.format_for_prompt()

        # Agent tools integration (simplified for now)
        if name == "spawn_agent" and self.agent_manager:
            agent = self.agent_manager.spawn_agent(
                task_name=arguments.get("task_name", "subagent"),
                message=arguments.get("message", ""),
            )
            return (
                f"Agent spawned: {agent.agent_id}\n"
                f"Task: {agent.task_name}\n"
                f"Status: {agent.status}"
            )

        if name == "send_message" and self.agent_manager:
            return self.agent_manager.send_message(
                arguments.get("target", ""),
                arguments.get("message", ""),
            )

        if name == "wait_agent" and self.agent_manager:
            result = await self.agent_manager.wait_agent(
                arguments.get("targets", [""])[0] if isinstance(arguments.get("targets"), list) else arguments.get("target", ""),
                arguments.get("timeout_ms", 60000),
            )
            return json.dumps(result, indent=2)

        if name == "list_agents" and self.agent_manager:
            agents = self.agent_manager.list_agents()
            return json.dumps(agents, indent=2)

        if name == "close_agent" and self.agent_manager:
            result = self.agent_manager.close_agent(arguments.get("target", ""))
            return json.dumps(result, indent=2)

        func = _TOOL_MAP[name]
        try:
            if name in ("read_file", "write_file", "list_files", "grep_search"):
                return func(self.config, **arguments)
            return func(**arguments)
        except TypeError as e:
            try:
                signature = inspect.signature(func)
                missing = [
                    param_name for param_name, param in signature.parameters.items()
                    if param.default is inspect.Parameter.empty
                    and param.kind in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                    and param_name != "config"
                    and param_name not in arguments
                ]
            except (TypeError, ValueError):
                missing = []
            if missing:
                return f"Error: tool '{name}' missing required argument '{missing[0]}'"
            return f"Error: tool '{name}' called with invalid arguments: {e}"
        except Exception as e:
            return f"Error executing tool '{name}': {e}"

    def get_schema(self) -> list[dict[str, Any]]:
        return get_tools_schema()
