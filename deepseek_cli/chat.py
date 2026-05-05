"""Interactive chat mode for DeepSeek CLI.

Inspired by Codex CLI's TUI — simplified to a terminal REPL.
"""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown

from .agents import AgentManager
from .api import DeepSeekAPI, DeepSeekError
from .config import Config
from .events import (
    AgentMessageEvent,
    ErrorEvent,
    ItemCompletedEvent,
    ItemStartedEvent,
    ReasoningEvent,
    TurnCompletedEvent,
)
from .goals import GoalManager, GoalStatus
from .tools.registry import ToolRegistry


class ChatSession:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.api = DeepSeekAPI(config)
        self.goal_manager = GoalManager(
            session_id="interactive",
            persist_dir=config.cwd / ".deepseek" if config.session_persistence else None,
        )
        self.agent_manager = AgentManager(config, goal_manager=self.goal_manager)
        self.tools = ToolRegistry(config, self.goal_manager, self.agent_manager)
        self.messages: list[dict[str, Any]] = []
        self.console = Console()
        self.canceled = False

        self._rebuild_system_message()

    def _handle_sigint(self, _sig: int, _frame: Any) -> None:
        self.canceled = True

    async def run(self) -> None:
        signal.signal(signal.SIGINT, self._handle_sigint)
        self._print_banner()

        if not self.config.api_key:
            self.console.print(
                "[bold red]Error:[/bold red] No API key found. Set DEEPSEEK_API_KEY or configure ~/.config/deepseek-cli/config.toml"
            )
            return

        while True:
            try:
                user_input = self.console.input("[bold green]> [/bold green]")
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Goodbye![/dim]")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            if user_input.startswith("/"):
                if await self._handle_command(user_input):
                    break
                continue

            await self._chat_turn(user_input)

        await self.api.close()

    def _print_banner(self) -> None:
        self.console.print(
            "\n[bold bright_blue]╭────────────────────────────────────────╮[/bold bright_blue]"
        )
        self.console.print(
            "[bold bright_blue]│     🤖 DeepSeek CLI — v4 Pro Ready     │[/bold bright_blue]"
        )
        self.console.print(
            "[bold bright_blue]╰────────────────────────────────────────╯[/bold bright_blue]"
        )
        self.console.print(
            f"[dim]Model:[/dim] {self.config.model}  [dim]Sandbox:[/dim] {self.config.sandbox}  [dim]Approval:[/dim] {self.config.approval_policy}"
        )
        self.console.print(
            "[dim]Type a message to chat. Use /help for commands. Ctrl+C or /exit to quit.\n[/dim]"
        )

    def _rebuild_system_message(self) -> None:
        system = self.config.system_prompt
        system += f"\n\nCurrent working directory: {self.config.cwd}"
        if self.config.sandbox != "danger-full-access":
            system += f"\nSandbox mode: {self.config.sandbox}"

        # Inject active goal
        goal_text = self.goal_manager.format_for_system_prompt()
        if goal_text:
            system += goal_text

        # Replace or prepend system message
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": system}
        else:
            self.messages.insert(0, {"role": "system", "content": system})

    async def _chat_turn(self, user_input: str) -> None:
        self._rebuild_system_message()
        self.messages.append({"role": "user", "content": user_input})
        self.console.print()
        self.console.print(f"[bold green]You[/bold green] {user_input}")

        max_tool_rounds = 10
        for round_num in range(max_tool_rounds):
            self.canceled = False
            try:
                content_buffer: list[str] = []
                reasoning_buffer: list[str] = []
                reasoning_seen = False
                tool_calls: list[dict[str, Any]] | None = None
                finished = False

                self.console.print("[bold bright_blue]DeepSeek[/bold bright_blue]", end=" ")

                async for chunk in self.api.chat_completion(
                    messages=self.messages,
                    tools=self.tools.get_schema(),
                    stream=True,
                ):
                    if self.canceled:
                        self.console.print("\n[dim][canceled][/dim]")
                        break

                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    finish_reason = chunk.get("choices", [{}])[0].get("finish_reason")

                    if "reasoning_content" in delta:
                        reasoning_seen = True
                    reasoning = delta.get("reasoning_content")
                    if reasoning is not None:
                        reasoning_buffer.append(reasoning)

                    content = delta.get("content")
                    if content:
                        content_buffer.append(content)
                        self.console.print(content, end="")

                    tc = delta.get("tool_calls")
                    if tc:
                        if tool_calls is None:
                            tool_calls = []
                        for t in tc:
                            idx = t.get("index", 0)
                            while len(tool_calls) <= idx:
                                tool_calls.append({
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                })
                            if t.get("id"):
                                tool_calls[idx]["id"] = t["id"]
                            if t.get("function", {}).get("name"):
                                tool_calls[idx]["function"]["name"] = t["function"]["name"]
                            if t.get("function", {}).get("arguments"):
                                tool_calls[idx]["function"]["arguments"] += t["function"]["arguments"]

                    if finish_reason:
                        finished = True

                self.console.print()  # newline

                if reasoning_buffer and self.config.show_reasoning:
                    raw = "".join(reasoning_buffer)
                    self.console.print(
                        f"\n[dim]🧠 Reasoning:[/dim]\n[dim]{raw.strip()}[/dim]\n"
                    )

                if self.canceled:
                    return

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_buffer) if content_buffer else "",
                }
                if reasoning_seen:
                    assistant_msg["reasoning_content"] = "".join(reasoning_buffer)

                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                    self.messages.append(assistant_msg)

                    for tc in tool_calls:
                        func = tc["function"]
                        name = func["name"]
                        try:
                            args = json.loads(func["arguments"])
                        except json.JSONDecodeError as e:
                            result = f"Error: invalid JSON in tool arguments: {e}. Please retry with valid JSON."
                            self.console.print(f"[dim]❌ {name} invalid arguments[/dim]")
                            self.messages.append(
                                self.api.build_tool_result_message(tc["id"], result)
                            )
                            continue

                        self.console.print(f"[dim]🔧 Using tool: {name}...[/dim]")
                        result = await self.tools.execute(name, args)
                        status = "failed" if result.startswith("Error:") or "Error executing" in result else "completed"
                        # Truncate long results for display
                        lines = result.strip().split("\n")
                        if len(lines) > 5:
                            icon = "❌" if status == "failed" else "✅"
                            self.console.print(f"[dim]{icon} {name} returned {len(lines)} lines[/dim]")
                        else:
                            icon = "❌" if status == "failed" else "✅"
                            self.console.print(f"[dim]{icon} {name} done[/dim]")
                        self.messages.append(
                            self.api.build_tool_result_message(tc["id"], result)
                        )
                    continue  # Next tool round

                if content_buffer:
                    self.messages.append(assistant_msg)

                self._trim_history()
                return

            except DeepSeekError as e:
                self.console.print(f"[bold red]Error:[/bold red] {e}")
                return
            except Exception as e:
                self.console.print(f"[bold red]Error:[/bold red] {e}")
                return

        self.console.print("[bold red]Error:[/bold red] Max tool rounds exceeded")

    def _trim_history(self) -> None:
        limit = self.config.conversation_history_limit
        if len(self.messages) > limit + 1:
            system = self.messages[0]
            trimmed = self.messages[-limit:]
            self.messages = [system] + trimmed

    async def _handle_command(self, cmd: str) -> bool:
        parts = cmd.split()
        if not parts:
            return False
        command = parts[0].lower()

        match command:
            case "/exit" | "/quit":
                self.console.print("[dim]Goodbye![/dim]")
                return True
            case "/clear":
                system = self.messages[0]
                self.messages = [system]
                self.console.print("[dim]Conversation history cleared.[/dim]")
            case "/history":
                self.console.print(f"[dim]Messages in context: {len(self.messages)}[/dim]")
            case "/model":
                self.console.print(f"[dim]Current model: {self.config.model}[/dim]")
            case "/config":
                from .config import CONFIG_FILE
                self.console.print(f"[dim]Config file: {CONFIG_FILE}[/dim]")
            case "/tools":
                names = [t["function"]["name"] for t in self.tools.get_schema()]
                self.console.print(f"[dim]Available tools: {', '.join(names)}[/dim]")
            case "/sandbox":
                self.console.print(f"[dim]Current sandbox: {self.config.sandbox}[/dim]")
            case "/goal":
                if len(parts) > 1:
                    objective = " ".join(parts[1:])
                    self.goal_manager.set_goal(objective)
                    self.console.print(f"[dim]Goal set: {objective}[/dim]")
                else:
                    goal = self.goal_manager.get_goal()
                    if goal:
                        self.console.print(f"[dim]{goal.format_for_prompt()}[/dim]")
                    else:
                        self.console.print("[dim]No active goal. Use /goal <objective> to set one.[/dim]")
            case "/agents":
                agents = self.agent_manager.list_agents()
                if agents:
                    for a in agents:
                        self.console.print(f"[dim]{a['agent_id']} ({a['task_name']}): {a['status']}[/dim]")
                else:
                    self.console.print("[dim]No active agents.[/dim]")
            case "/help":
                self._print_help()
            case _:
                self.console.print(f"[bold red]Unknown command:[/bold red] {command}. Try /help.")

        return False

    def _print_help(self) -> None:
        help_text = """
## Commands

- `/clear` — Clear conversation history
- `/history` — Show conversation message count
- `/model` — Show current model
- `/config` — Open config file location
- `/tools` — List available tools
- `/sandbox` — Show current sandbox mode
- `/goal [objective]` — Set or view current goal
- `/agents` — List active subagents
- `/help` — Show this help
- `/exit` or `/quit` — Exit

## Keyboard

- `Ctrl+C` — Cancel generation or exit

## Environment

- `DEEPSEEK_API_KEY` — Override API key
- `DEEPSEEK_MODEL` — Override model
- `DEEPSEEK_BASE_URL` — Override API base URL
"""
        self.console.print(Markdown(help_text))
