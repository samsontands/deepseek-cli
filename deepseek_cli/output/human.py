"""Human-readable event processor for DeepSeek CLI.

Renders events to stderr with colors. Prints final message to stdout.
Inspired by Codex CLI's EventProcessorWithHumanOutput.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax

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


class HumanOutputProcessor(EventProcessor):
    def __init__(self, config: Config, last_message_path: Path | None = None) -> None:
        self.config = config
        self.console = Console(stderr=True, force_terminal=True)
        self.stdout_console = Console(file=sys.stdout, force_terminal=True)
        self.last_message_path = last_message_path
        self.final_message: str | None = None
        self.final_message_rendered = False
        self.emit_final_message_on_shutdown = False
        self.last_token_usage: dict[str, int] | None = None
        self._show_reasoning = config.show_reasoning
        self._show_raw = config.show_raw_reasoning
        self._color = config.color != "never"

    def print_config_summary(self, config: Config, prompt: str) -> None:
        from rich.table import Table

        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold", justify="right")
        table.add_column()

        table.add_row("workdir", str(config.cwd))
        table.add_row("model", config.model)
        table.add_row("sandbox", config.sandbox)
        table.add_row("approval", config.approval_policy)

        self.console.print(f"\n[bold]DeepSeek CLI[/bold] v0.2.0")
        self.console.print("─" * 40)
        self.console.print(table)
        self.console.print("─" * 40)
        self.console.print(f"[cyan]user[/cyan]\n{prompt}\n")

    def process(self, event: Event) -> CodexStatus:
        match event:
            case TurnStartedEvent():
                return CodexStatus.Running

            case AgentMessageEvent(text=text):
                self._render_agent_message(text)
                self.final_message = text
                self.final_message_rendered = True
                return CodexStatus.Running

            case ReasoningEvent(summary=summary, raw_content=raw):
                self._render_reasoning(summary, raw)
                return CodexStatus.Running

            case ItemStartedEvent(name=name, arguments=args):
                self._render_item_started(name, args)
                return CodexStatus.Running

            case ItemCompletedEvent(name=name, result=result, status=status):
                self._render_item_completed(name, result, status)
                return CodexStatus.Running

            case TurnCompletedEvent(status=status, error=error):
                return self._handle_turn_completed(status, error)

            case ErrorEvent(message=msg):
                self.console.print(f"[bold red]ERROR:[/bold red] {msg}")
                return CodexStatus.Running

            case WarningEvent(message=msg):
                self.console.print(f"[bold yellow]warning:[/bold yellow] {msg}")
                return CodexStatus.Running

            case TokenUsageEvent(input_tokens=inp, output_tokens=out, reasoning_tokens=reason):
                self.last_token_usage = {
                    "input": inp,
                    "output": out,
                    "reasoning": reason,
                }
                return CodexStatus.Running

            case _:
                return CodexStatus.Running

    def _render_agent_message(self, text: str) -> None:
        # Use markdown rendering for the agent message
        self.console.print()
        md = Markdown(text)
        self.console.print(md)

    def _render_reasoning(self, summary: str, raw: str) -> None:
        if not self._show_reasoning:
            return
        content = raw if self._show_raw and raw else summary
        if not content or not content.strip():
            return
        width = min(shutil.get_terminal_size().columns - 4, 100)
        self.console.print(
            Panel(
                content.strip(),
                title="[dim]🧠 Reasoning[/dim]",
                border_style="dim",
                width=width,
            )
        )

    def _render_item_started(self, name: str, args: dict[str, Any]) -> None:
        if name == "run_command":
            cmd = args.get("command", "")
            self.console.print(f"[italic magenta]exec[/italic magenta] [bold]{cmd}[/bold]")
        elif name == "read_file":
            path = args.get("path", "")
            self.console.print(f"[dim]📖 read {path}[/dim]")
        elif name == "write_file":
            path = args.get("path", "")
            self.console.print(f"[dim]✏️  write {path}[/dim]")
        elif name == "list_files":
            path = args.get("path", ".")
            self.console.print(f"[dim]📂 ls {path}[/dim]")
        elif name == "grep_search":
            pattern = args.get("pattern", "")
            self.console.print(f"[dim]🔍 grep '{pattern}'[/dim]")
        else:
            self.console.print(f"[dim]🔧 {name} ...[/dim]")

    def _render_item_completed(self, name: str, result: str, status: str) -> None:
        if status == "completed":
            self.console.print(f"[green]  ✓ {name} succeeded[/green]")
        elif status == "failed":
            self.console.print(f"[red]  ✗ {name} failed[/red]")
        elif status == "declined":
            self.console.print(f"[yellow]  ⊘ {name} declined[/yellow]")

    def _handle_turn_completed(self, status: str, error: str | None) -> CodexStatus:
        match status:
            case "completed":
                self.emit_final_message_on_shutdown = True
                return CodexStatus.InitiateShutdown
            case "failed":
                self.final_message = None
                self.final_message_rendered = False
                self.emit_final_message_on_shutdown = False
                if error:
                    self.console.print(f"[bold red]ERROR:[/bold red] {error}")
                return CodexStatus.InitiateShutdown
            case "interrupted":
                self.final_message = None
                self.final_message_rendered = False
                self.emit_final_message_on_shutdown = False
                self.console.print("[dim]turn interrupted[/dim]")
                return CodexStatus.InitiateShutdown
            case _:
                return CodexStatus.Running

    def process_warning(self, message: str) -> CodexStatus:
        self.console.print(f"[bold yellow]warning:[/bold yellow] {message}")
        return CodexStatus.Running

    def print_final_output(self) -> None:
        # Write last message to file if requested
        if self.emit_final_message_on_shutdown and self.last_message_path:
            try:
                self.last_message_path.write_text(
                    self.final_message or "", encoding="utf-8"
                )
            except Exception as e:
                self.console.print(f"[red]Failed to write last message: {e}[/red]")

        # Print token usage
        if self.last_token_usage:
            total = (
                self.last_token_usage.get("input", 0)
                + self.last_token_usage.get("output", 0)
            )
            self.console.print(f"\n[dim]tokens used[/dim]\n{total:,}")

        # Print final message to stdout if not already rendered in TTY
        stdout_tty = sys.stdout.isatty()
        stderr_tty = sys.stderr.isatty()

        if self.emit_final_message_on_shutdown and self.final_message:
            if not (stdout_tty and stderr_tty):
                # Non-TTY: print to stdout
                print(self.final_message)
            elif not self.final_message_rendered:
                # TTY but not rendered: print to stderr
                self.console.print(f"\n[italic magenta]deepseek[/italic magenta]\n{self.final_message}")
