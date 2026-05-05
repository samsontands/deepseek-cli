"""Non-interactive execution mode for DeepSeek CLI.

Inspired by `codex exec` — runs a prompt headlessly and exits.
"""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from pathlib import Path
from typing import Any

from .agents import AgentManager
from .api import DeepSeekAPI, DeepSeekError
from .config import Config
from .events import (
    AgentMessageEvent,
    CodexStatus,
    ErrorEvent,
    Event,
    ItemCompletedEvent,
    ItemStartedEvent,
    ReasoningEvent,
    TokenUsageEvent,
    TurnCompletedEvent,
    TurnStartedEvent,
)
from .goals import GoalManager
from .output.human import HumanOutputProcessor
from .output.jsonl import JsonlOutputProcessor
from .tools.registry import ToolRegistry


class ExecSession:
    def __init__(
        self,
        config: Config,
        prompt: str,
        processor: Any,
        output_schema: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.prompt = prompt
        self.processor = processor
        self.output_schema = output_schema
        self.api = DeepSeekAPI(config)
        self.goal_manager = GoalManager(
            session_id="exec",
            persist_dir=config.cwd / ".deepseek" if config.session_persistence else None,
        )
        self.agent_manager = AgentManager(config, goal_manager=self.goal_manager)
        self.tools = ToolRegistry(config, self.goal_manager, self.agent_manager)
        self.messages: list[dict[str, Any]] = []
        self.canceled = False
        self.error_seen = False

        self._rebuild_system_message()

    def _handle_sigint(self, _sig: int, _frame: Any) -> None:
        self.canceled = True

    def _rebuild_system_message(self) -> None:
        system = self.config.system_prompt
        system += f"\n\nCurrent working directory: {self.config.cwd}"
        if self.config.sandbox != "danger-full-access":
            system += f"\nSandbox mode: {self.config.sandbox}"

        goal_text = self.goal_manager.format_for_system_prompt()
        if goal_text:
            system += goal_text

        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": system}
        else:
            self.messages.insert(0, {"role": "system", "content": system})

    async def run(self) -> int:
        signal.signal(signal.SIGINT, self._handle_sigint)

        self._rebuild_system_message()
        self.processor.print_config_summary(self.config, self.prompt)

        if not self.config.api_key:
            self.processor.process(
                ErrorEvent(
                    "No API key found. Set DEEPSEEK_API_KEY or configure ~/.config/deepseek-cli/config.toml"
                )
            )
            return 1

        # Start turn
        self.processor.process(TurnStartedEvent())
        self.messages.append({"role": "user", "content": self.prompt})

        try:
            await self._run_turn()
        except DeepSeekError as e:
            self.processor.process(ErrorEvent(str(e)))
            self.error_seen = True
        except Exception as e:
            self.processor.process(ErrorEvent(f"Unexpected error: {e}"))
            self.error_seen = True

        await self.api.close()
        self.processor.print_final_output()

        return 1 if self.error_seen else 0

    async def _run_turn(self) -> None:
        max_tool_rounds = 10
        for _ in range(max_tool_rounds):
            if self.canceled:
                self.processor.process(TurnCompletedEvent(status="interrupted"))
                return

            content_buffer: list[str] = []
            reasoning_buffer: list[str] = []
            reasoning_seen = False
            tool_calls: list[dict[str, Any]] | None = None
            turn_finished = False

            async for chunk in self.api.chat_completion(
                messages=self.messages,
                tools=self.tools.get_schema(),
                stream=True,
            ):
                if self.canceled:
                    break

                delta = chunk.get("choices", [{}])[0].get("delta", {})
                finish_reason = chunk.get("choices", [{}])[0].get("finish_reason")

                # Reasoning
                if "reasoning_content" in delta:
                    reasoning_seen = True
                reasoning = delta.get("reasoning_content")
                if reasoning is not None:
                    reasoning_buffer.append(reasoning)

                # Content
                content = delta.get("content")
                if content:
                    content_buffer.append(content)

                # Tool calls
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
                    turn_finished = True

            # Emit any buffered reasoning
            if reasoning_buffer:
                self.processor.process(
                    ReasoningEvent(
                        summary="",
                        raw_content="".join(reasoning_buffer),
                    )
                )

            if self.canceled:
                self.processor.process(TurnCompletedEvent(status="interrupted"))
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

                # Execute tools
                for tc in tool_calls:
                    func = tc["function"]
                    name = func["name"]
                    try:
                        args = json.loads(func["arguments"])
                    except json.JSONDecodeError as e:
                        result = f"Error: invalid JSON in tool arguments: {e}. Please retry with valid JSON."
                        self.processor.process(
                            ItemCompletedEvent(name=name, result=result, status="failed")
                        )
                        self.messages.append(
                            self.api.build_tool_result_message(tc["id"], result)
                        )
                        continue

                    self.processor.process(ItemStartedEvent(name=name, arguments=args))
                    result = await self.tools.execute(name, args)
                    status = "failed" if result.startswith("Error:") or "Error executing" in result else "completed"
                    self.processor.process(
                        ItemCompletedEvent(name=name, result=result, status=status)
                    )
                    self.messages.append(
                        self.api.build_tool_result_message(tc["id"], result)
                    )
                # Loop for next iteration with tool results
                continue

            # No tool calls — turn is done
            if content_buffer:
                text = "".join(content_buffer)
                self.processor.process(AgentMessageEvent(text=text))
                self.messages.append(assistant_msg)

            # Token usage (estimated since DeepSeek doesn't stream usage)
            self.processor.process(
                TokenUsageEvent(
                    input_tokens=sum(len(m.get("content", "")) for m in self.messages) // 4,
                    output_tokens=len("".join(content_buffer)) // 4,
                    reasoning_tokens=len("".join(reasoning_buffer)) // 4,
                )
            )

            self.processor.process(TurnCompletedEvent(status="completed"))
            return

        # Max tool rounds exceeded
        self.processor.process(
            TurnCompletedEvent(status="failed", error="Max tool rounds exceeded")
        )
        self.error_seen = True
