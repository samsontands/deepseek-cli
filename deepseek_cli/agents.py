"""Lightweight subagent system for DeepSeek CLI.

Inspired by Codex CLI's spawn_agent / wait_agent / send_message tools.
Each agent is an independent async task with its own API session and message history.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console

from .api import DeepSeekAPI, DeepSeekError
from .config import Config
from .goals import GoalManager


class AgentStatus:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    ERRORED = "errored"
    INTERRUPTED = "interrupted"


@dataclass
class Agent:
    agent_id: str
    task_name: str
    status: str = AgentStatus.PENDING
    final_message: str | None = None
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    _task: asyncio.Task | None = None
    _message_queue: asyncio.Queue[str] = field(default_factory=lambda: asyncio.Queue())
    _done_event: asyncio.Event = field(default_factory=asyncio.Event)


class AgentManager:
    def __init__(self, config: Config, goal_manager: GoalManager | None = None) -> None:
        self.config = config
        self.goal_manager = goal_manager
        self.agents: dict[str, Agent] = {}
        self.console = Console(stderr=True)

    def spawn_agent(
        self,
        task_name: str,
        message: str,
        fork_context: list[dict[str, Any]] | None = None,
    ) -> Agent:
        agent_id = f"agent-{uuid.uuid4().hex[:8]}"
        agent = Agent(
            agent_id=agent_id,
            task_name=task_name,
            messages=[],
        )

        # Build system prompt
        system = self.config.system_prompt
        system += f"\n\nYou are a sub-agent named '{task_name}' (ID: {agent_id})."
        system += "\nYou have the same tools as the main agent. Work autonomously on your assigned task."
        system += "\nWhen you are done, summarize your results clearly."

        agent.messages.append({"role": "system", "content": system})
        if fork_context:
            agent.messages.extend(fork_context)
        agent.messages.append({"role": "user", "content": message})

        self.agents[agent_id] = agent
        agent.status = AgentStatus.RUNNING
        agent._task = asyncio.create_task(self._run_agent(agent))
        return agent

    async def _run_agent(self, agent: Agent) -> None:
        api = DeepSeekAPI(self.config)
        from .tools.registry import ToolRegistry

        tools = ToolRegistry(self.config, goal_manager=self.goal_manager, agent_manager=self)
        try:
            max_tool_rounds = 10
            final_message = ""
            for _ in range(max_tool_rounds):
                content_buffer: list[str] = []
                reasoning_buffer: list[str] = []
                reasoning_seen = False
                tool_calls: list[dict[str, Any]] | None = None

                async for chunk in api.chat_completion(
                    messages=agent.messages,
                    tools=tools.get_schema(),
                    stream=True,
                ):
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        content_buffer.append(content)

                    if "reasoning_content" in delta:
                        reasoning_seen = True
                    reasoning = delta.get("reasoning_content")
                    if reasoning is not None:
                        reasoning_buffer.append(reasoning)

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

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_buffer) if content_buffer else "",
                }
                if reasoning_seen:
                    assistant_msg["reasoning_content"] = "".join(reasoning_buffer)

                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                    agent.messages.append(assistant_msg)
                    for tc in tool_calls:
                        func = tc["function"]
                        try:
                            args = json.loads(func["arguments"])
                        except json.JSONDecodeError:
                            args = {}
                        result = await tools.execute(func["name"], args)
                        agent.messages.append(api.build_tool_result_message(tc["id"], result))
                    continue

                final_message = "".join(content_buffer)
                agent.messages.append(assistant_msg)
                break

            agent.final_message = final_message
            agent.status = AgentStatus.COMPLETED
        except DeepSeekError as e:
            agent.error = str(e)
            agent.status = AgentStatus.ERRORED
        except Exception as e:
            agent.error = f"Unexpected error: {e}"
            agent.status = AgentStatus.ERRORED
        finally:
            await api.close()
            agent._done_event.set()

    def send_message(self, agent_id: str, message: str) -> str:
        agent = self.agents.get(agent_id)
        if not agent:
            return f"Error: Agent {agent_id} not found"
        agent.messages.append({"role": "user", "content": message})
        return f"Message queued to {agent_id}"

    async def wait_agent(self, agent_id: str, timeout_ms: int = 60000) -> dict[str, Any]:
        agent = self.agents.get(agent_id)
        if not agent:
            return {"error": f"Agent {agent_id} not found"}

        timeout_sec = timeout_ms / 1000.0
        try:
            await asyncio.wait_for(agent._done_event.wait(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            return {
                "status": agent.status,
                "timed_out": True,
                "message": f"Agent {agent_id} is still {agent.status}",
            }

        return {
            "status": agent.status,
            "timed_out": False,
            "message": agent.final_message or agent.error or "",
        }

    def list_agents(self) -> list[dict[str, Any]]:
        return [
            {
                "agent_id": a.agent_id,
                "task_name": a.task_name,
                "status": a.status,
            }
            for a in self.agents.values()
        ]

    def close_agent(self, agent_id: str) -> dict[str, Any]:
        agent = self.agents.get(agent_id)
        if not agent:
            return {"error": f"Agent {agent_id} not found"}

        previous_status = agent.status
        if agent._task and not agent._task.done():
            agent._task.cancel()
            agent.status = AgentStatus.INTERRUPTED

        del self.agents[agent_id]
        return {"previous_status": previous_status}

    def get_agent(self, agent_id: str) -> Agent | None:
        return self.agents.get(agent_id)
