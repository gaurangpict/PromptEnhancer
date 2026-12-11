"""A scripted stand-in for the LLM, so tests run offline and give the same result every time."""

import copy
import json
from typing import Any

from app.llm import LLMResponse, Message, ToolCall, Usage


class ToolCalls(list):
    """A scripted reply in which the model calls tools instead of answering."""


def tool_calls(*calls: tuple[str, dict[str, Any] | str]) -> ToolCalls:
    """tool_calls(("search_files", {"query": "orders"}), ...). Pass the arguments
    as a string to send them exactly as written (e.g. broken JSON)."""
    return ToolCalls(
        ToolCall(id=f"call_{i}", name=name, arguments=a if isinstance(a, str) else json.dumps(a))
        for i, (name, a) in enumerate(calls)
    )


Reply = str | dict[str, Any] | Exception | ToolCalls


class FakeLLM:
    def __init__(self, *replies: Reply) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                # A copy: callers keep appending to the same history list.
                "messages": copy.deepcopy(messages),
                "model": model,
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        if not self._replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = Usage(calls=1, prompt_tokens=100, completion_tokens=50)
        if isinstance(reply, ToolCalls):
            return LLMResponse(text="", usage=usage, tool_calls=list(reply))
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(text=text, usage=usage)


def gap(
    id: str,
    impact: int,
    confidence: int,
    question: str | None = None,
    kind: str = "yesno",
    options: list[dict[str, str]] | None = None,
    default: int = 0,
) -> dict[str, Any]:
    """A valid raw gap as the model would return it; override fields to break it."""
    if options is None:
        options = {
            "yesno": [
                {"label": "Yes", "effect": f"Include {id}."},
                {"label": "No", "effect": f"Do not include {id}."},
            ],
            "either": [
                {"label": "A", "effect": f"Use option A for {id}."},
                {"label": "B", "effect": f"Use option B for {id}."},
            ],
            "choice": [
                {"label": "Short", "effect": f"Keep {id} short."},
                {"label": "Medium", "effect": f"Keep {id} medium."},
                {"label": "Long", "effect": f"Make {id} long."},
            ],
        }[kind]
    return {
        "id": id,
        "dimension": "scope",
        "impact": impact,
        "confidence": confidence,
        "question": question or f"Include {id.replace('_', ' ')}?",
        "kind": kind,
        "options": options,
        "default": default,
    }


def analysis(*gaps: dict[str, Any], task_type: str = "writing", known: list[str] | None = None):
    return {"task_type": task_type, "known": known or [], "gaps": list(gaps)}
