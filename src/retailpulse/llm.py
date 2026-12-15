"""Thin LLM client: one provider-agnostic call, token accounting, JSON parsing."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from retailpulse.config import Settings


class ChatModel(Protocol):
    def invoke(self, input: list[BaseMessage]) -> BaseMessage: ...


def make_chat_model(settings: Settings) -> ChatModel:
    if not settings.llm_api_key:
        raise RuntimeError("Set GROQ_API_KEY (or LLM_API_KEY + LLM_BASE_URL) before asking questions.")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model, base_url=settings.llm_base_url, api_key=settings.llm_api_key,
        temperature=0, max_retries=3, timeout=60,
    )


class LLMClient:
    def __init__(self, model: ChatModel) -> None:
        self.model = model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def reset(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = 0

    def ask(self, system: str, user: str) -> str:
        msg = self.model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        self.calls += 1
        usage = getattr(msg, "usage_metadata", None) or {}
        self.input_tokens += int(usage.get("input_tokens", 0))
        self.output_tokens += int(usage.get("output_tokens", 0))
        content = msg.content
        return content if isinstance(content, str) else json.dumps(content)


_FENCE = re.compile(r"```(?:json|sql)?\s*(.*?)```", re.S | re.I)


def strip_fences(text: str) -> str:
    m = _FENCE.search(text)
    return (m.group(1) if m else text).strip()


def parse_json(text: str) -> dict[str, Any]:
    body = strip_fences(text)
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object in model output: {text[:200]!r}")
    out = json.loads(body[start : end + 1])
    if not isinstance(out, dict):
        raise ValueError("Model output JSON is not an object.")
    return out
