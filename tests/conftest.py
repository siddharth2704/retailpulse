from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from retailpulse.config import PKG, Settings
from retailpulse.data_gen import build_frames, write_duckdb


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("wh") / "retail.duckdb"
    write_duckdb(build_frames(n_stores=6, start="2025-06-01", end="2026-11-30", seed=1), path)
    return path


@pytest.fixture()
def settings(db_path: Path) -> Settings:
    return Settings(db_path=db_path, knowledge_dir=PKG / "knowledge", llm_api_key="test", tracking=False)


Handler = Callable[[str, str], str]


class ScriptedModel:
    """Deterministic stand-in for a chat model. Dispatches on the ROLE line of the system prompt.

    Each handler may be a string or a list of strings (consumed in order, for retry tests).
    """

    def __init__(self, scripts: dict[str, str | list[str] | Handler]) -> None:
        self.scripts = scripts
        self.seen: list[tuple[str, str]] = []

    def invoke(self, input: list[BaseMessage]) -> AIMessage:
        system, user = str(input[0].content), str(input[1].content)
        role = re.search(r"ROLE: (\w+)", system).group(1)  # type: ignore[union-attr]
        self.seen.append((role, user))
        script = self.scripts[role]
        if callable(script):
            text = script(system, user)
        elif isinstance(script, list):
            text = script.pop(0)
        else:
            text = script
        return AIMessage(content=text, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
