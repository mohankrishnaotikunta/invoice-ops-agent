"""Test doubles shared across test modules."""

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from app.llm import LLMClient, LLMError, RawCompletion


class ScriptedLLM(LLMClient):
    """Returns pre-written replies in order and remembers every prompt it was sent.
    A reply that is an Exception is raised instead (e.g. LLMError for "Ollama is down")."""

    provider = "ollama"

    def __init__(self, *replies: str | dict[str, Any] | Exception) -> None:
        super().__init__("scripted-model")
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str | None] = []
        self.images: list[list[bytes]] = []

    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        self.prompts.append(prompt)
        self.systems.append(system)
        self.images.append(list(images))
        if not self.replies:
            raise LLMError("ScriptedLLM ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return RawCompletion(text, input_tokens=100, output_tokens=50)
