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


class FakeEmbedder:
    """A deterministic stand-in for the sentence-transformer: each word is hashed into one of 384
    slots, so texts that share words are close and texts that do not are not. It lets retrieval
    tests run with no model download, and with a known, explainable ordering."""

    DIMS = 384

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import re
        import zlib

        vectors = []
        for text in texts:
            vector = [0.0] * self.DIMS
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vector[zlib.crc32(word.encode()) % self.DIMS] += 1.0
            norm = sum(x * x for x in vector) ** 0.5 or 1.0
            vectors.append([x / norm for x in vector])
        return vectors


class GoldenLLM(LLMClient):
    """Answers every extraction request with the golden answer key of the invoice being read: the
    one whose printed invoice number appears in the prompt. It lets the whole workflow run on the
    60 synthetic invoices with a perfect reader, so the tests exercise checks and routing, not the
    model's accuracy (the eval harness measures that)."""

    provider = "ollama"

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        super().__init__("golden-reader")
        self.fields = {
            r["expected_fields"]["invoice_number"]: r["expected_fields"] for r in records
        }

    def _call(
        self,
        prompt: str,
        schema: type[BaseModel],
        system: str | None,
        images: Sequence[bytes] = (),
    ) -> RawCompletion:
        hits = [number for number in self.fields if number in prompt]
        if not hits:
            raise LLMError("GoldenLLM: no known invoice number in the prompt")
        fields = dict(self.fields[max(hits, key=len)])
        tax = fields.pop("tax", None)  # the answer key stores one tax; the schema wants a list
        fields["taxes"] = [] if tax is None else [tax]
        return RawCompletion(json.dumps(fields), 100, 50)
