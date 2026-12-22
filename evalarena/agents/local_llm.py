"""Typed access to local Ollama generation and embeddings."""

from collections.abc import Sequence
from dataclasses import dataclass
from os import getenv
from time import perf_counter
from typing import TypeVar

from pydantic import BaseModel

from evalarena.llm.ollama_admission import ollama_generation_slot

Model = TypeVar("Model", bound=BaseModel)


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float


class LocalOllama:
    def __init__(self, model: str = "qwen2.5:3b", *, client=None,
                 seed: int = 42, context_tokens: int = 4096,
                 output_tokens: int = 512, timeout: float = 120):
        self._owns_client = client is None
        if client is None:
            from ollama import Client

            client = Client(host=getenv("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=timeout)
        self.client = client
        self.model = model
        self.usage: list[Generation] = []
        self.options = {
            "seed": seed, "temperature": 0, "num_ctx": context_tokens,
            "num_predict": output_tokens,
        }

    def close(self) -> None:
        """Release connections opened by this adapter."""
        if self._owns_client:
            self.client.close()

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Generation:
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        start = perf_counter()
        with ollama_generation_slot():
            response = self.client.chat(
                model=self.model, messages=messages, format=schema, options=self.options,
            )
        return self._record(response, start)

    def _record(self, response, start: float) -> Generation:
        generation = Generation(
            response.message.content or "", response.prompt_eval_count,
            response.eval_count, (perf_counter() - start) * 1000,
        )
        self.usage.append(generation)
        return generation

    def native_tool(self, objective: str, schemas: list[dict]) -> tuple[str, dict]:
        start = perf_counter()
        with ollama_generation_slot():
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "system", "content": "Choose exactly one listed function for this task."},
                          {"role": "user", "content": objective}],
                tools=schemas, options=self.options,
            )
        self._record(response, start)
        calls = response.message.tool_calls or []
        if len(calls) != 1:
            raise ValueError("Expected one native tool call.")
        return calls[0].function.name, dict(calls[0].function.arguments)

    def structured(self, prompt: str, schema: type[Model], *, system: str = "") -> Model:
        response = self.complete(prompt, system=system, schema=schema.model_json_schema())
        return schema.model_validate_json(response.text)

    def embed(self, texts: Sequence[str], *, model: str = "embeddinggemma") -> list[list[float]]:
        with ollama_generation_slot():
            return self.client.embed(model=model, input=list(texts), truncate=False).embeddings
