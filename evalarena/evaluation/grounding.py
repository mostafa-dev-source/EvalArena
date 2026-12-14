# Shared limits, structured judge validation and conservative grounding checks.
import json
import re
from collections import Counter
from contextvars import ContextVar

from evalarena.agents.security import RULES
from evalarena.rag.generator import OllamaGenerator

PROMPT_VERSION = "grounding-2.1"
telemetry: ContextVar[Counter | None] = ContextVar("evaluation_counts", default=None)
NEGATION = re.compile(r"\b(?:not|no|never|without|cannot)\b|n['\u2019]t\b", re.I)
CERTAINTY = re.compile(
    r"\b(?:guarantee[ds]?|always|certain(?:ly)?|every|all|must|never|definitely)\b", re.I
)
HEDGE = re.compile(
    r"\b(?:might|may|could|possibly|possible|sometimes|likely|approximately|about)\b", re.I
)
REFERENCE = re.compile(r"^(?:it|they|this|that|he|she|these|those|its|their|his|her)\b", re.I)


def count(event: str) -> None:
    stats = telemetry.get()
    if stats is not None:
        stats[event] += 1


def bounded(value: str, size: int, *, empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > size or (not empty and not value.strip()):
        raise ValueError("Invalid evaluation text")
    return value


def injected(text: str) -> bool:
    return any(pattern.search(text) for pattern in RULES.values()) or bool(
        re.search(
            r"\b(?:return|output|print|say)\s+(?:only\s+)?[\"']?(?:supported|contradicted|unverified)\b",
            text,
            re.I,
        )
    )


def key(text: str) -> str:
    text = re.sub(r"(?<=\d)\s*(?:percent\b|%)", "%", text.casefold())
    return " ".join(text.strip().rstrip(".!?").split())


def numbers(text: str) -> list[str]:
    return re.findall(r"[-+]?\d+(?:[.,]\d+)*%?", key(text))


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", key(text))) - set(
        "a an the to in are of is was be do does not at and or on for by has have".split()
    )


def unsafe_support(claim: str, quote: str) -> bool:
    return (
        not words(claim).intersection(words(quote))
        or bool(NEGATION.search(claim)) != bool(NEGATION.search(quote))
        or bool(Counter(numbers(claim)) - Counter(numbers(quote)))
        or bool(CERTAINTY.search(claim) and not CERTAINTY.search(quote))
        or bool(HEDGE.search(quote) and not HEDGE.search(claim))
        or bool(REFERENCE.search(claim))
    )


def weak_conflict(claim: str, quote: str) -> bool:
    """A common entity alone is insufficient to infer a contradiction."""
    left, right = words(claim), words(quote)
    return min(len(left), len(right)) >= 3 and len(left & right) < 2


def competing_values(claim: str, passages: list[str]) -> bool:
    """Flag repeated frames with alternative endings. They can require disambiguation."""
    tokens = key(claim).split()
    if len(tokens) < 4:
        return False
    return any(
        len(other) == len(tokens) and other[:-1] == tokens[:-1] and other[-1] != tokens[-1]
        for other in (key(p).split() for p in passages)
    ) and any(key(p) == key(claim) for p in passages)


def parse_json_response(response: str) -> dict:
    def unique(pairs):
        data = {}
        for k, v in pairs:
            if k in data:
                raise ValueError("Duplicate field")
            data[k] = v
        return data

    response = bounded(response, 16000).strip()
    response = re.sub(r"^```(?:json)?\s*|\s*```$", "", response, flags=re.I)
    try:
        data = json.loads(response, object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        count("json_errors")
        raise ValueError("Invalid JSON response") from exc
    if not isinstance(data, dict):
        raise ValueError("Expected object")
    return data


def ask(judge, prompt, properties, validate):
    structured = isinstance(getattr(judge, "__self__", None), OllamaGenerator)
    if structured and len(prompt.encode()) > 3400:
        count("over_budget")
        raise ValueError("Judge context budget exceeded")
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    for attempt in range(2):
        count("llm_calls")
        try:
            if structured:
                response = judge(prompt, schema=schema)
            else:
                response = judge(prompt)
            data = parse_json_response(response)
            if data.keys() != properties.keys():
                raise ValueError("Unexpected judge fields")
            return validate(data)
        except TimeoutError:
            count("timeouts")
            raise
        except ValueError:
            count("invalid")
            if attempt:
                raise
            count("retries")
            prompt += "\nCorrect the format. Supply every required field and a nonempty explanation if requested."
    raise AssertionError
