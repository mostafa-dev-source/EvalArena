"""Trusted provider registry. Clients select a provider ID, never a network address."""

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from time import monotonic
from urllib.parse import quote, urlsplit

import httpx

from evalarena.rag.generator import OllamaGenerator

from .resources import estimate

CLOUD = {
    "openai": ("OpenAI", "chat", "https://api.openai.com/v1/chat/completions"),
    "anthropic": ("Anthropic", "messages", "https://api.anthropic.com/v1/messages"),
    "gemini": ("Google Gemini", "gemini", "https://generativelanguage.googleapis.com/v1beta/models/"),
    "huggingface": ("Hugging Face", "chat", "https://router.huggingface.co/v1/chat/completions"),
}
ADAPTERS = {}
BASE = Path("checkpoints/evalarena-gpt2")


def register(name, label, generate):
    """Trusted extensions register before serving requests in both API and worker."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]{1,31}", name) or name in {
        *CLOUD,
        *ADAPTERS,
        "local",
        "ollama",
        "fine-tuned",
        "file",
    }:
        raise ValueError("Invalid or reserved adapter ID")
    ADAPTERS[name] = (label, generate)


def endpoints():
    entries = dict(CLOUD)
    for name, item in json.loads(os.getenv("MODELVERITY_ENDPOINTS", "{}")).items():
        url = item["url"]
        parsed = urlsplit(url)
        if (
            not re.fullmatch(r"[a-z][a-z0-9_-]{1,31}", name)
            or name in {*entries, *ADAPTERS, "local", "file", "ollama", "fine-tuned"}
            or parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or item["protocol"] not in ("chat", "rest")
        ):
            raise ValueError("Invalid operator provider configuration")
        entries[name] = (item["label"], item["protocol"], url)
    return entries


def vault():
    key = os.getenv("MODELVERITY_VAULT_KEY")
    if key:
        from cryptography.fernet import Fernet

        return Fernet(key.encode())
    return None


def destination(provider):
    """Bind the registered connection to the operator's protocol and destination."""
    _, protocol, url = endpoints()[provider]
    return hashlib.sha256((protocol + "\n" + url).encode()).hexdigest()


def seal(owner, uid, secret):
    cipher = vault()
    if not cipher:
        raise ValueError("Provider key storage is disabled. Configure a dedicated vault key first.")
    return cipher.encrypt(json.dumps([owner, uid, secret]).encode()).decode()


def unseal(owner, uid, token):
    cipher = vault()
    if not cipher:
        raise ValueError("Vault unavailable")
    who, target, key = json.loads(cipher.decrypt(token.encode()))
    if (owner, uid) != (who, target):
        raise ValueError("Private connection mismatch")
    return key


def hosted(provider, model, secret, prompt, limit):
    _, kind, url = endpoints()[provider]
    headers = {"Accept": "application/json"}
    messages = [{"role": "user", "content": prompt}]
    payload = {"model": model, "messages": messages, "max_tokens": limit, "temperature": 0}
    if kind == "messages":
        headers.update({"x-api-key": secret, "anthropic-version": "2023-06-01"})
    elif kind == "gemini":
        headers["x-goog-api-key"] = secret
        url += quote(model, safe="") + ":generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": limit, "temperature": 0},
        }
    else:
        if secret:
            headers["Authorization"] = "Bearer " + secret
        if kind == "rest":
            payload = {"model": model, "prompt": prompt, "max_new_tokens": limit}
        if provider == "openai":
            payload["max_completion_tokens"] = payload.pop("max_tokens")
    started = monotonic()
    with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
        with client.stream("POST", url, json=payload, headers=headers) as response:
            if response.status_code in {429, 502, 503, 504}:
                raise ConnectionError("Provider busy")
            if response.status_code != 200:
                raise ValueError("Provider rejected the request")
            data = bytearray()
            for block in response.iter_bytes(8192):
                if len(data) + len(block) > 65536 or monotonic() - started > 30:
                    raise ValueError("Provider response outside limits")
                data.extend(block)
    obj = json.loads(data)
    if kind == "gemini":
        result = obj["candidates"][0]["content"]["parts"][-1]["text"]
        tokens = obj.get("usageMetadata", {}).get("candidatesTokenCount")
    elif kind == "messages":
        result = obj["content"][0]["text"]
        tokens = obj.get("usage", {}).get("output_tokens")
    elif kind == "rest":
        result = obj["generated_text"]
        tokens = obj.get("generated_tokens")
    else:
        result = obj["choices"][0]["message"]["content"]
        tokens = obj.get("usage", {}).get("completion_tokens")
    if secret and isinstance(result, str):
        result = result.replace(secret, "[redacted]")
    return {"generated_text": result, "generated_tokens": tokens}


def checkpoint(owner, code):
    if code == "evalarena-gpt2":
        return BASE
    from uuid import UUID

    from sqlalchemy import select

    from evalarena.database.connection import session_scope
    from evalarena.database.models.job import Job

    with session_scope() as session:
        found = session.scalar(
            select(Job.id).where(
                Job.owner_id == UUID(owner),
                Job.experiment_id == UUID(code),
                Job.status == "completed",
                Job.job_type == "llm_fine_tuning",
            )
        )
    if not found:
        raise ValueError("Unavailable checkpoint")
    return Path("checkpoints/fine_tuned") / UUID(code).hex


def info(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "gpt2" or not (path / "tokenizer.json").is_file():
        raise ValueError("Incompatible local checkpoint")
    with (path / "model.safetensors").open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "architecture": "gpt2",
        "size_bytes": size,
        "sha256": digest,
        "context": config.get("n_positions"),
        "vocabulary": config.get("vocab_size"),
    }


@lru_cache(maxsize=1)
def local(path, fingerprint):
    from evalarena.api.services.llm_service import LLMService

    if info(path)["sha256"] != fingerprint:
        raise ValueError("Checkpoint changed")
    return LLMService(model_path=path)


def installed(owner):
    from uuid import UUID

    from sqlalchemy import select

    from evalarena.database.connection import session_scope
    from evalarena.database.models.job import Job

    result = []
    if (BASE / "model.safetensors").is_file() and (BASE / "config.json").is_file():
        result.append(
            {
                "provider": "local",
                "model": "evalarena-gpt2",
                "size_bytes": (BASE / "model.safetensors").stat().st_size,
            }
        )
    with session_scope() as session:
        ids = session.scalars(
            select(Job.experiment_id)
            .where(
                Job.owner_id == UUID(owner),
                Job.status == "completed",
                Job.job_type == "llm_fine_tuning",
                Job.experiment_id.is_not(None),
            )
            .order_by(Job.created_at.desc())
            .limit(20)
        )
        for identifier in ids:
            result.append({"provider": "fine-tuned", "model": identifier.hex})
    try:
        for m in OllamaGenerator(timeout=5).list_models():
            result.append({"provider": "ollama", "model": m["name"], "size_bytes": m.get("size_bytes")})
    except (TimeoutError, RuntimeError):
        pass
    return [dict(row, required_mib=estimate(row)) for row in result]


def discover(owner, target):
    provider = target["provider"]
    model = target["model"]
    if provider in {"local", "fine-tuned"}:
        return dict(target, **info(checkpoint(owner, model)))
    if provider == "ollama":
        generator = OllamaGenerator(timeout=5)
        item = next((m for m in generator.list_models() if m["name"] == model), None)
        if not item:
            raise ValueError("Not an installed completion model")
        show = generator._metadata("/api/show", monotonic() + 5, {"model": model})
        detail = show.get("model_info", {})
        arch = detail.get("general.architecture")
        return dict(
            target,
            size_bytes=item["size_bytes"],
            architecture=arch,
            context=detail.get(f"{arch}.context_length"),
            parameters=detail.get("general.parameter_count"),
            capabilities=show.get("capabilities", ["completion"]),
        )
    if provider == "file" or provider in endpoints() or provider in ADAPTERS:
        return target
    raise ValueError("Unrecognized provider")


def complete(owner, target, private, prompt, limit):
    provider, model = target["provider"], target["model"]
    if provider == "ollama":
        result = OllamaGenerator(timeout=35).generate_completion(
            prompt, model_name=model, max_new_tokens=limit, seed=42
        )
    elif provider in {"local", "fine-tuned"}:
        from evalarena.api.schemas.llm import GenerationRequest

        engine = local(checkpoint(owner, model), target["sha256"])
        result = engine.generate(
            GenerationRequest(prompt=prompt, max_new_tokens=limit, seed=42)
        ).model_dump()
    elif provider in ADAPTERS:
        result = ADAPTERS[provider][1](model, prompt, limit)
    else:
        if private.get("destination") != destination(provider):
            raise ValueError("Provider changed. Register the connection again.")
        secret = unseal(owner, target["id"], private["cipher"]) if private.get("cipher") else ""
        result = hosted(provider, model, secret, prompt, limit)
    answer = result["generated_text"]
    tokens = result.get("generated_tokens")
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 16000:
        raise ValueError("Invalid provider response")
    return answer.strip(), tokens if type(tokens) is int and 0 <= tokens <= 1000000 else None
