from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal
from urllib import error, request


Provider = Literal["none", "llama_cpp"]


@dataclass
class LLMConfig:
    provider: Provider = "none"
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None


def _http_post(url: str, headers: dict[str, str], payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"LLM HTTP error: {exc.code} - {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc


def call_llm(config: LLMConfig, prompt: str, system: str = "") -> str:
    if config.provider == "none":
        raise RuntimeError("LLM provider not configured.")

    if config.provider == "llama_cpp":
        model = config.model or "local-model"
        base_url = (config.base_url or "http://127.0.0.1:8080").rstrip("/")
        url = f"{base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system or "You are a helpful scientific privacy assistant."},
                {"role": "user", "content": prompt},
            ],
        }
        data = _http_post(url, headers, payload)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"No llama.cpp choice returned: {data}")
        text = choices[0].get("message", {}).get("content", "")
        return text.strip()

    raise RuntimeError(f"Unsupported provider: {config.provider}")
