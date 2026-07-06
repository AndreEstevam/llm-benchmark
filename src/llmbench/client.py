"""Thin wrapper over the Ollama client: streaming chat + raw timing capture.

This module does no metric math — it only performs I/O and returns the raw
Ollama timing payload (nanoseconds) alongside wall-clock TTFT. Keeping it dumb
means the CLI benchmark and the Streamlit UI compute identical numbers downstream.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ollama import Client

# Timing fields Ollama attaches to the final (done) chunk of /api/chat.
_RAW_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
    "done_reason",
)


def get(obj: Any, name: str, default: Any = None) -> Any:
    """Read `name` from a dict or a pydantic/attr object, robustly."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class ChatResult:
    text: str
    ttft_s: float | None  # wall-clock time to first streamed token
    wall_s: float  # total wall-clock for the request
    raw: dict = field(default_factory=dict)  # Ollama timing fields (ns)


def get_client(host: str | None = None) -> Client:
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    return Client(host=host)


def chat(
    client: Client,
    model: str,
    user: str,
    system: str | None = None,
    *,
    num_ctx: int | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    on_token: Callable[[str], None] | None = None,
) -> ChatResult:
    """Stream a single chat turn and return text + timings.

    `on_token` (optional) is called with each content chunk — used by the UI to
    render incrementally while still computing metrics the same way as the CLI.
    """
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    options: dict[str, Any] = {"temperature": temperature}
    if num_ctx:
        options["num_ctx"] = num_ctx
    if max_tokens:
        options["num_predict"] = max_tokens

    start = time.perf_counter()
    ttft: float | None = None
    parts: list[str] = []
    final: Any = None

    for chunk in client.chat(model=model, messages=messages, options=options, stream=True):
        content = get(get(chunk, "message"), "content", "") or ""
        if content:
            if ttft is None:
                ttft = time.perf_counter() - start
            parts.append(content)
            if on_token:
                on_token(content)
        if get(chunk, "done"):
            final = chunk

    wall = time.perf_counter() - start
    raw = {k: get(final, k) for k in _RAW_KEYS}
    return ChatResult(text="".join(parts), ttft_s=ttft, wall_s=wall, raw=raw)


def list_model_names(client: Client) -> list[str]:
    """Names of models currently installed in Ollama."""
    resp = client.list()
    models = get(resp, "models", []) or []
    names = []
    for m in models:
        names.append(get(m, "model") or get(m, "name"))
    return [n for n in names if n]


def ensure_model(client: Client, model: str, console: Any | None = None) -> None:
    """Pull `model` into Ollama if it isn't already installed.

    Ollama matches exact tags, so `gemma2:2b` and `gemma2` are distinct. This
    checks the installed set and pulls (blocking) only when missing.
    """
    installed = set(list_model_names(client))
    if model in installed:
        return
    if console is not None:
        console.print(f"[yellow]pulling[/] {model} (not installed)…")
    client.pull(model)
    if console is not None:
        console.print(f"[green]pulled[/] {model}")
