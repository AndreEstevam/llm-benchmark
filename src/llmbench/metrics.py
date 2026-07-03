"""Derived performance metrics for one benchmark run."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .client import ChatResult

_NS_PER_S = 1_000_000_000
_NS_PER_MS = 1_000_000


def _tok_per_s(count: int | None, duration_ns: int | None) -> float | None:
    if not count or not duration_ns:
        return None
    return count / (duration_ns / _NS_PER_S)


def _ms(duration_ns: int | None) -> float | None:
    if duration_ns is None:
        return None
    return duration_ns / _NS_PER_MS


@dataclass
class RunMetrics:
    model: str
    prompt_id: str
    regime: str
    cold: bool  # first (model-loading) run of a model/prompt pair

    ttft_ms: float | None
    prompt_tokens: int | None
    output_tokens: int | None
    prompt_eval_tok_s: float | None
    gen_tok_s: float | None  # headline throughput
    load_ms: float | None
    total_ms: float | None
    wall_ms: float

    num_ctx: int | None
    context_used: int | None  # prompt + output tokens

    peak_vram_mib: float | None
    gpu_split: str | None

    @classmethod
    def from_result(
        cls,
        *,
        model: str,
        prompt_id: str,
        regime: str,
        cold: bool,
        num_ctx: int | None,
        result: ChatResult,
        peak_vram_mib: float | None = None,
        gpu_split: str | None = None,
    ) -> "RunMetrics":
        raw = result.raw
        prompt_tokens = raw.get("prompt_eval_count")
        output_tokens = raw.get("eval_count")
        context_used = None
        if prompt_tokens is not None or output_tokens is not None:
            context_used = (prompt_tokens or 0) + (output_tokens or 0)

        return cls(
            model=model,
            prompt_id=prompt_id,
            regime=regime,
            cold=cold,
            ttft_ms=(result.ttft_s * 1000) if result.ttft_s is not None else None,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            prompt_eval_tok_s=_tok_per_s(prompt_tokens, raw.get("prompt_eval_duration")),
            gen_tok_s=_tok_per_s(output_tokens, raw.get("eval_duration")),
            load_ms=_ms(raw.get("load_duration")),
            total_ms=_ms(raw.get("total_duration")),
            wall_ms=result.wall_s * 1000,
            num_ctx=num_ctx,
            context_used=context_used,
            peak_vram_mib=peak_vram_mib,
            gpu_split=gpu_split,
        )

    def as_dict(self) -> dict:
        return asdict(self)
