"""Orchestrate model x prompt x repeats and collect RunMetrics."""

from __future__ import annotations

from typing import Any

from .client import ChatResult, chat, ensure_model, get_client
from .config import ModelSpec, ModelsConfig, PromptSpec, Suite
from .gpu import VramSampler, model_placement
from .metrics import RunMetrics


def _run_once(
    client: Any,
    model: str,
    prompt: PromptSpec,
    num_ctx: int,
    temperature: float,
    cold: bool,
) -> RunMetrics:
    with VramSampler() as sampler:
        result: ChatResult = chat(
            client,
            model=model,
            user=prompt.user,
            system=prompt.system,
            num_ctx=num_ctx,
            temperature=temperature,
            max_tokens=prompt.max_tokens,
        )
    split = model_placement(client, model)
    return RunMetrics.from_result(
        model=model,
        prompt_id=prompt.id,
        regime=prompt.regime,
        cold=cold,
        num_ctx=num_ctx,
        result=result,
        peak_vram_mib=sampler.peak_mib,
        gpu_split=split,
    )


def run_suite(
    models_cfg: ModelsConfig,
    suite: Suite,
    *,
    model_filter: list[str] | None = None,
    repeats: int | None = None,
    auto_pull: bool = True,
    console: Any | None = None,
) -> list[RunMetrics]:
    """Run every prompt against every (filtered) model.

    Each (model, prompt) pair does one *cold* run first (captures model-load
    cost) followed by `repeats` warm runs used for steady-state aggregates.
    Missing models are pulled automatically unless `auto_pull` is False.
    """
    client = get_client()
    results: list[RunMetrics] = []

    targets: list[ModelSpec] = [
        m for m in models_cfg.models if not model_filter or m.name in model_filter
    ]
    if console and model_filter:
        missing = set(model_filter) - {m.name for m in targets}
        if missing:
            console.print(f"[yellow]warning:[/] not in models config: {', '.join(sorted(missing))}")

    reps = repeats if repeats is not None else models_cfg.defaults.repeats
    temp = models_cfg.defaults.temperature

    for spec in targets:
        if auto_pull:
            ensure_model(client, spec.name, console=console)
        num_ctx = models_cfg.ctx_for(spec)
        for prompt in suite.prompts:
            if console:
                console.print(f"[cyan]{spec.name}[/] · {prompt.id} ([dim]{prompt.regime}[/])")
            # Cold run first — pays the load cost, recorded separately.
            results.append(_run_once(client, spec.name, prompt, num_ctx, temp, cold=True))
            for _ in range(reps):
                results.append(_run_once(client, spec.name, prompt, num_ctx, temp, cold=False))

    return results
