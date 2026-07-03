"""Load and validate the YAML configs (models + prompt suite)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    name: str
    # Optional per-model context-window override; falls back to Defaults.num_ctx.
    num_ctx: int | None = None


class Defaults(BaseModel):
    num_ctx: int = 4096
    temperature: float = 0.0
    repeats: int = 3


class ModelsConfig(BaseModel):
    defaults: Defaults = Field(default_factory=Defaults)
    models: list[ModelSpec]

    def ctx_for(self, spec: ModelSpec) -> int:
        return spec.num_ctx or self.defaults.num_ctx


class PromptSpec(BaseModel):
    id: str
    regime: str
    system: str | None = None
    user: str
    # Cap generation length; None lets the model stop naturally.
    max_tokens: int | None = None


class Suite(BaseModel):
    prompts: list[PromptSpec]


def _load_yaml(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}


def load_models(path: str | Path) -> ModelsConfig:
    return ModelsConfig.model_validate(_load_yaml(path))


def load_suite(path: str | Path) -> Suite:
    return Suite.model_validate(_load_yaml(path))
