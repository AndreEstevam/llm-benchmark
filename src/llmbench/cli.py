"""Command-line interface: `llmbench run | list-models | report`."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from . import report as report_mod
from .client import ensure_model, get_client, list_model_names
from .config import load_models, load_suite
from .gpu import nvml_available
from .runner import run_suite

app = typer.Typer(add_completion=False, help="Local LLM performance benchmarking over Ollama.")
console = Console()


@app.command()
def run(
    models: Optional[List[str]] = typer.Option(None, "--models", "-m", help="Subset of models to run (default: all in config)."),
    repeats: Optional[int] = typer.Option(None, "--repeats", "-r", help="Warm runs per prompt (default: config)."),
    models_config: Path = typer.Option(Path("config/models.yaml"), "--models-config"),
    suite: Path = typer.Option(Path("config/suite.yaml"), "--suite"),
    out: Path = typer.Option(Path("results"), "--out"),
    pull: bool = typer.Option(True, "--pull/--no-pull", help="Auto-pull models missing from Ollama."),
) -> None:
    """Run the prompt suite across models and write CSV/markdown/plots."""
    if not nvml_available():
        console.print("[yellow]note:[/] no NVIDIA GPU visible — VRAM metrics will be blank (CPU-only run).")
    mcfg = load_models(models_config)
    scfg = load_suite(suite)
    results = run_suite(mcfg, scfg, model_filter=models, repeats=repeats, auto_pull=pull, console=console)
    report_mod.write_all(results, out, console=console)


@app.command()
def pull(
    models_config: Path = typer.Option(Path("config/models.yaml"), "--models-config"),
) -> None:
    """Pull every model listed in the config into Ollama."""
    client = get_client()
    mcfg = load_models(models_config)
    for spec in mcfg.models:
        ensure_model(client, spec.name, console=console)
    console.print("[green]done[/] — all configured models present.")


@app.command("list-models")
def list_models() -> None:
    """List models currently installed in Ollama."""
    client = get_client()
    names = list_model_names(client)
    if not names:
        console.print("[yellow]no models installed[/] — pull one, e.g. `ollama pull llama3.2:3b`")
        return
    for n in names:
        console.print(n)


@app.command()
def report(
    runs_csv: Path = typer.Option(Path("results/runs.csv"), "--runs-csv"),
    out: Path = typer.Option(Path("results"), "--out"),
) -> None:
    """Re-render summary/report/plots from an existing runs.csv."""
    report_mod.rerender(runs_csv, out, console=console)


if __name__ == "__main__":
    app()
