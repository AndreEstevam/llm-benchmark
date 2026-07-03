"""Aggregate RunMetrics into CSV, a markdown table, and comparison plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .metrics import RunMetrics

# Steady-state metrics we aggregate (median across warm runs).
_MEDIAN_COLS = [
    "ttft_ms",
    "gen_tok_s",
    "prompt_eval_tok_s",
    "total_ms",
    "prompt_tokens",
    "output_tokens",
    "context_used",
    "peak_vram_mib",
]


def to_frame(results: list[RunMetrics]) -> pd.DataFrame:
    return pd.DataFrame([r.as_dict() for r in results])


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (model, regime): median of warm runs + cold-run load time + placement."""
    # `cold` may load from CSV as strings ("True"/"False") — coerce to bool.
    if df["cold"].dtype != bool:
        df = df.copy()
        df["cold"] = df["cold"].astype(str).str.lower().isin(["true", "1"])

    warm = df[~df["cold"]]
    if warm.empty:
        warm = df  # fall back if only cold runs exist

    agg = warm.groupby(["model", "regime"], as_index=False)[_MEDIAN_COLS].median(numeric_only=True)

    # Model-load time comes from the cold runs.
    cold = df[df["cold"]]
    if not cold.empty:
        load = cold.groupby(["model", "regime"], as_index=False)["load_ms"].median(numeric_only=True)
        agg = agg.merge(load, on=["model", "regime"], how="left")

    # GPU/CPU split is categorical — take the first observed value per group.
    split = (
        df.dropna(subset=["gpu_split"])
        .groupby(["model", "regime"], as_index=False)["gpu_split"]
        .first()
    )
    agg = agg.merge(split, on=["model", "regime"], how="left")
    return agg.round(2)


def _by_model(summary: pd.DataFrame) -> pd.DataFrame:
    """Collapse regimes to one row per model for the headline plots."""
    cols = [c for c in ["gen_tok_s", "ttft_ms", "peak_vram_mib"] if c in summary]
    return summary.groupby("model", as_index=False)[cols].median(numeric_only=True)


def write_markdown(summary: pd.DataFrame, path: Path) -> None:
    lines = ["# LLM benchmark report", "", "Median across warm runs, grouped by model and regime.", ""]
    try:
        lines.append(summary.to_markdown(index=False))
    except Exception:
        lines.append("```")
        lines.append(summary.to_string(index=False))
        lines.append("```")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(summary: pd.DataFrame, outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_model = _by_model(summary)
    specs = [
        ("gen_tok_s", "Generation throughput (tokens/s)", "gen_tok_s.png"),
        ("ttft_ms", "Time to first token (ms)", "ttft_ms.png"),
        ("peak_vram_mib", "Peak VRAM (MiB)", "peak_vram.png"),
    ]
    written: list[Path] = []
    for col, title, fname in specs:
        if col not in per_model or per_model[col].dropna().empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(per_model["model"], per_model[col])
        ax.set_title(title)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        dest = outdir / fname
        fig.savefig(dest, dpi=120)
        plt.close(fig)
        written.append(dest)
    return written


def write_all(results: list[RunMetrics], outdir: Path, console: Any | None = None) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    df = to_frame(results)
    df.to_csv(outdir / "runs.csv", index=False)

    summary = build_summary(df)
    summary.to_csv(outdir / "summary.csv", index=False)
    write_markdown(summary, outdir / "report.md")
    plots = write_plots(summary, outdir)

    if console is not None:
        _print_table(summary, console)
        console.print(f"\n[green]wrote[/] {outdir/'runs.csv'}, {outdir/'summary.csv'}, {outdir/'report.md'}")
        for p in plots:
            console.print(f"[green]wrote[/] {p}")
    return summary


def _print_table(summary: pd.DataFrame, console: Any) -> None:
    from rich.table import Table

    cols = ["model", "regime", "gen_tok_s", "ttft_ms", "prompt_tokens", "output_tokens", "peak_vram_mib", "gpu_split"]
    cols = [c for c in cols if c in summary.columns]
    table = Table(title="Benchmark summary (median, warm runs)")
    for c in cols:
        table.add_column(c, justify="right" if c not in ("model", "regime", "gpu_split") else "left")
    for _, row in summary.iterrows():
        table.add_row(*("" if pd.isna(row[c]) else str(row[c]) for c in cols))
    console.print(table)


def rerender(csv_path: Path, outdir: Path, console: Any | None = None) -> pd.DataFrame:
    """Rebuild summary/report/plots from an existing runs.csv."""
    df = pd.read_csv(csv_path)
    summary = build_summary(df)
    outdir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(outdir / "summary.csv", index=False)
    write_markdown(summary, outdir / "report.md")
    write_plots(summary, outdir)
    if console is not None:
        _print_table(summary, console)
    return summary
