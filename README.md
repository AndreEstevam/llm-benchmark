# llm-benchmark

A small, modular harness to test **locally-hosted LLMs** (served by
[Ollama](https://ollama.com)) as the reasoning engine for a GIS chatbot, and
measure whether they are fast enough on constrained hardware.

It focuses on **performance**: time-to-first-token (TTFT), generation throughput
(tokens/s), prompt-eval speed, context usage, peak VRAM, and — crucially on a
6 GB GPU — how much of a model actually stays on the **GPU vs offloads to CPU**.

Two ways to use it:

- **Automated suite** — `llmbench run` benchmarks every model against a prompt
  suite and writes `results/{runs,summary}.csv`, `results/report.md`, and plots.
- **Playground** — a Streamlit app to chat with a model and watch the same
  metrics live.

Everything runs **isolated in Docker**.

## Requirements (Windows + RTX 4050)

- **Docker Desktop** with the **WSL2 backend**.
- A current **NVIDIA Windows driver** (provides CUDA-on-WSL).
- The **NVIDIA Container Toolkit** enabled so `--gpus all` works.

Verify GPU passthrough works before anything else:

```bash
docker run --rm --gpus all ubuntu nvidia-smi   # should list the RTX 4050
```

> No GPU passthrough? The stack still runs CPU-only (much slower) and VRAM
> metrics show `n/a` — nothing crashes.

## Quick start

```bash
# 1. Build + start Ollama and the bench container
docker compose up -d --build

# 2. Confirm the bench container can reach Ollama
docker compose run --rm bench llmbench list-models

# 3. Benchmark a single model (missing models are pulled automatically)
docker compose run --rm bench llmbench run --models llama3.2:3b --repeats 2

# 4. Full suite (all models in config/models.yaml)
docker compose run --rm bench llmbench run
```

Outputs appear in `./results/` on the host. Open the **playground** at
<http://localhost:8501> (the running `bench` container).

> `llmbench run` auto-pulls any model in the config that Ollama doesn't have yet.
> To pre-pull everything up front use `docker compose run --rm bench llmbench pull`,
> or disable auto-pull with `--no-pull`.

## The 6 GB cliff

`config/models.yaml` deliberately includes `llama3.1:8b`, which at Q4 does not
fully fit in 6 GB. After running it, check the `gpu_split` column in
`results/report.md`: partial CPU offload shows up there and as a sharp drop in
`gen_tok_s`. That is exactly the feasibility signal that matters.

## Test regimes

Each model is exercised under four **regimes** — prompt shapes chosen to isolate a
different performance characteristic rather than to score answer quality. They map
directly to how the real GIS chatbot will load the model. Runs are grouped by
regime in `results/report.md`, so you can see, e.g., a model that streams fast on a
tiny prompt but collapses once a big system prompt is attached.

| Regime | Prompt shape | What it stresses | Watch |
| --- | --- | --- | --- |
| `latency_floor` | Tiny system + tiny question, ~8-token answer | Best-case round-trip with almost no compute | `ttft_ms` — the floor below which nothing gets faster |
| `sustained_gen` | Short prompt, ~400–500 tokens out | Steady-state decoding once generation is rolling | `gen_tok_s` — the headline throughput number |
| `heavy_system` | Large fixed system prompt (Guidelines + Terms + Command Palette) + short question | Prompt-eval cost of the big preamble your bot pays on **every** turn | `prompt_eval_tok_s`, `prompt_tokens`, and TTFT inflation vs `latency_floor` |
| `long_context` | Long pasted document + a question near the end | Filling the context window; whether the model spills to CPU as context grows | `prompt_eval_tok_s`, `gpu_split`, `context_used` vs `num_ctx` |

Why these four: the chatbot's turns are a mix of quick lookups (`latency_floor`),
longer explanatory answers (`sustained_gen`), a constant guardrail/command preamble
on every request (`heavy_system`), and retrieval-augmented turns that stuff a
document into the window (`long_context`). A model can be viable in one regime and
infeasible in another — the `heavy_system` and `long_context` regimes are where the
6 GB GPU tends to bite first.

Regimes are defined in `config/suite.yaml`; add or edit prompts there and tag each
with a `regime`. The shipped prompts are **scaffold placeholders** — swap in real
GIS chatbot content (especially a genuinely long document for `long_context`) for
representative numbers.

## Configuration

- `config/models.yaml` — which models to test; optional per-model `num_ctx`.
- `config/suite.yaml` — the prompt suite, grouped by **regime** (see
  [Test regimes](#test-regimes) above). Each prompt has an `id`, a `regime`, an
  optional `system` prompt, the `user` message, and an optional `max_tokens`.

## Project layout

```
config/            models.yaml, suite.yaml
src/llmbench/      config, client, gpu, metrics, runner, report, cli
app/chat.py        Streamlit playground
docker-compose.yml ollama + bench services (GPU passthrough)
Dockerfile         bench image
results/           CSVs, report.md, plots (gitignored)
```

## Metrics captured

| metric | meaning |
| --- | --- |
| `ttft_ms` | wall-clock time to first streamed token |
| `gen_tok_s` | steady-state generation throughput (headline) |
| `prompt_eval_tok_s` | prompt ingestion speed |
| `load_ms` | model load time (from the cold run) |
| `prompt_tokens` / `output_tokens` | token counts from Ollama |
| `context_used` vs `num_ctx` | how full the window got |
| `peak_vram_mib` | peak GPU memory during the run (NVML) |
| `gpu_split` | GPU vs CPU placement (from `/api/ps`) |

## Running without Docker (optional)

```bash
pip install -e .
# point at a local Ollama; defaults to http://localhost:11434
llmbench run --models llama3.2:3b
streamlit run app/chat.py
```
