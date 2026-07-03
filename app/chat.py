"""Streamlit playground: chat with a local model and see live performance metrics.

Reuses llmbench.client / .gpu / .metrics so the numbers shown here match what the
CLI benchmark reports.
"""

from __future__ import annotations

import streamlit as st

from llmbench.client import chat, get_client, list_model_names
from llmbench.gpu import VramSampler, model_placement
from llmbench.metrics import RunMetrics

st.set_page_config(page_title="LLM playground", layout="wide")
st.title("Local LLM playground")


@st.cache_resource
def _client():
    return get_client()


client = _client()

# --- Sidebar: model + generation controls ---
with st.sidebar:
    st.header("Model")
    names = list_model_names(client)
    if not names:
        st.error("No models installed. Pull one, e.g. `ollama pull llama3.2:3b`.")
        st.stop()
    model = st.selectbox("Model", names)
    num_ctx = st.slider("num_ctx", 512, 32768, 4096, step=512)
    temperature = st.slider("temperature", 0.0, 1.5, 0.0, step=0.1)
    system = st.text_area("System prompt", value="You are a helpful assistant.")
    if st.button("Clear conversation"):
        st.session_state.pop("history", None)

st.session_state.setdefault("history", [])  # list[(role, content)]

# Replay history.
for role, content in st.session_state["history"]:
    with st.chat_message(role):
        st.markdown(content)

prompt = st.chat_input("Message the model…")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state["history"].append(("user", prompt))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        acc: list[str] = []

        def _on_token(tok: str) -> None:
            acc.append(tok)
            placeholder.markdown("".join(acc))

        with VramSampler() as sampler:
            result = chat(
                client,
                model=model,
                user=prompt,
                system=system or None,
                num_ctx=num_ctx,
                temperature=temperature,
                on_token=_on_token,
            )
        placeholder.markdown(result.text)

    st.session_state["history"].append(("assistant", result.text))

    m = RunMetrics.from_result(
        model=model,
        prompt_id="chat",
        regime="interactive",
        cold=False,
        num_ctx=num_ctx,
        result=result,
        peak_vram_mib=sampler.peak_mib,
        gpu_split=model_placement(client, model),
    )

    def _fmt(v, unit=""):
        return "n/a" if v is None else f"{v:,.1f}{unit}" if isinstance(v, float) else f"{v}{unit}"

    st.divider()
    c = st.columns(4)
    c[0].metric("TTFT", _fmt(m.ttft_ms, " ms"))
    c[1].metric("Gen speed", _fmt(m.gen_tok_s, " tok/s"))
    c[2].metric("Peak VRAM", _fmt(m.peak_vram_mib, " MiB"))
    c[3].metric("Placement", m.gpu_split or "n/a")
    c2 = st.columns(4)
    c2[0].metric("Prompt tokens", _fmt(m.prompt_tokens))
    c2[1].metric("Output tokens", _fmt(m.output_tokens))
    c2[2].metric("Context used", f"{m.context_used or 0} / {num_ctx}")
    c2[3].metric("Prompt eval", _fmt(m.prompt_eval_tok_s, " tok/s"))
