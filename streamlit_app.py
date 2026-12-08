"""
Streamlit chat UI for the financial RAG agent.

Run:
    pip install -e ".[ui]"
    streamlit run streamlit_app.py

Needs GEMINI_API_KEY (in your environment or a local .env file). The agent, its
embedding model and reranker load once per server via @st.cache_resource.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from financial_rag.agent import answer_and_sources, check_faithfulness

load_dotenv()

st.set_page_config(page_title="Financial RAG Agent", page_icon="📊", layout="centered")

EXAMPLE_QUESTIONS = [
    "What was Reliance's revenue from operations?",
    "What were Reliance's finance costs for the latest quarter?",
    "Did Reliance report any exceptional items?",
]


def _has_api_key() -> bool:
    """True if a Gemini/Google API key is set, so the app can show a friendly message instead of crashing when it's missing."""
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


@st.cache_resource(show_spinner="Loading agent, embeddings and reranker (first run downloads models)...")
def load_agent():
    """Build the agent once and reuse across reruns/sessions."""
    from financial_rag.agent import AgentConfig, build_agent

    config = AgentConfig()
    agent, kb = build_agent(config)
    return config, agent, kb


def _verdict_dict(verdict) -> Optional[dict]:
    """Flatten the faithfulness guardrail result into a plain dict so it can be stored in session state and redrawn on later reruns."""
    if verdict is None:
        return None
    return {"faithful": verdict.faithful, "score": verdict.score, "reason": verdict.reason}


def _render_verdict(v: Optional[dict], n_sources: int = 0) -> None:
    """Show the faithfulness guardrail result (skip when there's nothing to verify).

    The score is the LLM judge's 1-5 faithfulness rating (5 = every claim backed by
    the retrieved context), shown alongside how many sources the answer drew on - so
    it reads as "faithfulness 5/5", never as a count of sources.
    """
    if not v or v.get("score") is None:
        return
    src = f"{n_sources} source{'' if n_sources == 1 else 's'}"
    if v["faithful"]:
        st.success(f"✓ Verified against {src} · faithfulness score {v['score']}/5")
    else:
        st.warning(f"⚠ Not fully supported by {src} · faithfulness score {v['score']}/5: {v.get('reason', '')}")


def _render_sources(sources: list[dict]) -> None:
    """List the files + pages behind the answer (clean links, not raw chunks)."""
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = s.get("page")
            label = s["filename"] + (f", p.{page}" if page else "")
            url = s.get("url") or ""
            href = f"{url}#page={page}" if (url and page) else url
            st.markdown(f"- [{label}]({href})" if href else f"- {label}")


def _run_retrieval_eval(kb) -> str:
    """Offline retrieval metrics (no API key), reusing the app's loaded models."""
    from financial_rag.evaluation.dataset import load_eval_queries
    from financial_rag.evaluation.retrieval import evaluate_retrieval, format_table
    from financial_rag.knowledge_base import EMBED_CACHE_FILENAME
    from financial_rag.retrieval.embeddings import DEFAULT_EMBED_MODEL

    results = evaluate_retrieval(
        kb.chunks,
        load_eval_queries(),
        embed_fn=kb.embed_fn,
        use_reranker=kb.reranker is not None,
        reranker=kb.reranker,
        embed_cache_path=(kb.data_dir / EMBED_CACHE_FILENAME),
        embed_model_id=DEFAULT_EMBED_MODEL,
    )
    return format_table(results)


def _run_agent_eval(agent, config, judge: bool) -> str:
    """Agent behaviour metrics (live Gemini calls, concurrent), reusing the app's agent."""
    import os

    from financial_rag.evaluation.agent import format_summary, run_agent_eval
    from financial_rag.evaluation.dataset import load_eval_queries

    workers = int(os.getenv("RAG_EVAL_WORKERS", "4"))
    _, summary = run_agent_eval(
        load_eval_queries(), config=config, judge=judge, agent=agent, max_workers=workers
    )
    return format_summary(summary)


# --- Guard: no key -> explain, don't crash ---------------------------------
if not _has_api_key():
    st.title("📊 Financial RAG Agent")
    st.error(
        "No Gemini API key found.\n\n"
        "Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, then restart "
        "(`streamlit run streamlit_app.py`). Get a key at "
        "https://aistudio.google.com/apikey."
    )
    st.stop()

config, agent, kb = load_agent()

# --- Sidebar ----------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.markdown(
        "Citation-grounded financial Q&A over **NSE India** filings. "
        "Answers are backed by retrieved passages; the agent declines when the "
        "filings don't cover a question."
    )
    st.divider()
    st.subheader("Knowledge base")
    st.metric("Chunks", kb.size)
    st.caption("Companies: " + (", ".join(kb.companies()) or "— (empty)"))
    st.divider()
    st.subheader("Configuration")
    st.text(f"model:      {config.model}")
    st.text(f"embeddings: {'on' if config.use_embeddings else 'off'}")
    st.text(f"reranker:   {'on' if config.use_reranker else 'off'}")
    st.text(f"dense:      {config.vector_backend}")
    st.text(f"top_k:      {config.top_k}")
    if st.button("🗑️  New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = f"ui-{uuid.uuid4()}"
        st.rerun()

    st.divider()
    st.subheader("Evaluation")
    st.caption("Run the offline eval on demand — your chat stays as it is.")
    if st.button("📊 Retrieval eval", use_container_width=True):
        with st.spinner("Scoring BM25 / hybrid / +reranker…"):
            st.session_state.retrieval_eval = _run_retrieval_eval(kb)
    if st.session_state.get("retrieval_eval"):
        st.code(st.session_state["retrieval_eval"])
    judge = st.checkbox("Include faithfulness (LLM judge — slower)", value=False)
    if st.button("🤖 Agent eval (uses API)", use_container_width=True):
        with st.spinner("Running agent eval — live Gemini calls, concurrent…"):
            st.session_state.agent_eval = _run_agent_eval(agent, config, judge)
    if st.session_state.get("agent_eval"):
        st.code(st.session_state["agent_eval"])

# --- State ------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui-{uuid.uuid4()}"

st.title("📊 Financial RAG Agent")
st.caption("Ask about a company's financials — every claim is cited from its filings.")

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("meta"):
                st.caption(msg["meta"])
            _render_verdict(msg.get("verdict"), len(msg.get("sources", [])))
            _render_sources(msg.get("sources", []))

# Example-question buttons (only before the first turn)
pending = None
if not st.session_state.messages:
    st.markdown("**Try one:**")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, example in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(example, use_container_width=True):
            pending = example

prompt = st.chat_input("Ask a financial question…") or pending

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reasoning…"):
            kb.begin_turn()
            start = time.perf_counter()
            context_blocks: list[str] = []
            try:
                answer, context_blocks = answer_and_sources(agent, prompt, st.session_state.thread_id)
            except Exception as exc:
                answer = f"⚠️ Error: {exc}"
            elapsed = time.perf_counter() - start
            sources = list(kb.last_sources)
            verdict = (check_faithfulness(config, prompt, answer, "\n\n".join(context_blocks))
                       if config.use_guardrail else None)
        meta = f"⏱ {elapsed:.1f}s total · {kb.retrieval_seconds * 1000:.0f} ms retrieval"
        st.markdown(answer)
        st.caption(meta)
        _render_verdict(_verdict_dict(verdict), len(sources))
        _render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "meta": meta,
         "verdict": _verdict_dict(verdict)}
    )
