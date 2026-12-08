"""
Interactive CLI for the financial RAG agent (Google Gemini).

Ask financial questions in a conversation; the agent retrieves cited passages from
the knowledge base and answers with grounded, citation-backed responses.

Run:
    finrag-chat                    # installed console script
    python -m financial_rag.cli.chat

Requires GEMINI_API_KEY (in your environment or a local .env file).
In-chat commands: /help, /companies, /reset, /exit
"""

from __future__ import annotations

import sys
import time

from dotenv import load_dotenv


def _print_banner(kb) -> None:
    """Print the welcome header: what the tool is, how big the corpus is, and the available commands."""
    companies = kb.companies()
    print("=" * 70)
    print("  Financial RAG Agent  -  citation-backed financial Q&A (Gemini)")
    print("=" * 70)
    print(f"  Corpus: {kb.size} chunks"
          + (f" across {', '.join(companies)}" if companies else " (empty)"))
    if kb.is_empty:
        print("  Knowledge base is empty. Try: 'Add RELIANCE to the knowledge base'")
    print("  Commands: /help  /companies  /reset  /exit")
    print("-" * 70)


def main() -> None:
    """
    Run the interactive chat loop: start the agent (an LLM that can call retrieval
    tools), then read questions, print cited answers, and handle /commands until
    the user exits. Optionally runs a faithfulness check (does the answer match its
    sources) on each reply.
    """
    load_dotenv()  # pulls GEMINI_API_KEY and RAG_* / AGENT_* overrides from .env

    try:
        from financial_rag.agent import AgentConfig, answer_and_sources, build_agent, check_faithfulness
    except ImportError as exc:
        print(f"Missing dependency: {exc}\n"
              "Install the project first:  pip install -e .", file=sys.stderr)
        sys.exit(1)

    config = AgentConfig()
    if not config.api_key:
        print("No Gemini API key found. Set GEMINI_API_KEY in your environment or .env "
              "(copy .env.example to .env).", file=sys.stderr)
        sys.exit(1)

    from financial_rag.retrieval.query import ConversationContext

    print(f"Loading agent (model={config.model}, "
          f"embeddings={'on' if config.use_embeddings else 'off'}, "
          f"reranker={'on' if config.use_reranker else 'off'})...")
    # Per-conversation memory of the last company/metric, so terse follow-ups
    # ("what about TCS?") are rewritten into full queries before retrieval.
    convo = ConversationContext()
    try:
        agent, kb = build_agent(config, convo=convo)
    except Exception as exc:
        print(f"Failed to start agent: {exc}", file=sys.stderr)
        print("Check that GEMINI_API_KEY is valid and dependencies are installed.", file=sys.stderr)
        sys.exit(1)

    _print_banner(kb)
    run_config = {"configurable": {"thread_id": config.thread_id}}

    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        # ---- in-chat commands ------------------------------------------------
        lowered = user_input.lower()
        if lowered in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if lowered == "/help":
            print("Ask a financial question, e.g. 'What was RELIANCE's FY25-26 revenue?'\n"
                  "  /companies  list companies in the knowledge base\n"
                  "  /reset      start a fresh conversation (clears chat memory)\n"
                  "  /exit       quit")
            continue
        if lowered == "/companies":
            companies = kb.companies()
            print(f"Corpus: {kb.size} chunks"
                  + (f" across {', '.join(companies)}" if companies else " (empty)"))
            continue
        if lowered == "/reset":
            # A new thread id gives the MemorySaver a clean conversation history.
            run_config = {"configurable": {"thread_id": config.thread_id + "-" + str(id(user_input))}}
            convo.reset()  # also forget the last company/metric for follow-ups
            print("Conversation reset.")
            continue

        # ---- normal turn -----------------------------------------------------
        kb.begin_turn()
        start = time.perf_counter()
        try:
            answer, context_blocks = answer_and_sources(agent, user_input, run_config["configurable"]["thread_id"])
        except Exception as exc:
            print(f"[error] {exc}", file=sys.stderr)
            continue
        elapsed = time.perf_counter() - start

        print(f"\nAgent > {answer}")
        if kb.last_sources:
            print("\nSources:")
            for s in kb.last_sources:
                page = f", p.{s['page']}" if s.get("page") else ""
                print(f"  - {s['filename']}{page}  {s['url']}")

        status = ""
        if config.use_guardrail:
            verdict = check_faithfulness(config, user_input, answer, "\n\n".join(context_blocks))
            if verdict.score is not None:
                tag = "verified" if verdict.faithful else "UNVERIFIED"
                n = len(kb.last_sources)
                src = f"{n} source{'' if n == 1 else 's'}"
                status = f" | {tag} against {src}, faithfulness score {verdict.score}/5"
                if not verdict.faithful and verdict.reason:
                    status += f" ({verdict.reason})"
        print(f"\n  [answered in {elapsed:.1f}s | retrieval {kb.retrieval_seconds * 1000:.0f} ms{status}]")


if __name__ == "__main__":
    main()
