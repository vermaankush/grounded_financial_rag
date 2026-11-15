"""
Shared helpers for running the agent (the AI that answers questions) for one turn.

One home for "run a turn and pull the text out", imported by the CLI, the
Streamlit UI, and the evaluation harness - so the message-extraction logic that
was copied into each of them now lives in a single, tested place.
"""

from __future__ import annotations


def message_text(message) -> str:
    """Flatten a LangChain message's content (str, or a list of blocks) to plain text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content)


def answer_and_sources(agent, question: str, thread_id: str) -> tuple[str, list[str]]:
    """
    Run one agent turn and return (answer_text, retrieved_context_blocks).

    `sources` are the retrieval tool's outputs this turn - the grounding the agent
    actually saw; their count equals the number of retrieval calls made.
    """
    result = agent.invoke(
        {"messages": [("user", question)]},
        {"configurable": {"thread_id": thread_id}},
    )
    messages = result.get("messages", [])
    answer = message_text(messages[-1]) if messages else "(no response)"
    sources = [message_text(m) for m in messages if getattr(m, "type", "") == "tool"]
    return answer, sources
