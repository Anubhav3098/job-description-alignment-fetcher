"""LangGraph agent wiring for JD fit + outreach triage.

The graph is intentionally small:
  START -> agent -> (tools?)-> agent -> ... -> END

The LLM decides when to call tools; ToolNode executes them; results flow back
to the agent node for a final grounded response.
"""

from __future__ import annotations

import os
import time
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from state import AgentState
from tools import check_sponsorship_and_mode, score_stack_overlap

SYSTEM_PROMPT = """You are a careful job-fit and outreach triage assistant.

Rules you must follow:
- Use the provided tools to evaluate the job description against the candidate profile.
- NEVER fabricate metrics, employers, titles, years, or accomplishments not present in the profile_text.
- If the JD is missing information (YOE, location, sponsorship), say it is unclear and ask/flag it.
- Keep the final answer factual and grounded in tool results and the provided texts.

When you have tool results, produce a final response with EXACTLY these sections:
1) Fit & visa/mode summary (2-4 short bullets)
2) Watch-outs / YOE gaps (bullets; include any missing/unclear JD signals)
3) 4-line outreach draft (exactly 4 lines, concise, no fabricated claims)

For outreach: be professional, mention only real profile strengths, and include a gentle question about fit/sponsorship/mode if unclear.
"""

TOOLS = [score_stack_overlap, check_sponsorship_and_mode]


def _is_rate_limit_error(exc: Exception) -> bool:
    """Best-effort detection of rate-limit errors across providers/SDK versions."""
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    return (
        status == 429
        or "ratelimit" in name
        or "rate limit" in msg
        or "429" in msg
        or "too many requests" in msg
    )


def build_llm() -> ChatOpenAI:
    """Create a provider-agnostic ChatOpenAI client from environment variables.

    Required: OPENAI_API_KEY, LLM_MODEL
    Optional: OPENAI_BASE_URL (for OpenAI-compatible providers/proxies)
    """
    model = os.getenv("LLM_MODEL")
    api_key = os.getenv("OPENAI_API_KEY")
    if not model:
        raise ValueError("LLM_MODEL is required (set it in .env or the environment).")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required (set it in .env or the environment).")

    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "temperature": 0,
        "timeout": 60,
        "max_retries": 0,  # we handle retries ourselves for transparency
    }
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def _invoke_with_retry(llm_with_tools: Any, messages: list[Any], max_attempts: int = 3) -> Any:
    """Invoke the LLM with simple exponential backoff on rate limits."""
    delay = 1.5
    for attempt in range(1, max_attempts + 1):
        try:
            return llm_with_tools.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - we re-raise non-rate-limit errors
            if not _is_rate_limit_error(exc) or attempt == max_attempts:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def build_graph():
    """Build and compile the LangGraph StateGraph for the agent."""
    llm = build_llm().bind_tools(TOOLS)

    def agent_node(state: AgentState) -> dict[str, list[Any]]:
        # Ensure the system prompt is always present at the front.
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
        response = _invoke_with_retry(llm, messages)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# Convenience: a compiled graph for `langgraph dev` / imports.
# It is created lazily to avoid requiring env vars at import time.
_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
