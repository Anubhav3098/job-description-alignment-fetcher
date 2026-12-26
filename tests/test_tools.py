"""Unit and routing tests for the job-fit agent.

These tests avoid live LLM calls by:
- testing the pure tool functions directly
- mocking the LLM inside the agent graph to emit deterministic tool_calls
"""

from __future__ import annotations

from pathlib import Path
import sys

from langchain_core.messages import AIMessage

# Ensure the project root is importable when tests are run from the tests/ dir.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent
from tools import check_sponsorship_and_mode, score_stack_overlap


def test_score_stack_overlap_counts_matches_and_yoe_gap():
    jd = """
    Looking for a Python engineer with AWS, Docker, RAG, LLM experience and Git/Linux.
    Must have 3+ years of experience.
    """
    profile = """
    Senior engineer with Python, AWS, Docker, SQL, and MCP experience. Built GenAI agents.
    """
    result = score_stack_overlap.invoke(
        {
            "jd_text": jd,
            "profile_text": profile,
            "min_yoe_required": 3,
            "candidate_yoe": 5.5,
        }
    )

    assert "Stack overlap:" in result
    assert "python" in result.lower()
    assert "aws" in result.lower()
    assert "docker" in result.lower()
    assert "rag" in result.lower()  # appears as missing
    assert "Missing from profile" in result
    assert "meets requirement" in result.lower()
    assert "5.5 >= 3" in result


def test_score_stack_overlap_reports_below_yoe():
    result = score_stack_overlap.invoke(
        {
            "jd_text": "Need Python and AWS. 7+ years required.",
            "profile_text": "Python and AWS experience.",
            "min_yoe_required": 7,
            "candidate_yoe": 5.5,
        }
    )
    assert "below requirement" in result.lower()
    assert "1.5 year" in result.lower()


def test_check_sponsorship_and_mode_detects_remote_and_no_explicit_sponsorship():
    jd = """
    Remote-first role. Collaborate with teams across Europe.
    Must be authorized to work. No sponsorship available.
    """
    result = check_sponsorship_and_mode.invoke({"jd_text": jd})
    lower = result.lower()
    assert "work mode: remote" in lower
    assert "eor/contract cues: none detected" in lower
    assert "restrictive" in lower or "no sponsorship" in lower
    assert "location cues:" in lower


def test_check_sponsorship_and_mode_detects_positive_signals_and_eor():
    jd = """
    Hybrid role in Dubai, UAE. Employer of record possible.
    Visa sponsorship and relocation assistance provided.
    """
    result = check_sponsorship_and_mode.invoke({"jd_text": jd})
    lower = result.lower()
    assert "hybrid" in lower
    assert "eor" in lower
    assert "visa sponsorship" in lower
    assert "relocation" in lower


def test_graph_routes_tool_calls_and_returns_final_answer(monkeypatch):
    """Graph should go agent -> tools -> agent and surface tool results."""

    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            # The real code binds tools; the fake ignores them but keeps the interface.
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                # First model turn: request both tools (as LangGraph/LC expects).
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_sponsor",
                            "name": "check_sponsorship_and_mode",
                            "args": {"jd_text": "Remote role. Visa sponsorship available."},
                        },
                        {
                            "id": "call_score",
                            "name": "score_stack_overlap",
                            "args": {
                                "jd_text": "Python AWS Docker 3+ years",
                                "profile_text": "Python AWS Docker 5.5 years",
                                "min_yoe_required": 3,
                                "candidate_yoe": 5.5,
                            },
                        },
                    ],
                )
            # Second model turn: final answer after tool results are in messages.
            # Make sure tool messages are actually present.
            tool_messages = [m for m in messages if getattr(m, "type", None) == "tool"]
            assert len(tool_messages) == 2
            return AIMessage(
                content=(
                    "1) Fit & visa/mode summary\n"
                    "- Strong Python/AWS/Docker overlap.\n"
                    "- Remote role; sponsorship signal present.\n\n"
                    "2) Watch-outs / YOE gaps\n"
                    "- Confirm location details.\n\n"
                    "3) 4-line outreach draft\n"
                    "Hi team,\n"
                    "I'm interested in the role and my Python/AWS background aligns well.\n"
                    "I've built production ML/automation systems with Docker.\n"
                    "Could you confirm the work mode and sponsorship details?"
                )
            )

    monkeypatch.setattr(agent, "build_llm", lambda: FakeLLM())

    graph = agent.build_graph()
    result = graph.invoke(
        {"messages": [("user", "Evaluate this JD against my profile.")]},
        config={"recursion_limit": 8},
    )

    messages = result["messages"]
    # ToolMessages should be in the final state.
    tool_names = [getattr(m, "name", None) for m in messages if getattr(m, "type", None) == "tool"]
    assert "check_sponsorship_and_mode" in tool_names
    assert "score_stack_overlap" in tool_names

    final_ai = [m for m in messages if isinstance(m, AIMessage) and not m.tool_calls][-1]
    assert "Fit & visa/mode summary" in final_ai.content
    assert "4-line outreach draft" in final_ai.content
