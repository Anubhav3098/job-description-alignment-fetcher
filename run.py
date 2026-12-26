"""CLI entrypoint for the Job-Fit & Outreach Triage agent.

Example:
  python run.py --jd-file fixtures/sample_jd.txt
  pbpaste | python run.py --stdin
  python run.py --clipboard
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from agent import get_graph
from ingest import add_jd_args, load_jd

RECURSION_LIMIT = 8


def load_profile(path: str) -> str:
    p = Path(path).expanduser()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Profile file not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Profile file is empty: {p}")
    return text


def build_prompt(profile_text: str, jd_text: str, candidate_yoe: float) -> str:
    """Compose the user prompt. The LLM handles extraction but must use tools."""
    return (
        "Evaluate this job description against the candidate profile.\n\n"
        "Instructions:\n"
        "- Call `check_sponsorship_and_mode` on the JD.\n"
        "- Call `score_stack_overlap` with jd_text, profile_text, min_yoe_required, candidate_yoe.\n"
        "- For min_yoe_required: infer the minimum years required from the JD. "
        "If the JD states a range (e.g. 3-5 years), use the lower bound as the minimum. "
        "If not stated, use 0 and mention that it is unclear.\n"
        f"- candidate_yoe is {candidate_yoe:g} (from the profile context; do not invent other numbers).\n"
        "- Then produce the final answer in the required 3 sections.\n\n"
        "=== CANDIDATE PROFILE (source of truth; do not fabricate) ===\n"
        f"{profile_text}\n\n"
        "=== JOB DESCRIPTION ===\n"
        f"{jd_text}\n"
    )


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    # LangChain messages can have list-of-parts content; keep it readable.
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def _timestamp() -> str:
    """Wall-clock time for the live progress log."""
    return datetime.now().strftime("%H:%M:%S")


def _iter_updates(chunk: Any) -> list[tuple[str, Any]]:
    """Normalize `updates` stream chunks across LangGraph versions.

    LangGraph 1.x yields `{node: update}` dicts; older releases yielded
    `(node, update)` tuples.
    """
    if isinstance(chunk, dict):
        return list(chunk.items())
    if isinstance(chunk, tuple) and len(chunk) == 2:
        return [(chunk[0], chunk[1])]
    return []


def _progress_note(messages: list[Any]) -> str:
    """Short tail for a progress line, e.g. which tools the agent is calling."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                names = [call.get("name", "<unknown>") for call in msg.tool_calls]
                return "calling " + ", ".join(names)
            return "final answer ready"
    return ""


def extract_final_answer(messages: list[Any]) -> str:
    """Return the last AI message content that is not a tool call."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return _stringify_content(msg.content).strip()
    return "(No final answer produced.)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LangGraph job-fit triage agent.")
    add_jd_args(parser)
    parser.add_argument(
        "--profile-file",
        default="profile.txt",
        help="Path to candidate profile text (default: profile.txt).",
    )
    parser.add_argument(
        "--candidate-yoe",
        type=float,
        default=5.5,
        help="Candidate years of experience passed to the scoring tool (default: 5.5).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    profile_text = load_profile(args.profile_file)
    jd_text = load_jd(args)

    graph = get_graph()
    prompt = build_prompt(profile_text, jd_text, candidate_yoe=args.candidate_yoe)

    initial_state = {"messages": [HumanMessage(content=prompt)]}
    messages: list[Any] = []
    step = 0
    last_tick = time.perf_counter()

    for chunk in graph.stream(
        initial_state,
        config={"recursion_limit": RECURSION_LIMIT},
        stream_mode="updates",
    ):
        for node, update in _iter_updates(chunk):
            step += 1
            now = time.perf_counter()
            elapsed = now - last_tick
            last_tick = now

            node_messages = update.get("messages", []) if isinstance(update, dict) else []
            if node_messages:
                messages = add_messages(messages, node_messages)

            note = _progress_note(node_messages)
            suffix = f" -> {note}" if note else ""
            print(
                f"{_timestamp()} | [{step}/{RECURSION_LIMIT}] Node '{node}' finished "
                f"({elapsed:.1f}s){suffix}",
                flush=True,
            )

    print("\n=== Final outreach draft ===", flush=True)
    print(extract_final_answer(messages), flush=True)


if __name__ == "__main__":
    main()
