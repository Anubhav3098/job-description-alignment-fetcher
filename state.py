"""Shared graph state for the job-fit triage agent."""

from __future__ import annotations

from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State passed between graph nodes.

    `messages` accumulates the conversation (system/human/AI/tool messages).
    The `add_messages` reducer appends new messages instead of replacing them,
    which is the standard LangGraph pattern for chat-style agent loops.
    """

    messages: Annotated[list[AnyMessage], add_messages]
