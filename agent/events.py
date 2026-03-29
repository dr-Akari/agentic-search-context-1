"""
All SSE event dataclasses emitted by the agent harness and manager orchestrator.
Each event carries an `event_type` string so the JS client can switch on it.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class SessionStartEvent:
    event_type: Literal["session_start"] = "session_start"
    session_id: str = ""
    mode: str = "direct"
    query: str = ""


@dataclass
class TurnStartEvent:
    event_type: Literal["turn_start"] = "turn_start"
    turn: int = 0
    token_count: int = 0
    phase: str = "unrestricted"


@dataclass
class ThinkingTokenEvent:
    event_type: Literal["thinking_token"] = "thinking_token"
    delta: str = ""


@dataclass
class ToolCallStartEvent:
    event_type: Literal["tool_call_start"] = "tool_call_start"
    call_index: int = 0
    tool_call_id: str = ""
    tool_name: str = ""


@dataclass
class ToolCallArgsDeltaEvent:
    event_type: Literal["tool_call_args_delta"] = "tool_call_args_delta"
    call_index: int = 0
    tool_call_id: str = ""
    args_delta: str = ""


@dataclass
class ToolCallCompleteEvent:
    event_type: Literal["tool_call_complete"] = "tool_call_complete"
    call_index: int = 0
    tool_call_id: str = ""
    tool_name: str = ""
    args: dict = field(default_factory=dict)


@dataclass
class ToolResultEvent:
    event_type: Literal["tool_result"] = "tool_result"
    call_index: int = 0
    tool_call_id: str = ""
    tool_name: str = ""
    result: str = ""
    truncated: bool = False


@dataclass
class TurnEndEvent:
    event_type: Literal["turn_end"] = "turn_end"
    turn: int = 0
    token_count: int = 0
    phase: str = ""
    finish_reason: str = ""   # "tool_calls" | "stop" | "hard_cutoff"


@dataclass
class FinalAnswerEvent:
    event_type: Literal["final_answer"] = "final_answer"
    content: str = ""
    total_turns: int = 0
    total_tokens: int = 0


@dataclass
class ErrorEvent:
    event_type: Literal["error"] = "error"
    message: str = ""
    turn: int = 0


@dataclass
class StreamEndEvent:
    event_type: Literal["stream_end"] = "stream_end"
    session_id: str = ""


# Manager-specific events

@dataclass
class ManagerPlanEvent:
    event_type: Literal["manager_plan"] = "manager_plan"
    sub_queries: list[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class ManagerSubQueryStartEvent:
    event_type: Literal["manager_subquery_start"] = "manager_subquery_start"
    index: int = 0
    sub_query: str = ""


@dataclass
class ManagerSubQueryEndEvent:
    event_type: Literal["manager_subquery_end"] = "manager_subquery_end"
    index: int = 0
    sub_query: str = ""
    answer: str = ""


@dataclass
class ManagerSynthesisTokenEvent:
    event_type: Literal["manager_synthesis_token"] = "manager_synthesis_token"
    delta: str = ""


@dataclass
class ManagerFinalEvent:
    event_type: Literal["manager_final"] = "manager_final"
    content: str = ""
    sub_query_count: int = 0
