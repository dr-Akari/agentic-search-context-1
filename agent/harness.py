"""
Core observe-reason-act agent loop for Context-1.

Runs as an async generator yielding AgentEvent objects consumed by the
SSE server. Each yield is safe to serialize and send to the browser
immediately, enabling real-time trace visualization.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import AsyncGenerator

from openai import AsyncOpenAI
from openai._types import NOT_GIVEN

from config import settings
from corpus.chroma_store import ChromaStore
from agent.context_manager import ContextManager
from agent.tools import ToolExecutor, get_active_schemas
from agent.events import (
    TurnStartEvent, ThinkingTokenEvent,
    ToolCallStartEvent, ToolCallArgsDeltaEvent, ToolCallCompleteEvent,
    ToolResultEvent, TurnEndEvent, FinalAnswerEvent, ErrorEvent,
)

# ------------------------------------------------------------------ #
# System prompt (faithful to white paper design)                      #
# ------------------------------------------------------------------ #

SYSTEM_PROMPT = """\
You are Context-1, an agentic retrieval model. Your task is to find and return \
relevant documents from a corpus that answer the user's question.

## Reasoning Loop
You operate in a loop of: think → act → observe → think → ...
- Write free-form reasoning text before calling tools. This is your scratchpad.
- After each set of tool calls you receive observations with results.
- When you have gathered enough information, produce a final answer as a plain \
text response with NO tool calls. This terminates the loop.

## Tools

### search_corpus(query, n_results=10)
Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion. Returns up to 50 \
ranked chunks. Previously seen chunks are automatically excluded — you will \
always get fresh results.

### grep_corpus(pattern)
Case-insensitive regex search. Returns up to 5 matching chunks. Use for exact \
terms, identifiers, codes, dates, or names.

### read_document(document_id)
Fetch the complete text of a document. Use when a chunk from search suggests \
the full document contains more relevant context.

### prune_chunks(chunk_ids)
Remove irrelevant chunks from your active context to free token budget. \
Use proactively — do not wait until the hard cutoff.

## Parallel Tool Calls
Call multiple tools in a single turn whenever they are independent. This \
reduces latency and is strongly preferred.

## Context Window Budget
Your window is 32,768 tokens. Your current usage is shown after every turn.

- **Unrestricted** (< 75% full): Search freely.
- **Soft threshold** (75–87.5%): Results are truncated. Prioritize pruning \
  irrelevant chunks before issuing more searches.
- **Hard cutoff** (> 87.5%): Call prune_chunks immediately, or produce your \
  final answer. No other actions are permitted.

## Final Answer Format
Respond with a ranked list of relevant documents. For each document include:
- The document_id and chunk_id
- A 1–3 sentence justification of relevance

Example:
<final_answer>
[
  {
    "rank": 1,
    "document_id": "...",
    "chunk_id": "...",
    "title": "...",
    "justification": "This chunk directly describes the quarterly revenue figures requested."
  }
]
</final_answer>

Rank by relevance descending. Err toward inclusion — the downstream model can \
filter, but cannot recover missing documents.\
"""


# ------------------------------------------------------------------ #
# Streaming tool call accumulator                                     #
# ------------------------------------------------------------------ #

@dataclass
class _ToolCallAcc:
    index: int
    tool_call_id: str
    tool_name: str
    args_buffer: str = ""


# ------------------------------------------------------------------ #
# Harness                                                             #
# ------------------------------------------------------------------ #

class AgentHarness:
    def __init__(self, store: ChromaStore) -> None:
        self._store = store
        self._llm = AsyncOpenAI(
            base_url=settings.context1_base_url,
            api_key=settings.context1_api_key,
        )

    async def run(
        self,
        user_query: str,
        system_prompt: str | None = None,
    ) -> AsyncGenerator:
        ctx = ContextManager()
        executor = ToolExecutor(self._store, ctx)

        messages: list[dict] = [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]
        ctx.update(messages)

        for turn in range(1, settings.max_trajectory_length + 1):
            ctx.update(messages)
            yield TurnStartEvent(turn=turn, token_count=ctx.tokens_used, phase=ctx.phase)

            active_schemas = get_active_schemas(ctx.available_tools)
            # Hard phase: force prune_chunks
            tool_choice = (
                {"type": "function", "function": {"name": "prune_chunks"}}
                if ctx.phase == "hard"
                else "auto"
            )
            max_new = max(256, min(2048, ctx.tokens_remaining - 512))

            accumulated_content = ""
            tool_calls_acc: dict[int, _ToolCallAcc] = {}
            finish_reason: str | None = None

            try:
                stream = await self._llm.chat.completions.create(
                    model=settings.context1_model,
                    messages=messages,
                    tools=active_schemas if active_schemas else NOT_GIVEN,
                    tool_choice=tool_choice if active_schemas else NOT_GIVEN,
                    stream=True,
                    stream_options={"include_usage": False},
                    max_tokens=max_new,
                    temperature=0.0,
                )

                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason

                    # Stream reasoning text
                    if delta.content:
                        accumulated_content += delta.content
                        yield ThinkingTokenEvent(delta=delta.content)

                    # Accumulate tool calls
                    if delta.tool_calls:
                        for tc_delta in delta.tool_calls:
                            idx = tc_delta.index
                            if idx not in tool_calls_acc:
                                tool_calls_acc[idx] = _ToolCallAcc(
                                    index=idx,
                                    tool_call_id=tc_delta.id or "",
                                    tool_name=(tc_delta.function.name or "") if tc_delta.function else "",
                                )
                                yield ToolCallStartEvent(
                                    call_index=idx,
                                    tool_call_id=tc_delta.id or "",
                                    tool_name=(tc_delta.function.name or "") if tc_delta.function else "",
                                )
                            acc = tool_calls_acc[idx]
                            if tc_delta.id and not acc.tool_call_id:
                                acc.tool_call_id = tc_delta.id
                            if tc_delta.function:
                                if tc_delta.function.name and not acc.tool_name:
                                    acc.tool_name = tc_delta.function.name
                                if tc_delta.function.arguments:
                                    acc.args_buffer += tc_delta.function.arguments
                                    yield ToolCallArgsDeltaEvent(
                                        call_index=idx,
                                        tool_call_id=acc.tool_call_id,
                                        args_delta=tc_delta.function.arguments,
                                    )

            except Exception as exc:
                yield ErrorEvent(message=str(exc), turn=turn)
                yield TurnEndEvent(turn=turn, token_count=ctx.tokens_used,
                                   phase=ctx.phase, finish_reason="error")
                return

            # ---- Emit complete events for all accumulated tool calls ----
            for idx in sorted(tool_calls_acc):
                acc = tool_calls_acc[idx]
                try:
                    args = json.loads(acc.args_buffer) if acc.args_buffer else {}
                except json.JSONDecodeError:
                    args = {}
                yield ToolCallCompleteEvent(
                    call_index=idx,
                    tool_call_id=acc.tool_call_id,
                    tool_name=acc.tool_name,
                    args=args,
                )

            # ---- No tool calls → model produced final text answer ----
            if not tool_calls_acc:
                messages.append({"role": "assistant", "content": accumulated_content})
                ctx.update(messages)
                yield FinalAnswerEvent(
                    content=accumulated_content,
                    total_turns=turn,
                    total_tokens=ctx.tokens_used,
                )
                yield TurnEndEvent(turn=turn, token_count=ctx.tokens_used,
                                   phase=ctx.phase, finish_reason="stop")
                return

            # ---- Append assistant message (content + tool_calls) ----
            tool_calls_for_msg = [
                {
                    "id": tool_calls_acc[i].tool_call_id,
                    "type": "function",
                    "function": {
                        "name": tool_calls_acc[i].tool_name,
                        "arguments": tool_calls_acc[i].args_buffer,
                    },
                }
                for i in sorted(tool_calls_acc)
            ]
            messages.append({
                "role": "assistant",
                "content": accumulated_content or None,
                "tool_calls": tool_calls_for_msg,
            })

            # ---- Execute tool calls in parallel ----
            async def _run_one(idx: int, acc: _ToolCallAcc) -> tuple[int, _ToolCallAcc, str]:
                try:
                    args = json.loads(acc.args_buffer) if acc.args_buffer else {}
                except json.JSONDecodeError:
                    args = {}
                result = await executor.execute(acc.tool_name, args)
                return idx, acc, result

            tasks = [_run_one(idx, acc) for idx, acc in tool_calls_acc.items()]
            task_results = await asyncio.gather(*tasks, return_exceptions=True)

            for item in task_results:
                if isinstance(item, Exception):
                    yield ErrorEvent(message=str(item), turn=turn)
                    continue
                idx, acc, result = item
                # Append to message history
                messages.append({
                    "role": "tool",
                    "tool_call_id": acc.tool_call_id,
                    "content": result + ctx.observation_footer(),
                })
                yield ToolResultEvent(
                    call_index=idx,
                    tool_call_id=acc.tool_call_id,
                    tool_name=acc.tool_name,
                    result=result,
                )

            ctx.update(messages)
            yield TurnEndEvent(
                turn=turn,
                token_count=ctx.tokens_used,
                phase=ctx.phase,
                finish_reason="tool_calls",
            )

        # Max trajectory reached — emit best-effort final answer
        yield ErrorEvent(message=f"Max trajectory length ({settings.max_trajectory_length}) reached.", turn=turn)
        yield FinalAnswerEvent(
            content="[Max trajectory length reached — partial results above.]",
            total_turns=turn,
            total_tokens=ctx.tokens_used,
        )
