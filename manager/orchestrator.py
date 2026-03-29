"""
Manager LLM orchestrator.

1. Decomposes the user question into focused sub-queries.
2. Runs each sub-query through AgentHarness, forwarding all events to the caller.
3. Synthesises a final answer from the collected retrieval results.

The manager LLM uses any OpenAI-compatible endpoint (configure via .env).
"""
from __future__ import annotations

import json
import re
from typing import AsyncGenerator

from openai import AsyncOpenAI

from config import settings
from corpus.chroma_store import ChromaStore
from agent.harness import AgentHarness
from agent.events import (
    FinalAnswerEvent, ErrorEvent,
    ManagerPlanEvent, ManagerSubQueryStartEvent, ManagerSubQueryEndEvent,
    ManagerSynthesisTokenEvent, ManagerFinalEvent,
)

_PLAN_SYSTEM = """\
You are a research planner. Given a complex question, decompose it into \
focused sub-queries that together will provide enough information to answer it. \
Each sub-query must be self-contained and retrieval-friendly.

Respond ONLY with valid JSON — no markdown, no explanation:
{"sub_queries": ["...", "..."], "reasoning": "..."}

Limit to 3–5 sub-queries. Fewer, more precise queries are better.\
"""

_SYNTHESIS_SYSTEM = """\
You are a research synthesiser. You receive a question and a set of retrieved \
document excerpts. Produce a comprehensive, well-cited answer.
- Cite sources inline using [document_id] notation.
- Be factual; only use information from the provided documents.
- Structure the answer clearly with headings if helpful.\
"""


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in response")
    return json.loads(match.group())


class ManagerOrchestrator:
    def __init__(self, store: ChromaStore) -> None:
        self._store = store
        self._harness = AgentHarness(store)
        self._llm = AsyncOpenAI(
            base_url=settings.manager_base_url,
            api_key=settings.manager_api_key,
        )

    async def run(self, user_query: str) -> AsyncGenerator:
        # ---- Step 1: Planning ----
        try:
            plan_resp = await self._llm.chat.completions.create(
                model=settings.manager_model,
                messages=[
                    {"role": "system", "content": _PLAN_SYSTEM},
                    {"role": "user", "content": f"Question: {user_query}"},
                ],
                max_tokens=512,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            plan_text = plan_resp.choices[0].message.content or ""
            plan = _extract_json(plan_text)
            sub_queries: list[str] = plan.get("sub_queries") or [user_query]
            reasoning: str = plan.get("reasoning", "")
        except Exception as exc:
            yield ErrorEvent(message=f"Planning failed: {exc}", turn=0)
            sub_queries = [user_query]
            reasoning = ""

        yield ManagerPlanEvent(sub_queries=sub_queries, reasoning=reasoning)

        # ---- Step 2: Retrieve for each sub-query ----
        collected_answers: list[str] = []
        for i, sq in enumerate(sub_queries):
            yield ManagerSubQueryStartEvent(index=i, sub_query=sq)
            sub_answer = ""
            async for event in self._harness.run(sq):
                yield event  # forward all harness events to UI
                if isinstance(event, FinalAnswerEvent):
                    sub_answer = event.content
            collected_answers.append(sub_answer)
            yield ManagerSubQueryEndEvent(index=i, sub_query=sq, answer=sub_answer)

        # ---- Step 3: Synthesis ----
        combined = "\n\n---\n\n".join(
            f"Sub-query {i+1}: {sq}\n\nRetrieved:\n{ans}"
            for i, (sq, ans) in enumerate(zip(sub_queries, collected_answers))
        )
        synthesis_messages = [
            {"role": "system", "content": _SYNTHESIS_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Original question: {user_query}\n\n"
                    f"Retrieved context:\n{combined}\n\n"
                    "Now write a comprehensive answer to the original question."
                ),
            },
        ]

        full_synthesis = ""
        try:
            stream = await self._llm.chat.completions.create(
                model=settings.manager_model,
                messages=synthesis_messages,
                max_tokens=2048,
                temperature=0.3,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    delta = chunk.choices[0].delta.content
                    full_synthesis += delta
                    yield ManagerSynthesisTokenEvent(delta=delta)
        except Exception as exc:
            yield ErrorEvent(message=f"Synthesis failed: {exc}", turn=0)

        yield ManagerFinalEvent(
            content=full_synthesis,
            sub_query_count=len(sub_queries),
        )
