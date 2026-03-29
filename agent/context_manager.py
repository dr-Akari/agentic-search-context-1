"""
Tracks token budget, phase transitions, and chunk deduplication for the agent loop.
"""
from typing import Literal

import tiktoken

from config import settings

# Approximate message encoding overhead (follows OpenAI token counting spec)
_MSG_OVERHEAD = 4   # per message: role + separators
_REPLY_PRIMING = 2  # for the reply assistant turn
_SAFETY_MARGIN = 1.12  # 12% buffer since we use cl100k_base, not the actual tokenizer


class ContextManager:
    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("cl100k_base")
        self._seen_ids: set[str] = set()
        self._pruned_ids: set[str] = set()
        self._token_count: int = 0

    # ------------------------------------------------------------------ #
    # Token accounting                                                     #
    # ------------------------------------------------------------------ #

    def count_tokens(self, messages: list[dict]) -> int:
        total = _REPLY_PRIMING
        for m in messages:
            total += _MSG_OVERHEAD
            content = m.get("content") or ""
            if isinstance(content, str):
                total += len(self._enc.encode(content))
            # Tool call arguments also consume tokens
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                total += len(self._enc.encode(fn.get("name", "")))
                total += len(self._enc.encode(fn.get("arguments", "")))
        return int(total * _SAFETY_MARGIN)

    def update(self, messages: list[dict]) -> None:
        self._token_count = self.count_tokens(messages)

    @property
    def tokens_used(self) -> int:
        return self._token_count

    @property
    def tokens_remaining(self) -> int:
        return max(0, settings.context_window - self._token_count)

    # ------------------------------------------------------------------ #
    # Phase                                                                #
    # ------------------------------------------------------------------ #

    @property
    def phase(self) -> Literal["unrestricted", "soft", "hard"]:
        if self._token_count < settings.soft_threshold:
            return "unrestricted"
        elif self._token_count < settings.hard_threshold:
            return "soft"
        return "hard"

    @property
    def available_tools(self) -> list[str]:
        if self.phase == "hard":
            return ["prune_chunks"]
        return ["search_corpus", "grep_corpus", "read_document", "prune_chunks"]

    def observation_footer(self) -> str:
        used = self._token_count
        total = settings.context_window
        pct = (used / total) * 100
        p = self.phase
        footer = f"\n\n[Token usage: {used:,} / {total:,} ({pct:.1f}%) — phase: {p}]"
        if p == "soft":
            footer += (
                "\n[Search results are now truncated. Prune irrelevant chunks to "
                "recover budget before continuing.]"
            )
        elif p == "hard":
            footer += (
                "\n[HARD CUTOFF: you must call prune_chunks to free space, "
                "or produce your final answer immediately.]"
            )
        return footer

    def truncate_result(self, text: str, max_tokens: int) -> tuple[str, bool]:
        """Truncate text to at most max_tokens. Returns (text, was_truncated)."""
        tokens = self._enc.encode(text)
        if len(tokens) <= max_tokens:
            return text, False
        truncated = self._enc.decode(tokens[:max_tokens])
        return truncated + "\n...[truncated]", True

    def result_token_budget(self, tool_name: str) -> int:
        """Per-tool result size limit based on current phase."""
        if self.phase == "unrestricted":
            return 4096
        elif self.phase == "soft":
            return {"search_corpus": 1024, "grep_corpus": 512, "read_document": 2048}.get(tool_name, 1024)
        else:
            return 256

    # ------------------------------------------------------------------ #
    # Chunk tracking                                                       #
    # ------------------------------------------------------------------ #

    def mark_seen(self, chunk_ids: list[str]) -> None:
        self._seen_ids.update(chunk_ids)

    def mark_pruned(self, chunk_ids: list[str]) -> None:
        self._pruned_ids.update(chunk_ids)

    @property
    def excluded_ids(self) -> list[str]:
        """IDs to exclude from future searches (seen + pruned)."""
        return list(self._seen_ids | self._pruned_ids)

    @property
    def seen_count(self) -> int:
        return len(self._seen_ids)

    @property
    def pruned_count(self) -> int:
        return len(self._pruned_ids)
