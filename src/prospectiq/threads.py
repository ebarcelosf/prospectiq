"""EmailThreadBuilder — keeps a compact running summary that flows into next email + meeting notes."""
from __future__ import annotations

from typing import Optional


class RunningSummary:
    """Compact rolling memory of a thread. Capped at ~280 chars; keeps last 2 beats."""

    def __init__(self) -> None:
        self._beats: list[str] = []

    def add(self, beat: str) -> None:
        beat = beat.strip().replace("\n", " ")
        if not beat:
            return
        # skip exact duplicate of the most recent beat to keep summary readable
        if self._beats and self._beats[-1] == beat[:160]:
            return
        self._beats.append(beat[:160])
        # keep only last 2 beats
        if len(self._beats) > 2:
            self._beats = self._beats[-2:]

    def text(self) -> str:
        return " | ".join(self._beats)


class EmailThreadBuilder:
    """Tracks per-thread state so we can chain in_reply_to + sequence_index + carryover phrases."""

    def __init__(self) -> None:
        self._summaries: dict[str, RunningSummary] = {}
        self._last_email_id: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def next_seq(self, thread_id: str) -> int:
        n = self._counters.get(thread_id, 0)
        self._counters[thread_id] = n + 1
        return n

    def last_email_id(self, thread_id: str) -> Optional[str]:
        return self._last_email_id.get(thread_id)

    def record(self, thread_id: str, email_id: str, beat: str) -> None:
        self._last_email_id[thread_id] = email_id
        self._summaries.setdefault(thread_id, RunningSummary()).add(beat)

    def summary(self, thread_id: str) -> str:
        return self._summaries.get(thread_id, RunningSummary()).text()
