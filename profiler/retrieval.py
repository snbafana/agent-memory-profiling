"""Retrieval strategies. Selection is separate from the storage implementation."""

import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from .replay import Context

if TYPE_CHECKING:
    from .tasks import Event


@dataclass(frozen=True)
class Note:
    slot: str
    label: str
    text: str


class MemoryPolicy(Protocol):
    def observe(self, ctx: Context, event: "Event") -> None: ...
    def retrieve(self, ctx: Context, query: str) -> list[Note]: ...
    def update(self, ctx: Context, event: "Event", prediction: str) -> None: ...


class Memory:
    """Override any hook. Mutable non-slot state belongs in ctx.state, not on self."""

    def __init__(self, policy="lexical", budget=2):
        if budget < 0:
            raise ValueError("negative retrieval budget")
        self.policy = policy
        self.budget = budget

    def observe(self, ctx, event):
        if event.op == "delete":
            ctx.delete(event.slot)
        else:
            ctx.write(event.slot, event.text)

    def retrieve(self, ctx, query):
        if self.policy == "none":
            return []
        notes = [
            Note(slot, slot, value)
            for slot in ctx.live_slots()
            if (value := ctx.read(slot)) is not None
        ]
        return select(notes, query, self.policy, self.budget)

    def update(self, ctx, event, prediction):
        pass


def terms(text):
    return set(re.findall(r"[a-z0-9][a-z0-9_+-]{2,}", text.lower())) - {
        "the",
        "from",
        "and",
        "how",
        "what",
        "can",
        "you",
        "this",
        "are",
        "our",
        "want",
        "for",
        "that",
        "more",
        "have",
        "now",
        "with",
        "about",
        "which",
        "your",
        "should",
        "into",
        "let",
        "would",
        "all",
        "just",
        "out",
        "these",
        "some",
        "not",
        "using",
        "need",
        "lets",
        "make",
        "when",
        "there",
        "but",
    }


def rank(query, notes):
    """Binary term frequency with IDF across the currently visible notes."""
    from math import log

    query = terms(query)
    tokens = [terms(n.text) for n in notes]
    freq = Counter(t for s in tokens for t in s.intersection(query))

    def score(i):
        return (
            sum(log((1 + len(notes)) / (0.5 + freq[t])) for t in sorted(tokens[i] & query))
            / (len(tokens[i]) + 6) ** 0.35
        )

    return [
        notes[i]
        for i in sorted(range(len(notes)), key=lambda i: (-score(i), i))
        if tokens[i] & query
    ]


def select(notes, query, policy, budget):
    if callable(policy):
        return policy(notes, query, budget)
    if policy == "none":
        return []
    if policy == "first":
        return list(notes[:budget])
    if policy == "recent":
        return list(reversed(notes[-budget:])) if budget else []
    if policy == "lexical":
        return rank(query, notes)[:budget]
    if policy == "all":
        return list(notes)
    raise ValueError(policy)
