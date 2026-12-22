"""Time-bounded probes. Never give labels, later messages or tool results to the policy."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .ingest import get


@dataclass(frozen=True)
class Note:
    slot: str
    label: str
    text: str


@dataclass(frozen=True)
class Probe:
    family: str
    trace: str
    seq: int
    at: float
    query: str
    notes: tuple[Note, ...]
    options: tuple[str, ...]
    gold: frozenset[str]

    @property
    def key(self):
        return f"{self.family}:{self.trace}:{self.seq}"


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


def project_notes(summary):
    cwd = None
    for i, line in enumerate(summary.splitlines()):
        if line.startswith("#"):
            head = line.lstrip("# ").strip()
            if head.startswith("/"):
                cwd = head.split(" + ")[0].split(" plus ")[0].split(" / ")[0].rstrip("/")
            elif not re.match(r"20\d\d-\d\d-\d\d", head):
                cwd = None
        elif cwd and line.startswith("- ") and len(line) > 12 and "tokens truncated" not in line:
            yield Note(str(i), cwd, line[2:][:500])


def requests(db):
    # No inherited turns, repeated automation prompts, or pasted session context.
    sql = """SELECT s.trace,s.seq,s.at,s.snippet,o.cwd,a.hash
           FROM step s JOIN origin o ON o.trace=s.trace
           JOIN access a ON a.rowid=(
             SELECT rowid FROM access WHERE trace=s.trace AND kind='injected'
             AND seq<s.seq ORDER BY seq DESC LIMIT 1)
           WHERE s.kind='user' AND s.snippet IS NOT NULL
           AND o.parent IS NULL AND o.fork IS NULL AND o.native_id=s.trace
           ORDER BY s.at,s.trace,s.seq"""
    seen = set()
    for tid, seq, at, question, cwd, key in db.execute(sql):
        if not 18 <= len(question) <= 520 or any(
            v in question
            for v in ("<", "/Users/", "http", "[Turn context", "###", "Automation ID:")
        ):
            continue
        normalized = " ".join(question.casefold().split())
        if normalized in seen or len(terms(question)) < 3:
            continue
        seen.add(normalized)
        yield tid, seq, at, question, cwd, key


def workspaces(db):
    cache = {}
    for tid, seq, at, q, cwd, key in requests(db):
        if key not in cache:
            cache[key] = tuple(project_notes(get(db, key)))
        notes = cache[key]
        options = tuple(sorted({n.label for n in notes}))
        if cwd in options and 2 <= len(options) <= 26:
            yield Probe("workspace", tid, seq, at, q, notes, options, frozenset([cwd]))


def cited(db):
    # The trace ID is a label from a later citation. The evidence index contains
    # only requests from sessions that had finished before the current task.
    by_trace = defaultdict(list)
    for tid, seq, at, q, _, _ in requests(db):
        by_trace[tid].append((seq, at, q))
    evidence = []
    for tid, end in db.execute("select id,stop from trace order by stop"):
        if tid in by_trace:
            evidence.append((end, Note(tid, tid, by_trace[tid][0][2])))
    labels = defaultdict(set)
    for writer, reader, seq in db.execute(
        "select writer,reader,seq from trace_dependencies where complete_before_read"
    ):
        if reader not in by_trace:
            continue
        # Don't attach a citation to a different user turn even if its prompt was filtered.
        prev = db.execute(
            "select seq from step where trace=? and seq<? and kind='user' and snippet is not null order by seq desc limit 1",
            (reader, seq),
        ).fetchone()
        if prev:
            labels[reader, prev[0]].add(writer)
    for tid, queries in by_trace.items():
        for seq, at, q in queries:
            if (tid, seq) not in labels:
                continue
            notes = tuple(n for end, n in evidence if end < at and n.slot != tid)
            options = tuple(n.label for n in notes)
            gold = frozenset(labels[tid, seq]).intersection(options)
            if gold and len(notes) > 1:
                yield Probe("cited", tid, seq, at, q, notes, options, gold)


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


def sweep(probes):
    counts = Counter()
    by_trace = defaultdict(Counter)
    for ex in probes:
        counts["n"] += 1
        by_trace[ex.trace]["n"] += 1
        counts["choices"] += len(ex.options)
        counts["random_top1"] += len(ex.gold) / len(ex.options)
        for policy in ("first", "recent", "lexical"):
            top = select(ex.notes, ex.query, policy, 5)
            for k in (1, 3, 5):
                hit = bool({x.label for x in top[:k]} & ex.gold)
                counts[f"{policy}@{k}"] += hit
                by_trace[ex.trace][f"{policy}@{k}"] += hit
            counts[f"{policy}_chars"] += sum(len(n.text) for n in top)
    return {
        "queries": counts["n"],
        "sessions": len(by_trace),
        "mean": {k: v / counts["n"] for k, v in counts.items() if k != "n"},
        "macro_session": {
            k: sum(b[k] / b["n"] for b in by_trace.values()) / len(by_trace)
            for k in counts
            if "@" in k
        },
    }
