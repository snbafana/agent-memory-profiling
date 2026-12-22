"""Agent-independent instrumentation. Callers supply a mapping for non-standard tools."""

import json
from collections import Counter
from dataclasses import dataclass

from .atif_io import iter_trace
from .ingest import SUMMARY, digest


@dataclass(frozen=True)
class Access:
    kind: str
    slot: str
    version: str | None = None
    value: str | None = None
    tokens: int | None = None
    hit: bool | None = None
    store: str | None = None


def default_mapper(row):
    if row["kind"] == "memory":
        yield Access(**row["access"])
    if row["source"] == "system" and row["kind"] == "text":
        for part in SUMMARY.findall(row["text"]):
            yield Access("load", "context/memory_summary", value=part)
    if row["kind"] == "citation":
        yield Access("cite", row["uri"])


def profile_rows(rows, mapper=default_mapper):
    """Rows are already in observation order. A mapper can emit multiple accesses per action."""
    heads = {}
    writers = {}
    order = {}
    edges = []
    log = []
    usage = Counter()
    for ordinal, row in enumerate(rows):
        session = row["session_id"]
        trace = row["trajectory_id"]
        for a in mapper(row):
            if a.kind not in {"write", "delete", "load", "read", "retrieve", "cite"} or not a.slot:
                raise ValueError("invalid memory access")
            if a.tokens is not None and (not isinstance(a.tokens, int) or a.tokens < 0):
                raise ValueError("invalid token count")
            key = (
                (session, trace, a.slot)
                if a.store is None
                else ("shared", a.store, a.slot, "explicit")
            )
            step = "action:" + str(len(log))
            owner = (session, trace)
            if owner in order:
                edges.append([order[owner], "next", step])
            order[owner] = step
            checksum = digest(a.value.encode()) if a.value is not None else None
            prev = heads.get(key)
            if a.kind in ("write", "delete"):
                version = a.version or digest(
                    json.dumps([key, ordinal, step, checksum, a.kind, prev]).encode()
                )
                if (key, version) in writers:
                    raise ValueError("duplicate version")
                node = "version:" + str(len(log))
                if prev:
                    edges.append([writers[key, prev][0], "superseded_by", node])
                writers[key, version] = (node, a.kind, checksum)
                heads[key] = version
                edges.append([step, a.kind, node])
            else:
                version = a.version or prev
                if version and (key, version) in writers:
                    node, kind, _content = writers[key, version]
                    if a.hit and kind == "delete":
                        raise ValueError("hit on tombstone")
                    if a.hit is not False:
                        edges.append([node, a.kind, step])
                if a.kind == "read":
                    usage["unknown" if a.hit is None else "hits" if a.hit else "misses"] += 1
            usage[a.kind] += 1
            if a.tokens is not None:
                usage[a.kind + "_tokens"] += a.tokens
            log.append(
                {
                    "id": step,
                    "session": session,
                    "trace": trace,
                    "step": row["step_id"],
                    "ordinal": ordinal,
                    "kind": a.kind,
                    "slot": a.slot,
                    "version": version,
                    "hash": checksum,
                    "hit": a.hit,
                    "tokens": a.tokens,
                }
            )
    return {"counts": usage, "accesses": log, "edges": edges}


def profile_atif(path, mapper=default_mapper):
    return profile_rows(iter_trace(path), mapper)
