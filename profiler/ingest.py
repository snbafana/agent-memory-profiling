"""Input order is observation order. A shared store must be explicit."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Event:
    session: str
    step: int
    kind: str
    slot: str = ""
    value: str | None = None
    version: str | None = None
    store: str | None = None
    hit: bool | None = None
    tokens: int | None = None

    def __post_init__(self):
        if self.kind not in {"write", "delete", "read", "retrieve", "load", "prompt"}:
            raise ValueError("invalid event kind")
        if type(self.step) is not int or self.step < 0 or not self.session:
            raise ValueError("expected session and nonnegative step")
        for field in (self.session, self.slot, self.store, self.version, self.value):
            if field is not None and not isinstance(field, str):
                raise ValueError("expected text fields")
        if self.kind == "prompt":
            if not self.value:
                raise ValueError("prompt needs text")
        elif not self.slot:
            raise ValueError("missing slot")
        if self.hit is not None and type(self.hit) is not bool:
            raise ValueError("invalid hit")
        if self.tokens is not None and (type(self.tokens) is not int or self.tokens < 0):
            raise ValueError("invalid token count")


def read_log(path):
    with Path(path).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield Event(**json.loads(line))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid event at line {index}") from exc


def from_replay(trace, session="run"):
    """Reads see the old snapshot. Only committed writes become versions."""

    def key(write):
        return f"{write.step}:{write.index}" if write else None

    for i, step in enumerate(trace.steps):
        for read in step.reads:
            yield Event(session, i, "read", read.slot, version=key(read.source), hit=read.hit)
        for write in step.writes:
            if not write.suppressed:
                yield Event(
                    session,
                    i,
                    "delete" if write.tombstone else "write",
                    write.slot,
                    write.data.decode() if write.data else None,
                    key(write),
                )


def from_atif(path, mapper=None):
    """Import ATIF v2. A custom mapper(session, step) can interpret tool-specific accesses."""
    import atif
    from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument

    doc = atif.load(Path(path), unknown="error")
    if isinstance(doc, AtifEventsDocument):
        doc = atif.consolidate(doc)
    if not isinstance(doc, AtifTrajectoriesDocument):
        raise TypeError("expected ATIF v2 events or trajectories")
    for t in doc.trajectories:
        session = t.session_id or t.trajectory_id
        for step in t.steps:
            if step.source == "user" and step.message_text:
                yield Event(session, step.step_id, "prompt", value=step.message_text)
            if mapper:
                yield from mapper(session, step)
                continue
            if step.source == "system":
                for text in re.findall(
                    r"=+ MEMORY_SUMMARY BEGINS =+\s*(.*?)\s*=+ MEMORY_SUMMARY ENDS =+",
                    step.message_text or "",
                    re.DOTALL,
                ):
                    yield Event(session, step.step_id, "load", "memory_summary", text)
            ext = (step.extensions or {}).get("local.memory-profiler", {})
            for access in ext.get("accesses", []):
                yield Event(session, step.step_id, **access)
