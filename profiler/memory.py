"""Versioned storage for a single replay. See Replay for step and branch semantics."""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Write:
    """A version is identified within a trace by (step, index), never by its value."""

    step: int
    index: int
    slot: str
    data: bytes | None = field(repr=False)
    suppressed: bool = False

    @property
    def tombstone(self) -> bool:
        return self.data is None

    @property
    def value(self) -> Any:
        return None if self.tombstone else json.loads(self.data)


class MemoryStore(Protocol):
    """A zero-argument factory creates an isolated instance for each run or branch.

    Reads see the pre-action snapshot. Restore must also rewind indexes, recency,
    and any state affecting selection. Snapshot tokens must survive later commits.
    """

    def read(self, slot: str) -> Write | None: ...
    def live_slots(self) -> list[str]: ...
    def commit(self, writes: tuple[Write, ...]) -> None: ...
    def snapshot(self) -> Any: ...
    def restore(self, snapshot: Any) -> None: ...


class InMemory:
    """Reference store. Overwriting moves a key to the end of the insertion order."""

    def __init__(self):
        self.slots: dict[str, Write] = {}

    def read(self, slot):
        return self.slots.get(slot)

    def live_slots(self):
        return [key for key, value in self.slots.items() if not value.tombstone]

    def commit(self, writes):
        for write in writes:
            self.slots.pop(write.slot, None)
            self.slots[write.slot] = write

    def snapshot(self):
        return self.slots.copy()

    def restore(self, snapshot):
        self.slots = snapshot.copy()
