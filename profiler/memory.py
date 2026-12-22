"""Versioned storage for a single replay. See Replay for step and branch semantics."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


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

    def __deepcopy__(self, memo):
        return self  # immutable versions are shared between branches


class Memory:
    """Override read/write to change storage. Fork must isolate all mutable state."""

    def __init__(self):
        self.slots: dict[str, Write] = {}

    def read(self, slot: str) -> Write | None:
        return self.slots.get(slot)

    def write(self, version: Write) -> None:
        self.slots.pop(version.slot, None)
        self.slots[version.slot] = version

    def fork(self):
        return deepcopy(self)

    def live_slots(self):
        return [key for key, version in self.slots.items() if not version.tombstone]
