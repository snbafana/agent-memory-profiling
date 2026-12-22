"""Offline replay of atomic actions. No callback should depend on external mutable state.

agent(ctx) chooses an action, task(env, action, rng) simulates it, and
policy(ctx, action, outcome) updates the agent's state and memory. Keep tool state
in env and agent history in ctx.state (both deepcopyable). Use only the supplied
RNG. Reads see the start-of-action snapshot; writes commit in call order.
"""

import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from random import Random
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


@dataclass(frozen=True)
class Read:
    step: int
    index: int
    slot: str
    source: Write | None
    hidden: bool = False

    @property
    def hit(self) -> bool:
        return self.source is not None and not self.source.tombstone


@dataclass(frozen=True)
class Outcome:
    observation: Any = None
    score: float = 0
    cost: float = 0
    done: bool = False


@dataclass(frozen=True)
class _Checkpoint:
    env: Any
    state: Any
    slots: dict[str, Write]
    rng_state: object


class Context:
    def __init__(self, step, state, rng, slots, target, seed=0):
        self.step = step
        self.seed = seed
        self.state = state
        self.rng = rng
        self._slots = slots
        self._target = target
        self._reads: list[Read] = []
        self._writes: list[Write] = []

    def live_slots(self):
        """Committed keys, in order of last successful write."""
        writes = sorted(self._slots.values(), key=lambda w: (w.step, w.index))
        return [w.slot for w in writes if not w.tombstone]

    def read(self, slot: str, default=None):
        index = len(self._reads)
        target = self._target
        hidden = isinstance(target, Read) and target.index == index and target.slot == slot
        source = None if hidden else self._slots.get(slot)
        read = Read(self.step, index, slot, source, hidden)
        self._reads.append(read)
        return source.value if read.hit else default

    def write(self, slot: str, value: Any) -> None:
        """Store a JSON value. JSON null is distinct from a deletion."""
        self._stage(slot, json.dumps(value, allow_nan=False, separators=(",", ":")).encode())

    def delete(self, slot: str) -> None:
        self._stage(slot, None)

    def _stage(self, slot, data):
        write = Write(self.step, len(self._writes), slot, data)
        if write == self._target:
            write = replace(write, suppressed=True)
        self._writes.append(write)


@dataclass(frozen=True)
class Step:
    action: Any
    outcome: Outcome
    reads: tuple[Read, ...]
    writes: tuple[Write, ...]
    _before: _Checkpoint = field(repr=False, compare=False)


@dataclass(frozen=True)
class Trace:
    seed: int
    steps: tuple[Step, ...]
    env: Any
    state: Any
    _program: "Replay" = field(repr=False, compare=False)

    @property
    def score(self) -> float:
        return sum(s.outcome.score for s in self.steps)

    @property
    def cost(self) -> float:
        return sum(s.outcome.cost for s in self.steps)

    @property
    def metrics(self) -> dict[str, float]:
        reads = [r for s in self.steps for r in s.reads]
        writes = [w for s in self.steps for w in s.writes if not w.suppressed]
        hits = sum(r.hit for r in reads)
        return {
            "actions": len(self.steps),
            "cost": self.cost,
            "reads": len(reads),
            "hits": hits,
            "misses": len(reads) - hits,
            "writes": len(writes),
            "tombstones": sum(w.tombstone for w in writes),
            "bytes_read": sum(len(r.source.data) for r in reads if r.hit),
            "bytes_written": sum(len(w.data) for w in writes if not w.tombstone),
        }

    def edges(self):
        """Yield (source, kind, destination). Integers are actions, Writes are versions.

        State edges conservatively cover environment and agent history. A miss
        caused by deletion depends on its tombstone; an empty or hidden read
        has no incoming version edge.
        """
        for i, step in enumerate(self.steps):
            if i:
                yield i - 1, "state", i
            for read in step.reads:
                if read.source is not None:
                    yield read.source, "read", i
            for write in step.writes:
                if not write.suppressed:
                    yield i, "write", write

    def branch(self, *, suppress: Write | None = None, hide: Read | None = None) -> "Trace":
        """Select exactly one event from this trace, not an entire slot."""
        if (suppress is None) == (hide is None):
            raise ValueError("select exactly one write to suppress or read to hide")
        target = suppress if suppress is not None else hide
        if not isinstance(target, Write if suppress is not None else Read):
            raise TypeError("suppress requires a Write and hide requires a Read")
        i = target.step
        step = self.steps[i] if 0 <= i < len(self.steps) else None
        if not step or not any(e is target for e in (*step.reads, *step.writes)):
            raise ValueError("event does not belong to this trace")
        return self._program._run(self.seed, step._before, self.steps[:i], target)


@dataclass(frozen=True)
class Pair:
    """Positive delta means the memory event improved the score."""

    baseline: Trace
    branch: Trace

    @property
    def delta(self) -> float:
        return self.baseline.score - self.branch.score

    @property
    def cost_delta(self) -> float:
        return self.baseline.cost - self.branch.cost


@dataclass(frozen=True)
class Replay:
    agent: Callable[[Context], Any]
    task: Callable[[Any, Any, Random], Outcome]
    policy: Callable[[Context, Any, Outcome], None] | None = None
    env: Any = field(default_factory=dict)
    state: Any = field(default_factory=dict)
    max_steps: int = 100

    def run(self, seed: int = 0) -> Trace:
        start = _Checkpoint(self.env, self.state, {}, Random(seed).getstate())
        return self._run(seed, start, (), None)

    def _run(self, seed, start, prefix, target):
        env, state = deepcopy((start.env, start.state))
        slots = start.slots.copy()
        rng = Random(0)
        rng.setstate(start.rng_state)
        # Share immutable events and private snapshots, not user-visible mutable payloads.
        steps = [replace(s, action=deepcopy(s.action), outcome=deepcopy(s.outcome)) for s in prefix]
        for i in range(len(prefix), self.max_steps):
            before = _Checkpoint(*deepcopy((env, state)), slots.copy(), rng.getstate())
            ctx = Context(i, state, rng, slots, target, seed)
            action = deepcopy(self.agent(ctx))
            outcome = self.task(env, deepcopy(action), rng)
            if self.policy is not None:
                self.policy(ctx, deepcopy(action), deepcopy(outcome))
            state = ctx.state
            reads, writes = tuple(ctx._reads), tuple(ctx._writes)
            if target is not None:
                if not any(r.hidden for r in reads) and not any(w.suppressed for w in writes):
                    raise ValueError("target event was not reproduced at the checkpoint")
                target = None
            for write in writes:
                if not write.suppressed:
                    slots[write.slot] = write
            steps.append(Step(action, deepcopy(outcome), reads, writes, before))
            if outcome.done:
                return Trace(seed, tuple(steps), env, state, self)
        raise RuntimeError(f"task did not finish within {self.max_steps} steps")

    def paired(
        self,
        seeds: Iterable[int],
        *,
        suppress: Callable[[Trace], Write] | None = None,
        hide: Callable[[Trace], Read] | None = None,
    ) -> list[Pair]:
        """Resolve the event separately for each seed, then replay its suffix."""
        if (suppress is None) == (hide is None):
            raise ValueError("provide exactly one event selector")
        pairs = []
        for seed in seeds:
            base = self.run(seed)
            if suppress is not None:
                branch = base.branch(suppress=suppress(base))
            else:
                branch = base.branch(hide=hide(base))
            pairs.append(Pair(base, branch))
        return pairs
