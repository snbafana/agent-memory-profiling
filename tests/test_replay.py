"""Synthetic offline examples. The task simulates tools; only the policy sees results."""

from dataclasses import FrozenInstanceError
from random import Random

import pytest

from profiler.replay import Outcome, Replay


def test_two_step_lookup_then_answer():
    def agent(ctx):
        if ctx.step == 0:
            return "lookup", "A"
        return "answer", ctx.read("code", "unknown")

    def task(env, action, rng):
        tool, arg = action
        if tool == "lookup":
            return Outcome(env[arg], cost=2)
        return Outcome(score=int(arg == env["A"]), cost=1, done=True)

    def policy(ctx, action, outcome):
        if action[0] == "lookup":
            ctx.write("code", outcome.observation)

    replay = Replay(agent, task, policy, env={"A": "42"})
    (pair,) = replay.paired([7], suppress=lambda t: t.steps[0].writes[0])
    base, branch = pair.baseline, pair.branch
    assert pair.delta == 1
    assert base.steps[1].action == ("answer", "42")
    assert branch.steps[1].action == ("answer", "unknown")
    assert branch.steps[0].writes[0].suppressed
    assert branch.steps[1].reads[0].source is None
    assert base.metrics == {
        "actions": 2,
        "cost": 3,
        "reads": 1,
        "hits": 1,
        "misses": 0,
        "writes": 1,
        "tombstones": 0,
        "bytes_read": 4,
        "bytes_written": 4,
    }
    assert branch.metrics["bytes_written"] == branch.metrics["bytes_read"] == 0
    version = base.steps[0].writes[0]
    assert list(base.edges()) == [(0, "write", version), (0, "state", 1), (version, "read", 1)]
    assert list(branch.edges()) == [(0, "state", 1)]


def test_propagation_recomputes_derived_write_and_tool_path():
    def agent(ctx):
        if ctx.step == 0:
            return "fetch"
        if ctx.step == 1:
            return "verify" if ctx.read("token") else "reject"
        return "open" if ctx.read("verified") else "stop"

    def task(env, action, rng):
        env.setdefault("tools", []).append(action)
        return Outcome(
            action == "verify", score=int(action == "open"), cost=2, done=action in ("open", "stop")
        )

    def policy(ctx, action, result):
        if action == "fetch":
            ctx.write("token", "synthetic")
        elif action in ("verify", "reject"):
            ctx.write("verified", result.observation)

    base = Replay(agent, task, policy).run()
    branch = base.branch(suppress=base.steps[0].writes[0])
    assert base.env["tools"] == ["fetch", "verify", "open"]
    assert branch.env["tools"] == ["fetch", "reject", "stop"]
    assert (base.score, branch.score) == (1, 0)
    derived = branch.steps[1].writes[0]
    assert derived.value is False and base.steps[1].writes[0].value is True
    assert branch.steps[2].reads[0].source is derived
    assert (derived, "read", 2) in branch.edges()


def test_overwrites_tombstones_and_one_hidden_read():
    def agent(ctx):
        return ctx.read("x", "-"), ctx.read("x", "-")

    def task(env, action, rng):
        env["n"] = env.get("n", 0) + 1
        return Outcome(done=env["n"] == 4)

    def policy(ctx, action, outcome):
        if ctx.step == 0:
            ctx.write("x", None)
        elif ctx.step == 1:
            ctx.write("x", "new")
        elif ctx.step == 2:
            ctx.delete("x")

    base = Replay(agent, task, policy).run()
    empty, first, second, deleted = base.steps
    assert empty.reads[0].source is None and not empty.reads[0].hit
    assert first.action == (None, None) and first.reads[0].hit
    assert second.action == ("new", "new")
    tombstone = second.writes[0]
    assert tombstone.tombstone and not deleted.reads[0].hit
    assert (tombstone, "read", 3) in base.edges()
    assert deleted.action == ("-", "-")

    older = base.branch(suppress=empty.writes[0])
    assert older.steps[2].action == ("new", "new")
    restored = base.branch(suppress=first.writes[0])
    assert restored.steps[2].action == (None, None)
    assert restored.steps[2].reads[0].source is empty.writes[0]
    assert base.branch(suppress=tombstone).steps[3].action == ("new", "new")

    hidden = base.branch(hide=second.reads[0])
    assert hidden.steps[2].action == ("-", "new")
    a, b = hidden.steps[2].reads
    assert a.hidden and a.source is None and not a.hit
    assert b.source is first.writes[0] and b.hit
    assert list(hidden.edges()).count((first.writes[0], "read", 2)) == 1


def test_checkpoint_restores_nested_state_and_rng_without_rerunning_prefix():
    calls = []

    def agent(ctx):
        calls.append(ctx.step)
        ctx.state["history"].append(ctx.rng.random())
        if ctx.step == 0:
            ctx.write("route", "long")
            return "start"
        if ctx.step == 1:
            return ctx.read("route", "short")
        return "finish"

    def task(env, action, rng):
        env["draws"].append(rng.random())
        return Outcome(
            env["draws"],
            score=env["draws"][0] if action == "finish" else 0,
            cost=1,
            done=action in ("short", "finish"),
        )

    env, state = {"draws": []}, {"history": []}
    replay = Replay(agent, task, env=env, state=state)
    pairs = replay.paired([10, 20], hide=lambda t: t.steps[1].reads[0])
    assert calls == [0, 1, 2, 1] * 2
    for seed, pair in zip([10, 20], pairs, strict=True):
        rng = Random(seed)
        draws = [rng.random() for _ in range(6)]
        base, short = pair.baseline, pair.branch
        assert base.seed == short.seed == seed
        assert base.state["history"] == draws[::2]
        assert short.state["history"] == draws[:4:2]
        assert base.env["draws"] == draws[1::2]
        assert short.env["draws"] == draws[1:4:2]
        assert short.steps[0].outcome.observation == [draws[1]]
        assert pair.delta == draws[1] and pair.cost_delta == 1
        assert short.metrics["actions"] == 2
        short.env["draws"].clear()
        short.state["history"].clear()
        short.steps[0].outcome.observation.clear()
        assert base.steps[0].outcome.observation == [draws[1]]
        assert base.branch(hide=base.steps[1].reads[0]).env["draws"] == draws[1:4:2]
    assert env == {"draws": []} and state == {"history": []}


def test_versions_cannot_leak_mutations_and_only_one_identical_write_is_removed():
    def agent(ctx):
        if ctx.step == 0:
            value = {"nested": [1]}
            ctx.write("x", value)
            ctx.write("x", value)
            value["nested"].append(2)
            return ctx.read("x", "pending")
        ctx.read("x")["nested"].clear()
        return ctx.read("x")

    replay = Replay(agent, lambda env, action, rng: Outcome(done=action != "pending"))
    base = replay.run()
    first, last = base.steps[0].writes
    with pytest.raises(FrozenInstanceError):
        last.slot = "other"
    last.value["nested"].clear()
    assert last.value == base.steps[1].action == {"nested": [1]}
    assert base.steps[1].reads[0].source is last
    branch = base.branch(suppress=last)
    assert branch.steps[1].reads[0].source == first
    assert branch.metrics["writes"] == 1
    with pytest.raises(ValueError, match="belong"):
        base.branch(suppress=replay.run().steps[0].writes[0])
    with pytest.raises(ValueError, match="exactly one"):
        base.branch(suppress=last, hide=base.steps[1].reads[0])


def test_redundant_information_in_policy_state_gets_no_memory_credit():
    def agent(ctx):
        if ctx.step == 0:
            return "lookup"
        return ctx.read("answer", ctx.state["last_observation"])

    def task(env, action, rng):
        if action == "lookup":
            return Outcome("blue")
        return Outcome(score=int(action == "blue"), done=True)

    def policy(ctx, action, outcome):
        if action == "lookup":
            ctx.state["last_observation"] = outcome.observation
            ctx.write("answer", outcome.observation)

    replay = Replay(agent, task, policy)
    (pair,) = replay.paired([0], suppress=lambda t: t.steps[0].writes[0])
    assert pair.baseline.metrics["hits"] == pair.branch.metrics["misses"] == 1
    assert pair.baseline.score == 1 and pair.delta == 0


def test_store_rolls_back_recency_and_hidden_reads_do_not_warm_it():
    from profiler.memory import InMemory

    class LRU(InMemory):
        def read(self, slot):
            item = super().read(slot)
            if item:
                self.slots[slot] = self.slots.pop(slot)
            return item

    def agent(ctx):
        if ctx.step == 0:
            ctx.write("first", 1)
            ctx.write("second", 2)
            assert ctx.read("first") is None
        elif ctx.step == 1:
            ctx.read("first")
        else:
            return ctx.live_slots()

    initial = Replay(agent, lambda env, a, rng: Outcome(done=a is not None), store=LRU).run()
    read = initial.steps[1].reads[0]
    for _ in range(2):
        assert initial.branch(hide=read).steps[-1].action == ["first", "second"]
        assert initial.branch(suppress=initial.steps[0].writes[0]).steps[-1].action == ["second"]
        assert initial.steps[-1].action == ["second", "first"]
