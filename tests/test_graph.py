import pytest

from profiler import Outcome, Replay
from profiler.graph import mermaid, profile
from profiler.ingest import Event, from_replay, read_log


def test_history_and_isolation():
    def ev(session, step, kind, **kw):
        return Event(session, step, kind, "rule", store="shared", **kw)

    graph = profile(
        [
            ev("a", 0, "write", value="text", version="first"),
            ev("b", 0, "read", hit=True),
            ev("b", 1, "write", value="text"),
            ev("a", 1, "load"),
            ev("a", 2, "delete"),
            ev("c", 0, "read", hit=False),
            ev("c", 1, "read", hit=True, version="first"),
            Event("d", 0, "read", "rule", hit=True),
        ]
    )
    assert graph["sessions"] == [("a", "b"), ("a", "c"), ("b", "a")]
    assert graph["counts"]["misses"] == 1 and graph["counts"]["unresolved"] == 1
    assert graph["nodes"]["m0"]["hash"] == graph["nodes"]["m2"]["hash"]
    assert ("m0", "superseded_by", "m2") in graph["edges"]
    assert ("m0", "read", "a6") in graph["edges"]
    order = {key: i for i, key in enumerate(graph["nodes"])}
    assert all(order[a] < order[b] for a, _, b in graph["edges"])
    assert "superseded_by" in mermaid(graph) and "text" not in mermaid(graph)


def test_json_log(tmp_path):
    p = tmp_path / "events"
    p.write_text(
        '{"session":"s","step":0,"kind":"write","slot":"key","version":"a"}\\n'.replace("\\n", "\n")
    )
    events = list(read_log(p))
    with pytest.raises(ValueError, match="duplicate"):
        profile(events * 2)


def test_replay_graph_excludes_suppressed_writes():
    def agent(ctx):
        if not ctx.step:
            ctx.write("key", "blue")
        else:
            return ctx.read("key", "red")

    base = Replay(agent, lambda env, a, rng: Outcome(done=a is not None)).run()
    branch = base.branch(suppress=base.steps[0].writes[0])
    assert ("m0", "read", "a1") in profile(from_replay(base))["edges"]
    assert not profile(from_replay(branch))["edges"]
