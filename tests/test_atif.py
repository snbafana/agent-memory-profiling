import json

from profiler.ingest import from_atif


def ndjson(*rows):
    return b"\n".join(json.dumps(row).encode() for row in rows)


def test_external_events(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(
        ndjson(
            {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}},
            {
                "type": "event",
                "trajectory_id": "x",
                "event": {
                    "event_id": "1",
                    "timestamp": "2025-01-01T00:00:00Z",
                    "trajectory": {"agent": {"name": "other"}},
                },
            },
            {
                "type": "event",
                "trajectory_id": "x",
                "event": {
                    "event_id": "2",
                    "timestamp": "2025-01-01T00:00:01Z",
                    "step": {"source": "user", "content": [{"text": "test"}]},
                },
            },
        )
        + b"\n"
    )
    assert [(e.kind, e.value) for e in from_atif(path)] == [("prompt", "test")]


def test_custom_mapper_and_store(tmp_path):
    path = tmp_path / "example.jsonl"
    path.write_bytes(
        ndjson(
            {
                "type": "meta",
                "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"},
            },
            {
                "type": "trajectory",
                "trajectory_id": "s",
                "trajectory": {"agent": {"name": "example"}},
            },
            {
                "type": "step",
                "trajectory_id": "s",
                "step": {
                    "step_id": 1,
                    "source": "agent",
                    "content": [{"type": "text", "text": "done"}],
                    "extensions": {
                        "local.memory-profiler": {
                            "accesses": [{"kind": "write", "slot": "flag", "value": "on"}]
                        }
                    },
                },
            },
        )
        + b"\n"
    )
    (event,) = from_atif(path)
    assert (event.kind, event.slot, event.value) == ("write", "flag", "on")
    assert not list(from_atif(path, lambda session, step: []))
