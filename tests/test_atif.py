"""No fixtures from private rollouts; all examples here are synthetic."""

import subprocess
import sys

import atif
import orjson
import pytest
import zstandard as zstd

from profiler import atif_io as io

SUMMARY = (
    "========= MEMORY_SUMMARY BEGINS =========\nline 1\n========= MEMORY_SUMMARY ENDS ========="
)
CITATION = "answer\n<oai-mem-citation>\nMEMORY.md:1-2\n</oai-mem-citation>"


def ndjson(*rows):
    return b"\n".join(map(orjson.dumps, rows))


def item(kind, **data):
    return {"type": "response_item", "payload": {"type": kind, **data}}


def rollout():
    return [
        {
            "type": "session_meta",
            "payload": {
                "id": "synthetic",
                "cli_version": "1.2",
                "base_instructions": {"text": "base"},
                "custom": {"keep": [False, None, {}]},
            },
        },
        {"type": "turn_context", "payload": {"model": "example", "turn_id": "turn"}},
        item("message", role="developer", content=[{"type": "input_text", "text": SUMMARY}]),
        {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}},
        item("message", role="user", content="hello"),
        item("function_call", name="example", arguments='{"cmd":"never run"}', call_id="call"),
        item("function_call_output", call_id="call", output="result"),
        {"type": "event_msg", "payload": {"type": "agent_message", "message": "unique"}},
        item("message", role="assistant", content=[{"type": "output_text", "text": CITATION}]),
        {"type": "future_record", "payload": {"unmapped": 123}},
    ]


@pytest.mark.parametrize("compressed", [False, True])
def test_export(tmp_path, compressed, capsys):
    rows = rollout()
    data = b"\n" + ndjson(*rows)
    src = tmp_path / ("source.jsonl.zst" if compressed else "source.jsonl")
    dest = tmp_path / "nested" / "result.atif.jsonl"
    if compressed:
        # Multiple frames, including one boundary inside a JSON token.
        z = zstd.ZstdCompressor()
        data = z.compress(data[:12]) + z.compress(data[12:])
    src.write_bytes(data)
    counts = io.export_trace(src, dest, include_raw=True)
    assert counts["records"] == len(rows)
    assert counts["source_only"] == 2
    assert counts["actions"] == 1
    assert counts["warnings"] == 0
    assert src.read_bytes() == data
    assert dest.stat().st_mode & 0o077 == 0
    assert not atif.validate(dest)
    doc = atif.load(dest)
    assert doc.meta.schema_version == "ATIF-v2.0"
    assert doc.trajectories[0].session_id == "synthetic"
    assert doc.trajectories[0].trajectory.agent.model.name == "example"
    assert len(doc.trajectories[0].steps) == counts["steps"]
    retained = [ext.extension.data for ext in doc.extensions]
    assert [r["record"] for r in retained] == rows
    assert [r["line"] for r in retained] == list(range(2, len(rows) + 2))
    assert sum(len(r["event_ids"]) for r in retained) == counts["events"]
    result = list(io.iter_trace(dest))
    assert [r["text"] for r in result] == [
        "base",
        SUMMARY,
        "hello",
        "example",
        "result",
        "unique",
        CITATION,
    ]
    assert result[3]["arguments"] == {"cmd": "never run"}
    assert result[4]["action_id"] == result[3]["action_id"] == "call"
    assert capsys.readouterr() == ("", "")


def test_context_summary_survives_base_instructions(tmp_path):
    src = tmp_path / "source.jsonl"
    dest = tmp_path / "trace"
    context = {"type": "turn_context", "payload": {"developer_instructions": {"text": SUMMARY}}}
    src.write_bytes(
        ndjson(rollout()[0], context, context, item("message", role="user", content="hi"))
    )
    io.export_trace(src, dest)
    assert [r["text"] for r in io.iter_trace(dest)] == ["base", SUMMARY, "hi"]


def test_external_trajectories(tmp_path):
    path = tmp_path / "other.atif.jsonl"
    path.write_bytes(
        ndjson(
            {
                "type": "meta",
                "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"},
            },
            {
                "type": "trajectory",
                "trajectory_id": "a",
                "trajectory": {"agent": {"name": "other"}},
            },
            {
                "type": "step",
                "trajectory_id": "a",
                "step": {
                    "step_id": 1,
                    "source": "agent",
                    "content": [
                        {"type": "reasoning", "reasoning": {"text": "before"}},
                        {"type": "action", "action_id": "second"},
                        {"type": "text", "text": "after"},
                    ],
                    "actions": [
                        {"action_id": "first", "name": "unreferenced"},
                        {
                            "action_id": "second",
                            "name": "inline",
                            "output": [{"type": "text", "text": "returned"}],
                        },
                    ],
                    "citations": [{"cited_text": "quotation", "uri": "https://example.invalid/"}],
                },
            },
            {
                "type": "trajectory",
                "trajectory_id": "b",
                "trajectory": {"agent": {"name": "other"}},
            },
            {
                "type": "step",
                "trajectory_id": "b",
                "step": {
                    "step_id": 1,
                    "source": "user",
                    "content": [{"type": "text", "text": "another"}],
                },
            },
        )
        + b"\n"
    )
    rows = list(io.iter_trace(path))
    assert [(r["kind"], r["text"]) for r in rows] == [
        ("reasoning", "before"),
        ("action", "inline"),
        ("output", "returned"),
        ("text", "after"),
        ("action", "unreferenced"),
        ("citation", "quotation"),
        ("text", "another"),
    ]
    assert [r["trajectory_id"] for r in rows] == ["a"] * 6 + ["b"]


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
    assert [r["text"] for r in io.iter_trace(path)] == ["test"]


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"null",
        b"{}",
        b"[]",
        b'{"type":"response_item"}',
        b'{"type":"event_msg","payload":{}}',
        b"secret malformed",
    ],
)
def test_invalid_input(tmp_path, bad):
    src = tmp_path / "source.jsonl"
    dest = tmp_path / "result"
    dest.write_bytes(b"unchanged")
    src.write_bytes(ndjson(*rollout()) + b"\n" + bad if bad else bad)
    with pytest.raises(io.TraceError) as err:
        io.export_trace(src, dest)
    assert "secret" not in str(err.value)
    assert dest.read_bytes() == b"unchanged"


def test_truncated_frame_and_size_limits(tmp_path, monkeypatch):
    src = tmp_path / "source.jsonl.zst"
    dest = tmp_path / "result"
    data = ndjson(*rollout())
    compressed = zstd.ZstdCompressor(write_checksum=True).compress(data)
    src.write_bytes(compressed[:-1])
    with pytest.raises(io.TraceError, match="truncated"):
        io.export_trace(src, dest)
    src.write_bytes(compressed)
    monkeypatch.setattr(io, "_MAX_ROLLOUT", len(data) - 1)
    with pytest.raises(io.TraceError, match="decoded size"):
        io.export_trace(src, dest)
    monkeypatch.setattr(io, "_MAX_ROLLOUT", len(data))
    monkeypatch.setattr(io, "_MAX_RECORDS", 1)
    with pytest.raises(io.TraceError, match="record limit"):
        io.export_trace(src, dest)
    assert not dest.exists()


def test_refuse_unsafe_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    src = tmp_path / "source.jsonl"
    src.write_bytes(ndjson(*rollout()))
    with pytest.raises(io.TraceError):
        io.export_trace(src, src)
    with pytest.raises(io.TraceError):
        io.export_trace(src, tmp_path / ".codex" / "result")
    assert not (tmp_path / ".codex").exists()
    assert src.read_bytes() == ndjson(*rollout())


def test_validation_before_publish(tmp_path, monkeypatch):
    src = tmp_path / "source.jsonl"
    src.write_bytes(ndjson(*rollout()))
    dest = tmp_path / "dest"
    dest.write_bytes(b"previous")
    monkeypatch.setattr(atif, "dump_record", lambda record: b"invalid private data")
    with pytest.raises(io.TraceError, match="validation"):
        io.export_trace(src, dest)
    assert dest.read_bytes() == b"previous"
    with pytest.raises(io.TraceError):
        list(io.iter_trace(dest))


def test_cli_counts_only(tmp_path):
    src = tmp_path / "source.jsonl"
    dest = tmp_path / "trace.atif.jsonl.zst"
    cmd = [sys.executable, "-B", "-m", "profiler.atif_io", src, dest]
    src.write_bytes(ndjson(*rollout()))
    result = subprocess.run(cmd, capture_output=True, check=True)
    assert result.stderr == b""
    assert all(type(n) is int for n in orjson.loads(result.stdout).values())
    assert list(io.iter_trace(dest))[-1]["text"] == CITATION
    src.write_bytes(b"secret invalid data")
    result = subprocess.run(cmd, capture_output=True, check=False)
    assert result.returncode and result.stdout == b""
    assert b"secret" not in result.stderr and b"Traceback" not in result.stderr
