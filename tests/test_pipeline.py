import json
import sqlite3

import pytest
import zstandard as zstd

from profiler.atif_io import export_trace
from profiler.experiments.audit import audit
from profiler.experiments.edit_case import grade_file, transform
from profiler.experiments.timeline import compare, schedule_cases, verify_timeline
from profiler.experiments.workspace import summarize, trace_record, trials
from profiler.generic import Access, profile_atif, profile_rows
from profiler.ingest import connect, get, ingest
from profiler.profile import graph, lineage, memory_lineage, report
from profiler.retrieval import Memory
from profiler.tasks import Event, compile_stream, from_atif, grade, load_scenario
from profiler.workload import cited, workspaces

A = "12345678-1234-1234-1234-123456789abc"
B = "22345678-1234-1234-1234-123456789abc"
SUMMARY = "========= MEMORY_SUMMARY BEGINS =========\n#### /tmp/one\n- first compiler repository\n#### /tmp/two\n- other workflow repository\n========= MEMORY_SUMMARY ENDS ========="


def rollout(tid, day, question, body="done"):
    def msg(role, text):
        return (
            "response_item",
            {
                "type": "message",
                "role": role,
                "content": [
                    {"type": "input_text" if role != "assistant" else "output_text", "text": text}
                ],
            },
        )

    items = [
        ("session_meta", {"id": tid, "cwd": "/tmp/one", "cli_version": "1.0"}),
        msg("developer", SUMMARY),
        msg("user", question),
        (
            "response_item",
            {
                "type": "function_call",
                "call_id": "a",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": "cat /nonexistent/.codex/memories/MEMORY.md"}),
            },
        ),
        (
            "response_item",
            {
                "type": "function_call_output",
                "call_id": "a",
                "output": "Process exited with code 0\nOutput:\ncompiler note",
            },
        ),
        msg("assistant", body),
    ]
    return b"".join(
        (
            json.dumps({"timestamp": f"2026-11-{day:02}T12:00:0{i}Z", "type": typ, "payload": p})
            + "\n"
        ).encode()
        for i, (typ, p) in enumerate(items)
    )


@pytest.fixture
def local(tmp_path):
    home = tmp_path / "home"
    (home / "sessions").mkdir(parents=True)
    (home / "archived_sessions").mkdir()
    (home / "memories").mkdir()
    (home / "memories" / "MEMORY.md").write_text("unavailable future secret")
    path = home / "sessions" / f"rollout-{B}.jsonl"
    path.write_bytes(
        rollout(
            B,
            2,
            "which compiler repository should we open?",
            f"<oai-mem-citation>\nMEMORY.md:2-4|note=[test]\n{A}\n</oai-mem-citation>",
        )
    )
    data = rollout(A, 1, "build the first compiler")
    arc = home / "archived_sessions" / f"rollout-{A}.jsonl.zst"
    arc.write_bytes(zstd.compress(data[:42]) + zstd.compress(data[42:]))
    db = connect(tmp_path / "out")
    assert ingest(db, home) == {"scanned": 2, "changed": 2, "issues": 0}
    return home, path, arc, db


def test_snapshots_and_inputs(local, tmp_path):
    home, _path, _arc, db = local
    assert ingest(db, home)["changed"] == 0
    assert db.execute("select count(*) from memory").fetchone()[0] == 1
    (home / "memories" / "MEMORY.md").write_text("new fact")
    ingest(db, home)
    v = db.execute("select hash,previous from versions order by observed").fetchall()
    assert len(v) == 2 and v[1]["previous"] == v[0]["hash"]
    assert get(db, v[1]["hash"]) == "new fact"
    assert next(iter(lineage(db, B)))["writer"] == A
    assert any(e[1] == "prior_citation" for e in graph(db))
    assert len(list(cited(db))) == 0  # no multiple choice without distractors
    ex = list(workspaces(db))[-1]
    assert ex.trace == B
    assert not any("future" in n.text for n in ex.notes)
    assert db.execute("select count(*) from access where kind='read_result'").fetchone()[0] == 2
    result = report(db, tmp_path / "out")
    assert result["coverage"]["traces"] == 2
    assert "new fact" not in (tmp_path / "out" / "profile.json").read_text()


def test_truncation_and_forks(local):
    home, path, arc, db = local
    arc.write_bytes(arc.read_bytes()[:-1])
    assert ingest(db, home)["issues"] == 1
    assert db.execute("select records from trace where id=?", (A,)).fetchone() is None
    fork = path.with_name(f"rollout-{B}_32345678-1234-1234-1234-123456789abc.jsonl")
    fork.write_bytes(path.read_bytes())
    ingest(db, home)
    assert db.execute("select count(*) from trace").fetchone()[0] == 2
    assert len(list(workspaces(db))) == 1
    fork.unlink()
    ingest(db, home)
    assert db.execute("select count(*) from trace").fetchone()[0] == 1


def test_inconsistent_graph(local, tmp_path):
    db = local[-1]
    folder = tmp_path / "out"
    report(db, folder)
    assert audit(db, folder, [])["edges"] > 0
    (folder / "graph.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="graph counts"):
        audit(db, folder, [])


def test_other_agent_shared_store():
    rows = [
        {"session_id": s, "trajectory_id": s, "step_id": 1, "command": cmd}
        for s, cmd in [("s1", "save"), ("s2", "lookup")]
    ]

    def mapper(row):
        if row["command"] == "save":
            yield Access("write", "key", store="common", value="remember")
        else:
            yield Access("read", "key", store="common", hit=True)
            yield Access("read", "key", store="independent", hit=False)

    result = profile_rows(iter(rows), mapper)
    written, shared, independent = result["accesses"]
    assert written["version"] == shared["version"] and independent["version"] is None
    assert ["version:0", "read", "action:1"] in result["edges"]


def test_full_atif_roundtrip(local, tmp_path):
    _, path, arc, _ = local
    for f in (path, arc):
        out = tmp_path / "converted.atif.jsonl.zst"
        export_trace(f, out)
        assert profile_atif(out)["counts"]["load"] == 1
        assert "compiler" in next(from_atif(out)).text


def test_instrumented_atif(tmp_path):
    records = [
        {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
        {"type": "trajectory", "trajectory_id": "a", "trajectory": {"agent": {"name": "custom"}}},
        {
            "type": "step",
            "trajectory_id": "a",
            "step": {
                "step_id": 1,
                "source": "user",
                "content": [{"type": "text", "text": "task"}],
                "extensions": {
                    "local.memory-profiler": {
                        "accesses": [
                            {"kind": "write", "slot": "a", "version": "v1", "value": "old"},
                            {"kind": "read", "slot": "a", "hit": True, "tokens": 3},
                            {"kind": "delete", "slot": "a"},
                            {"kind": "read", "slot": "a", "hit": False},
                        ]
                    }
                },
            },
        },
    ]
    p = tmp_path / "input.atif.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in records))
    result = profile_atif(p)
    assert result["counts"]["read_tokens"] == 3
    assert result["counts"]["hits"] == result["counts"]["misses"] == 1
    assert result["edges"][-2][1] == "delete"
    assert "old" not in json.dumps(result)

    def interpret(row):
        if row["kind"] == "memory":
            a = row["access"]
            if a["kind"] == "write":
                yield Event("put", a["slot"], a["value"])
            if a["kind"] == "delete":
                yield Event("delete", a["slot"])
            if a["kind"] == "read":
                yield Event("ask", "query", "is it there?", options=("yes", "no"))

    def model(query, options, context, rng):
        return ("yes" if context == "old" else "no"), {"input_tokens": 1, "output_tokens": 1}

    events = list(from_atif(p, interpret))
    rows = compare(
        events, model, iter([0, 1]), {"all": Memory("all"), "none": Memory("none")}, ("all", "a")
    )
    scores = verify_timeline(rows, events, {1: "yes", 3: "no"})
    assert scores["all"] == 1 and scores["none"] == scores["all_ablate"] == 0.5


def test_schedules_and_recency():
    writes = [Event("put", "a", "old"), Event("put", "b", "other"), Event("put", "a", "remember")]
    task = Event("ask", "q", "question", options=("yes", "no"))
    cases = [(w.slot, {3: task}, {3: "yes"}, {}) for w in writes]
    assert list(schedule_cases(writes, cases, "immediate")[1]) == [1, 3, 5]
    events, labels = schedule_cases(writes, cases, "delayed")
    assert list(labels) == [3, 4, 5]
    rows = compare(events, decide, [0], {"recent": Memory("recent", 1)})
    assert verify_timeline(rows, events, labels)["recent"] == 1


def decide(question, choices, context, rng):
    return (
        choices[choices.index("yes")] if "remember" in context else "no",
        {"input_tokens": len(context), "output_tokens": 1, "seconds": 0},
    )


def test_generic_stream(tmp_path):
    path = tmp_path / "events"
    path.write_text(
        '{"op":"put","slot":"a","text":"remember"}\n'
        '{"op":"merge","slot":"b","inputs":["a"]}\n'
        '{"op":"delete","slot":"a"}\n'
        '{"op":"ask","slot":"x","inputs":["b"],"text":"task","options":["yes","no"],"answer":"yes"}\n'
    )
    events, answers = load_scenario(path)
    base = compile_stream(events, decide).run()
    assert grade(base, answers) == 1
    assert grade(base.branch(suppress=base.steps[0].writes[0]), answers) == 0
    assert grade(base.branch(hide=base.steps[3].reads[0]), answers) == 0
    assert "answer" not in vars(events[-1])


def test_custom_memory():
    events = [
        Event("put", "x", "remember"),
        Event("ask", "one", "remember?", options=("yes", "no")),
        Event("ask", "two", "remember again?", options=("yes", "no")),
    ]

    class Consume(Memory):
        def update(self, ctx, event, prediction):
            ctx.delete("x")

    rows = compare(
        events, decide, [1, 2], {"all": Memory("all"), "consume": Consume("all")}, ("all", "x")
    )
    metrics = verify_timeline(rows, events, {1: "yes", 2: "yes"})
    assert metrics["consume"] == 0.5 and metrics["all"] == 1 and metrics["all_ablate"] == 0


def test_intervention_arms(local):
    ex = list(workspaces(local[-1]))[-1]

    def predict(q, opts, ctx, rng):
        return (
            "/tmp/one" if "compiler" in ctx else "/tmp/two",
            {"input_tokens": len(ctx), "output_tokens": 1, "seconds": 0},
        )

    runs = [trace_record(ex, arm, t) for arm, t in trials(ex, predict, 0)]
    assert len(runs) == 4 and summarize(runs)["none"]["mean_gain"] == 1
    assert runs[2]["ranked"] == runs[0]["ranked"] and runs[3]["ranked"] != runs[0]["ranked"]


def test_grade_edit():
    before = "// original\nint x; // fresh\n"
    old = "// original\nint x;\n"
    assert grade_file(old, before, transform(before, old, "new"))["correct"]
    assert not grade_file(old, before, transform(before, old, "all"))["correct"]
    assert not grade_file(old, before, "// original\n")["correct"]


def test_completed_writes_and_forks(local):
    home, path, _, db = local
    dest = "extensions/ad_hoc/notes/demo.md"
    note = home / "memories" / dest
    note.parent.mkdir(parents=True)
    note.write_text("example\n")
    target = "/tmp/.codex/memories/" + dest
    shared = home / "memories/MEMORY.md"
    shared.write_text(
        f"# Group\n## Task 1\n- {dest}\n## Lessons\n- Calibrate [Task 1]\n# Other\n- Unknown [Task 1]\n"
    )

    def row(kind, **p):
        return (
            json.dumps({"type": kind, "timestamp": "2026-11-02T13:01:35Z", "payload": p}) + "\n"
        ).encode()

    def change(id, file, status="completed"):
        return row(
            "event_msg",
            type="item_completed",
            item={
                "type": "FileChange",
                "id": id,
                "status": status,
                "changes": {file: {"type": "add", "content": "example\n"}},
            },
        )

    full = path.read_bytes() + b"".join(
        [
            row("turn_context", turn_id="turn-1"),
            row(
                "response_item",
                type="custom_tool_call",
                name="exec",
                call_id="outer",
                input=f"await tools.apply_patch('*** Add File: {target}')",
            ),
            change("nested", target),
            row("response_item", type="custom_tool_call_output", call_id="outer", output=[]),
            row(
                "response_item",
                type="custom_tool_call",
                name="apply_patch",
                call_id="direct",
                input="*** Add File: /tmp/.codex/memories/direct.md",
            ),
            change("direct", "/tmp/.codex/memories/direct.md"),
            row(
                "response_item",
                type="custom_tool_call_output",
                call_id="direct",
                output="Exit code: 0\nSuccess. Updated",
            ),
            change("other", "/tmp/.codex/automations/job/memory.md"),
            change("bad", target, "failed"),
            change("outside", "/tmp/project/MEMORY.md"),
            row(
                "event_msg",
                type="item_completed",
                item={
                    "type": "CommandExecution",
                    "id": "shell",
                    "command": [
                        "sh",
                        "-c",
                        "cat >> ~/.codex/automations/job/memory.md <<'END'\nx\nEND",
                    ],
                    "status": "completed",
                    "exit_code": 0,
                },
            ),
        ]
    )
    path.write_bytes(full)
    fork = path.with_name("rollout-32345678-1234-1234-1234-123456789abc.jsonl")
    fork.write_bytes(full)
    assert ingest(db, home)["changed"] == 2
    assert ingest(db, home)["changed"] == 0
    assert db.execute("select count(*) from writes").fetchone()[0] == 4
    proof = memory_lineage(db, "MEMORY.md", line=3)
    step = next(x for x in proof["observed"] if "step" in x)
    assert step["matches_snapshot"] and step["step"]["trace"] == B
    assert step["step"]["turn"] == "turn-1" and step["step"]["call"] == "nested"
    assert not proof["inferred"]
    assert memory_lineage(db, "MEMORY.md", bullet="Calibrate")["inferred"][0]["citation_line"] == 3
    assert not memory_lineage(db, "MEMORY.md", line=7)["inferred"]
    with pytest.raises(ValueError):
        memory_lineage(db, "MEMORY.md", bullet="Task 1")
    assert sum(e[1] == "matching_content" for e in graph(db)) == 1
    version = proof["snapshot"]["hash"]
    shared.write_text("New version")
    note.write_text("New contents")
    ingest(db, home)
    assert memory_lineage(db, "MEMORY.md", line=3, version=version) == proof
    assert not memory_lineage(db, "memories/" + dest)["observed"][0]["matches_snapshot"]


def test_extraction_source_and_worker_are_separate(local):
    home, _, _, db = local
    summaries = home / "memories/rollout_summaries"
    summaries.mkdir()
    (summaries / "task.md").write_text(f"thread_id: {A}\nupdated_at: 2026-11-01\nextracted")
    (home / "memories/MEMORY.md").write_text("- rollout_summaries/task.md")
    src = sqlite3.connect(home / "memories_1.sqlite")
    src.executescript("""
        create table stage1_outputs(thread_id,generated_at,raw_memory,rollout_summary,usage_count,
            source_updated_at,selected_for_phase2);
        create table jobs(kind,job_key,status,worker_id,started_at,finished_at);
    """)
    src.execute("insert into stage1_outputs values(?,2,'raw','extracted',0,1,1)", (A,))
    src.execute("insert into jobs values('memory_stage1',?,'done',?,1,2)", (A, B))
    src.execute("insert into jobs values('memory_consolidate_global','global','error',?,2,3)", (B,))
    src.commit()
    src.close()
    ingest(db, home)
    r = memory_lineage(db, "MEMORY.md", line=1)
    assert any(x.get("source_thread") == A for x in r["observed"])
    assert any(x.get("latest_extraction_state", {}).get("worker") == B for x in r["observed"])
    assert any("contains_stage1_summary" in x for x in r["observed"])
    assert not any("step" in x for x in r["observed"])
    assert r["unknown"]
    assert sum(edge[1] == "recorded_output" for edge in graph(db)) == 2
