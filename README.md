# agent-memory-profiling

Start with a recorded session, identify what memory was visible, then change one read or write and measure what happens downstream. Historical access is evidence of exposure. To measure usefulness you need an executable task and a grader.

## Profile this Mac

From this directory, using Python 3.12:

```bash
uv sync --locked --python 3.12 --extra local
source .venv/bin/activate
python -m profiler ingest
python -m profiler report
```

The native importer streams Codex rollouts, including archived Zstandard files, from `~/.codex`. It snapshots the local Markdown and stage-one memory stores, without modifying them. Rerun ingest to update changed files. Use `python -m profiler --out PRIVATE_DIR ingest --home CODEX_DIR` for another corpus, and pass the same output directory before each subcommand. Use a fresh directory to keep an earlier experiment frozen.

Outputs default to `~/.local/share/memory-profiler/` (0700). Treat the entire directory as private. The SQLite index contains prompts, local paths and memory contents. ATIF exports can contain sensitive text even without raw records.

- `report.md` and `profile.json` contain coverage, byte reuse under simulated LRU capacities and retrieval accuracy. The LRU simulation measures identical bullet text. It does not estimate provider prompt-cache savings.
- `profile.sqlite` holds source file hashes, trace IDs, ordered steps, accesses and content-addressed snapshots. Inspect the `versions`, `observed_versions` and `trace_dependencies` views. `graph.jsonl` contains typed edges. Use `python -m profiler lineage TRACE_ID --depth 2` to follow recorded references.
- A citation, an injected passage, a read attempt and a successful write are different events. Some summaries were truncated. Only observed versions are available. We cannot reconstruct an unlogged write or infer causality from a citation. Workspace and prior-citation retrieval are proxies, not historical task grades.

## Trace a memory backward

Use a fresh private directory to keep older results intact.

```bash
out="$HOME/.local/share/memory-profiler-lineage"
python -m profiler --out "$out" ingest
python -m profiler --out "$out" report
python -m profiler --out "$out" lineage --memory MEMORY.md --line 10
```

Use a path relative to `~/.codex`, such as `memories/MEMORY.md` or `automations/job/memory.md`. Omit the line for the whole path. Use `--bullet` with a unique local substring or `--line` with a one-based line. Add `--version` with the snapshot's unique hash prefix or observation time. The normal `lineage TRACE_ID` query still follows prior session citations.

The trace separates explicit file citations, completed edits and matching contents from inferred task references. A completed FileChange identifies the step even for a patch nested in another tool. Repeated event IDs for the same slot count once. Command redirections and shell patches without a confirmed file event stay candidates, including unsuccessful exits. The importer does not execute commands, resolve arbitrary scripts or reconstruct file contents from diffs.

A stage-one source thread supplies evidence. The worker identifies the session that claimed a job. Only the latest job state is available, so it cannot identify the writer of an older bullet. To resolve that gap, future consolidation runs would need to record input versions, source turns, the run ID and before/after file hashes with the edited spans.

## Reproduce the local experiments

The profiling commands work without a model. For the following runs, use Apple silicon with MLX. `python -m profiler.experiments.weights` is an optional one-time download of pinned Qwen2.5-1.5B-Instruct 4-bit weights. Skip it when cached. Install Harbor separately with `uv tool install harbor==0.2.0` if needed. See [HARBOR.md](HARBOR.md) for the expected interpreter and offline verifier contract.

```bash
python -m profiler workspace routing1 --limit 24 --seeds 3
python -m profiler preferences choices1 --seeds 6 --harbor
python -m profiler timeline now1 --schedule immediate --seeds 6 --harbor
python -m profiler timeline later1 --schedule delayed --seeds 6 --harbor
python -m profiler edit edit1 --seeds 6
python -m profiler report --experiment routing1 --include choices1 now1 later1 edit1
python -m profiler audit routing1 choices1 now1 later1 edit1
python -m pytest -q
```

Use new names for new runs. Audit checks the SQLite index, content hashes, graph counts, paired arms, logged grades and Harbor rewards. Its `audit.json` counts decisions, not independent tasks. The routing run's `credit.jsonl` records paired score and token differences for each top note. Each Harbor run groups many decisions into one trial. The edit task always uses Harbor.

The optional preferences and timeline experiments require a local probes.json in the private output directory. The edit experiment requires a local edit-fixture.json. These depend on personal source records and are not distributed. Seven questions are hand-authored from corrections and later observed notes. The immediate schedule asks each question after its write. Delayed asks all seven after the last write. Six seeds cover all six answer orders, not six independent users. The edit probe applies a choice of three transformations to a frozen file in memory. It checks the original comments and code against recorded evidence. None of these calls Codex again or executes a historical shell command.

## Bring your own traces

For an ATIF v2 trajectory or event stream, use `python -m profiler atif FILE.atif.jsonl run1`. To convert a single Codex file first, run `python -m profiler.atif_io ROLLOUT DEST.atif.jsonl`. This SDK path is bounded (16 MiB decoded Codex input, 50,000 records, 64 MiB ATIF). The native corpus importer does not require conversion.

A step can supply `extensions["local.memory-profiler"].accesses`, a list of Access fields. For other formats, pass rows in observation order with session_id, trajectory_id and step_id. Translate your own operations explicitly:

```python
from profiler.generic import Access, profile_rows

def map_event(row):
    if row["op"] == "put":
        yield Access("write", row["key"], value=row["text"], store="notes")
    if row["op"] == "get":
        yield Access("read", row["key"], hit=row["found"], store="notes")

profile = profile_rows(rows, map_event)
```

An explicit store links sessions. Otherwise slots are isolated per session and trajectory. Supply the version on a read when it targets an older revision. If the source doesn't record a hit, leave it unknown. ATIF gives you structure, not the semantics of proprietary tools. `profile_atif(path, mapper)` accepts the same mapping over normalized rows.

## Bring your own memory and grader

For fixed task streams, `tasks.load_scenario` accepts one JSON object per line. Labels are stripped before replay. For example:

```jsonl
{"op":"put","slot":"rule","text":"Use blue."}
{"op":"merge","slot":"brief","inputs":["rule"]}
{"op":"ask","slot":"task","inputs":["brief"],"text":"Which color?","options":["blue","red"],"answer":"blue"}
```

Run `python -m profiler scenario demo1 PATH --suppress 0` to compare against dropping the first write. For custom ATIF tools, map each row to zero or more Event objects with `tasks.from_atif(path, interpret)`. Use `compile_stream(events, decide, rewrite)` for explicit dependencies or subclass `retrieval.Memory` to change observe, retrieve and update. Keep mutable policy data in ctx.state, and use ctx.read/write/delete for tracked values. Writes commit at step boundaries.

For arbitrary actions, use Replay directly. This example runs without a model or external service:

```python
from profiler.replay import Outcome, Replay

def agent(ctx):
    if ctx.step == 0:
        ctx.write("rule", "blue")
    elif ctx.step == 1:
        ctx.write("brief", ctx.read("rule", "red"))
    else:
        return ctx.read("brief", "red")

def task(env, action, rng):
    env["calls"] = env.get("calls", 0) + 1
    return Outcome(done=env["calls"] == 3, score=int(action == "blue"))

base = Replay(agent, task).run(seed=7)
hidden = base.branch(hide=base.steps[2].reads[0])
omitted = base.branch(suppress=base.steps[0].writes[0])
assert (base.score, hidden.score, omitted.score) == (1, 0, 0)
```

Hiding a read changes one observation. Suppressing a write changes what later retrieval and derived writes can see. Each branch restores the pre-step environment, agent state, slots and RNG, then reruns the suffix. Checkpoints are in memory. Use isolated fixtures for tools, no live side effects, and keep external state out of callbacks. A seed cannot rewind a live API or make arbitrary model calls deterministic. See [tests/test_pipeline.py](tests/test_pipeline.py) for a custom store, independent ATIF input, and both schedules, and [tests/test_replay.py](tests/test_replay.py) for alternate paths and overwrite semantics.
