# Agent Memory Profiler

**Given the tasks my agent actually runs, what should it remember, retrieve on demand, or forget?**

I think about agent memory as a cache. A cache hit tells you the agent found a note. It doesn't tell you whether that note helped, wasted tokens, or made the answer worse.

This profiler traces how information moves across sessions. To test whether a memory mattered, you can replay a task without one read or write and compare the outcome and cost.

## Why replay the write?

Say one session saves the port a service runs on. A second session reads it and writes a runbook. A third uses the runbook to answer a question.

```mermaid
flowchart LR
    A[Session A] -->|saves| P[Port 8080]
    P -->|read by| B[Session B]
    B -->|writes| R[Runbook]
    R -->|used by| C[Session C]
```

Removing the original note right before C runs tells you very little. The port is already in the runbook. Suppress A's write instead, let B rebuild the runbook, and see whether C still gets the port right.

## Try it

From the repo root with Python 3.12 or 3.13, no model or API key needed:

```bash
python3 -m profiler inspect examples/demo.ndjson .private/demo
```

Open `.private/demo/graph.md` to see the path above. `profile.json` contains the full graph. `candidates.json` contains the question and the notes loaded before it.

The trace shows what the agent saw. Measuring the effect takes a grader. You can [replay a task](tests/test_replay.py) with your own [memory implementation](profiler/memory.py) (`read`, `write`, `fork`), or export paired Harbor tasks with and without the notes.

<details>
<summary>Use your own traces or export Harbor tasks</summary>

Follow the [example event log](examples/demo.ndjson), or run `uv sync --extra atif` and use `uv run python -m profiler inspect --atif TRACE OUTPUT`. The [ATIF adapter](profiler/ingest.py) reads `step.extensions["local.memory-profiler"].accesses` or accepts a custom mapper.

Review each candidate, add an exact `answer` (`"8080"` for the demo), and set `approved` to `true`. Then run:

```bash
python3 -m profiler harbor .private/demo/candidates.json .private/tasks
```

This creates two tasks per approved question. It doesn't run them. Use a fresh output directory for each run and keep real traces private.

[Offline Harbor bridge](HARBOR.md) · [Original Codex experiments](https://github.com/snbafana/agent-memory-profiling/tree/prototype)

</details>
