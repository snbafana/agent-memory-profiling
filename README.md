# Agent Memory Profiler

Agent Memory Profiler is a Python library for measuring how memory affects an agent's performance on the tasks it actually runs.

You can use it to:

- Trace which sessions wrote a memory, which sessions read it, and how it changed over time.
- [Replay a task](tests/test_replay.py) without a specific read or write and compare the outcome and cost.
- Sample prompts from your traces and create paired [Harbor](https://github.com/harbor-framework/harbor) tasks with and without the notes the agent saw.

## Quickstart

Run the [example trace](examples/demo.ndjson) from the repo root with Python 3.12 or 3.13. No model or API key is required.

```bash
python3 -m profiler inspect examples/demo.ndjson .private/demo
```

Open `.private/demo/graph.md` to see how one session saves port 8080, another copies it into a runbook, and a third reads the runbook. To test whether the original write mattered, suppress it and replay from there. Removing the note at the last step leaves the answer in the runbook.

The full graph is in `profile.json`. To export the example as two Harbor tasks, set `"answer": "8080"` and `"approved": true` in `candidates.json`, then run:

```bash
python3 -m profiler harbor .private/demo/candidates.json .private/tasks
```

For your own workloads, use the [ATIF adapter](profiler/ingest.py) or implement `read`, `write`, and `fork` on [Memory](profiler/memory.py). Keep real traces and generated tasks private.
