# Away from benchmarks and toward profilers: thinking about LLM memory as cache optimization

I think context management is the most important part of harness design. You can think about it similarly to cache design for machine processors. When you don't have the memory you need, cache miss. When you do, cache hit. When loading the wrong context or extra context degrades model performance, cache pollution.

We use profilers to understand how a program actually reads and writes to memory. I'd like to be able to do the same thing for an agent. Given the distribution of tasks I actually run, what information should the agent save? What should it load by default, retrieve on demand or evict entirely?

## Memory is an agentic cache

Memory is some mutable state backed by a version history you can diff against. A location $M_i$ and a particular version of that location $M_i^j$ are two different things. An overwrite creates another node. A delete is itself a write.

```mermaid
flowchart LR
    a[Session A] -->|write| m[port v1]
    m -->|read| b[Session B]
    b -->|write| n[runbook v1]
    n -->|load| c[Session C]
    m -->|superseded by| d[port v2]
```

Say A saves the port a service runs on. B reads that memory and writes a runbook. C uses the runbook. How important was A's original write?

If you remove the port right before C runs, the answer is still in the runbook. You have to go back to the original write, suppress it and let B write the runbook again. B may now look somewhere it never looked in the original trace. This is why we replay the inputs and recompute the subsequent actions.

## Try it

From the checkout with Python 3.12 or 3.13, no API key or model needed:

```bash
python3 -m profiler inspect examples/demo.ndjson .private/demo --sample 5 --seed 7
```

Open `graph.md` in a Mermaid viewer. `profile.json` has the full graph of version changes, ordered reads and writes, and links between sessions. The graph shows what could have influenced an action. To measure the effect, you need a task and a way to grade it.

## Bring your own memory

[Memory](profiler/memory.py) is a working dictionary. Override only what changes:

- `read(slot)` returns the immutable write you found, or `None`.
- `write(version)` applies one committed write. A tombstone means the key was deleted.
- `fork()` returns an isolated copy, including indexes and eviction state. The default uses `deepcopy`.

```python
from profiler import Memory, Outcome, Replay

class FirstWriteWins(Memory):
    def write(self, version):
        previous = self.read(version.slot)
        if version.tombstone or previous is None or previous.tombstone:
            super().write(version)

def agent(ctx):
    if ctx.step == 0:
        ctx.write("port", 8080)
    elif ctx.step == 1:
        ctx.write("runbook", ctx.read("port", 80))
    else:
        return ctx.read("runbook")

def grade(env, answer, rng):
    return Outcome(done=answer is not None, score=int(answer == 8080))

run = Replay(agent, grade, store=FirstWriteWins).run(seed=7)
branch = run.branch(suppress=run.steps[0].writes[0])
assert (run.score, branch.score) == (1, 0)
```

Use `run.branch(hide=run.steps[1].reads[0])` to hide one read instead. Writes become visible at the next step. Keep simulated tool state in `env` and agent state in `ctx.state`. A checkpoint can't undo a live API call. Repeat stochastic runs with `Replay.paired` and compare scores and costs across seeds.

## From traces to tasks

1. **Ingest.** Emit one [event](examples/demo.ndjson) per line in observation order. Use the same `store` across sessions only when they share memory. A read can name an older `version`. To use ATIF v2, run `uv sync --extra atif` and add `--atif` to the inspect command with your trace. The [adapter](profiler/ingest.py) reads `step.extensions["local.memory-profiler"].accesses` or accepts your own mapper. ATIF alone can't tell us what your tools mean.
2. **Sample.** Inspect writes a seeded sample of prompts and prior explicit loads to `candidates.json`. Review the context, supply an independent exact `answer` ("8080" in the demo) and set `approved` to true. Keep these files private.
3. **Evaluate.** Run `python3 -m profiler harbor .private/demo/candidates.json .private/tasks`. Each approved question produces two Harbor tasks, with and without the notes. This tests context at decision time. Use [replay](profiler/replay.py) for upstream write interventions or [the offline Harbor bridge](HARBOR.md) to grade your own simulation.

Run tests with `uv run pytest -q`. The [prototype branch](https://github.com/snbafana/agent-memory-profiling/tree/prototype) keeps the Codex corpus importer, SQLite lineage queries and local model experiments.
