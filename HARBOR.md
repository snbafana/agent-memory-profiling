# Offline Harbor replay

Call `run_trial(output_dir, replay, grade=None)` from the project root in your usual
Python environment. The bridge starts the installed Harbor 0.2.0 interpreter at
`~/.local/share/uv/tools/harbor/bin/python`. The project doesn't need Harbor installed.

For an existing `profiler.replay.Replay` called `program` that already computes a score:

```python
from profiler.harbor_bridge import run_trial

def replay():
    trace = program.run(seed=17)
    return {"reward": trace.score, **trace.metrics}

result = run_trial(".private/harbor/seed-17", replay)
print(result["verifier_result"]["rewards"])
```

Pass the function, not its result. Harbor requests one fresh evaluation during the
agent phase. If your program produces an ungraded prediction instead, pass a second
callback. This complete synthetic example runs the comparison during verification:

```python
from profiler.harbor_bridge import run_trial
from profiler.replay import Outcome, Replay

def agent(ctx):
    if ctx.step == 0:
        ctx.write("color", "blue")
        return "stored"
    return ctx.read("color")

def task(env, action, rng):
    return Outcome(done=action != "stored")

def grade(trace):
    return {"reward": int(trace.steps[-1].action == "blue"), "hits": trace.metrics["hits"]}

result = run_trial(".private/harbor/recall-01", Replay(agent, task).run, grade)
assert result["verifier_result"]["rewards"] == {"reward": 1, "hits": 1}
```

## Contract

- Each call needs a new directory. The bridge creates it with private permissions
  and returns the parsed Harbor `result.json`. Existing paths raise `FileExistsError`.
- Both callbacks are synchronous and run in the caller. With `grade`, the exact
  object returned by `replay()` goes to `grade(object)`. Without it, the verifier
  uses the metrics from the live replay. It doesn't independently check their accuracy.
- Return a flat dict with a `reward` key and optional additional metrics. Use nonempty
  string keys and finite Python ints or floats, not booleans. Zero is a valid score.
- Callback exceptions propagate to the caller. Harbor records a failed trial on
  pipe closure without receiving the callback traceback. Invalid metrics fail
  verification. Harbor failures raise rather than returning a score.

## What runs locally

Harbor runs its own `Trial.run()`, custom agent, and stock `Verifier.verify()`.
The generated task lives under `memory-replay/` in the output directory. Its
`tests/test.sh` is a placeholder, not a standalone evaluator. The custom environment
recognizes only Harbor 0.2.0's two fixed test commands and implements them in Python.
It requests the grade over a pipe and writes `verifier/reward.json`, which Harbor
parses. No shell, Docker, model provider, registry, or upload is involved.

The worker gets a temporary home and a minimal environment, uses the bundled
LiteLLM price map, and blocks Python network and process-launch calls via an audit
hook. **Use trusted offline callbacks only.** The caller isn't sandboxed and callbacks
must enforce their own time limits. Predictions stay in the caller, but paths, metric
names and values are recorded. Keep them free of private content. Harbor's task
checksum identifies the generated task, not the callback, data, or seed. Track those
separately and rerun through this API, not Harbor's CLI.

## Test

From the project root, run only the synthetic suite:

```bash
~/.local/share/uv/tools/harbor/bin/python -B -m unittest discover -s tests -p test_harbor.py -v
```

Expect six passes, including four real trials. The integration tests skip when the
tool interpreter is absent; a skipped run doesn't verify Harbor.
