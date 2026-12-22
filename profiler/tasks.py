"""Mine prompts with prior loads only. A human supplies each independent answer key."""

import base64
import json
from pathlib import Path
from random import Random


def sample(events, count=10, seed=0):
    """Seeded reservoir sample. Never backfill an earlier prompt with a later answer."""
    if count < 1:
        raise ValueError("sample size must be positive")
    prompts, context = [], {}
    seen = 0
    rng = Random(seed)
    for e in events:
        if e.kind == "load" and e.value is not None and e.hit is not False:
            context.setdefault(e.session, {})[e.store, e.slot] = e.value
        if e.kind != "prompt":
            continue
        seen += 1
        i = rng.randrange(seen) if seen > count else seen - 1
        if i >= count:
            continue
        candidate = {
            "session": e.session,
            "step": e.step,
            "prompt": e.value,
            "context": list(context.get(e.session, {}).values()),
            "answer": None,
            "approved": False,
        }
        if i == len(prompts):
            prompts.append(candidate)
        else:
            prompts[i] = candidate
    return prompts


def export_harbor(candidates, dest):
    """Create an isolated exact-answer task pair per approved prompt. Never run trace code."""
    tasks = [c for c in candidates if c.get("approved") is True]
    if not tasks:
        raise ValueError("no approved tasks")
    for c in tasks:
        if not all(isinstance(c.get(k), str) and c[k].strip() for k in ("prompt", "answer")):
            raise ValueError("a prompt and independent answer are required")
        if len(c["answer"].encode()) > 65536:
            raise ValueError("answer too long")
        if (
            not isinstance(c.get("context"), list)
            or not c["context"]
            or not all(isinstance(s, str) and s.strip() for s in c["context"])
        ):
            raise ValueError("paired tasks need nonempty context")
    dest = Path(dest)
    dest.mkdir(parents=True, mode=0o700, exist_ok=False)
    for i, c in enumerate(tasks):
        for arm in ("with", "without"):
            task = dest / f"task-{i:04d}-{arm}"
            for sub in ("environment", "tests", "solution"):
                (task / sub).mkdir(parents=True)
            (task / "task.toml").write_text("[environment]\nallow_internet = false\n")
            prompt = (
                c["prompt"]
                + "\n\nUse /work/notes.txt if available. Write only the answer to /work/answer.txt.\n"
            )
            (task / "instruction.md").write_text(prompt)
            env = task / "environment"
            (env / "Dockerfile").write_text("FROM python:3.12-slim\nWORKDIR /work\n")
            if arm == "with":
                (env / "notes.txt").write_text("\n".join(c["context"]))
                with (env / "Dockerfile").open("a") as f:
                    f.write("COPY notes.txt /work/notes.txt\n")
            (task / "tests/expected.json").write_text(json.dumps(c["answer"]))
            (task / "tests/test.sh").write_text(VERIFY)
            # The reference answer is data, never interpolated into the shell.
            (task / "solution/solve.sh").write_text(
                "#!/bin/sh\nprintf %s '"
                + base64.b64encode(c["answer"].encode()).decode()
                + "' | base64 -d > /work/answer.txt\n"
            )
            for script in ("solution/solve.sh", "tests/test.sh"):
                (task / script).chmod(0o700)
    return len(tasks) * 2


VERIFY = """#!/bin/sh
set -eu
python3 -I - <<'PY'
import json
from pathlib import Path

answer = Path('/work/answer.txt')
expected = json.loads(Path('/tests/expected.json').read_text())
ok = (not answer.is_symlink() and answer.is_file()
      and answer.stat().st_size <= 65536 and answer.read_bytes().strip() == expected.encode().strip())
Path('/logs/verifier/reward.txt').write_text('1' if ok else '0')
PY
"""
