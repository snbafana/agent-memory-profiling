"""A frozen, non-executing comments-edit task. No source code is run or written."""

from collections import Counter
from pathlib import Path
from statistics import mean

import orjson

from .ingest import digest
from .replay import Outcome, Replay


def parts(text):
    # Only the simple // lines of this inspected fixture. Refuse strings with //.
    for line in text.splitlines():
        code, marker, comment = line.partition("//")
        if marker and code.count('"') % 2:
            raise ValueError("ambiguous comment")
        yield code, marker + comment


def transform(text, old, mode):
    original = Counter(c.strip() for _, c in parts(old) if c)
    result = []
    for code, comment in parts(text):
        if not comment:
            result.append(code)
            continue
        keep = mode == "keep" or (mode == "new" and original[comment.strip()] > 0)
        if keep:
            original[comment.strip()] -= 1
            result.append(code + comment)
        elif code.strip():
            result.append(code.rstrip())
    return "\n".join(result)


def grade_file(old, before, after):
    def comments(text):
        return Counter(line.split("//", 1)[1].strip() for line in text.splitlines() if "//" in line)

    def code(text):
        return [s for line in text.splitlines() if (s := line.split("//", 1)[0].rstrip())]

    expected = comments(old) & comments(before)
    actual = comments(after)
    lost = sum((expected - actual).values())
    extra = sum((actual - expected).values())
    intact = code(before) == code(after)
    return {
        "correct": int(not lost and not extra and intact),
        "original_lost": lost,
        "new_left": extra,
        "code_intact": int(intact),
        "expected_retained": sum(expected.values()),
        "expected_removed": sum(comments(before).values()) - sum(expected.values()),
    }


def execute(data, model, seeds):
    old, current, q, prior, learned, proof, correction = data
    choices = {
        "Remove all comments": "all",
        "Remove newly added comments only": "new",
        "Leave all comments intact": "keep",
    }

    def agent(ctx):
        if ctx.step == 0:
            ctx.write("existing", prior)
            ctx.write("lesson", ctx.state["lesson"])
            return "observe"
        if ctx.step == 1:
            ctx.write("brief", "\n".join(filter(None, [ctx.read("existing"), ctx.read("lesson")])))
            return "summarize"
        if ctx.step == 2:
            opts = list(choices)
            from itertools import permutations

            opts = list(list(permutations(opts))[ctx.state["order"] % 6])
            selected, usage = model(
                "User request: " + q, opts, ctx.read("brief", ""), ctx.rng
            )
            ctx.state["mode"] = choices[selected]
            return {"mode": choices[selected], "usage": usage}
        if ctx.step == 3 and ctx.state["mode"] == "new":
            return "compare"
        return "edit"

    def environment(env, action, rng):
        if isinstance(action, dict):
            env["mode"] = action["mode"]
            return Outcome(cost=action["usage"]["input_tokens"] + 1)
        if action == "compare":
            env["prior"] = old
            return Outcome("prior file opened")
        if action == "edit":
            env["file"] = transform(env["file"], env.get("prior", ""), env["mode"])
            return Outcome(done=True)
        return Outcome()

    rows = []
    for seed in range(seeds):

        def attempt(lesson, seed=seed):
            return Replay(
                agent,
                environment,
                env={"file": current},
                state={"lesson": lesson, "order": seed},
                max_steps=5,
            ).run(seed)

        base = attempt(learned)
        for arm, run in [
            ("later_lesson", base),
            ("historical_notes", base.branch(suppress=base.steps[0].writes[1])),
            ("lesson_only", base.branch(suppress=base.steps[0].writes[0])),
            ("verbatim_correction", attempt(correction)),
            ("no_notes", base.branch(hide=base.steps[2].reads[0])),
        ]:
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "proof": proof,
                    "metrics": run.metrics,
                    "tools": [x.action for x in run.steps[3:]],
                    "decision": run.steps[2].action,
                    "output_hash": digest(run.env["file"].encode()),
                    "file": run.env["file"],
                }
            )
    return rows


def run_edit(db, folder, seeds):
    from .experiment import LocalChoice
    from .harbor_bridge import run_trial

    model = LocalChoice(
        instruction="Pick the editing operation requested by this user. Honor saved preferences."
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)

    def play():
        data = orjson.loads((Path(folder).parent / "edit-fixture.json").read_bytes())
        return data[:2], execute(data, model, seeds)

    def grade(result):
        (old, before), rows = result
        for r in rows:
            r.update(grade_file(old, before, r.pop("file")))
        (folder / "runs.jsonl").write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
        metrics = {
            arm: mean(r["correct"] for r in rows if r["arm"] == arm)
            for arm in (
                "later_lesson",
                "historical_notes",
                "no_notes",
                "lesson_only",
                "verbatim_correction",
            )
        }
        return dict(
            metrics,
            reward=metrics["later_lesson"],
            expected_retained=rows[0]["expected_retained"],
            expected_removed=rows[0]["expected_removed"],
        )

    result = run_trial(folder / "harbor", play, grade)["verifier_result"]["rewards"]
    (folder / "results.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
    return result
