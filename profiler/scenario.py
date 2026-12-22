"""Replay a stream of memory writes and downstream tasks. Data is never executable."""

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from statistics import mean

import orjson

from .ingest import SUMMARY, digest, get
from .replay import Outcome, Replay


@dataclass(frozen=True)
class Event:
    op: str
    slot: str
    text: str = ""
    inputs: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    evidence: str = ""


def load_scenario(path):
    """One JSON line per operation. Answers are separated before execution."""
    events = []
    answers = {}
    for line in Path(path).read_bytes().splitlines():
        if not line.strip():
            continue
        item = orjson.loads(line)
        if "answer" in item:
            answers[len(events)] = item.pop("answer")
        for field in ("options", "inputs"):
            if field in item:
                item[field] = tuple(item[field])
        events.append(Event(**item))
    if not events:
        raise ValueError("empty scenario")
    return events, answers


def from_atif(path, interpret=None):
    """A mapper can yield any sequence of Event objects for each normalized row."""
    from .atif_io import iter_trace

    for row in iter_trace(path):
        if interpret is not None:
            yield from interpret(row)
        elif row["kind"] == "text" and row["source"] == "system":
            for text in SUMMARY.findall(row["text"]):
                yield Event(
                    "put", "summary", text, evidence=f"{row['trajectory_id']}:{row['step_id']}"
                )


def ordered(choices, ctx):
    if len(choices) == 3:
        return list(tuple(permutations(choices))[ctx.seed % 6])
    result = list(choices)
    ctx.rng.shuffle(result)
    return result


def compile_stream(events, decide, rewrite=None):
    events = tuple(events)
    if not events:
        raise ValueError("empty stream")

    def agent(ctx):
        event = events[ctx.step]
        action = {"op": event.op, "step": ctx.step}
        if event.op == "put":
            ctx.write(event.slot, event.text)
        elif event.op == "delete":
            ctx.delete(event.slot)
        elif event.op in ("merge", "ask"):
            visible = [v for slot in event.inputs if (v := ctx.read(slot)) is not None]
            if event.op == "merge":
                if rewrite:
                    rewrite(ctx, event, visible)
                elif visible:
                    ctx.write(event.slot, "\n".join(visible))
                else:
                    ctx.delete(event.slot)
            else:
                choices = list(event.options)
                if not 2 <= len(choices) <= 26 or len(set(choices)) != len(choices):
                    raise ValueError("need 2-26 distinct choices")
                choices = ordered(choices, ctx)
                answer, cost = decide(event.text, choices, "\n".join(visible), ctx.rng)
                if answer not in choices:
                    raise ValueError("invalid prediction")
                action.update(prediction=answer, usage=cost)
        else:
            raise ValueError("unknown operation")
        return action

    def advance(env, action, rng):
        cost = action.get("usage", {})
        return Outcome(
            cost=cost.get("input_tokens", 0) + cost.get("output_tokens", 0),
            done=action["step"] == len(events) - 1,
        )

    return Replay(agent, advance, max_steps=len(events))


def grade(trace, answers):
    predictions = {
        i: s.action["prediction"] for i, s in enumerate(trace.steps) if "prediction" in s.action
    }
    if not predictions or predictions.keys() != answers.keys():
        raise ValueError("need a grade for every question")
    return mean(int(predictions[k] == v) for k, v in answers.items())


# A rubric is a new task, grounded in a historical correction. Never pass the
# rubric, the correcting message, or a later summary to the earlier agent.
def personal_cases(db):
    folder = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent
    cases = orjson.loads((folder / "probes.json").read_bytes())
    snapshots = list(
        db.execute("""select a.hash,min(s.at) at from access a join step s using(trace,seq)
        where a.kind='injected' group by a.hash order by at""")
    )
    decoded = {key: get(db, key).splitlines() for key, _ in snapshots}
    for name, prefix, seq, phrase, needle, question, choices, target in cases:
        choices = tuple(choices)
        src = db.execute(
            "select at,trace,snippet from step where trace like ? and seq=? and kind='user'",
            (prefix + "%", seq),
        ).fetchall()
        if len(src) != 1 or phrase not in (src[0]["snippet"] or "").lower():
            continue
        for key, t in snapshots:
            if t <= src[0]["at"]:
                continue
            found = [
                line
                for line in decoded[key]
                if needle in line.lower()
                and line.startswith("- ")
                and "tokens truncated" not in line
            ]
            if not found:
                continue
            note = found[0]
            other = next(
                (
                    line
                    for line in decoded[key]
                    if line.startswith("- ")
                    and needle not in line.lower()
                    and "tokens truncated" not in line
                    and len(line) > 35
                    and not set(line.lower().split()).intersection({name})
                ),
                None,
            )
            if not other:
                continue
            evidence = {
                "source": src[0]["trace"],
                "seq": seq,
                "observed": t,
                "summary": key,
                "note_hash": digest(note.encode()),
                "correction_at": src[0]["at"],
            }
            events = [
                Event("put", "background", other),
                Event("put", "preference", note, evidence=key),
                Event("merge", "brief", inputs=("background", "preference")),
                Event("ask", "decision", question, ("brief",), choices),
            ]
            yield name, events, {3: choices[target]}, evidence
            break


def evaluate(cases, model, seeds):
    records = []
    for name, events, answers, proof in cases:
        prog = compile_stream(events, model)
        for seed in range(seeds):
            baseline = prog.run(seed)
            variants = {
                "baseline": baseline,
                "hide_brief": baseline.branch(hide=baseline.steps[3].reads[0]),
                "omit_preference": baseline.branch(suppress=baseline.steps[1].writes[0]),
                "omit_background": baseline.branch(suppress=baseline.steps[0].writes[0]),
            }
            for arm, run in variants.items():
                last = run.steps[-1].action
                records.append(
                    {
                        "case": name,
                        "seed": seed,
                        "arm": arm,
                        "evidence": proof,
                        "answer_index": events[3].options.index(last["prediction"]),
                        "expected_index": events[3].options.index(answers[3]),
                        "brief_hash": digest(run.steps[2].writes[0].data),
                        "metrics": run.metrics,
                        "usage": last["usage"],
                    }
                )
    if not records:
        raise ValueError("no supported cases")
    return records


def verify(records):
    result = {}
    for arm in sorted({r["arm"] for r in records}):
        rows = [r for r in records if r["arm"] == arm]
        result[arm] = mean(int(r["answer_index"] == r["expected_index"]) for r in rows)
        result[arm + "_tokens"] = mean(r["metrics"]["cost"] for r in rows)
    result["reward"] = result["baseline"]
    result["gain"] = result["baseline"] - result["omit_preference"]
    return result
