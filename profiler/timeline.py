"""Compare memory policies on a chronology of tasks. Never run code from an input trace."""

import tempfile
from dataclasses import replace
from pathlib import Path
from statistics import mean

import orjson

from .atif_io import export_trace
from .ingest import digest
from .replay import Outcome, Replay
from .scenario import Event, from_atif, personal_cases
from .workload import Note, select


class Memory:
    """Override any hook. Mutable non-slot state belongs in ctx.state, not on self."""

    def __init__(self, policy="lexical", budget=2):
        self.policy = policy
        self.budget = budget

    def observe(self, ctx, event):
        if event.op == "delete":
            ctx.delete(event.slot)
        else:
            ctx.write(event.slot, event.text)

    def retrieve(self, ctx, query):
        if self.policy == "none":
            return []
        notes = [
            Note(slot, slot, value)
            for slot in ctx.live_slots()
            if (value := ctx.read(slot)) is not None
        ]
        return select(notes, query, self.policy, self.budget)

    def update(self, ctx, event, prediction):
        pass


def timeline(events, model, memory):
    """Every question is a new model context; a policy can write after an answer."""
    events = tuple(events)

    def agent(ctx):
        event = events[ctx.step]
        if event.op in ("put", "delete"):
            memory.observe(ctx, event)
            return {"op": event.op}
        if event.op != "ask":
            raise ValueError("timeline supports put, delete, ask")
        from .scenario import ordered

        choices = ordered(event.options, ctx)
        recalled = memory.retrieve(ctx, event.text)
        answer, usage = model(
            event.text, choices, "\n".join(note.text for note in recalled), ctx.rng
        )
        if answer not in choices:
            raise ValueError("invalid answer")
        memory.update(ctx, event, answer)
        return {
            "op": "ask",
            "prediction": answer,
            "usage": usage,
            "loaded": [n.slot for n in recalled],
        }

    def advance(env, action, rng):
        env["index"] += 1
        cost = action.get("usage", {})
        return Outcome(
            cost=cost.get("input_tokens", 0) + cost.get("output_tokens", 0),
            done=env["index"] == len(events),
        )

    if not events:
        raise ValueError("no events")
    return Replay(agent, advance, state=[], env={"index": 0}, max_steps=len(events))


def personal_stream(db, schedule="delayed"):
    """Read the notes back via ATIF and verify identity before using any of them."""
    events = []
    manifest = []
    cases = sorted(personal_cases(db), key=lambda case: case[3]["observed"])
    with tempfile.TemporaryDirectory() as temp:
        for name, case, answers, evidence in cases:
            source = db.execute(
                """SELECT t.source,t.id FROM access a JOIN step s USING(trace,seq)
                JOIN trace t ON t.id=a.trace WHERE a.kind='injected' AND a.hash=? AND s.at=?
                ORDER BY t.id LIMIT 1""",
                (evidence["summary"], evidence["observed"]),
            ).fetchone()
            dest = Path(temp) / "record.atif.jsonl"
            counts = export_trace(Path(source["source"]), dest)
            summary = next(
                e for e in from_atif(dest) if digest(e.text.encode()) == evidence["summary"]
            )
            line = next(
                v for v in summary.text.splitlines() if digest(v.encode()) == evidence["note_hash"]
            )
            events.append(Event("put", name, line, evidence=summary.evidence))
            manifest.append(dict(evidence, case=name, trace=source["id"], atif=counts))
    if not manifest:
        raise ValueError("No local preference records matched")
    events, labels = schedule_cases(events, cases, schedule)
    return events, labels, manifest


def schedule_cases(writes, cases, schedule):
    if schedule not in ("immediate", "delayed"):
        raise ValueError("unknown schedule")
    events = list(writes) if schedule == "delayed" else []
    labels = {}
    for write, (name, case, answers, _) in zip(writes, cases, strict=True):
        if schedule == "immediate":
            events.append(write)
        labels[len(events)] = answers[3]
        events.append(replace(case[3], slot=name, inputs=()))
    return events, labels


def capture(run, events, seed, arm):
    """One record per action, keyed by run and transaction. No raw queries or answers."""
    rows = []
    last = {}
    for i, step in enumerate(run.steps):
        event = events[i]
        reads = [
            {
                "slot": r.slot,
                "source": [r.source.step, r.source.index] if r.source else None,
                "hidden": r.hidden,
                "hit": r.hit,
            }
            for r in step.reads
        ]
        writes = []
        for w in step.writes:
            key = digest(w.data) if w.data is not None else None
            tx = digest(orjson.dumps([arm, seed, i, w.index, w.slot, key, last.get(w.slot)]))
            writes.append(
                {
                    "slot": w.slot,
                    "version": tx,
                    "content": key,
                    "prior": last.get(w.slot),
                    "suppressed": w.suppressed,
                }
            )
            if not w.suppressed:
                last[w.slot] = tx
        row = {
            "seed": seed,
            "arm": arm,
            "step": i,
            "op": event.op,
            "slot": event.slot,
            "reads": reads,
            "writes": writes,
        }
        if event.op == "ask":
            row.update(
                choice=event.options.index(step.action["prediction"]),
                loaded=step.action["loaded"],
                usage=step.action["usage"],
            )
        rows.append(row)
    return rows


def compare(events, model, seeds, arms, ablate=None):
    events, seeds = tuple(events), tuple(seeds)
    rows = []
    for name, policy in arms.items():
        program = timeline(events, model, policy)
        for seed in seeds:
            base = program.run(seed)
            rows.extend(capture(base, events, seed, name))
            if ablate and name == ablate[0]:
                slot = ablate[1]
                target = next(w for step in base.steps for w in step.writes if w.slot == slot)
                branch = base.branch(suppress=target)
                rows.extend(capture(branch, events, seed, name + "_ablate"))
    return rows


def verify_timeline(rows, events, labels):
    result = {}
    if not labels or set(labels) != {i for i, e in enumerate(events) if e.op == "ask"}:
        raise ValueError("expected one label per task")
    for arm in sorted({r["arm"] for r in rows}):
        asks = [r for r in rows if r["arm"] == arm and r["op"] == "ask"]
        result[arm] = mean(
            int(events[r["step"]].options[r["choice"]] == labels[r["step"]]) for r in asks
        )
        result[arm + "_tokens"] = mean(
            r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in asks
        )
    result["reward"] = result["lexical"] if "lexical" in result else next(iter(result.values()))
    return result


def run_timeline(db, folder, seeds, harbor, schedule="delayed"):
    from .experiment import LocalChoice
    from .weights import REV

    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    model = LocalChoice(instruction="Choose the option that best follows the user's preference.")

    def play():
        events, labels, manifest = personal_stream(db, schedule)
        arms = {name: Memory(name) for name in ("none", "recent", "lexical", "all")}
        rows = compare(events, model, range(seeds), arms, ("lexical", events[0].slot))
        (folder / "activities.jsonl").write_bytes(
            b"".join(orjson.dumps(row) + b"\n" for row in rows)
        )
        (folder / "manifest.json").write_bytes(
            orjson.dumps(
                {
                    "model": REV,
                    "seeds": seeds,
                    "schedule": schedule,
                    "cases": manifest,
                    "labels": {
                        str(i): events[i].options.index(label) for i, label in labels.items()
                    },
                }
            )
        )
        return rows, events, labels

    if harbor:
        from .harbor_bridge import run_trial

        result = run_trial(folder / "harbor", play, lambda x: verify_timeline(*x))[
            "verifier_result"
        ]["rewards"]
    else:
        result = verify_timeline(*play())
    (folder / "results.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
    return result
