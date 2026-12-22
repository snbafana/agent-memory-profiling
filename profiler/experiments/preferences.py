"""Derive preference probes from corrections and later observed notes."""

from pathlib import Path
from statistics import mean

import orjson

from ..ingest import digest, get
from ..tasks import Event, compile_stream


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
