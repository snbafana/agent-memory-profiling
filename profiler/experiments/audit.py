"""Recompute metrics from private run logs rather than trusting summary files."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import orjson

from ..ingest import digest, get
from .preferences import verify
from .workspace import summarize


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(path):
    return orjson.loads(path.read_bytes())


def rows(path):
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def subsets(actual, expected):
    for key, value in expected.items():
        require(key in actual and actual[key] == value, "metric mismatch: " + key)


def ablations(data):
    groups = defaultdict(dict)
    for row in data:
        group = groups[row["key"], row["seed"]]
        require(row["arm"] not in group, "duplicate trace")
        group[row["arm"]] = row
    impact = []
    for (key, seed), group in groups.items():
        require(set(group) == {"baseline", "hide_read", "suppress_write", "none"}, "missing arm")
        b = group["baseline"]
        top = b["ranked"][0]
        original = {slot: content for _, slot, content, _ in b["writes"]}
        hide = group["hide_read"]
        omit = group["suppress_write"]
        require(
            hide["ranked"] == b["ranked"] and any(r[3] for r in hide["reads"]), "no read ablation"
        )
        require(
            top not in omit["ranked"] and any(w[1] == top and w[3] for w in omit["writes"]),
            "no write ablation",
        )
        require(not group["none"]["ranked"], "no-memory arm loaded a note")
        impact.append(
            {
                "key": key,
                "seed": seed,
                "slot": top,
                "version": original[top],
                "read_gain": b["correct"] - hide["correct"],
                "write_gain": b["correct"] - omit["correct"],
                "read_token_cost": b["metrics"]["cost"] - hide["metrics"]["cost"],
                "write_token_cost": b["metrics"]["cost"] - omit["metrics"]["cost"],
            }
        )
    return impact


def check_trial(db, base):
    stats = read(base / "results.json")
    if "arms" in stats:
        data = rows(base / "runs.jsonl")
        impact = ablations(data)
        require(stats["arms"] == summarize(data), "incorrect paired summary")
        (base / "credit.jsonl").write_bytes(b"".join(orjson.dumps(x) + b"\n" for x in impact))
        return len(data)
    if (base / "harbor").exists():
        trial = read(base / "harbor/result.json")
        require(not trial["exception_info"] and trial["finished_at"], "incomplete Harbor trial")
        reward = read(base / "harbor/verifier/reward.json")
        require(reward == trial["verifier_result"]["rewards"], "verifier mismatch")
        subsets(stats, reward)
    if "lexical_ablate" in stats:
        manifest = read(base / "manifest.json")
        data = rows(base / "activities.jsonl")
        cases = manifest["cases"]
        require(len(cases) > 0, "no cases")
        for case in cases:
            require(case["observed"] > case["correction_at"], "lesson predates source")
            require(case["atif"]["steps"] > 0, "empty ATIF")
            require(
                any(
                    digest(line.encode()) == case["note_hash"]
                    for line in get(db, case["summary"]).splitlines()
                ),
                "missing summary line",
            )
        labels = manifest["labels"]
        scores = defaultdict(list)
        counts = Counter()
        for x in data:
            if x["op"] != "ask":
                continue
            counts[x["seed"], x["arm"], x["step"]] += 1
            scores[x["arm"]].append(int(x["choice"] == labels[str(x["step"])]))
            scores[x["arm"] + "_tokens"].append(
                x["usage"]["input_tokens"] + x["usage"]["output_tokens"]
            )
        for seed in range(manifest["seeds"]):
            for k in labels:
                for arm in ("none", "lexical", "recent", "all", "lexical_ablate"):
                    require(counts[seed, arm, int(k)] == 1, "missing/repeated timeline choice")
        subsets(stats, {k: mean(v) for k, v in scores.items()})
        return sum(counts.values())
    data = rows(base / "runs.jsonl")
    if "omit_preference" in stats:
        require(
            len(data) == 4 * stats["seeds"] * stats["cases"], "incomplete preference experiment"
        )
        subsets(stats, verify(data))
    else:
        for arm in (
            "no_notes",
            "historical_notes",
            "later_lesson",
            "lesson_only",
            "verbatim_correction",
        ):
            items = [r for r in data if r["arm"] == arm]
            require(
                len(items) > 0 and all(r["code_intact"] for r in items), "missing or unsafe edit"
            )
            require(
                mean(int(r["original_lost"] == r["new_left"] == 0) for r in items) == stats[arm],
                "edit grade mismatch",
            )
    return len(data)


def audit(db, out, runs):
    require(db.execute("pragma integrity_check").fetchone()[0] == "ok", "index corruption")
    require(not db.execute("pragma foreign_key_check").fetchone(), "broken references")
    require(not db.execute("select * from issue").fetchone(), "unreadable files")
    for (key,) in db.execute("select hash from content"):
        require(digest(get(db, key).encode()) == key, "content hash mismatch")
    stats = read(out / "profile.json")
    traces, records = db.execute("select count(*),sum(records) from trace").fetchone()
    require(
        traces == stats["coverage"]["traces"] and records == stats["coverage"]["records"],
        "stale profile",
    )
    edges = Counter(r["edge"] for r in rows(out / "graph.jsonl"))
    require(dict(edges) == stats["edges"], "graph counts mismatch")
    for name in runs:
        if name in (".", "..") or Path(name).name != name or (out / name).is_symlink():
            raise ValueError("invalid run")
    decisions = {name: check_trial(db, out / name) for name in runs}
    result = {
        "traces": traces,
        "records": records,
        "edges": sum(edges.values()),
        "decisions": decisions,
        "total_decisions": sum(decisions.values()),
    }
    (out / "audit.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
    return result
