"""Derived views of logged evidence. No model judgments or HTML embeds from traces."""

import re
from collections import Counter, OrderedDict
from pathlib import Path

import orjson

from .ingest import HOME, digest, get
from .workload import cited, sweep, workspaces

REFERENCE = re.compile(r"(?<![\w./-])((?:rollout_summaries|extensions/ad_hoc/notes)/[\w.-]+\.md)\b")


def citations(lines, line):
    if line is None:
        return [
            (n, path, "observed")
            for n, text in enumerate(lines, 1)
            for path in dict.fromkeys(REFERENCE.findall(text))
        ]
    text = lines[line - 1]
    if REFERENCE.search(text):
        return [(line, path, "observed") for path in dict.fromkeys(REFERENCE.findall(text))]
    # A task label scopes supporting files, not the authorship of an individual sentence.
    group = max((n for n in range(line) if lines[n].startswith("# ")), default=0)
    labels = {
        int(n) for tag in re.findall(r"\[Task ([\d, ]+)\]", text) for n in re.findall(r"\d+", tag)
    }
    section = None
    refs = []
    for n in range(group, len(lines)):
        if n > group and lines[n].startswith("# "):
            break
        if lines[n].startswith("## "):
            m = re.match(r"## Task (\d+)\b", lines[n])
            section = int(m[1]) if m else None
        if n == line - 1 and not labels and section:
            labels.add(section)
        for path in dict.fromkeys(REFERENCE.findall(lines[n])):
            refs.append((n + 1, path, section))
    return [(n, path, "inferred") for n, path, task in refs if task in labels]


def memory_edges(db):
    exact = {}
    for row in db.execute("select * from writes order by trace,seq,slot"):
        step = f"{row['trace']}:{row['seq']}"
        yield step, row["kind"], row["slot"], dict(row)
        if row["hash"]:
            exact.setdefault((row["slot"], row["hash"]), []).append((row["at"], step))
    jobs = {}
    for row in db.execute("select * from memory_job order by root,kind,job_key"):
        job = f"{row['root']}/{row['kind']}/{row['job_key']}@{row['started']}"
        if row["kind"] == "memory_stage1":
            yield row["job_key"], "extraction_source", job, dict(row)
            if row["generated"] and row["status"] == "done" and row["finished"] == row["generated"]:
                jobs[row["root"], row["job_key"], row["generated"]] = job
        else:
            yield job, "consolidation_status", row["root"], dict(row)
    last = {}
    for slot, key, writer, observed, generated in db.execute(
        "select slot,hash,producer,observed,generated from memory order by observed,slot"
    ):
        version = f"{slot}@{observed}"
        root = slot.partition("/")[0]
        if slot in last:
            yield (last[slot], "observed_update", version, key)
        last[slot] = version
        yield version, "snapshot_of", slot, key
        for at, step in exact.get((slot, key), []):
            if at <= observed:
                yield step, "matching_content", version, key
        if (root, writer, generated) in jobs:
            yield jobs[root, writer, generated], "recorded_output", version, key
        if writer:
            yield writer, "source_thread", version, key
        if slot in (root + "/MEMORY.md", root + "/memory_summary.md"):
            for n, path, _ in citations(get(db, key).splitlines(), None):
                yield root + "/" + path, "cited_path", version, n


def memory_lineage(db, slot, line=None, bullet=None, version=None):
    slot = slot.removeprefix("~/.codex/").removeprefix(str(HOME) + "/")
    if "/" not in slot:
        slot = "memories/" + slot
    rows = db.execute(
        "select * from memory where slot=? order by observed desc", (slot,)
    ).fetchall()
    if version:
        rows = [r for r in rows if r["hash"].startswith(version) or str(r["observed"]) == version]
        if len(rows) != 1:
            raise ValueError("version must identify a single observed snapshot")
    if not rows and (line is not None or bullet is not None):
        raise ValueError("no captured contents for this path")
    current = rows[0] if rows else None
    refs = []
    root, _, relative = slot.partition("/")
    if current:
        lines = get(db, current["hash"]).splitlines()
        if bullet is not None:
            matches = [n for n, text in enumerate(lines, 1) if bullet and bullet in text]
            if len(matches) != 1:
                raise ValueError("use a unique bullet fragment or --line")
            line = matches[0]
        if line is not None and not 1 <= line <= len(lines):
            raise ValueError("line outside this snapshot")
        if relative in ("MEMORY.md", "memory_summary.md"):
            refs = citations(lines, line)
    result = {
        "slot": slot,
        "line": line,
        "snapshot": dict(current) if current else None,
        "observed": [],
        "inferred": [],
        "unknown": [],
    }
    when = current["observed"] if current else float("inf")

    def snapshot(path):
        return db.execute(
            "select * from memory where slot=? and observed<=? order by observed desc limit 1",
            (path, when),
        ).fetchone()

    paths = {slot: current}
    for n, path, confidence in refs:
        target = root + "/" + path
        result[confidence].append({"citation_line": n, "path": target})
        if target not in paths:
            paths[target] = snapshot(target)
    for path, snap in paths.items():
        if not snap:
            result["unknown"].append({"path": path, "gap": "no captured snapshot"})
        elif snap["producer"]:
            tid = snap["producer"]
            result["observed"].append({"path": path, "hash": snap["hash"], "source_thread": tid})
            job = db.execute(
                "select * from memory_job where root=? and kind='memory_stage1' and job_key=?",
                (root, tid),
            ).fetchone()
            if job:
                result["observed"].append({"latest_extraction_state": dict(job)})
                if job["generated"] and job["status"] != "done":
                    result["unknown"].append(
                        {
                            "thread": tid,
                            "gap": "retained output predates or differs from latest attempt",
                        }
                    )
            if "/rollout_summaries/" in path:
                stage = snapshot(f"{root}/stage1/{tid}/summary")
                if stage and get(db, stage["hash"]).strip() in get(db, snap["hash"]):
                    result["observed"].append({"contains_stage1_summary": dict(stage)})
                else:
                    result["unknown"].append({"thread": tid, "gap": "no matching stage-one text"})
            if not db.execute("select 1 from trace where id=?", (tid,)).fetchone():
                result["unknown"].append({"thread": tid, "gap": "source rollout unavailable"})
            result["unknown"].append(
                {"thread": tid, "gap": "no per-claim source turn in extraction"}
            )
    for w in db.execute("select * from writes order by at,trace,seq"):
        path = w["slot"]
        if path not in paths or w["at"] > when:
            continue
        snap = paths[path]
        match = bool(snap and w["hash"] and w["hash"] == snap["hash"])
        result["observed"].append({"step": dict(w), "matches_snapshot": match})
        if w["kind"] == "shell_candidate" or not match:
            result["unknown"].append(
                {"path": path, "seq": w["seq"], "gap": "no confirmed full-file content match"}
            )
    if relative in ("MEMORY.md", "memory_summary.md", "raw_memories.md"):
        job = db.execute(
            "select * from memory_job where root=? and kind='memory_consolidate_global'", (root,)
        ).fetchone()
        if job:
            result["observed"].append({"latest_consolidation_state": dict(job)})
        result["unknown"].append(
            "No recorded per-line consolidation edit. Job state is context only."
        )
    if refs:
        result["unknown"].append(
            "File citations do not pin a revision. Shown targets are snapshots as of observation."
        )
    if (
        line is not None
        and not refs
        and not any(row.get("matches_snapshot") for row in result["observed"])
    ):
        result["unknown"].append("No direct citation or matching write for this line.")
    elif not result["observed"] and not result["inferred"]:
        result["unknown"].append("No recorded writer or source citation.")
    return result


def graph(db):
    # A later injection can return to an earlier hash. Use event identities,
    # not just content hashes, to avoid cycles on A -> B -> A.
    prior = None
    for x in db.execute("select * from observed_versions order by at,trace,seq"):
        event = f"{x['trace']}:{x['seq']}"
        if prior and prior != event:
            yield (prior, "next_observed", event, x["hash"])
        prior = event
    yield from memory_edges(db)
    last_step = {}
    for tid, seq, kind, slot, key in db.execute(
        "select trace,seq,kind,slot,hash from access order by trace,seq,rowid"
    ):
        if kind in ("file_write", "patch_applied", "shell_candidate"):
            continue
        target = f"{tid}:{seq}"
        if tid in last_step and last_step[tid] != target:
            yield (last_step[tid], "next_access", target, tid)
        last_step[tid] = target
        if kind == "injected":
            yield ("snapshot:" + key, kind, target, slot)
        elif kind == "cited_trace":
            yield (slot.removeprefix("trace/"), kind, target, None)
        elif kind in ("write_attempt", "write_unsuccessful"):
            yield (target, kind, f"{slot}@{target}", key)
        else:
            yield (slot, kind, target, key)
    for writer, reader, seq, _, complete in db.execute("select * from trace_dependencies"):
        yield (writer, "prior_citation" if complete else "overlapping_citation", reader, seq)


def lineage(db, tid, depth=2):
    """Conservative session ancestry. Only completed-earlier sessions traverse."""
    found = {tid}
    frontier = {tid}
    for _ in range(depth):
        prior = set()
        for row in db.execute(
            "select writer,reader,seq from trace_dependencies where complete_before_read"
        ):
            if row["reader"] in frontier:
                yield dict(row)
                prior.add(row["writer"])
        frontier = prior - found
        if not frontier:
            break
        found.update(frontier)


def pressure(db):
    """Exact text reuse in the order of observed injections, excluding inherited sessions."""
    cache = {limit: OrderedDict() for limit in (1024, 4096, 16384, 32768)}
    used = Counter()
    hits = Counter()
    total = 0
    slots = {}
    chunks = {}
    for key, at, trace, seq in db.execute("""select a.hash,s.at,a.trace,a.seq from access a
      join step s using(trace,seq) join origin o using(trace)
      where a.kind='injected' and o.parent is null and o.fork is null and o.native_id=a.trace
      order by s.at,a.trace,a.seq"""):
        if key not in chunks:
            chunks[key] = [
                (digest(line.encode()), len(line.encode()), i)
                for i, line in enumerate(get(db, key).splitlines())
                if line.startswith("- ") and "tokens truncated" not in line
            ]
        for h, size, i in chunks[key]:
            total += size
            item = slots.setdefault(
                h,
                {
                    "bytes": size,
                    "loads": 0,
                    "first": at,
                    "summary": key,
                    "line": i + 1,
                    "trace": trace,
                    "seq": seq,
                },
            )
            item["loads"] += 1
            item["last"] = at
            for limit, lru in cache.items():
                if h in lru:
                    hits[limit] += size
                    lru.move_to_end(h)
                elif size <= limit:
                    while used[limit] + size > limit:
                        used[limit] -= lru.popitem(last=False)[1]
                    lru[h] = size
                    used[limit] += size
    return {
        "loaded_bytes": total,
        "unique_bullets": len(slots),
        "reuse_by_capacity": {str(k): hits[k] / max(total, 1) for k in cache},
        "by_hash": dict(sorted(slots.items(), key=lambda x: -x[1]["bytes"] * x[1]["loads"])),
    }


def report(db, folder):
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    def one(sql):
        return db.execute(sql).fetchone()[0]

    coverage = dict(db.execute("select kind,count(*) from access group by 1"))
    coverage.update(
        shared_writes=one(
            "select count(*) from writes where kind!='shell_candidate' and slot like 'memories%/%'"
        ),
        automation_writes=one(
            "select count(*) from writes where kind!='shell_candidate' and slot like 'automations/%'"
        ),
        shell_candidates=one("select count(*) from writes where kind='shell_candidate'"),
        traces=one("select count(*) from trace"),
        records=one("select sum(records) from trace"),
        task_starts=one("select count(distinct turn) from step where kind='task_started'"),
        user_prompts=one("select count(*) from step where kind='user' and snippet is not null"),
        memory_slots=one("select count(distinct slot) from memory"),
        stage_records=one(
            "select count(distinct producer) from memory where slot like '%/stage1/%'"
        ),
        trace_with_memory=one("select count(distinct trace) from access where kind='injected'"),
        trace_with_citation=one("select count(distinct trace) from access where kind='citation'"),
        malformed=one("select coalesce(sum(malformed),0) from trace"),
        metadata_only=one("select count(*) from trace where records=1"),
        issues=one("select count(*) from issue"),
    )
    slots = [
        dict(row)
        for row in db.execute("""select slot,count(distinct trace) sessions,
      sum(kind='read_attempt') attempts,sum(kind='read_result') nonempty,
      sum(kind='empty_or_unknown') unknown,sum(kind='citation') citations
      from access where slot like 'memories%/%' group by slot order by attempts desc,citations desc""")
    ]
    counts = Counter()
    with (folder / "graph.jsonl").open("wb") as f:
        for src, kind, dst, evidence in graph(db):
            counts[kind] += 1
            f.write(
                orjson.dumps({"src": src, "edge": kind, "dst": dst, "evidence": evidence}) + b"\n"
            )
    loads = Counter(row[0] for row in db.execute("select hash from access where kind='injected'"))
    sizes = {key: len(get(db, key).encode()) for key in loads}
    workload = list(workspaces(db))
    results = {
        "coverage": coverage,
        "edges": counts,
        "summaries": {
            "distinct": len(loads),
            "bytes": sum(sizes[k] * n for k, n in loads.items()),
            "partial": one(
                "select count(*) from access where kind='injected' and detail='partial'"
            ),
        },
        "slots": slots,
        "pressure": pressure(db),
        "workspace": sweep(workload),
        "cited": sweep(cited(db)),
    }
    results["summaries"]["largest_workspace_share"] = max(
        Counter(next(iter(x.gold)) for x in workload).values(), default=0
    ) / max(len(workload), 1)
    (folder / "profile.json").write_bytes(orjson.dumps(results, option=orjson.OPT_INDENT_2))
    return results


def markdown(data, experiment=None):
    c = data["coverage"]
    lines = [
        "# Memory profile",
        "",
        (
            f"{c['traces']:,} sessions, {c['records']:,} source records, {c['user_prompts']:,} prompt records. "
            f"{c['issues']} rejected files, {c['malformed']} malformed records. {c['metadata_only']} metadata-only files."
        ),
        "",
        "## What was visible",
        "",
        (
            f"{c['trace_with_memory']:,} sessions received a recorded summary. "
            f"{data['summaries']['distinct']:,} distinct summary texts, {data['summaries']['partial']:,} injections marked truncated. "
            f"{c['trace_with_citation']:,} sessions contained explicit file citations."
        ),
        "",
        (
            f"{c.get('read_attempt', 0):,} recognized file-read attempts by path, "
            f"{c.get('read_result', 0):,} nonempty results and {c.get('empty_or_unknown', 0):,} empty or unverified results. "
            "These are observable accesses, not cache misses or useful hits. Counts include forked histories."
        ),
        "",
        (
            f"{c['memory_slots']:,} memory paths and extraction records across both stores, including "
            f"{c['stage_records']} unique extraction sources. After deduplication we saw "
            f"{c['shared_writes']} direct shared memory file changes and "
            f"{c['automation_writes']} automation notebook changes. "
            f"{c['shell_candidates']} shell write candidates remain unconfirmed. "
            f"{data['edges'].get('prior_citation', 0):,} resolved references to already-ended sessions. "
            "File versions observed today are not substituted for missing past snapshots."
        ),
        "",
        "## Cache pressure",
        "",
        (
            f"{data['pressure']['unique_bullets']:,} distinct top-level memory bullets accounted for "
            f"{data['pressure']['loaded_bytes']:,} bytes in recorded injections outside known forks and child sessions. "
            "Below, a simulated least-recently-used cache stores exact bullet text, newest access last. "
            "This is repeated text, not a measure of model usefulness or realized billing savings."
        ),
        "",
        "| Cache capacity | Share of loaded bytes already cached |",
        "|---|---:|",
        *[
            f"| {int(k) // 1024} KiB | {v:.1%} |"
            for k, v in data["pressure"]["reuse_by_capacity"].items()
        ],
        "",
        "## Retrieval on historical requests",
        "",
        (
            "The first metric tests whether the selected note points at the logged workspace. "
            "The second tests whether a retrieved earlier session was actually cited. "
            "Neither substitutes for correctness on the original task."
        ),
        "",
        "| Test | Requests | Sessions | First 5 | Last 5 | Lexical top 5 | Lexical top 5, equal session weight |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("workspace", "cited"):
        s = data[name]
        if not s["queries"]:
            continue
        vals = [s["mean"][k + "@5"] for k in ("first", "recent", "lexical")] + [
            s["macro_session"]["lexical@5"]
        ]
        lines.append(
            f"| {name} | {s['queries']} | {s['sessions']} | "
            + " | ".join(f"{x:.1%}" for x in vals)
            + " |"
        )
    lines.extend(
        [
            "",
            (
                "First/last use the stored order. Lexical can abstain if there is no match. "
                "In the workspace test the stored order is document order, not recency."
            ),
        ]
    )
    lines.append(
        f"\nOne workspace accounts for {data['summaries']['largest_workspace_share']:.1%} of eligible requests. "
        "Compare equal-session averages before drawing conclusions."
    )
    if experiment:
        lines.extend(
            [
                "",
                "## Local model: workspace routing",
                "",
                (
                    "A paired, workspace-balanced sample of distinct sessions with at least one keyword match. "
                    "The model sees the same options in shuffled order for each seed. It cannot run commands. "
                    "The historical workspace is the label, not necessarily the only sensible choice."
                ),
                "",
                "| Condition | Tasks | Decisions | Accuracy | Mean model tokens | Wins / losses vs condition with baseline |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, res in experiment["arms"].items():
            lines.append(
                f"| {arm} | {res['tasks']} | {res['pairs']} | {res['accuracy']:.1%} | "
                f"{res['mean_tokens']:.0f} | {res['helped']} / {res['hurt']} |"
            )
        lines.extend(
            [
                "",
                (
                    "The baseline gets top-ranked notes. None gets just options and request. "
                    "Hide read removes the first selected note at decision time. Suppress write removes its original entry before retrieval, so another note can replace it. "
                    "Trials use a local model, not historical Codex. See results.json for paired intervals."
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def experiments(folder, runs):
    """Only show explicitly selected, completed runs. Don't pool different workloads."""
    lines = []
    for run in runs:
        base = folder / run
        result = orjson.loads((base / "results.json").read_bytes())
        if (base / "harbor").exists():
            reward = orjson.loads((base / "harbor/verifier/reward.json").read_bytes())
            if not all(result[key] == value for key, value in reward.items()):
                raise ValueError("Harbor results do not match")
        if "omit_preference" in result:
            rows = [orjson.loads(s) for s in (base / "runs.jsonl").read_bytes().splitlines()]
            lines.extend(
                [
                    "",
                    "## Which notes changed the answer?",
                    "",
                    (
                        "Each question is a new, hand-graded probe based on a real correction and a later recorded memory. "
                        "These are not independent users or historical Codex re-executions. Each cell counts correct decisions over shuffled option orders."
                    ),
                    "",
                    "| Case | Both notes | Relevant only | Background only | Neither |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for case in sorted({r["case"] for r in rows}) + [None]:
                cells = []
                for arm in ("baseline", "omit_background", "omit_preference", "hide_brief"):
                    group = [
                        r for r in rows if r["arm"] == arm and (case is None or r["case"] == case)
                    ]
                    cells.append(
                        f"{sum(r['answer_index'] == r['expected_index'] for r in group)}/{len(group)}"
                    )
                lines.append("| " + (case or "**Total**") + " | " + " | ".join(cells) + " |")
        elif "lexical_ablate" in result:
            manifest = orjson.loads((base / "manifest.json").read_bytes())
            schedule = (
                "All writes precede the questions, so the number of intervening writes varies."
                if manifest.get("schedule") == "delayed"
                else "A question immediately follows its relevant write, favoring recency."
            )
            lines.extend(
                [
                    "",
                    "## Chronological replay: " + manifest.get("schedule", "immediate"),
                    "",
                    (
                        f"{len(manifest['cases'])} saved preferences, introduced in first-observed order via ATIF. {schedule} "
                        "The model only sees notes available by that point. The last arm suppresses the first write and reruns the suffix."
                    ),
                    "",
                    "| Policy | Accuracy | Tokens per decision |",
                    "|---|---:|---:|",
                ]
            )
            for key, label in [
                ("none", "No notes"),
                ("recent", "Last two"),
                ("lexical", "Up to two lexical matches"),
                ("all", "All so far"),
                ("lexical_ablate", "Lexical, first write suppressed"),
            ]:
                lines.append(f"| {label} | {result[key]:.1%} | {result[key + '_tokens']:.1f} |")
        elif "later_lesson" in result:
            lines.extend(
                [
                    "",
                    "## Frozen file edit",
                    "",
                    (
                        "The supplied edit fixture defines the grader: retain "
                        f"{result['expected_retained']} original comments, remove {result['expected_removed']} additions, preserve non-comment code. "
                        "The local model chooses among three edits in a simulator. No original files are modified. "
                        "The lesson and verbatim arms give later information deliberately, not as historical evidence."
                    ),
                    "",
                    "| Context | Correct edits |",
                    "|---|---:|",
                ]
            )
            for key in (
                "no_notes",
                "historical_notes",
                "later_lesson",
                "lesson_only",
                "verbatim_correction",
            ):
                lines.append(f"| {key.replace('_', ' ')} | {result[key]:.1%} |")
            decisions = [
                orjson.loads(s)["decision"]["usage"]
                for s in (base / "runs.jsonl").read_bytes().splitlines()
            ]
            ranked = [d["probabilities"] for d in decisions if "probabilities" in d]
            if ranked:
                first = sum(p.index(max(p)) == 0 for p in ranked)
                lines.append(
                    f"\nFirst option selected {first}/{len(ranked)} times. Strong option bias limits interpretation."
                )
        else:
            raise ValueError("unrecognized results")
        lines.extend(["", f"Run: [{run}]({run}/results.json)."])
    return "\n".join(lines) + "\n"
