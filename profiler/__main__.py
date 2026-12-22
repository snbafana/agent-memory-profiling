"""Local CLI. Never dispatch recorded actions, shell commands or network requests."""

import argparse
import os
from pathlib import Path

import orjson

from .experiments.preferences import evaluate, personal_cases, verify
from .experiments.workspace import LocalChoice, run_local
from .ingest import HOME, OUT, connect, ingest
from .profile import experiments, lineage, markdown, memory_lineage, report
from .tasks import compile_stream, grade, load_scenario
from .workload import workspaces


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(prog="python -m profiler")
    ap.add_argument("--out", type=Path, default=OUT)
    sub = ap.add_subparsers(dest="command", required=True)
    load = sub.add_parser("ingest")
    load.add_argument("--home", type=Path, default=HOME)
    report_cmd = sub.add_parser("report")
    report_cmd.add_argument("--experiment")
    report_cmd.add_argument("--include", nargs="+", default=[])
    sub.add_parser("audit").add_argument("runs", nargs="+")
    atif = sub.add_parser("atif")
    atif.add_argument("source", type=Path)
    atif.add_argument("run")
    profile = sub.add_parser("lineage")
    target = profile.add_mutually_exclusive_group(required=True)
    target.add_argument("trace", nargs="?")
    target.add_argument("--memory", metavar="SLOT")
    loc = profile.add_mutually_exclusive_group()
    loc.add_argument("--line", type=int)
    loc.add_argument("--bullet")
    profile.add_argument("--version")
    profile.add_argument("--depth", type=int, default=2)
    for cmd in ("workspace", "preferences", "scenario", "timeline", "edit"):
        p = sub.add_parser(cmd)
        p.add_argument("run")
        p.add_argument("--seeds", type=int, default=6)
        if cmd == "workspace":
            p.add_argument("--limit", type=int, default=24)
            p.add_argument("--budget", type=int, default=3)
        elif cmd in ("preferences", "timeline"):
            p.add_argument("--harbor", action="store_true")
            if cmd == "timeline":
                p.add_argument("--schedule", choices=["immediate", "delayed"], default="delayed")
        elif cmd == "scenario":
            p.add_argument("source", type=Path)
            p.add_argument("--suppress", type=int, required=True)
    args = ap.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_relative_to(HOME.resolve()):
        raise ValueError("refusing to write inside Codex")
    db = connect(out)
    cmd = args.command
    for field in ("experiment", "run"):
        name = getattr(args, field, None)
        if name is not None and (
            not name or Path(name).name != name or name in (".", "..") or (out / name).is_symlink()
        ):
            raise ValueError("use a simple local run name")
    if cmd == "ingest":
        result = ingest(db, args.home.expanduser().resolve())
    elif cmd == "audit":
        from .experiments.audit import audit

        result = audit(db, out, args.runs)
    elif cmd == "atif":
        from .generic import profile_atif

        data = profile_atif(args.source)
        run = out / args.run
        run.mkdir(mode=0o700, exist_ok=False)
        (run / "profile.json").write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
        result = data["counts"]
    elif cmd == "report":
        if any(
            not item or Path(item).name != item or item in (".", "..") or (out / item).is_symlink()
            for item in args.include
        ):
            raise ValueError("use local run names")
        data = report(db, out)
        exp = (
            orjson.loads((out / args.experiment / "results.json").read_bytes())
            if args.experiment
            else None
        )
        (out / "report.md").write_text(markdown(data, exp) + experiments(out, args.include))
        result = data["coverage"]
    elif cmd == "lineage":
        if args.memory:
            try:
                result = memory_lineage(db, args.memory, args.line, args.bullet, args.version)
            except ValueError as exc:
                ap.error(str(exc))
        else:
            if args.line is not None or args.bullet is not None or args.version:
                ap.error("select --memory for snapshot options")
            result = list(lineage(db, args.trace, args.depth))
    else:
        run = out / args.run
        if args.seeds < 1:
            raise ValueError("expected positive seeds")
        if cmd == "edit":
            from .experiments.edit_case import run_edit

            result = run_edit(db, run, args.seeds)
        elif cmd == "timeline":
            from .experiments.timeline import run_timeline

            result = run_timeline(db, run, args.seeds, args.harbor, args.schedule)
        elif cmd == "workspace":
            result = run_local(
                workspaces(db), run, n=args.limit, seeds=args.seeds, budget=args.budget
            )
        else:
            run.mkdir(mode=0o700, exist_ok=False)
            model = LocalChoice(
                instruction="Choose the option that best follows the user's preference."
            )
            if cmd == "preferences":
                cases = list(personal_cases(db))

                def play():
                    rows = evaluate(cases, model, args.seeds)
                    (run / "runs.jsonl").write_bytes(
                        b"".join(orjson.dumps(x) + b"\n" for x in rows)
                    )
                    return rows

                if args.harbor:
                    from .harbor_bridge import run_trial

                    trial = run_trial(run / "harbor", play, verify)
                    result = trial["verifier_result"]["rewards"]
                else:
                    result = verify(play())
                result["cases"] = len(cases)
                result["seeds"] = args.seeds
            else:
                events, answers = load_scenario(args.source)
                prog = compile_stream(events, model)
                pairs = prog.paired(
                    range(args.seeds), suppress=lambda t: t.steps[args.suppress].writes[0]
                )
                result = [
                    {
                        "baseline": grade(x.baseline, answers),
                        "branch": grade(x.branch, answers),
                        "baseline_metrics": x.baseline.metrics,
                        "branch_metrics": x.branch.metrics,
                    }
                    for x in pairs
                ]
            (run / "results.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
    print(orjson.dumps(result, option=orjson.OPT_INDENT_2).decode())
    if cmd == "ingest" and result["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
