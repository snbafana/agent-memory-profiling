"""Inspect a log, then create Harbor tasks from reviewed samples."""

import argparse
import json
import os
from pathlib import Path

from .graph import mermaid, profile
from .ingest import from_atif, read_log
from .tasks import export_harbor, sample


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="python -m profiler")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="profile a memory log or ATIF v2 file")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("out", type=Path)
    inspect.add_argument("--atif", action="store_true")
    inspect.add_argument("--sample", type=int, default=10)
    inspect.add_argument("--seed", type=int, default=0)
    create = commands.add_parser("harbor", help="export reviewed candidates as paired Harbor tasks")
    create.add_argument("source", type=Path)
    create.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "harbor":
        print(export_harbor(json.loads(args.source.read_text()), args.out), "tasks")
        return
    events = list((from_atif if args.atif else read_log)(args.source))
    graph = profile(events)
    candidates = sample(events, args.sample, args.seed)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "profile.json").write_text(json.dumps(graph, indent=2))
    (args.out / "graph.md").write_text("```mermaid\n" + mermaid(graph) + "```\n")
    (args.out / "candidates.json").write_text(json.dumps(candidates, indent=2))
    print(json.dumps(graph["counts"]), len(candidates), "candidates")


if __name__ == "__main__":
    main()
