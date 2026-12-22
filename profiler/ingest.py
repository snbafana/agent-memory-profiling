"""Read-only Codex import. The index contains private data; never put it in source control."""

import hashlib
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import orjson
import zstandard as zstd

HOME = Path.home() / ".codex"
OUT = Path.home() / ".local" / "share" / "memory-profiler"
SCHEMA = """
CREATE TABLE IF NOT EXISTS trace(
 id TEXT PRIMARY KEY, source TEXT, stamp TEXT, start REAL, stop REAL, revision TEXT,
 records INTEGER, malformed INTEGER, last_tokens INTEGER, source_hash TEXT);
CREATE TABLE IF NOT EXISTS step(
 trace TEXT REFERENCES trace ON DELETE CASCADE, seq INTEGER, at REAL, turn TEXT,
 kind TEXT, tool TEXT, call TEXT, size INTEGER, digest TEXT, snippet TEXT,
 PRIMARY KEY(trace,seq)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS content(hash TEXT PRIMARY KEY, body BLOB);
CREATE TABLE IF NOT EXISTS access(
 trace TEXT,seq INTEGER, kind TEXT,slot TEXT,hash TEXT REFERENCES content,detail TEXT,
 FOREIGN KEY(trace,seq) REFERENCES step ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS access_trace ON access(trace,seq);
CREATE INDEX IF NOT EXISTS access_slot ON access(slot,hash);
CREATE TABLE IF NOT EXISTS memory(
 slot TEXT, hash TEXT REFERENCES content, observed REAL, generated REAL, producer TEXT,
 uses INTEGER, PRIMARY KEY(slot,observed));
CREATE TABLE IF NOT EXISTS memory_job(
 root TEXT, kind TEXT, job_key TEXT, status TEXT, worker TEXT, started INTEGER,
 finished INTEGER, generated INTEGER, source_updated INTEGER, selected INTEGER,
 PRIMARY KEY(root,kind,job_key));
CREATE TABLE IF NOT EXISTS issue(path TEXT PRIMARY KEY, problem TEXT);
CREATE TABLE IF NOT EXISTS origin(
 trace TEXT PRIMARY KEY REFERENCES trace ON DELETE CASCADE, cwd TEXT,
 native_id TEXT, parent TEXT, fork TEXT, model_provider TEXT);
CREATE VIEW IF NOT EXISTS writes AS
 SELECT * FROM (
  SELECT a.*,s.at,s.turn,s.call,s.tool,row_number() over(
    partition by a.slot,coalesce(s.call,s.digest)
    order by a.kind='file_write' desc,o.native_id=a.trace desc,
      o.fork is null desc,o.parent is null desc,t.start,a.trace,a.seq) AS rank
  FROM access a JOIN step s USING(trace,seq) JOIN origin o USING(trace)
  JOIN trace t ON t.id=a.trace WHERE a.kind IN ('file_write','patch_applied','shell_candidate')
 ) WHERE rank=1;
CREATE VIEW IF NOT EXISTS versions AS
 SELECT slot,observed,hash,producer,generated,
 lag(hash) over(partition by slot order by observed) AS previous FROM memory;
CREATE VIEW IF NOT EXISTS trace_dependencies AS
 SELECT DISTINCT t.id AS writer,a.trace AS reader,a.seq,a.kind,
 t.stop<s.at AS complete_before_read
 FROM access a JOIN trace t ON t.id=substr(a.slot,7)
 JOIN step s ON s.trace=a.trace AND s.seq=a.seq
 WHERE a.kind='cited_trace' AND t.id!=a.trace AND t.start<s.at;
CREATE VIEW IF NOT EXISTS observed_versions AS
 WITH seen AS (SELECT a.slot,a.hash,a.trace,a.seq,s.at,
 lag(a.hash) over(partition by a.slot order by s.at,a.trace,a.seq) previous
 FROM access a JOIN step s USING(trace,seq) WHERE a.kind='injected')
 SELECT * FROM seen WHERE previous IS NOT hash;
"""
CITATION = re.compile(r"<oai-mem-citation>(.*?)</oai-mem-citation>", re.DOTALL)
RANGE = re.compile(r"(?m)^\s*([\w./-]+\.md):(\d+(?:-\d+)?)\|note=")
SUMMARY = re.compile(r"=+ MEMORY_SUMMARY BEGINS =+\s*(.*?)\s*=+ MEMORY_SUMMARY ENDS =+", re.DOTALL)
PATH = re.compile(r"(?:\.codex/|CODEX_HOME[}/]+)(memories(?:_v2)?)/([\w./-]+\.md)\b")
UUID = re.compile(r"[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}", re.IGNORECASE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stamp(t):
    return datetime.fromisoformat(t).timestamp() if t else 0


def connect(out=OUT):
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if out.is_symlink() or out.stat().st_mode & 0o077:
        raise PermissionError("Use a private directory (mode 0700)")
    db = sqlite3.connect(out / "profile.sqlite")
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=wal")
    db.execute("PRAGMA foreign_keys=on")
    db.executescript(SCHEMA)
    return db


def save(db, body):
    key = digest(body)
    db.execute("insert or ignore into content values(?,?)", (key, zstd.compress(body)))
    return key


def get(db, key):
    return zstd.decompress(
        db.execute("select body from content where hash=?", (key,)).fetchone()[0]
    ).decode()


def snapshot(db, home=HOME):
    now = time.time()

    def store(slot, body, when=None, writer=None, uses=None):
        key = save(db, body)
        prev = db.execute(
            "select hash,observed from memory where slot=? order by observed desc limit 1", (slot,)
        ).fetchone()
        if prev and prev[0] == key:
            db.execute(
                "update memory set uses=? where slot=? and observed=?", (uses, slot, prev[1])
            )
        else:
            db.execute(
                "insert into memory values(?,?,?,?,?,?)", (slot, key, now, when, writer, uses)
            )

    for f in (home / "automations").glob("*/memory.md"):
        if (
            f.is_file()
            and not f.is_symlink()
            and not f.parent.is_symlink()
            and not f.parent.parent.is_symlink()
        ):
            store(f.relative_to(home).as_posix(), f.read_bytes())
    for root in ("memories", "memories_v2"):
        db.execute("delete from memory_job where root=?", (root,))
        base = home / root
        if base.is_symlink():
            continue
        for f in sorted(base.rglob("*.md")):
            if f.is_symlink() or any(part.startswith(".") for part in f.relative_to(base).parts):
                continue
            data = f.read_bytes()
            match = re.match(rb"thread_id: ([a-f0-9-]{36})\s+updated_at: (\S+)", data)
            # Updated_at is a source timestamp, not the time this file became available.
            store(f.relative_to(home).as_posix(), data, writer=match[1].decode() if match else None)
        path = home / (root + "_1.sqlite")
        if path.is_file() and not path.is_symlink():
            src = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            try:
                src.execute("begin")
                if src.execute("select 1 from sqlite_master where name='jobs'").fetchone():
                    db.executemany(
                        "insert into memory_job values(?,?,?,?,?,?,?,?,?,?)",
                        src.execute(
                            """select ?,kind,job_key,status,worker_id,started_at,finished_at,
                            generated_at,source_updated_at,selected_for_phase2
                            from jobs left join stage1_outputs on job_key=thread_id
                            where kind in ('memory_stage1','memory_consolidate_global')""",
                            (root,),
                        ),
                    )
                for tid, created, raw, summary, uses in src.execute(
                    "select thread_id,generated_at,raw_memory,rollout_summary,usage_count from stage1_outputs"
                ):
                    for label, body in (("raw", raw), ("summary", summary)):
                        if body:
                            store(f"{root}/stage1/{tid}/{label}", body.encode(), created, tid, uses)
            finally:
                src.close()
    db.commit()


def compressed_lines(f):
    """Check frame boundaries even if a truncated file ends on a valid JSON line."""
    decoder = None
    pending = bytearray()
    while data := f.read(16384):
        while data:
            if decoder is None:
                decoder = zstd.ZstdDecompressor().decompressobj()
            decoded = decoder.decompress(data)
            data = decoder.unused_data
            if decoder.eof:
                decoder = None
            start = 0
            while (stop := decoded.find(b"\n", start)) != -1:
                if pending:
                    pending.extend(decoded[start : stop + 1])
                    yield bytes(pending)
                    pending.clear()
                else:
                    yield decoded[start : stop + 1]
                start = stop + 1
            pending.extend(decoded[start:])
    if decoder is not None:
        raise ValueError("truncated zstd frame")
    if pending:
        yield bytes(pending)


@contextmanager
def lines(path):
    with path.open("rb") as f:
        if path.suffix == ".zst":
            yield compressed_lines(f)
        else:
            yield f


def messages(p):
    return "\n".join(
        x.get("text", "")
        for x in p.get("content", [])
        if isinstance(x, dict) and isinstance(x.get("text"), str)
    )


def prompt(value):
    value = value.strip()
    if value.startswith(
        (
            "<environment_context",
            "# AGENTS.md",
            "<turn_aborted",
            "<subagent_notification",
            "<codex_internal_context",
            "A session you delegated",
            "<heartbeat>",
        )
    ):
        return None
    value = value.partition("[Turn context:")[0].strip()
    if "## My request:" in value:
        value = value.rsplit("## My request:", 1)[-1].strip()
    value = re.sub(r"^(?:\[(?:Right now:|From |On screen|Continued from)[^\]]+\]\s*)+", "", value)
    return value[:1600] or None


SLOT = r"(?:memories(?:_v2)?/[\w./-]+\.md|automations/[\w.-]+/memory\.md)"
DEST = re.compile(
    r"""(?:>>?|(?:^|\s)tee(?:\s+-a)?\s+|\*\*\* (?:Add|Update|Delete) File:)\s*["']?(?:[~/\w.-]*/\.codex/|\$\{?CODEX_HOME\}?/)"""
    + f"({SLOT})"
    + r"""(?=["'\s;]|$)"""
)


def import_one(db, path):
    stat = path.stat()
    key = f"6:{stat.st_size}:{stat.st_mtime_ns}"
    matches = UUID.findall(path.name)
    tid = matches[-1] if matches else path.stem
    prev = db.execute("select stamp,source from trace where id=?", (tid,)).fetchone()
    if prev and prev[0] == key and prev[1] == str(path):
        db.execute("delete from issue where path=?", (str(path),))
        return False
    db.execute("delete from trace where id=?", (tid,))
    db.execute("insert into trace(id,source,stamp) values(?,?,?)", (tid, str(path), key))
    start = stop = bad = seq = 0
    turn = revision = tokens = None
    calls = {}
    patches = {}
    completed = set()
    pending = {}

    def shell(cmd, status):
        if not isinstance(cmd, str) or ".md" not in cmd:
            return
        for slot in sorted(set(DEST.findall(cmd))):
            if ".." not in Path(slot).parts and (call, slot) not in completed:
                record("shell_candidate", slot, note=status)
                completed.add((call, slot))

    checksum = hashlib.sha256()
    steps = []
    accesses = []

    def record(kind, slot, body=None, note=None):
        accesses.append(
            (tid, seq, kind, slot, save(db, body.encode()) if body is not None else None, note)
        )

    with lines(path) as f:
        for seq, line in enumerate(f, 1):
            checksum.update(line)
            try:
                row = orjson.loads(line)
                typ = row["type"]
                p = row["payload"]
                at = stamp(row.get("timestamp"))
                if not isinstance(p, dict):
                    raise TypeError()
            except (KeyError, ValueError, TypeError, AttributeError):
                bad += 1
                continue
            if not start:
                start = at
            stop = max(at, stop)
            kind = p.get("type")
            if typ == "session_meta":
                revision = (p.get("git") or {}).get("commit_hash")
                db.execute(
                    "insert or ignore into origin values(?,?,?,?,?,?)",
                    (
                        tid,
                        p.get("cwd"),
                        p.get("id") or p.get("session_id"),
                        p.get("parent_thread_id"),
                        p.get("forked_from_id"),
                        p.get("model_provider"),
                    ),
                )
                continue
            if typ == "turn_context" or (typ == "event_msg" and kind == "task_started"):
                turn = p.get("turn_id") or turn
                if typ == "turn_context":
                    continue
            if typ == "event_msg" and kind == "token_count":
                info = p.get("info") or {}
                tokens = (info.get("total_token_usage") or {}).get("total_tokens", tokens)
                continue
            if typ == "event_msg" and kind == "item_completed":
                item = p.get("item") or {}
                tool = item.get("type")
                call = item.get("id")
                start_count = len(accesses)
                if tool == "FileChange" and isinstance(item.get("changes"), dict):
                    for target, change in item["changes"].items():
                        slot = target.partition("/.codex/")[2]
                        if not re.fullmatch(SLOT, slot) or ".." in Path(slot).parts:
                            continue
                        op = change.get("type")
                        completed.add((call, slot))
                        if item.get("status") == "completed":
                            record(
                                "file_write",
                                slot,
                                change.get("content") if op == "add" else None,
                                op,
                            )
                        else:
                            record("write_unsuccessful", slot, note=item.get("status"))
                elif tool == "CommandExecution":
                    cmd = item.get("command", "")
                    if isinstance(cmd, list):
                        cmd = " ".join(cmd)
                    shell(cmd, f"{item.get('status')} exit={item.get('exit_code')}")
                if len(accesses) != start_count:
                    steps.append(
                        (tid, seq, at, turn, kind, tool, call, len(line), digest(line), None)
                    )
                continue
            if typ == "event_msg" and kind not in (
                "task_started",
                "task_complete",
                "turn_aborted",
                "user_message",
            ):
                continue
            if typ not in ("event_msg", "response_item", "compacted"):
                continue
            tool = call = snippet = None
            if typ == "compacted":
                kind = "compacted"
            elif kind == "message":
                kind = p.get("role", "message")
                if kind == "user":
                    snippet = prompt(messages(p))
                if kind in ("developer", "system", "assistant"):
                    value = messages(p)
                    if kind != "assistant":
                        for part in SUMMARY.findall(value):
                            record(
                                "injected",
                                "context/memory_summary",
                                part,
                                "partial" if "tokens truncated" in part else "as-logged",
                            )
                    else:
                        for block in CITATION.findall(value):
                            for name, span in RANGE.findall(block):
                                record("citation", "memories/" + name, None, span)
                            for uid in set(UUID.findall(block)):
                                record("cited_trace", "trace/" + uid)
            elif kind == "user_message":
                # Keep a bounded query for retrieval experiments. Never run a captured command.
                snippet = (p.get("message") or "")[:1600]
            elif kind in ("function_call", "custom_tool_call", "local_shell_call"):
                tool = p.get("name") or kind
                call = p.get("call_id") or p.get("id")
                arg = p.get("arguments") or p.get("input") or ""
                if tool in ("exec_command", "shell_command", "shell") and isinstance(arg, str):
                    try:
                        spec = orjson.loads(arg)
                        cmd = spec.get("cmd", spec.get("command", ""))
                        if isinstance(cmd, list):
                            cmd = " ".join(cmd)
                    except (ValueError, AttributeError):
                        cmd = arg
                    if call and isinstance(cmd, str) and ".md" in cmd and DEST.search(cmd):
                        pending[call] = cmd
                    if (
                        isinstance(cmd, str)
                        and len(cmd) < 4096
                        and not re.search(r"[\n;]|>>?|&&|[|][|]", cmd)
                    ):
                        names = {"/".join(pair) for pair in PATH.findall(cmd)}
                        if names and re.match(r"^\s*(cat|head|tail|rg|grep|sed|nl|awk|wc)\s", cmd):
                            calls[call] = (names, cmd)
                            for name in names:
                                record("read_attempt", name, None, cmd.split()[0])
                if tool == "apply_patch" and isinstance(arg, str):
                    for op, spec in re.findall(r"(?m)^\*\*\* (Update|Add|Delete) File: (.*)$", arg):
                        for pair in PATH.findall(spec):
                            name = "/".join(pair)
                            record("write_attempt", name, None, op)
                            if call:
                                patches.setdefault(call, []).append((name, op))
            elif kind in ("function_call_output", "custom_tool_call_output"):
                call = p.get("call_id")
                if call in pending:
                    out = str(p.get("output", ""))
                    code = re.search(r"Process exited with code (-?\d+)", out)
                    shell(pending.pop(call), "exit=" + code[1] if code else "exit unknown")

                if call in patches:
                    out = p.get("output")
                    if (
                        isinstance(out, str)
                        and out.startswith("Exit code: 0")
                        and "Success. Updated" in out
                    ):
                        for name, op in patches.pop(call):
                            if (call, name) not in completed:
                                record("patch_applied", name, note=op)
                if call in calls:
                    names, cmd = calls.pop(call)
                    value = p.get("output", "")
                    if isinstance(value, str):
                        result = value.partition("Output:\n")[2]
                        ok = "Process exited with code 0" in value
                        for name in names:
                            record(
                                "read_result" if ok and result.strip() else "empty_or_unknown",
                                name,
                                result if len(names) == 1 and ok else None,
                                cmd.split()[0],
                            )
            elif kind == "reasoning":
                continue
            steps.append(
                (tid, seq, at, turn, kind or typ, tool, call, len(line), digest(line), snippet)
            )
    if not seq:
        raise ValueError("empty file")
    if bad:
        raise ValueError("malformed records")
    db.executemany("insert into step values(?,?,?,?,?,?,?,?,?,?)", steps)
    db.executemany("insert into access values(?,?,?,?,?,?)", accesses)
    db.execute(
        "update trace set start=?,stop=?,revision=?,records=?,malformed=?,last_tokens=?,source_hash=? where id=?",
        (start, stop, revision, seq, bad, tokens, checksum.hexdigest(), tid),
    )
    db.execute("delete from issue where path=?", (str(path),))
    return True


def ingest(db, home=HOME, limit=None):
    if not (home / "sessions").is_dir() and not (home / "archived_sessions").is_dir():
        raise ValueError("no Codex session directories")
    snapshot(db, home)
    paths = sorted(
        (
            p
            for root in ["sessions", "archived_sessions"]
            for p in (home / root).rglob("rollout-*.jsonl*")
            if p.name.endswith((".jsonl", ".jsonl.zst")) and not p.is_symlink()
        ),
        key=lambda p: p.stat().st_size,
    )
    count = 0
    for i, path in enumerate(paths[:limit], 1):
        try:
            with db:
                count += import_one(db, path)
        except (OSError, ValueError, TypeError, zstd.ZstdError, sqlite3.IntegrityError) as e:
            with db:
                db.execute("delete from trace where source=?", (str(path),))
                db.execute(
                    "insert or replace into issue values(?,?)", (str(path), type(e).__name__)
                )
        if i % 500 == 0:
            print("Scanned", i, flush=True)
    if limit is None:
        # Only discard this importer's missing entries, never the source files.
        current = {str(p) for p in paths}
        with db:
            for table, column in (("trace", "source"), ("issue", "path")):
                known = db.execute(f"select {column} from {table}").fetchall()
                for (path,) in known:
                    if path not in current and Path(path).is_relative_to(home):
                        db.execute(f"delete from {table} where {column}=?", (path,))
    return {
        "scanned": len(paths[:limit]),
        "changed": count,
        "issues": db.execute("select count(*) from issue").fetchone()[0],
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--home", type=Path, default=HOME)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    os.umask(0o077)
    print(ingest(connect(args.out), args.home, args.limit))
