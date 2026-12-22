"""Local Codex rollout -> ATIF v2 trajectories, and ATIF v2 -> profiling rows.

Run python -m profiler.atif_io SOURCE DEST. Only counts go to stdout. DEST
is private. With --include-raw, besides the SDK projection, one local.memory-profiler.codex
extension per nonblank line retains the original JSON (data.record), 1-based
line and emitted event_ids. Empty event_ids means source-only, including
mirrored messages, unchanged context and unknown events. No blob resolution,
tool execution or network access. Treat the export as sensitive as the input.
"""

import argparse
import gzip
import io
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

import atif
import orjson
import zstandard as zstd
from atif.adapters.codex.envelope import extract_codex_message_parts
from atif.adapters.codex.events import resolve_codex_ids
from atif.adapters.codex.norm import normalize_codex_records
from atif.adapters.codex.translator import CodexTranslator
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument, EventRecord

# The SDK consolidates a whole document in memory. Cap decoded input before
# parsing, plus record count for small but object-heavy records.
_MAX_ROLLOUT = 16 << 20
_MAX_ATIF = 64 << 20
_MAX_RECORDS = 50_000
_NAMESPACE = "local.memory-profiler.codex"


class TraceError(ValueError):
    """A refusal safe to show without revealing paths, identifiers or content."""


def _unzstd(stream: BinaryIO, limit: int) -> bytes:
    # stream_reader accepts truncated final frames. Require EOF for every
    # frame, including when a frame happens to end on a JSON line boundary.
    out = bytearray()
    decoder = None
    while chunk := stream.read(256):
        # Small input chunks also bound expansion of contiguous RLE blocks.
        while chunk:
            if decoder is None:
                decoder = zstd.ZstdDecompressor(max_window_size=_MAX_ATIF).decompressobj()
            out.extend(decoder.decompress(chunk))
            if len(out) > limit:
                raise TraceError("decoded size limit exceeded")
            chunk = decoder.unused_data
            if decoder.eof:
                decoder = None
    if decoder is not None or not out:
        raise TraceError("empty or truncated zstd stream")
    return bytes(out)


def _read(path: Path, limit: int) -> bytes:
    if not path.is_file() or path.stat().st_size > limit:
        raise TraceError("expected a regular file within the size limit")
    with path.open("rb") as stream:
        if path.suffix == ".zst":
            return _unzstd(stream, limit)
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=stream) as gz:
                data = gz.read(limit + 1)
        else:
            data = stream.read(limit + 1)
    if len(data) > limit:
        raise TraceError("decoded size limit exceeded")
    return data


def _rollout(data: bytes) -> tuple[list[int], list[dict]]:
    lines, rows = [], []
    for n, line in enumerate(io.BytesIO(data), 1):
        if not line.strip():
            continue
        if len(rows) >= _MAX_RECORDS:
            raise TraceError("rollout record limit exceeded")
        try:
            row = orjson.loads(line)
        except orjson.JSONDecodeError:
            raise TraceError(f"invalid JSON at line {n}") from None
        if not isinstance(row, dict) or not isinstance(row.get("type"), str):
            raise TraceError(f"invalid rollout record at line {n}")
        payload = row.get("payload")
        if not isinstance(payload, dict) or (
            row["type"] in ("event_msg", "response_item")
            and not isinstance(payload.get("type"), str)
        ):
            raise TraceError(f"invalid rollout payload at line {n}")
        rows.append(row)
        lines.append(n)
    if not any(
        r["type"] in {"session_meta", "turn_context", "event_msg", "response_item", "compacted"}
        for r in rows
    ):
        raise TraceError("empty or unrecognized Codex rollout")
    return lines, rows


def _translate(rows: list[dict], lines: list[int], name: str):
    records, _ = normalize_codex_records(rows)
    if len(records) != len(rows):
        raise TraceError("Codex normalization changed record count")
    sid, tid, _ = resolve_codex_ids(
        records, session_id="", trajectory_id="", filename=name, raw_data=rows
    )
    translator = CodexTranslator(session_id=sid, trajectory_id=tid)
    # The SDK's global has_response_item_messages switch also discards
    # unique legacy messages in mixed logs. Match exact mirrors one for one.
    mirrors = Counter()
    context = set()
    for _, kind, payload in records:
        if kind == "response_item" and payload["type"] == "message":
            role = payload.get("role")
            parts = extract_codex_message_parts(payload.get("content"), role)
            text = "".join(p.get("text", "") for p in parts)
            if role in ("developer", "system"):
                context.add(text.strip())
            elif role in ("assistant", "user"):
                mirrors["agent_message" if role == "assistant" else "user_message", text] += 1

    event_ids = []
    findings = []

    def events() -> Iterator[EventRecord]:
        for line, (ts, kind, payload) in zip(lines, records, strict=True):
            ids = []
            event_ids.append(ids)
            if kind == "event_msg" and payload["type"] in ("user_message", "agent_message"):
                key = (payload["type"], payload.get("message") or payload.get("text"))
                if mirrors[key]:
                    mirrors[key] -= 1
                    continue
            emitted = translator.feed_record(ts, kind, payload)
            if kind in ("session_meta", "turn_context"):
                # The SDK selects only the first nonempty instruction field.
                # Surface additional captured memory without replaying context.
                context.add(translator.extras.get("system_instructions", ""))
                for key in (
                    "instructions",
                    "developer_instructions",
                    "user_instructions",
                    "memory_summary",
                ):
                    value = payload.get(key)
                    if isinstance(value, dict):
                        value = value.get("text")
                    if not isinstance(value, str) or value.strip() in context:
                        continue
                    if key == "memory_summary" or "MEMORY_SUMMARY BEGINS" in value:
                        context.add(value.strip())
                        emitted.extend(
                            translator.feed_record(
                                ts,
                                "response_item",
                                {
                                    "type": "message",
                                    "role": "developer",
                                    "content": value,
                                },
                            )
                        )
            for event in emitted:
                body = event["event"]
                ids.append(body["event_id"])
                # Source attribution also prevents ATIF folding distinct
                # adjacent messages into one undelimited text fragment.
                for part in body.get("step", {}).get("content", []):
                    part.setdefault("extensions", {})[_NAMESPACE] = {"line": line}
                yield EventRecord.model_validate(event)
        for event in translator.finalize():
            event_ids[-1].append(event["event"]["event_id"])
            yield EventRecord.model_validate(event)

    doc = atif.consolidate(events(), on_finding=findings.append)
    if not doc.trajectories or any(f.severity == atif.Severity.ERROR for f in findings):
        raise TraceError("Codex consolidation failed")
    return doc, event_ids, findings


def _validate(data: bytes) -> int:
    findings = atif.validate_bytes(data)
    errors = sum(f.severity == atif.Severity.ERROR for f in findings)
    if errors:
        raise TraceError(f"ATIF validation failed ({errors} errors)")
    return sum(f.severity == atif.Severity.WARNING for f in findings)


def _encode(doc, data: bytes, lines: list[int], event_ids: list[list[str]]) -> bytes:
    out = io.BytesIO()

    def write(record: bytes):
        if out.tell() + len(record) + 1 > _MAX_ATIF:
            raise TraceError("ATIF output size limit exceeded")
        out.write(record)
        out.write(b"\n")

    for record in doc.to_records():
        write(atif.dump_record(record))
    # Embed already parsed lines verbatim, including nulls and large numbers.
    raw_lines = (line.strip() for line in io.BytesIO(data) if line.strip())
    for line, ids, raw in zip(lines, event_ids, raw_lines, strict=True):
        write(
            orjson.dumps(
                {
                    "type": "extension",
                    "extension": {
                        "namespace": _NAMESPACE,
                        "data": {"line": line, "event_ids": ids, "record": orjson.Fragment(raw)},
                    },
                }
            )
        )
    return out.getvalue()


def export_trace(source: Path, dest: Path, *, include_raw=False) -> dict[str, int]:
    """Atomically export one .jsonl[.zst] rollout to NDJSON (zstd for .zst).

    Refuse inputs over 16 MiB decoded or 50,000 records and outputs over
    64 MiB. TraceError leaves the destination untouched. Counts distinguish
    source records, SDK events, consolidated steps/actions and diagnostics.
    """
    if not source.name.endswith((".jsonl", ".jsonl.zst")):
        raise TraceError("expected .jsonl or .jsonl.zst")
    try:
        target = dest.resolve()
        if target.is_relative_to((Path.home() / ".codex").resolve()):
            raise TraceError("refusing destination inside Codex storage")
        if dest.is_symlink() or (dest.exists() and dest.samefile(source)):
            raise TraceError("refusing symlink or source overwrite")
        data = _read(source, _MAX_ROLLOUT)
        lines, rows = _rollout(data)
        doc, ids, findings = _translate(rows, lines, source.name)
        encoded = _encode(doc, data, lines, ids) if include_raw else _encode(doc, b"", [], [])
        warnings = _validate(encoded)
        counts = {
            "records": len(rows),
            "source_only": ids.count([]),
            "events": sum(map(len, ids)),
            "trajectories": len(doc.trajectories),
            "steps": sum(len(t.steps) for t in doc.trajectories),
            "actions": sum(len(s.actions) for t in doc.trajectories for s in t.steps),
            "warnings": warnings + sum(f.severity == atif.Severity.WARNING for f in findings),
        }
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix == ".zst":
            encoded = zstd.ZstdCompressor(write_checksum=True).compress(encoded)
        elif dest.suffix == ".gz":
            encoded = gzip.compress(encoded, mtime=0)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as tmp:
            tmp.write(encoded)
            tmp.close()
            Path(tmp.name).replace(dest)
        return counts
    except TraceError:
        raise
    except Exception:  # noqa: BLE001
        # SDK/Pydantic and OS exceptions may quote private input or paths.
        raise TraceError("could not read, convert or write trace") from None


def _load(source: Path) -> AtifTrajectoriesDocument:
    data = _read(source, _MAX_ATIF)
    if data.count(b"\n") > 3 * _MAX_RECORDS:
        raise TraceError("ATIF record limit exceeded")
    _validate(data)
    findings = []
    doc = atif.loads(data, unknown="error", on_finding=findings.append)
    if isinstance(doc, AtifEventsDocument):
        doc = atif.consolidate(doc, on_finding=findings.append)
    if not isinstance(doc, AtifTrajectoriesDocument) or not doc.trajectories:
        raise TraceError("expected ATIF v2 events or trajectories")
    if any(f.severity == atif.Severity.ERROR for f in findings):
        raise TraceError("ATIF decoding or consolidation failed")
    return doc


def _part(part, context: dict, *, output: bool = False):
    if part.text is not None:
        yield dict(context, kind="output" if output else "text", text=part.text)
    if part.reasoning and part.reasoning.text is not None:
        yield dict(context, kind="reasoning", text=part.reasoning.text)
    if part.data is not None:
        yield dict(context, kind="data", text=orjson.dumps(part.data).decode())
    if part.source:
        yield dict(context, kind="media", text="", media=part.source.model_dump(exclude_none=True))


def _action(action, context: dict):
    context = dict(context, action_id=action.action_id, name=action.name)
    yield dict(
        context,
        kind="action",
        text=action.name,
        arguments=action.arguments,
        canonical=action.canonical.model_dump(exclude_none=True) if action.canonical else None,
        errored=action.errored,
    )
    for part in action.output:
        yield from _part(part, context, output=True)
    if action.error and action.error.message:
        yield dict(context, kind="error", text=action.error.message)


def iter_trace(source: Path) -> Iterator[dict[str, Any]]:
    """Yield private, inert profiling rows from ATIF v2 events or trajectories.

    Input: NDJSON, optionally .zst or .gz, up to 64 MiB decoded. Validate
    and consolidate before yielding. Order is trajectory then stored step
    then content order, not wall time. Delta prefixes aren't replayed.
    Actions occur once at their first reference (unreferenced ones follow
    content), immediately followed by their outputs, not completion order.

    Each dict has session_id, trajectory_id, step_id, source, kind, text.
    Step-less agent instructions use step_id=None and source=system. Kinds:
    text, reasoning, action, output, data (JSON), media (reference only),
    citation, compaction, error. Action and result rows add action_id/name;
    actions also have arguments, canonical and errored. Step-level memory
    events can be supplied as local.memory-profiler/accesses. Never execute row values.
    """
    try:
        doc = _load(source)
    except TraceError:
        raise
    except Exception:  # noqa: BLE001 - never include an SDK excerpt in diagnostics
        raise TraceError("could not read ATIF trace") from None
    for traj in doc.trajectories:
        base = {"session_id": traj.session_id, "trajectory_id": traj.trajectory_id}
        instructions = traj.trajectory.agent.system_instructions
        if instructions:
            yield dict(base, step_id=None, source="system", kind="text", text=instructions)
        for step in traj.steps:
            ctx = dict(base, step_id=step.step_id, source=step.source)
            ext = (step.extensions or {}).get("local.memory-profiler", {})
            for item in ext.get("accesses", []):
                yield dict(ctx, kind="memory", access=item, text="")
            pending = {a.action_id: a for a in step.actions}
            for part in step.content:
                if part.action_id in pending:
                    yield from _action(pending.pop(part.action_id), ctx)
                yield from _part(part, ctx)
            for action in pending.values():
                yield from _action(action, ctx)
            for citation in step.citations:
                yield dict(
                    ctx,
                    kind="citation",
                    text=citation.cited_text or "",
                    uri=citation.uri,
                    title=citation.title,
                )
            # The Codex adapter also puts these two fields in content.
            for kind, text in (
                ("compaction", step.compaction and step.compaction.summary),
                ("error", step.error and step.error.message),
            ):
                if text and text != step.message_text:
                    yield dict(ctx, kind=kind, text=text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a local Codex rollout to ATIF v2")
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--include-raw",
        action="store_true",
        help="Also embed all original records, including content absent from ATIF",
    )
    args = parser.parse_args()
    try:
        print(
            orjson.dumps(
                export_trace(args.source, args.dest, include_raw=args.include_raw)
            ).decode()
        )
    except TraceError as exc:
        parser.exit(1, f"Export failed: {exc}\n")
