"""One ordered log, three views. An observed dependency isn't causal credit."""

from collections import Counter
from hashlib import sha256


def profile(events):
    heads, versions, previous = {}, {}, {}
    nodes, edges, sessions = {}, [], set()
    counts = Counter()
    for i, event in enumerate(events):
        session, kind = event.session, event.kind
        counts[kind] += 1
        counts[kind + "_tokens"] += event.tokens or 0
        if kind == "prompt":
            continue
        key = (event.store, None if event.store is not None else session, event.slot)
        action = f"a{i}"
        nodes[action] = {
            "session": session,
            "step": event.step,
            "kind": kind,
            "slot": event.slot,
            "store": event.store,
        }
        if session in previous:
            edges.append((previous[session], "next", action))
        previous[session] = action
        content = sha256(event.value.encode()).hexdigest() if event.value is not None else None
        if kind in ("write", "delete"):
            version = event.version or f"v{i}"
            if (key, version) in versions:
                raise ValueError("duplicate version in slot")
            node = f"m{i}"
            nodes[node] = {**nodes[action], "version": version, "hash": content}
            if key in heads:
                edges.append((heads[key], "superseded_by", node))
            edges.append((action, kind, node))
            heads[key] = versions[key, version] = node
            continue
        if kind == "read":
            counts[{True: "hits", False: "misses", None: "unknown"}[event.hit]] += 1
        if event.hit is False:
            continue
        source = versions.get((key, event.version)) if event.version else heads.get(key)
        if not source:
            counts["unresolved"] += 1
            continue
        origin = nodes[source]
        if origin["kind"] == "delete" or (content and origin["hash"] and content != origin["hash"]):
            counts["unresolved"] += 1
            continue
        # Unknown reads do not establish a successful transfer.
        if kind == "read" and event.hit is None and event.version is None and not content:
            continue
        edges.append((source, kind, action))
        if origin["session"] != session and kind in ("read", "load"):
            sessions.add((origin["session"], session))
    return {"counts": dict(counts), "nodes": nodes, "edges": edges, "sessions": sorted(sessions)}


def mermaid(graph, limit=40):
    """Bound the view, not the profile. Use opaque labels for untrusted input."""
    nodes = graph["nodes"]
    ids = {s: f"S{i}" for i, s in enumerate(dict.fromkeys(n["session"] for n in nodes.values()))}
    slots = {}
    lines = ["flowchart LR"]
    shown = set(list(nodes)[-limit:])
    for node, n in nodes.items():
        if node not in shown:
            continue
        key = (n["store"], n["session"] if n["store"] is None else None, n["slot"])
        slot = slots.setdefault(key, len(slots))
        label = (
            f"M{slot} v{node[1:]}"
            if node.startswith("m")
            else f"{ids[n['session']]} step {n['step']} {n['kind']} M{slot}"
        )
        lines.append(f'  {node}["{label}"]')
    for a, label, b in graph["edges"]:
        if a in shown and b in shown:
            lines.append(f"  {a} -->|{label}| {b}")
    return "\n".join(lines) + "\n"
