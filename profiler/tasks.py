"""Replay a stream of memory writes and downstream tasks. Data is never executable."""

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from statistics import mean

import orjson

from .ingest import SUMMARY
from .memory import InMemory
from .replay import Outcome, Replay
from .retrieval import MemoryPolicy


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
    with Path(path).open("rb") as stream:
        return curate(orjson.loads(line) for line in stream if line.strip())


def curate(rows):
    """Freeze a sequence of task records, keeping the answer key out of replay."""
    events = []
    answers = {}
    for row in rows:
        item = dict(row)
        if "answer" in item:
            answers[len(events)] = item.pop("answer")
        for field in ("options", "inputs"):
            if field in item:
                if not isinstance(item[field], (list, tuple)) or not all(
                    isinstance(v, str) for v in item[field]
                ):
                    raise ValueError("expected a list of strings")
                item[field] = tuple(item[field])
        event = Event(**item)
        if event.op not in ("put", "delete", "ask", "merge") or not event.slot:
            raise ValueError("invalid event")
        if event.op == "ask":
            if answers.get(len(events)) not in event.options:
                raise ValueError("expected a label from the task options")
        elif len(events) in answers:
            raise ValueError("only questions can have answers")
        events.append(event)
    if not answers:
        raise ValueError("expected at least one graded question")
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


def compile_stream(
    events, decide, rewrite=None, *, memory: MemoryPolicy | None = None, store=InMemory
):
    """Replay fixed inputs and recompute derived notes. Explicit input slots bypass ranking."""
    events = tuple(events)
    if not events:
        raise ValueError("empty stream")

    def agent(ctx):
        event = events[ctx.step]
        action = {"op": event.op, "step": ctx.step}
        if event.op in ("put", "delete"):
            if memory is not None:
                memory.observe(ctx, event)
            elif event.op == "put":
                ctx.write(event.slot, event.text)
            else:
                ctx.delete(event.slot)
        elif event.op in ("merge", "ask"):
            if event.op == "ask" and memory is not None and not event.inputs:
                recalled = memory.retrieve(ctx, event.text)
                visible = [note.text for note in recalled]
                action["loaded"] = [note.slot for note in recalled]
            else:
                pairs = [(k, v) for k in event.inputs if (v := ctx.read(k)) is not None]
                action["loaded"] = [k for k, _ in pairs]
                visible = [v for _, v in pairs]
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
                if memory is not None:
                    memory.update(ctx, event, answer)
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

    return Replay(agent, advance, max_steps=len(events), store=store)


def grade(trace, answers):
    predictions = {
        i: s.action["prediction"] for i, s in enumerate(trace.steps) if "prediction" in s.action
    }
    if not predictions or predictions.keys() != answers.keys():
        raise ValueError("need a grade for every question")
    return mean(int(predictions[k] == v) for k, v in answers.items())
