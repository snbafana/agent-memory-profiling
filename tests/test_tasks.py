import pytest

from profiler.retrieval import Memory
from profiler.tasks import compile_stream, curate, grade


def test_labels_are_not_visible_and_earlier_notes_can_backfill():
    events, answers = curate(
        [
            {"op": "put", "slot": "old", "text": "red"},
            {"op": "put", "slot": "new", "text": "blue"},
            {
                "op": "ask",
                "slot": "choice",
                "text": "color?",
                "options": ["red", "blue"],
                "answer": "blue",
            },
        ]
    )

    def predict(query, choices, context, rng):
        assert query == "color?"
        return context, {}

    assert "answer" not in vars(events[-1])
    base = compile_stream(events, predict, memory=Memory("recent", 1)).run()
    branch = base.branch(suppress=base.steps[1].writes[0])
    assert grade(base, answers) == 1 and grade(branch, answers) == 0
    assert base.steps[-1].action["loaded"] == ["new"]
    assert branch.steps[-1].action["loaded"] == ["old"]
    hidden = base.branch(hide=base.steps[-1].reads[-1])
    assert hidden.steps[-1].action["loaded"] == ["old"]


@pytest.mark.parametrize("answer", ["invalid", None])
def test_bad_labels_rejected_before_running(answer):
    with pytest.raises(ValueError, match="label"):
        curate([{"op": "ask", "slot": "q", "text": "?", "options": ["a", "b"], "answer": answer}])
