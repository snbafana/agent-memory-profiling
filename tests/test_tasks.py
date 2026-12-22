import json
import subprocess
from pathlib import Path

import pytest

from profiler.ingest import Event, read_log
from profiler.tasks import export_harbor, sample


def test_sampling_uses_only_prior_loads_in_this_session():
    rows = [
        Event("a", 0, "load", "k", "old"),
        Event("b", 1, "load", "k", "other"),
        Event("a", 2, "prompt", value="question"),
        Event("a", 3, "load", "k", "new"),
    ]
    assert sample(rows)[0]["context"] == ["old"]
    assert sample(rows * 40, 3, 7) == sample(iter(rows * 40), 3, 7)
    assert len(sample(rows * 40, 3, 7)) == 3


def test_pair_and_verifier(tmp_path):
    candidates = sample(read_log(Path(__file__).parents[1] / "examples/demo.ndjson"))
    out = tmp_path / "pairs"
    with pytest.raises(ValueError, match="approved"):
        export_harbor(candidates, out)
    candidates[0].update(approved=True, answer="8080")
    assert export_harbor(candidates, out) == 2
    a, b = sorted(out.iterdir())
    assert (a / "instruction.md").read_text() == (b / "instruction.md").read_text()
    assert (a / "environment/notes.txt").is_file()
    assert not (b / "environment/notes.txt").exists()
    assert json.loads((b / "tests/expected.json").read_text()) == "8080"
    assert "8080" not in (a / "instruction.md").read_text()

    # Remap the container paths to an isolated directory, keeping the verifier intact.
    def run(script):
        source = (a / script).read_text()
        for path in ["/work/", "/tests/", "/logs/verifier/"]:
            source = source.replace(path, "./")
        subprocess.run(["sh", "-ec", source], cwd=a / "tests", check=True)

    run("tests/test.sh")
    assert (a / "tests/reward.txt").read_text() == "0"
    run("solution/solve.sh")
    run("tests/test.sh")
    assert (a / "tests/reward.txt").read_text() == "1"
    with pytest.raises(FileExistsError):
        export_harbor(candidates, out)
