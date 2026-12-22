"""Run a trusted local replay under Harbor 0.2.0 without importing Harbor in the profiler."""

import json
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

HARBOR_PYTHON = Path.home() / ".local/share/uv/tools/harbor/bin/python"


def _validate(rewards):
    if not isinstance(rewards, dict) or "reward" not in rewards:
        raise ValueError("Expected a flat metrics dict containing 'reward'")
    for key, value in rewards.items():
        if not isinstance(key, str) or not key or type(value) not in (int, float):
            raise ValueError("Expected nonempty metric names and numeric values")
        if not math.isfinite(value):
            raise ValueError("Metrics must be finite")
    return json.dumps(rewards, allow_nan=False)


def run_trial(
    output_dir: str | Path,
    replay: Callable[[], object],
    grade: Callable[[object], dict[str, int | float]] | None = None,
) -> dict:
    """Run replay() once in the agent phase and optionally grade its result in verification.

    Without grade, replay itself must run the evaluation and return the metrics.
    Both callbacks are synchronous and trusted. Only numeric metrics cross the pipe.
    """
    if not callable(replay) or (grade is not None and not callable(grade)):
        raise TypeError("Expected a replay callback and an optional grade callback")
    output = Path(output_dir).expanduser().absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    output = output.resolve()

    with (
        TemporaryDirectory() as home,
        subprocess.Popen(
            [HARBOR_PYTHON, "-IB", Path(__file__).resolve(), output],
            cwd=home,
            env={
                "HOME": home,
                "PATH": "/usr/bin:/bin",
                "LITELLM_MODE": "PRODUCTION",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as process,
    ):
        # A strict exchange prevents retries from replaying a callback. On failure,
        # closing stdin gives Harbor EOF, not the caller's potentially private exception.
        with process.stdin as replies:
            if process.stdout.readline() != "replay\n":
                raise RuntimeError(f"Harbor did not start the agent; see {output}")
            prediction = replay()
            print("done", file=replies, flush=True)
            if process.stdout.readline() != "verify\n":
                raise RuntimeError(f"Harbor did not start verification; see {output}")
            metrics = grade(prediction) if grade is not None else prediction
            print(_validate(metrics), file=replies, flush=True)
        if process.wait() != 0:
            raise RuntimeError(f"Harbor worker failed; see {output}")

    result = json.loads((output / "result.json").read_text())
    if result["exception_info"] or not result["verifier_result"]:
        raise RuntimeError(f"Harbor trial failed; see {output / 'result.json'}")
    return result


if __name__ == "__main__":
    # Only the isolated Harbor interpreter enters here. Reserve stdout for the protocol.
    import asyncio

    protocol = sys.stdout
    sys.stdout = sys.stderr

    def deny_external_io(event, args):
        if event in {
            "socket.connect",
            "socket.getaddrinfo",
            "socket.sendto",
            "socket.sendmsg",
            "subprocess.Popen",
            "os.system",
            "os.posix_spawn",
            "os.exec",
        }:
            raise PermissionError(f"Offline Harbor worker refused {event}")

    sys.addaudithook(deny_external_io)

    import harbor

    if harbor.__version__ != "0.2.0":
        raise RuntimeError("This bridge requires Harbor 0.2.0")

    from harbor import BaseAgent, BaseEnvironment, ExecResult, Trial, TrialConfig

    class ReplayAgent(BaseAgent):
        @staticmethod
        def name():
            return "memory-replay"

        def version(self):
            return "1"

        async def setup(self, environment):
            pass

        async def run(self, instruction, environment, context):
            print("replay", file=protocol, flush=True)
            if input() != "done":
                raise RuntimeError("Replay did not complete")

    class LocalEnvironment(BaseEnvironment):
        is_mounted = True
        supports_gpus = False
        can_disable_internet = True

        @staticmethod
        def type():
            return "memory-local"

        def _validate_definition(self):
            if self.environment_dir != task / "environment":
                raise ValueError("Unexpected task")

        async def start(self, force_build):
            pass

        async def stop(self, delete):
            pass

        async def upload_dir(self, source_dir, target_dir):
            # Harbor stages /tests here. It is already local; never copy or run its contents.
            if source_dir != task / "tests" or target_dir != "/tests":
                raise PermissionError("Unexpected verifier directory")

        async def upload_file(self, *args, **kwargs):
            raise PermissionError("File transfers disabled")

        download_file = download_dir = upload_file

        async def exec(self, command, **kwargs):
            # Implement the verifier's two operations directly. No shell or host chmod.
            if command == "chmod +x /tests/test.sh":
                return ExecResult(return_code=0)
            if command != "/tests/test.sh > /logs/verifier/test-stdout.txt 2>&1":
                raise PermissionError("Unexpected verifier command")
            print("verify", file=protocol, flush=True)
            self.trial_paths.reward_json_path.write_text(input())
            return ExecResult(return_code=0)

    output = Path(sys.argv[1])
    task = output / "memory-replay"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Run the trusted local memory replay.\n")
    (task / "task.toml").write_text("[environment]\nallow_internet = false\n")
    (task / "tests/test.sh").write_text("# Implemented by LocalEnvironment.exec only\nexit 1\n")
    config = TrialConfig(
        trials_dir=output.parent,
        trial_name=output.name,
        task=harbor.TrialTaskConfig(path=task),
        agent=harbor.TrialAgentConfig(import_path="__main__:ReplayAgent"),
        environment=harbor.TrialEnvironmentConfig(import_path="__main__:LocalEnvironment"),
    )
    asyncio.run(Trial(config).run())
