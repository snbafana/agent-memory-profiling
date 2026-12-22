"""Exercise the installed Harbor trial and verifier using only synthetic memory."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.harbor_bridge import HARBOR_PYTHON, _validate, run_trial
from profiler.replay import Outcome, Replay


class ContractTest(unittest.TestCase):
    def test_bad_metrics(self):
        for metrics in (
            {},
            {"reward": True},
            {"reward": 1, "extra": float("inf")},
            {"reward": float("nan")},
            {"reward": {"value": 1}},
            {"reward": 0, 5: 1},
        ):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                _validate(metrics)

    def test_reject_precomputed_results_and_reused_output(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(TypeError):
                run_trial(Path(root) / "trial", {"reward": 1})
            with self.assertRaises(FileExistsError):
                run_trial(root, lambda: self.fail("reused a trial directory"))


@unittest.skipUnless(HARBOR_PYTHON.is_file(), "requires the local Harbor 0.2.0 tool")
class HarborTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "trial with spaces"

    def assert_private(self, marker):
        for path in self.out.rglob("*"):
            if path.is_file():
                self.assertNotIn(marker.encode(), path.read_bytes(), str(path))

    def test_replay_then_grade_inside_verifier(self):
        marker = "synthetic-lake-42"
        calls = []

        def agent(ctx):
            if ctx.step == 0:
                ctx.write("location", marker)
                return "stored"
            return ctx.read("location")

        def task(env, action, rng):
            return Outcome(done=action != "stored")

        def replay():
            calls.append("replay")
            self.assertTrue((self.out / "config.json").exists())
            self.assertFalse((self.out / "verifier/test-stdout.txt").exists())
            return Replay(agent, task).run()

        def grade(trace):
            calls.append("grade")
            self.assertTrue((self.out / "verifier/test-stdout.txt").exists())
            self.assertFalse((self.out / "verifier/reward.json").exists())
            branch = trace.branch(suppress=trace.steps[0].writes[0])
            return {
                "reward": int(trace.steps[-1].action == marker),
                "without_write": int(branch.steps[-1].action == marker),
                "hits": trace.metrics["hits"],
            }

        result = run_trial(self.out, replay, grade)
        self.assertEqual(calls, ["replay", "grade"])
        self.assertEqual(result, json.loads((self.out / "result.json").read_text()))
        self.assertIsNone(result["exception_info"])
        self.assertIsNone(result["agent_info"]["model_info"])
        self.assertEqual(result["agent_info"]["name"], "memory-replay")
        self.assertLessEqual(
            result["agent_execution"]["finished_at"], result["verifier"]["started_at"]
        )
        expected = {"reward": 1, "without_write": 0, "hits": 1}
        self.assertEqual(result["verifier_result"]["rewards"], expected)
        self.assertEqual(json.loads((self.out / "verifier/reward.json").read_text()), expected)
        self.assert_private(marker)

    def test_graded_callback_zero_is_a_valid_reward(self):
        def replay():
            def task(env, action, rng):
                return Outcome(done=True, score=int(action == "blue"), cost=0.25)

            trace = Replay(lambda ctx: ctx.read("color"), task).run()
            return {"reward": trace.score, "cost": trace.cost}

        result = run_trial(self.out, replay)
        self.assertEqual(result["verifier_result"]["rewards"], {"reward": 0, "cost": 0.25})

    def test_replay_failure_skips_verification(self):
        def fail():
            raise LookupError("synthetic-private-error")

        with self.assertRaisesRegex(LookupError, "synthetic-private-error"):
            run_trial(self.out, fail, lambda _: self.fail("unexpected grade"))
        result = json.loads((self.out / "result.json").read_text())
        self.assertIsNotNone(result["exception_info"])
        self.assertIsNone(result["verifier"])
        self.assert_private("synthetic-private-error")

    def test_invalid_grade_fails_verification_without_reward(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            run_trial(self.out, lambda: 12, lambda _: {"reward": float("nan")})
        result = json.loads((self.out / "result.json").read_text())
        self.assertIsNotNone(result["verifier"])
        self.assertIsNotNone(result["exception_info"])
        self.assertIsNone(result["verifier_result"])
        self.assertFalse((self.out / "verifier/reward.json").exists())
