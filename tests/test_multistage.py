import csv
import json
import os
import signal
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

from mario_ddqn.agent import MarioAgent
from scripts import train_multistage
from tests.test_continuation import FixedGame


class ShortStage(FixedGame):
    def reset(self, *, stage):
        self.stage = stage
        return super().reset()


class MultiStageTaskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def task(self, *options, game=ShortStage):
        parent = Path("runs/multistage")
        before = set(parent.glob("*-train"))
        with patch("mario_ddqn.environment.MarioEnv", game), redirect_stdout(StringIO()):
            train_multistage.main(["--device", "cpu", *map(str, options)])
        dest, = set(parent.glob("*-train")) - before
        return dest

    def test_preview_and_invalid_plans_never_run(self):
        with redirect_stdout(StringIO()) as log:
            train_multistage.main(["--dry-run"])
        self.assertIn("1-1=5000 1-2=5000 1-3=5000 1-4=5000", log.getvalue())
        for args in (["--stages", "2", "2"], ["--stages", "5"], ["--init-weights", "missing.pt"],
                     ["--init-weights", "w.pt", "--resume", "last.pt"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                train_multistage.main(args)
        self.assertFalse(Path("runs").exists())

    def test_transfer_initializes_both_networks_without_old_progress(self):
        source = MarioAgent(2, "cpu").online.state_dict()
        torch.save(source, "weights.pt")
        path = self.task("--init-weights", "weights.pt", "--episodes", 3, "--sampler", "thread",
                         "--stages", 4, 2, "--num-envs", 2)
        state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual((state["steps"], state["updates"], state["episode"]), (54, 0, 3))
        self.assertEqual(len(state["replay"]["actions"]), 54)
        self.assertFalse(state["optimizer"]["state"])
        for k in ("online", "target"):
            torch.testing.assert_close(state[k], source, rtol=0, atol=0)
        with (path / "level_summary.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r["level"], r["episodes"], r["steps"]) for r in rows],
                         [("1-4", "2", "36"), ("1-2", "1", "18")])

    def test_resume_inherits_stage_order_and_completes_remaining_episodes(self):
        class StopGame(ShortStage):
            def reset(self, *, stage):
                if stage == 4:
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                return super().reset(stage=stage)

        with patch("main.os.write"):
            paused = self.task("--stages", 2, 1, 4, 3, "--episodes", 6, "--num-envs", 1,
                               "--sampler", "thread", "--preset", "local", "--warmup", 32,
                               "--checkpoint-every", 2, "--keep-every", 2, game=StopGame)
        saved = torch.load(paused / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(saved["episode"], 3)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            train_multistage.parse_args(["--resume", str(paused), "--stages", "1", "2", "3", "4"])
        resumed = self.task("--resume", paused)
        config = json.loads((resumed / "config.json").read_text())
        self.assertEqual((config["start_episode"], config["target_episode"]), (3, 6))
        self.assertEqual(config["start_updates"], saved["updates"])
        self.assertEqual(config["stages"], [2, 1, 4, 3])
        self.assertTrue((resumed / "episode_000004.pt").exists())
        with (resumed / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r["start_id"], r["level"]) for r in rows],
                         [("4", "1-3"), ("5", "1-2"), ("6", "1-1")])
        self.assertGreater(int(rows[-1]["updates"]), saved["updates"])
