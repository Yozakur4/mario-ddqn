import csv
import hashlib
import os
import shutil
import signal
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import main
from test_process_env import FrameGame


def weights(directory):
    return torch.load(directory / "model.pt", map_location="cpu", weights_only=True)


def fingerprints(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in directory.iterdir()}


class FixedGame(FrameGame):
    """每局 18 步，动作同时影响画面和奖励。"""
    actions = 2

    def step(self, action):
        self.max_x += 1
        frame = np.full((84, 84), self.max_x + 50 * action, dtype=np.uint8)
        self.frames = self.frames[1:] + (frame,)
        return self.frames, float(action + 1), self.max_x == 18, False, False


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def train(self, *args, game=FixedGame):
        runs = Path("runs")
        before = set(runs.glob("*-train"))
        argv = ["main.py", "train", "--device", "cpu", *map(str, args)]
        with patch.object(sys, "argv", argv), patch("environment.MarioEnv", game), redirect_stdout(StringIO()):
            main.main()
        output, = set(runs.glob("*-train")) - before
        with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            return output, list(csv.DictReader(stream))

    def test_resume_matches_uninterrupted_training(self):
        snapshot = Path("interrupted")

        class SnapshotGame(FixedGame):
            resets = 0

            def reset(self):
                self.resets += 1
                if self.resets == 3:
                    # 第 2 局刚结束，让原训练继续，保留当时的完整断点供独立恢复。
                    shutil.copytree(next(Path("runs").glob("*-train")), snapshot)
                return super().reset()

        original, rows = self.train("--episodes", 3, "--warmup", 34, "--seed", 17,
                                    "--checkpoint-every", 2, game=SnapshotGame)
        resumed, tail = self.train("--resume", snapshot / "last.pt")
        self.assertEqual([r["episode"] for r in tail], ["3"])
        for key in ("total_steps", "updates", "epsilon", "reward"):
            self.assertEqual(tail[0][key], rows[-1][key], key)
        self.assertGreater(int(tail[0]["updates"]), int(rows[1]["updates"]))
        torch.testing.assert_close(weights(resumed), weights(original), rtol=0, atol=0)

    def test_warm_start_keeps_global_progress_and_refills_replay(self):
        original, rows = self.train("--episodes", 3, "--warmup", 34, "--seed", 17)
        source = Path("weights_only")
        source.mkdir()
        for name in ("model.pt", "metrics.csv", "config.json"):
            shutil.copy2(original / name, source / name)
        before = fingerprints(source)
        output, tail = self.train("--warm-start", source / "model.pt", "--episodes", 2)
        self.assertEqual(fingerprints(source), before)
        self.assertEqual([r["episode"] for r in tail], ["4", "5"])
        self.assertEqual([r["total_steps"] for r in tail], ["72", "90"])
        self.assertLess(float(tail[0]["epsilon"]), float(rows[-1]["epsilon"]))
        # 重新采集满 34 步，再到第 36 步才允许第一次梯度更新。
        updates = int(rows[-1]["updates"])
        self.assertEqual([int(r["updates"]) for r in tail], [updates, updates + 1])
        # 新 Adam 的首步参数改变量至多为学习率，留少量浮点误差。
        torch.testing.assert_close(weights(output), weights(source), rtol=0, atol=0.000251)

    def test_stop_drains_async_lanes_and_keeps_the_target(self):
        class StopGame(FixedGame):
            requested = False

            def step(self, action):
                if self.max_x == 4 and not StopGame.requested:
                    StopGame.requested = True
                    # 调用本次训练注册的处理器，避免向运行测试的终端发送信号。
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                return super().step(action)

        previous = signal.getsignal(signal.SIGINT)
        with patch("main.os.write"):
            paused, rows = self.train("--episodes", 3, "--async-train", "--num-envs", 2,
                                      "--warmup", 40, game=StopGame)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        self.assertEqual([row["episode"] for row in rows], ["1", "2"])
        self.assertEqual(rows[-1]["total_steps"], "36")
        self.assertFalse((paused / "model.pt").exists())
        finished, tail = self.train("--resume", paused / "last.pt")
        self.assertEqual([row["episode"] for row in tail], ["3"])
        self.assertEqual(tail[0]["total_steps"], "54")
        self.assertEqual(tail[0]["updates"], "5")
        self.assertTrue((finished / "model.pt").is_file())


if __name__ == "__main__":
    unittest.main()
