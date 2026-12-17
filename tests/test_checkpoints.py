import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from mario_ddqn.agent import MarioAgent
from mario_ddqn.checkpoints import atomic_save, restore_agent, save_checkpoint
from main import parse_args


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def parse(self, *options):
        with patch("sys.argv", ["main.py", "train", *map(str, options)]):
            return parse_args()

    def test_old_tutorial_run_continues_decay_and_refills_replay(self):
        config = dict(preset="tutorial", episodes=40_000, seed=42, sampler="process",
                      async_train=True, num_envs=12, warmup_steps=10_000)
        (self.path / "config.json").write_text(json.dumps(config))
        (self.path / "metrics.csv").write_text(
            "episode,total_steps,updates,epsilon\n40000,7727805,2572602,0.144865\n")
        model = self.path / "model.pt"
        source = MarioAgent(2, "cpu", tutorial=True)
        torch.save(source.online.state_dict(), model)
        args = self.parse("--warm-start", model, "--episodes", 20_000)
        self.assertEqual((args.start_episode, args.target_episode), (40_000, 60_000))
        self.assertEqual((args.num_envs, args.sampler, args.async_train), (12, "process", True))
        self.assertEqual(args.preset, "tutorial")
        agent = MarioAgent(2, "cpu", tutorial=True)
        restore_agent(agent, args.initial)
        self.assertEqual((agent.steps, agent.updates), (7_727_805, 2_572_602))
        self.assertEqual(args.warmup_until, 7_737_805)
        self.assertAlmostEqual(agent.epsilon(args.warmup), 0.144865, places=6)
        self.assertFalse(agent.optimizer.state)
        self.assertEqual(len(agent.memory), 0)
        for network in (agent.online, agent.target):
            torch.testing.assert_close(network.state_dict(), source.online.state_dict())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--resume", model)
        (self.path / "metrics.csv").write_text(
            "episode,total_steps,updates\n39901,7727805,2572602\n")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--warm-start", model)

    def test_resume_restores_rng_and_remaining_warmup_without_extending_target(self):
        agent = MarioAgent(2, "cpu")
        agent.steps = 123
        with torch.no_grad():
            agent.target[-1].bias.fill_(42)
        config = dict(preset="local", seed=17, warmup_steps=30, warmup_until=130,
                      target_episode=70, num_envs=1, async_train=False, sampler="thread",
                      checkpoint_every=10)
        path = self.path / "last.pt"
        save_checkpoint(agent, path, config, 44)
        expected = (random.random(), np.random.random(), torch.rand(1))
        args = self.parse("--resume", path)
        self.assertEqual((args.start_episode, args.episodes, args.target_episode), (44, 26, 70))
        self.assertEqual((args.warmup, args.warmup_until, args.seed), (30, 130, 17))
        restored = MarioAgent(2, "cpu")
        restore_agent(restored, args.initial)
        self.assertEqual(expected, (random.random(), np.random.random(), torch.rand(1)))
        torch.testing.assert_close(agent.target.state_dict(), restored.target.state_dict())
        self.assertEqual(restored.steps, 123)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--resume", path, "--episodes", 20_000)

    def test_interrupted_write_leaves_previous_checkpoint_intact(self):
        path = self.path / "last.pt"
        atomic_save({"episode": 8}, path)
        with patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            atomic_save({"episode": 9}, path)
        self.assertEqual(torch.load(path, weights_only=True)["episode"], 8)
        self.assertEqual(list(self.path.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
