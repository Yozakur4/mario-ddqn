import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from mario_ddqn.agent import MarioAgent
from main import parse_args, run_episodes
from tests.test_parallel import ShortGame


class PipelineTest(unittest.TestCase):
    def test_real_optimizer_step_and_target_sync_on_available_device(self):
        class ImageGame:
            def reset(self):
                self.max_x = 0
                return np.zeros((4, 84, 84), dtype=np.uint8)

            def step(self, action):
                self.max_x += 1
                state = np.full((4, 84, 84), self.max_x, dtype=np.uint8)
                return state, 2.0, self.max_x == 4, False, False

        # 在训练服务器运行单测时还会覆盖 CUDA 传输和延迟读取损失。
        device = "cuda" if torch.cuda.is_available() else "cpu"
        agent = MarioAgent(2, device, batch_size=2, tutorial=True)
        agent.tutorial_sync_steps = 4
        agent.epsilon = lambda *args: 0.0
        initial_bias = agent.online[-1].bias.detach().clone()
        args = SimpleNamespace(mode="train", episodes=1, warmup=2, async_train=True)
        rows = list(run_episodes([ImageGame()], agent, args, Path("out")))
        self.assertEqual(rows[0]["total_steps"], 4)
        self.assertEqual(rows[0]["updates"], 1)
        self.assertGreater(rows[0]["loss"], 0)
        self.assertGreater(rows[0]["updates_per_second"], 0)
        self.assertFalse(torch.equal(initial_bias, agent.online[-1].bias))
        torch.testing.assert_close(agent.target[-1].bias, agent.online[-1].bias)

    def test_async_is_opt_in_and_uses_twelve_environments_by_default(self):
        with patch.object(sys, "argv", ["main.py", "train"]):
            args = parse_args()
            self.assertFalse(args.async_train)
            self.assertEqual(args.num_envs, 1)
        with patch.object(sys, "argv", ["main.py", "train", "--async-train"]):
            self.assertEqual(parse_args().num_envs, 12)

    def test_next_round_overlaps_learning_and_only_one_round_can_run_ahead(self):
        # 两方都等到对方进入，串行执行会超时。
        learning = threading.Event()
        collecting = threading.Event()
        learned = []
        test = self

        class Game(ShortGame):
            def step(self, action):
                if self.max_x == 1:
                    collecting.set()
                    test.assertTrue(learning.wait(3), "第 2 步未与学习重叠")
                if self.max_x >= 2:
                    test.assertGreaterEqual(len(learned), self.max_x - 1)
                return super().step(action)

        agent = MarioAgent(2, "cpu")
        agent.act_batch = Mock(return_value=[0])

        def learn(warmup):
            if agent.steps == 1:
                learning.set()
                self.assertTrue(collecting.wait(3), "学习期间没有采样下一轮")
            learned.append(agent.steps)

        agent.learn = learn
        args = SimpleNamespace(mode="train", episodes=1, async_train=True, warmup=10)
        rows = list(run_episodes([Game(4, threading.Barrier(1))], agent, args, Path("out")))
        self.assertEqual(learned, [1, 2, 3, 4])
        self.assertEqual(rows[0]["total_steps"], 4)

    def test_async_keeps_exact_schedule_and_terminal_metrics_after_reset(self):
        barrier = threading.Barrier(2)
        envs = [ShortGame(2, barrier), ShortGame(3, barrier)]
        args = SimpleNamespace(mode="train", episodes=3, warmup=2, async_train=True)
        agent = MarioAgent(2, "cpu", tutorial=True)
        agent.tutorial_save_steps = 3
        agent.act_batch = Mock(side_effect=lambda states, eps: [0] * len(states))
        saves = []

        def learn(warmup):
            self.assertEqual(len(agent.memory), agent.steps)
            if agent.steps % 3 == 0:
                agent.updates += 1
                return torch.tensor(float(agent.steps))

        agent.learn = learn
        with patch("main.save_weights", side_effect=lambda a, p: saves.append(a.steps)):
            rows = list(run_episodes(envs, agent, args, Path("out")))
        self.assertEqual(saves, [3, 6])
        self.assertEqual([r["total_steps"] for r in rows], [3, 6, 7])
        self.assertEqual([r["max_x"] for r in rows], [2, 3, 2])
        self.assertEqual([r["loss"] for r in rows], [3., 4.5, 6.])
        self.assertEqual([r["updates"] for r in rows], [1, 2, 2])
        self.assertEqual([r["success"] for r in rows], [1, 0, 1])
        eps = [e for call in agent.act_batch.call_args_list for e in call.args[1]]
        self.assertEqual(eps, [agent.tutorial_decay ** i for i in range(7)])
        self.assertEqual([t[-1] for t in agent.memory], [False, False, True, False, False, False, True])
        for state, _, _, following, _ in agent.memory:
            self.assertEqual(state[:2], following[:2])
            self.assertEqual(state[2] + 1, following[2])


if __name__ == "__main__":
    unittest.main()
