import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from mario_ddqn.agent import MarioAgent
from main import run_episodes


class ShortGame:
    """不同长度的局，第一步要求两个环境同时执行。"""

    def __init__(self, length, barrier):
        self.length = length
        self.barrier = barrier
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.max_x = 0
        return self.length, self.resets, self.max_x

    def step(self, action):
        if self.resets == 1 and self.max_x == 0:
            self.barrier.wait(timeout=5)
        self.max_x += 1
        state = self.length, self.resets, self.max_x
        done = self.max_x == self.length
        # 短局正常通关，长局超时。
        success = done and self.length == 2
        return state, self.length, success, done and not success, success


class ParallelTest(unittest.TestCase):
    def test_single_environment_random_baseline_uses_no_pool_or_replay(self):
        game = ShortGame(2, threading.Barrier(1))
        agent = MarioAgent(2, "cpu")
        args = SimpleNamespace(mode="random", episodes=2)
        with patch("mario_ddqn.sampling.ThreadPoolExecutor") as pool:
            rows = list(run_episodes([game], agent, args, Path("out")))
        pool.assert_not_called()
        self.assertEqual([row["steps"] for row in rows], [2, 2])
        self.assertEqual([row["epsilon"] for row in rows], [1., 1.])
        self.assertNotIn("env_id", rows[0])
        self.assertEqual(agent.steps, 0)
        self.assertEqual(len(agent.memory), 0)

    def test_greedy_actions_use_one_forward_pass_and_keep_input_order(self):
        agent = MarioAgent(2, "cpu")
        agent.online = Mock(return_value=torch.tensor([[1., 4.], [3., 2.]]))
        with patch("mario_ddqn.agent.random.randrange", return_value=1):
            actions = agent.act_batch([10, 20, 30], [0., 1., 0.])
        self.assertEqual(actions, [1, 1, 0])
        agent.online.assert_called_once()
        torch.testing.assert_close(agent.online.call_args.args[0], torch.tensor([10., 30.]) / 255.)
        agent.online.reset_mock()
        agent.act_batch([10, 20], [1., 1.])
        agent.online.assert_not_called()

    def test_concurrent_steps_preserve_lane_state_and_global_schedule(self):
        barrier = threading.Barrier(2)
        envs = [ShortGame(2, barrier), ShortGame(3, barrier)]
        args = SimpleNamespace(mode="train", episodes=3, warmup=2)
        agent = MarioAgent(2, "cpu", tutorial=True)
        agent.tutorial_save_steps = 3
        agent.act_batch = Mock(side_effect=lambda states, eps: [0] * len(states))
        ticks = []

        def learn(warmup):
            self.assertIs(threading.current_thread(), threading.main_thread())
            ticks.append(agent.steps)
            if agent.steps >= warmup and agent.steps % 3 == 0:
                agent.updates += 1
                return float(agent.steps)

        agent.learn = learn
        with patch("main.save_weights") as save:
            rows = list(run_episodes(envs, agent, args, Path("out")))

        self.assertEqual([row["env_id"] for row in rows], [1, 2, 1])
        self.assertEqual([row["steps"] for row in rows], [2, 3, 2])
        self.assertEqual([row["reward"] for row in rows], [4, 9, 4])
        self.assertEqual([row["success"] for row in rows], [1, 0, 1])
        self.assertEqual([row["total_steps"] for row in rows], [3, 6, 7])
        self.assertEqual([row["updates"] for row in rows], [1, 2, 2])
        self.assertEqual([row["loss"] for row in rows], [3., 4.5, 6.])
        self.assertEqual([env.resets for env in envs], [2, 1])
        self.assertEqual(ticks, list(range(1, 8)))
        self.assertEqual([call.args[1].name for call in save.call_args_list],
                         ["step_000000003.pt", "step_000000006.pt"])
        eps = [e for call in agent.act_batch.call_args_list for e in call.args[1]]
        self.assertEqual(eps, [agent.tutorial_decay ** i for i in range(7)])
        for state, _, _, following, terminal in agent.memory:
            self.assertEqual(state[:2], following[:2])
            self.assertEqual(following[2], state[2] + 1)
            self.assertEqual(terminal, following[0] == following[2] == 2)


if __name__ == "__main__":
    unittest.main()
