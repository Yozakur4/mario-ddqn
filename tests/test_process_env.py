import multiprocessing
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from main import parse_args, run_episodes
from mario_ddqn.process_env import process_envs


class FrameGame:
    actions = 3

    def reset(self):
        self.max_x = 0
        self.frames = (np.zeros((84, 84), dtype=np.uint8),) * 4
        return self.frames

    def step(self, action):
        if action == 2:
            raise ValueError("simulated step failure")
        self.max_x += action + 1
        frame = np.full((84, 84), self.max_x, dtype=np.uint8)
        self.frames = self.frames[1:] + (frame,)
        success = self.max_x >= 3
        # 用奖励传回实际执行 step 的进程号。
        return self.frames, float(os.getpid()), success, False, success

    def close(self):
        pass


class ProcessEnvTest(unittest.TestCase):
    def test_sampler_option_is_opt_in(self):
        with patch.object(sys, "argv", ["main.py", "train", "--async-train"]):
            self.assertEqual(parse_args().sampler, "thread")
        with patch.object(sys, "argv", ["main.py", "train", "--async-train", "--sampler", "process"]):
            args = parse_args()
            self.assertEqual(args.sampler, "process")
            self.assertEqual(args.num_envs, 12)

    def test_single_learner_preserves_order_and_exact_episode_count(self):
        from mario_ddqn.agent import MarioAgent

        args = SimpleNamespace(mode="train", episodes=3, warmup=100, async_train=True,
                               sampler="process")
        agent = MarioAgent(2, "cpu", tutorial=True)
        # 同步结束的两局只能重开其中一局。
        agent.act_batch = Mock(side_effect=lambda states, eps: [1] * len(states))
        with process_envs(2, 42, FrameGame) as envs:
            with patch("mario_ddqn.sampling.ThreadPoolExecutor") as pool:
                rows = list(run_episodes(envs, agent, args, Path("out")))
                pool.assert_not_called()
        self.assertEqual([r["env_id"] for r in rows], [1, 2, 1])
        self.assertEqual([r["total_steps"] for r in rows], [3, 4, 6])
        self.assertEqual([r["max_x"] for r in rows], [4, 4, 4])
        self.assertEqual([r["reward"] for r in rows],
                         [2 * envs[0].pid, 2 * envs[1].pid, 2 * envs[0].pid])
        self.assertEqual([t[-1] for t in agent.memory], [False, False, True, True, False, True])
        self.assertEqual(agent.steps, 6)
        self.assertEqual(agent.updates, 0)
        eps = [e for call in agent.act_batch.call_args_list for e in call.args[1]]
        self.assertEqual(eps, [agent.tutorial_decay ** i for i in range(6)])

    def assert_frames(self, state, values):
        self.assertIsInstance(state, tuple)
        self.assertEqual(len(state), 4)
        for frame, value in zip(state, values):
            self.assertEqual(frame.shape, (84, 84))
            self.assertEqual(frame.dtype, np.uint8)
            np.testing.assert_array_equal(frame, value)

    def test_independent_workers_preserve_replay_frames(self):
        with process_envs(2, 42, factory=FrameGame) as envs:
            left, right = envs
            pids = {left.pid, right.pid}
            self.assertEqual(len(pids), 2)
            self.assertNotIn(os.getpid(), pids)
            self.assertEqual((left.actions, right.actions), (3, 3))
            initial = left.reset()
            right.reset()
            left.send_step(0)
            right.send_step(1)
            first, *result = left.recv_step()
            self.assertEqual(result, [left.pid, False, False, False])
            other, *result = right.recv_step()
            self.assertEqual(result, [right.pid, False, False, False])
            self.assertEqual((left.max_x, right.max_x), (1, 2))

            left.send_step(1)
            final, *result = left.recv_step()
            self.assertEqual(result, [left.pid, True, False, True])
            left.reset()
            self.assertEqual((left.max_x, right.max_x), (0, 2))
            # 共享内存已被新帧和 reset 重写，回放中的旧状态必须仍然有效。
            self.assert_frames(initial, [0, 0, 0, 0])
            self.assert_frames(first, [0, 0, 0, 1])
            self.assert_frames(final, [0, 0, 1, 3])
            self.assert_frames(other, [0, 0, 0, 2])
        self.assertTrue(pids.isdisjoint(p.pid for p in multiprocessing.active_children()))

    def test_worker_failure_propagates_and_closes_all_workers(self):
        with self.assertRaisesRegex(RuntimeError, "simulated step failure"):
            with process_envs(2, 42, factory=FrameGame) as envs:
                pids = {env.pid for env in envs}
                envs[0].reset()
                envs[0].send_step(2)
                envs[0].recv_step()
        self.assertTrue(pids.isdisjoint(p.pid for p in multiprocessing.active_children()))


if __name__ == "__main__":
    unittest.main()
