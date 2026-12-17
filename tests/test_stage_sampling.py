import unittest
from contextlib import closing
from types import SimpleNamespace

import numpy as np

from mario_ddqn.environment import MarioEnv
from mario_ddqn.process_env import process_envs
from mario_ddqn.sampling import collect_samples


class StageGame:
    """不同关卡的局长不同，便于检查按开局顺序轮转。"""
    lengths = {1: 4, 2: 2, 3: 1, 4: 1}

    def reset(self, *, stage):
        self.stage = stage
        self.max_x = 0
        return stage, 0

    def step(self, action):
        self.max_x += 1
        done = self.max_x == self.lengths[self.stage]
        return (self.stage, self.max_x), self.stage, done, False, done


class StageSamplingTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(mode="train", episodes=20, stages=[1, 2, 3, 4],
                                    async_train=True, sampler="thread", warmup=10,
                                    stop_requested=False)
        self.agent = SimpleNamespace(epsilon=lambda warmup, offset: 0.,
                                     act_batch=lambda states, eps: [0] * len(states))

    def test_round_robin_follows_starts_across_uneven_batches(self):
        envs = [StageGame(), StageGame()]
        rows = []
        for offset, count in ((0, 3), (3, 3), (6, 1)):
            for sample in collect_samples(envs, self.agent, self.args, limit=count, episode_offset=offset):
                before, _, _, after, _ = sample.transition
                self.assertEqual(after, (before[0], before[1] + 1))
                if sample.summary:
                    self.assertEqual(sample.summary["level"], f"1-{before[0]}")
                    rows.append(sample.summary)
        self.assertEqual(rows[0]["start_id"], 2)  # 第 2 局先完成。
        self.assertEqual(sorted((r["start_id"], r["level"]) for r in rows),
                         list(enumerate(["1-1", "1-2", "1-3", "1-4", "1-1", "1-2", "1-3"], 1)))

    def test_stop_drains_active_stages_without_launching_more(self):
        samples = collect_samples([StageGame(), StageGame()], self.agent, self.args,
                                  limit=10, episode_offset=0)
        first = next(samples)
        self.args.stop_requested = True
        drained = [first, *samples]
        self.assertEqual(len(drained), 6)
        self.assertEqual([s.summary["start_id"] for s in drained if s.summary], [2, 1])

    def test_single_lane_resumes_from_completed_count(self):
        self.args.async_train = False
        samples = collect_samples([StageGame()], self.agent, self.args, limit=3, episode_offset=7)
        self.assertEqual([(s.summary["start_id"], s.summary["level"]) for s in samples if s.summary],
                         [(8, "1-4"), (9, "1-1"), (10, "1-2")])

    def test_worker_switches_stages_without_rewriting_old_frames(self):
        with closing(MarioEnv(stage=3)) as reference:
            expected = np.stack(reference.reset())
        with process_envs(1, 42) as envs:
            worker = envs[0]
            original = worker.reset(stage=1)
            saved = np.stack(original)
            self.assertFalse(np.array_equal(saved, expected))
            worker.send_step(0)
            following = worker.recv_step()[0]
            saved_step = np.stack(following)
            third = worker.reset(stage=3)
            self.assertEqual(worker.max_x, 0)
            np.testing.assert_array_equal(np.stack(third), expected)
            np.testing.assert_array_equal(np.stack(worker.reset(stage=1)), saved)
            np.testing.assert_array_equal(np.stack(original), saved)
            np.testing.assert_array_equal(np.stack(following), saved_step)
            np.testing.assert_array_equal(np.stack(third), expected)
