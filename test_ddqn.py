import unittest

import numpy as np
import torch

from agent import ddqn_target
from environment import MarioEnv


class EnvironmentTest(unittest.TestCase):
    def test_first_decision_preserves_the_replay_state(self):
        env = MarioEnv()
        self.addCleanup(env.close)
        state = env.reset()
        before = np.stack(state)
        following, *_ = env.step(0)
        self.assertEqual(np.stack(following).shape, (4, 84, 84))
        np.testing.assert_array_equal(np.stack(state), before)
        np.testing.assert_array_equal(np.stack(following[:3]), before[1:])


class TargetTest(unittest.TestCase):
    def test_online_selects_and_target_evaluates(self):
        # 在线网络选动作 1，目标网络对动作 1 的估值是 4，不能取它的最大值 10。
        values = ddqn_target(
            rewards=torch.tensor([1.0, -2.0]),
            terminal=torch.tensor([False, True]),
            online_next=torch.tensor([[2.0, 5.0], [3.0, 1.0]]),
            target_next=torch.tensor([[10.0, 4.0], [7.0, 2.0]]),
            gamma=0.9,
        )
        torch.testing.assert_close(values, torch.tensor([4.6, -2.0]))


if __name__ == "__main__":
    unittest.main()
