import unittest
from contextlib import closing

import numpy as np
import torch

from mario_ddqn.agent import MarioAgent, ddqn_target
from mario_ddqn.environment import MarioEnv


class EnvironmentTest(unittest.TestCase):
    def test_evaluation_stages_leave_training_on_1_1(self):
        for stage in (2, 3, 4):
            with self.subTest(stage=stage), closing(MarioEnv(stage=stage)) as env:
                self.assertEqual(env.game.spec.id, f"SuperMarioBros-1-{stage}-v0")
                self.assertEqual(env.actions, 2)
                self.assertEqual(np.stack(env.reset()).shape, (4, 84, 84))
        with closing(MarioEnv()) as env:
            self.assertEqual(env.game.spec.id, "SuperMarioBros-1-1-v0")

    def test_first_decision_preserves_the_replay_state(self):
        env = MarioEnv()
        self.addCleanup(env.close)
        state = env.reset()
        before = np.stack(state)
        following, *_ = env.step(0)
        self.assertEqual(np.stack(following).shape, (4, 84, 84))
        np.testing.assert_array_equal(np.stack(state), before)
        np.testing.assert_array_equal(np.stack(following[:3]), before[1:])


class TutorialTest(unittest.TestCase):
    def test_tutorial_decay_starts_on_first_step_and_stops_at_floor(self):
        agent = MarioAgent(2, "cpu", tutorial=True)
        self.assertEqual(agent.memory.maxlen, 100_000)
        self.assertEqual(agent.epsilon(10_000), 1.0)
        agent.steps = 1
        self.assertAlmostEqual(agent.epsilon(10_000), 0.99999975, places=10)
        agent.steps = 144_924
        self.assertAlmostEqual(agent.epsilon(10_000), 0.964416, places=5)
        agent.steps = 10_000_000
        self.assertEqual(agent.epsilon(10_000), 0.1)

    def test_target_sync_occurs_even_on_steps_without_gradient_updates(self):
        agent = MarioAgent(2, "cpu", tutorial=True)
        with torch.no_grad():
            agent.online[-1].bias.fill_(2.0)
        agent.steps = 9_999
        agent.learn(10_000)
        self.assertFalse(torch.equal(agent.target[-1].bias, agent.online[-1].bias))
        agent.steps = 10_000
        agent.learn(10_000)
        torch.testing.assert_close(agent.target[-1].bias, agent.online[-1].bias)
        self.assertEqual(agent.updates, 0)

    def test_previous_run_keeps_its_linear_schedule(self):
        agent = MarioAgent(2, "cpu")
        self.assertEqual(agent.memory.maxlen, 20_000)
        agent.steps = 60_000
        self.assertAlmostEqual(agent.epsilon(10_000), 0.55)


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
