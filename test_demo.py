import argparse
import random
import unittest

import torch

from demo import Episode, parse_epsilon, parse_seed


class FakeEnv:
    def reset(self):
        self.actions = []
        return 0

    def step(self, action):
        self.actions.append(action)
        return len(self.actions), 0.0, False, False, False


class FakeAgent:
    actions = 2

    def q_values(self, state):
        return torch.tensor([1., 3.])


class EpisodeTest(unittest.TestCase):
    def test_input_ranges(self):
        for text in ("0", "0.1", "1"):
            self.assertEqual(parse_epsilon(text), float(text))
        self.assertEqual(parse_seed("0"), 0)
        for text in ("", "nan", "inf", "1.01", "-0.1", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_epsilon(text)
        for text in ("", "1.5", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_seed(text)

    def check_actions(self, episode, seed, epsilon):
        rng = random.Random(seed)
        expected = [rng.randrange(2) if rng.random() < epsilon else 1 for _ in range(100)]
        for _ in expected:
            episode.advance()
        self.assertEqual(episode.env.actions, expected)

    def test_greedy_by_default_and_random_at_one(self):
        self.check_actions(Episode(FakeEnv(), FakeAgent(), 17), 17, 0.0)
        self.check_actions(Episode(FakeEnv(), FakeAgent(), 17, epsilon=1.0), 17, 1.0)

    def test_seeded_exploration_repeats_after_reset_and_baseline(self):
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        episode = Episode(FakeEnv(), FakeAgent(), 42, epsilon=0.1)
        self.check_actions(episode, 42, 0.1)
        episode.reset()
        self.check_actions(episode, 42, 0.1)
        episode.reset(baseline=True)
        self.check_actions(episode, 42, 1.0)
        episode.reset(baseline=False)
        self.check_actions(episode, 42, 0.1)
        self.assertEqual(random.getstate(), state)


if __name__ == "__main__":
    unittest.main()
