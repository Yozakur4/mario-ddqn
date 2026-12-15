import random
import unittest

from replay import ReplayBuffer


class ReplayTest(unittest.TestCase):
    def test_indices_and_eviction_follow_insertion_order(self):
        replay = ReplayBuffer(3)
        self.assertEqual(replay.maxlen, 3)
        self.assertEqual(list(replay), [])
        for i in range(10):
            replay.append(i)
            expected = list(range(max(0, i - 2), i + 1))
            self.assertEqual(list(replay), expected)
            self.assertEqual(replay[-1], i)
            self.assertEqual(replay[-len(replay)], expected[0])
            for invalid in (len(replay), -len(replay) - 1):
                with self.assertRaises(IndexError):
                    replay[invalid]

    def test_sampling_uses_logical_indices_without_copying_transitions(self):
        replay = ReplayBuffer(256)
        data = [(object(), i) for i in range(567)]
        for transition in data:
            replay.append(transition)
        # 同样的种子和逻辑顺序应得到与普通列表完全相同的无放回抽样。
        batch = random.Random(42).sample(replay, 32)
        expected = random.Random(42).sample(data[-256:], 32)
        self.assertEqual(len(batch), 32)
        for actual, original in zip(batch, expected):
            self.assertIs(actual, original)

    def test_capacity_must_be_positive(self):
        with self.assertRaises(ValueError):
            ReplayBuffer(0)


if __name__ == "__main__":
    unittest.main()
