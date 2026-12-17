import io
import random
import unittest
import weakref

import numpy as np
import torch

from mario_ddqn.replay import ReplayBuffer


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

    def test_checkpoint_preserves_wrapped_order_sampling_and_frame_sharing(self):
        replay = ReplayBuffer(4)
        image = np.zeros((84, 84), dtype=np.uint8)
        state = (image,) * 4
        for i in range(6):
            # 不同对象即便像素相同，也各自保留一份。
            following = state[1:] + (np.full_like(image, i // 2),)
            replay.append((state, i % 2, i + 1e-10, following, i == 5))
            state = following
        stream = io.BytesIO()
        torch.save(replay.state_dict(), stream)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["frames"].shape, (7, 84, 84))
        restored = ReplayBuffer(4)
        restored.load_state_dict(checkpoint)
        self.assertEqual(restored.maxlen, replay.maxlen)
        self.assertEqual([row[2] for row in restored], [row[2] for row in replay])
        for actual, expected in zip(restored, replay):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[3], expected[3])
        for batch in (replay, restored):
            self.assertIs(batch[0][0][0], batch[0][0][1])
            self.assertIs(batch[0][3][-1], batch[1][0][-1])
            self.assertIsNot(batch[1][0][-1], batch[1][3][-1])
        self.assertEqual([row[-1] for row in restored], [False, False, False, True])
        self.assertEqual([r[1:3] for r in random.Random(42).sample(restored, 3)],
                         [r[1:3] for r in random.Random(42).sample(replay, 3)])

    def test_restored_frames_are_released_individually_when_evicted(self):
        replay = ReplayBuffer(2)
        for i in range(2):
            frames = (np.full((84, 84), i, np.uint8),) * 4
            replay.append((frames, 0, float(i), frames, False))
        checkpoint = replay.state_dict()
        replay.load_state_dict(checkpoint)
        oldest = weakref.ref(replay[0][0][0])
        recent = replay[-1][0][0]
        self.assertTrue(recent.flags.owndata)
        self.assertFalse(recent.flags.writeable)
        checkpoint["frames"].zero_()
        self.assertEqual(recent[0, 0], 1)
        replay.append((frames, 1, 2.0, frames, True))
        self.assertIsNone(oldest())
        saved_again = replay.state_dict()
        self.assertEqual(len(saved_again["frames"]), 2)
        self.assertEqual(saved_again["rewards"].tolist(), [1.0, 2.0])

    def test_empty_partial_and_invalid_checkpoints(self):
        replay = ReplayBuffer(3)
        restored = ReplayBuffer(3)
        for i in range(3):
            checkpoint = replay.state_dict()
            restored.load_state_dict(checkpoint)
            self.assertEqual(len(restored), i)
            frames = (np.full((84, 84), i, np.uint8),) * 4
            replay.append((frames, 0, i, frames, False))
        with self.assertRaises(ValueError):
            ReplayBuffer(1).load_state_dict(checkpoint)
        checkpoint["indices"][0, 0, 0] = -1
        with self.assertRaises(ValueError):
            restored.load_state_dict(checkpoint)
        self.assertEqual(len(restored), 2)


if __name__ == "__main__":
    unittest.main()
