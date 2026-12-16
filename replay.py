"""按写入顺序访问的环形经验池，供学习线程独占。"""

from collections.abc import Sequence

import numpy as np
import torch


class ReplayBuffer(Sequence):
    """保留共享帧的引用，支持 random.sample 无放回抽样。"""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("回放容量必须为正整数")
        self._slots = [None] * capacity
        self._size = 0
        self._next = 0

    @property
    def maxlen(self):
        return len(self._slots)

    def __len__(self):
        return self._size

    def append(self, transition):
        self._slots[self._next] = transition
        self._next = (self._next + 1) % self.maxlen
        if self._size < self.maxlen:
            self._size += 1

    def __getitem__(self, index):
        if not -self._size <= index < self._size:
            raise IndexError("经验索引越界")
        # 未写满时 _next 等于长度，写满后指向最旧经验。取模也支持负索引。
        return self._slots[(self._next + index) % self._size]

    def state_dict(self):
        """按逻辑顺序打包经验，同一帧只存一次，快照仅含整数和 CPU 张量。"""
        frames = []
        frame_ids = {}
        indices = np.empty((len(self), 2, 4), dtype=np.int32)
        actions = np.empty(len(self), dtype=np.int64)
        rewards = np.empty(len(self), dtype=np.float64)
        terminals = np.empty(len(self), dtype=np.bool_)

        def frame_index(frame):
            key = id(frame)
            if key not in frame_ids:
                if frame.shape != (84, 84) or frame.dtype != np.uint8:
                    raise ValueError("回放帧必须是 84×84 的 uint8 灰度图")
                frame_ids[key] = len(frames)
                frames.append(frame)
            return frame_ids[key]

        for i, (state, action, reward, following, terminal) in enumerate(self):
            if len(state) != 4 or len(following) != 4:
                raise ValueError("回放状态应包含四帧")
            indices[i, 0] = [frame_index(frame) for frame in state]
            indices[i, 1] = [frame_index(frame) for frame in following]
            actions[i], rewards[i], terminals[i] = action, reward, terminal

        packed = np.asarray(frames, dtype=np.uint8).reshape(-1, 84, 84)
        return {
            "capacity": self.maxlen,
            "frames": torch.from_numpy(packed),
            "indices": torch.from_numpy(indices),
            "actions": torch.from_numpy(actions),
            "rewards": torch.from_numpy(rewards),
            "terminals": torch.from_numpy(terminals),
        }

    def load_state_dict(self, state):
        """恢复原采样顺序，容量与当前训练配置必须匹配。"""
        size = len(state["indices"])
        if state["capacity"] != self.maxlen or size > self.maxlen:
            raise ValueError("断点的回放容量与当前配置不匹配")

        def unpack(key, shape, dtype):
            value = state[key]
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"断点中的回放数据 {key} 形状或类型不正确")
            return value.numpy()

        images = unpack("frames", (len(state["frames"]), 84, 84), torch.uint8)
        indices = unpack("indices", (size, 2, 4), torch.int32)
        actions = unpack("actions", (size,), torch.int64)
        rewards = unpack("rewards", (size,), torch.float64)
        terminals = unpack("terminals", (size,), torch.bool)
        if size and (indices.min() < 0 or indices.max() >= len(images)):
            raise ValueError("断点中的回放帧索引越界")

        # 单独分配每张图，避免尚未淘汰的一帧长期引用整个断点的存储。
        frames = [image.copy() for image in images]
        for frame in frames:
            frame.flags.writeable = False
        slots = [None] * self.maxlen
        for i, (current, following) in enumerate(indices):
            before = tuple(frames[j] for j in current)
            after = tuple(frames[j] for j in following)
            slots[i] = (before, int(actions[i]), float(rewards[i]), after, bool(terminals[i]))
        self._slots = slots
        self._size = size
        self._next = size % self.maxlen
