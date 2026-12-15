"""按写入顺序访问的环形经验池，供学习线程独占。"""

from collections.abc import Sequence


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
