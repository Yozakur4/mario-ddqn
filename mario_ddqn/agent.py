"""Double DQN：行为策略、经验回放与时序差分更新。"""

import random
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from mario_ddqn.replay import ReplayBuffer


def choose_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_network(actions):
    # 4 张连续的灰度帧输入，输出各个动作的 Q 值。
    return nn.Sequential(
        nn.Conv2d(4, 32, kernel_size=8, stride=4),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512),
        nn.ReLU(),
        nn.Linear(512, actions),
    )


@torch.no_grad()
def ddqn_target(rewards, terminal, online_next, target_next, gamma):
    # Double DQN 由在线网络选动作，目标网络估计该动作的价值。
    best_action = online_next.argmax(dim=1, keepdim=True)
    next_value = target_next.gather(1, best_action).squeeze(1)
    return rewards + gamma * next_value.masked_fill(terminal, 0.0)


class MarioAgent:
    gamma = 0.9
    learn_every = 3
    epsilon_min = 0.1
    tutorial_decay = 0.99999975
    tutorial_sync_steps = 10_000
    tutorial_save_steps = 500_000

    def __init__(self, actions, device, capacity=None, batch_size=32, *, tutorial=False):
        self.tutorial = tutorial
        if capacity is None:
            capacity = 100_000 if tutorial else 20_000
        self.actions = actions
        self.device = device
        self.online = make_network(actions).to(device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.00025)
        self.memory = ReplayBuffer(capacity)
        self.batch_size = batch_size
        self.steps = 0
        self.updates = 0

    def epsilon(self, warmup, offset=0):
        step = self.steps + offset
        if self.tutorial:
            # 教程从第一次决策开始衰减，收集经验阶段也计入步数。
            return max(self.epsilon_min, self.tutorial_decay ** step)
        progress = max(0, step - warmup) / 100_000
        return max(self.epsilon_min, 1.0 - 0.9 * progress)

    def _tensor(self, values, dtype=None):
        array = np.asarray(values, dtype=dtype)
        return torch.from_numpy(array).to(self.device, non_blocking=True)

    def _images(self, states):
        # 仅在采样后转换成浮点数，回放池中的相邻状态共享 uint8 帧。
        return self._tensor(states).float() / 255.0

    @torch.no_grad()
    def q_values(self, state):
        return self.online(self._images([state]))[0]

    def act(self, state, epsilon):
        return self.act_batch([state], [epsilon])[0]

    @torch.no_grad()
    def act_batch(self, states, epsilons):
        # 随机探索的环境无需前向计算，其他环境合并为一次推理。
        actions = []
        greedy = []
        for i, epsilon in enumerate(epsilons):
            if epsilon > 0 and random.random() < epsilon:
                actions.append(random.randrange(self.actions))
            else:
                greedy.append(i)
                actions.append(None)
        if greedy:
            images = self._images([states[i] for i in greedy])
            choices = self.online(images).argmax(dim=1).tolist()
            for i, action in zip(greedy, choices):
                actions[i] = action
        return actions

    def learn(self, warmup):
        # 教程按决策步同步，包括没有梯度更新的第 10,000 步。
        if self.tutorial and self.steps and self.steps % self.tutorial_sync_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        if self.steps < warmup or len(self.memory) < self.batch_size or self.steps % self.learn_every:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, terminal = zip(*batch)
        # 当前和下一状态合并传输，先提交所有数据，再执行网络计算。
        current, following = self._images((states, next_states)).unbind(0)
        action = self._tensor(actions, np.int64).unsqueeze(1)
        reward = self._tensor(rewards, np.float32)
        done = self._tensor(terminal, np.bool_)
        predicted = self.online(current).gather(1, action).squeeze(1)

        with torch.no_grad():
            expected = ddqn_target(
                reward,
                done,
                self.online(following),
                self.target(following),
                gamma=self.gamma,
            )

        loss = nn.functional.smooth_l1_loss(predicted, expected)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if not self.tutorial and self.updates % 1_000 == 0:
            self.target.load_state_dict(self.online.state_dict())
        # CUDA 下让日志端批量读回标量，避免每次更新都等待 GPU。
        return loss.detach() if loss.is_cuda else loss.item()
