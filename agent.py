"""Double DQN：行为策略、经验回放与时序差分更新。"""

import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn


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
    def __init__(self, actions, device, capacity=20_000, batch_size=32):
        self.actions = actions
        self.device = device
        self.online = make_network(actions).to(device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.00025)
        self.memory = deque(maxlen=capacity)
        self.batch_size = batch_size
        self.steps = 0
        self.updates = 0

    def _images(self, states):
        # 仅在采样后转换成浮点数，回放池中的相邻状态共享 uint8 帧。
        return torch.as_tensor(np.asarray(states), device=self.device).float() / 255.0

    @torch.no_grad()
    def q_values(self, state):
        return self.online(self._images([state]))[0]

    @torch.no_grad()
    def act(self, state, epsilon):
        if epsilon > 0 and random.random() < epsilon:
            return random.randrange(self.actions)
        return self.q_values(state).argmax().item()

    def learn(self, warmup):
        if self.steps < warmup or len(self.memory) < self.batch_size or self.steps % 3:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, terminal = zip(*batch)
        action = torch.tensor(actions, device=self.device).unsqueeze(1)
        predicted = self.online(self._images(states)).gather(1, action).squeeze(1)

        with torch.no_grad():
            following = self._images(next_states)
            expected = ddqn_target(
                torch.tensor(rewards, dtype=torch.float32, device=self.device),
                torch.tensor(terminal, dtype=torch.bool, device=self.device),
                self.online(following),
                self.target(following),
                gamma=0.9,
            )

        loss = nn.functional.smooth_l1_loss(predicted, expected)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % 1_000 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()
