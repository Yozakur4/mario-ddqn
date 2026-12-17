"""对接 PyTorch 教程使用的 Gym 环境，按 4 帧为单位做决策。"""

import os
from collections import deque

import gym_super_mario_bros
from gym_super_mario_bros import smb_env
import numpy as np
from nes_py.wrappers import JoypadSpace
from PIL import Image


def grayscale(rgb):
    image = Image.fromarray(rgb).convert("L")
    return np.asarray(image.resize((84, 84), Image.Resampling.BILINEAR))


def make_game(stage=1):
    # nes-py 8.2.1 的原生库可能在读取含中文的绝对路径时崩溃。
    # 仅在创建环境期间替换路径解析方式，保留原来的游戏文件。
    original = smb_env.rom_path

    def compatible_path(*args):
        path = original(*args)
        if path.isascii():
            return path
        relative = os.path.relpath(path)
        if not relative.isascii():
            raise ValueError("请从项目根目录运行，或将 Python 环境安装到纯英文路径。")
        return relative

    smb_env.rom_path = compatible_path
    try:
        return gym_super_mario_bros.make(
            f"SuperMarioBros-1-{stage}-v0", apply_api_compatibility=True, render_mode="rgb"
        )
    finally:
        smb_env.rom_path = original


class MarioEnv:
    def __init__(self, *, stage=1):
        self._games = {}
        self.game = self._game_for(stage)
        self.actions = self.game.action_space.n
        self.frames = deque(maxlen=4)

    def _game_for(self, stage):
        # 每个采样环境独立缓存已访问的关卡，只在开局时切换。
        if stage not in self._games:
            self._games[stage] = JoypadSpace(make_game(stage), [["right"], ["right", "A"]])
        return self._games[stage]

    def reset(self, *, stage=None):
        if stage is not None:
            self.game = self._game_for(stage)
        rgb, _ = self.game.reset()
        self.rgb = rgb  # 模拟器的当前画面，仅供即时显示，下一步可能被复用。
        frame = grayscale(rgb)
        self.frames.clear()
        self.frames.extend([frame] * 4)
        self.max_x = 0
        return tuple(self.frames)

    def step(self, action):
        reward = 0.0
        for _ in range(4):
            rgb, value, terminated, truncated, info = self.game.step(action)
            reward += float(value)
            self.max_x = max(self.max_x, int(info["x_pos"]))
            success = bool(info["flag_get"])
            if terminated or truncated or success:
                break

        self.rgb = rgb
        self.frames.append(grayscale(rgb))
        # 超时会结束本局，但只有真正的终止状态才会把 TD 目标中的未来价值置零。
        return tuple(self.frames), reward, bool(terminated or success), truncated, success

    def close(self):
        for game in self._games.values():
            game.close()
        self._games.clear()
