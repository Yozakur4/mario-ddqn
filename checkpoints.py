"""导入旧训练的最终权重，或保存和恢复可独立使用的 DDQN 断点。"""

import csv
import json
import random
from collections import deque


FORMAT = "mario-ddqn-v1"


def atomic_save(data, path):
    import torch

    temporary = path.with_suffix(".tmp")
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_source(path, *, resume):
    """旧 model.pt 没有步数，只能与同一次已完成训练的日志一起导入。"""
    import torch

    if path.is_dir():
        path = path / ("last.pt" if resume else "model.pt")
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError("--resume 需要完整断点 last.pt，旧 model.pt 请用 --warm-start")
        return state

    if path.name != "model.pt":
        raise ValueError("--warm-start 需要已完成训练的 model.pt，完整断点请用 --resume")
    config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    with (path.parent / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = deque(csv.DictReader(stream), maxlen=1)
    target = config.get("target_episode", config.get("episodes"))
    if not rows or int(rows[0]["episode"]) != target:
        raise ValueError("训练记录未达到目标局数，无法确认权重对应的步数。请检查原目录或使用 --resume")
    last = rows[0]
    return {
        "config": config, "episode": int(last["episode"]),
        "steps": int(last["total_steps"]), "updates": int(last["updates"]),
        "online": torch.load(path, map_location="cpu", weights_only=True),
    }


def learner_settings(agent):
    settings = {
        "replay_capacity": agent.memory.maxlen, "batch_size": agent.batch_size,
        "gamma": agent.gamma, "learning_rate": agent.optimizer.param_groups[0]["lr"],
        "epsilon_min": agent.epsilon_min, "learn_every_steps": agent.learn_every,
    }
    if agent.tutorial:
        settings.update(epsilon_decay=agent.tutorial_decay, sync_every_steps=agent.tutorial_sync_steps,
                        save_every_steps=agent.tutorial_save_steps)
    return settings


def rng_state(device):
    import numpy as np
    import torch

    name, keys, pos, has_gauss, cached = np.random.get_state()
    # weights_only=True 可以直接加载基础类型和张量，避免序列化 NumPy 对象。
    state = {"python": random.getstate(), "numpy": (name, keys.tolist(), pos, has_gauss, cached),
             "cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def save_checkpoint(agent, path, config, episode):
    """仅在采样队列清空、所有活跃局结束后调用。"""
    import torch

    atomic_save({
        "format": FORMAT, "config": config,
        "episode": episode, "steps": agent.steps, "updates": agent.updates,
        "online": agent.online.state_dict(), "target": agent.target.state_dict(),
        "optimizer": agent.optimizer.state_dict(), "replay": agent.memory.state_dict(),
        "rng": rng_state(torch.device(agent.device)),
    }, path)


def restore_agent(agent, state):
    """在新智能体完成初始化后加载，避免初始化网络时消耗恢复出的随机数。"""
    import numpy as np
    import torch

    config = state["config"]
    for key, value in learner_settings(agent).items():
        if key in config and config[key] != value:
            raise ValueError(f"原训练参数 {key}={config[key]} 与当前配置 {value} 不一致")
    agent.steps, agent.updates = state["steps"], state["updates"]
    agent.online.load_state_dict(state["online"])
    agent.target.load_state_dict(state.get("target", state["online"]))
    if state.get("format") != FORMAT:
        return

    agent.optimizer.load_state_dict(state["optimizer"])
    agent.memory.load_state_dict(state["replay"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["cpu"])
    device = torch.device(agent.device)
    if device.type == "cuda" and "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"], device)
    elif device.type == "mps" and "mps" in rng:
        torch.mps.set_rng_state(rng["mps"])
