"""多环境采样。工作线程或进程只推进各自的环境，不访问网络或回放池。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    env_id: int
    epsilon: float
    transition: tuple
    summary: dict | None


class Episode:
    def __init__(self, env_id, env):
        self.env_id = env_id
        self.env = env
        self.state = env.reset()
        self.steps = 0
        self.reward = 0.0

    def step(self, action, epsilon):
        return self.record(action, epsilon, self.env.step(action))

    def record(self, action, epsilon, result):
        state = self.state
        self.state, reward, terminal, truncated, success = result
        self.steps += 1
        self.reward += reward
        transition = (state, action, reward, self.state, terminal)
        summary = None
        if terminal or truncated:
            # 返回时环境可能已经开始下一局，必须在重置前保存当局指标。
            summary = {
                "steps": self.steps,
                "reward": self.reward,
                "max_x": self.env.max_x,
                "success": int(success),
            }
        return Sample(self.env_id, epsilon, transition, summary)


def dispatch_processes(games, actions, epsilons):
    # 先派发全部动作，返回惰性迭代器，等主进程处理完上一轮再按编号收取结果。
    for game, action in zip(games, actions):
        game.env.send_step(action)
    return (
        game.record(action, epsilon, game.env.recv_step())
        for game, action, epsilon in zip(games, actions, epsilons)
    )


def collect_samples(envs, agent, args, *, limit=None):
    """同步模式逐条交付，异步模式先派发下一轮，再交付上一轮。"""
    asynchronous = getattr(args, "async_train", False)
    budget = args.episodes if limit is None else limit
    active = [Episode(i, env) for i, env in enumerate(envs, 1)]
    started = len(active)
    pending = []
    processes = getattr(args, "sampler", "thread") == "process"
    threaded = not processes and (asynchronous or len(envs) > 1)
    executor = ThreadPoolExecutor(max_workers=len(envs)) if threaded else nullcontext()
    with executor as pool:
        step_map = pool.map if threaded else map
        while active:
            if args.mode == "train":
                # 上一轮已采集但尚未写入回放池的经验也占用决策步。
                epsilons = [agent.epsilon(args.warmup, len(pending) + i)
                            for i in range(len(active))]
            else:
                epsilons = [1.0 if args.mode == "random" else 0.0]
            actions = agent.act_batch([game.state for game in active], epsilons)
            if processes:
                results = dispatch_processes(active, actions, epsilons)
            else:
                results = step_map(Episode.step, active, actions, epsilons)
            yield from pending
            pending = []

            next_active = []
            for game, sample in zip(active, results):
                if asynchronous:
                    pending.append(sample)
                else:
                    yield sample
                if sample.summary is None:
                    next_active.append(game)
                elif started < budget and not getattr(args, "stop_requested", False):
                    next_active.append(Episode(game.env_id, game.env))
                    started += 1
            active = next_active

        # 收尾时再无新任务，仍需交付最后一轮的所有经验。
        yield from pending
