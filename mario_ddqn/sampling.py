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
    def __init__(self, env_id, env, *, stage=None, start_id=None):
        self.env_id = env_id
        self.env = env
        self.stage = stage
        self.start_id = start_id
        self.state = env.reset() if stage is None else env.reset(stage=stage)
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
            if self.stage is not None:
                summary.update(level=f"1-{self.stage}", start_id=self.start_id)
        return Sample(self.env_id, epsilon, transition, summary)


def dispatch_processes(games, actions, epsilons):
    # 先派发全部动作，返回惰性迭代器，等主进程处理完上一轮再按编号收取结果。
    for game, action in zip(games, actions):
        game.env.send_step(action)
    return (
        game.record(action, epsilon, game.env.recv_step())
        for game, action, epsilon in zip(games, actions, epsilons)
    )


def collect_samples(envs, agent, args, *, limit=None, episode_offset=0):
    """同步模式逐条交付，异步模式先派发下一轮，再交付上一轮。"""
    asynchronous = getattr(args, "async_train", False)
    budget = args.episodes if limit is None else limit
    stages = getattr(args, "stages", None)
    started = 0

    def begin(env_id, env):
        nonlocal started
        # 按开局顺序分配。不同关卡局长不同，完成顺序与开局顺序可能相反。
        index = episode_offset + started
        stage = stages[index % len(stages)] if stages else None
        started += 1
        return Episode(env_id, env, stage=stage, start_id=index + 1)

    active = [begin(i, env) for i, env in enumerate(envs[:budget], 1)]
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
                    next_active.append(begin(game.env_id, game.env))
            active = next_active

        # 收尾时再无新任务，仍需交付最后一轮的所有经验。
        yield from pending
