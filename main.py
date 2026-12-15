"""第一关的训练、随机基线和贪心评估入口。"""

import argparse
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agent import MarioAgent, choose_device
from environment import MarioEnv


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("参数必须为正整数")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "random", "eval"])
    parser.add_argument("--preset", choices=["local", "tutorial"], default="local",
                        help="local 为笔记本配置，tutorial 使用 PyTorch 教程超参数")
    parser.add_argument("--episodes", type=positive, help="默认训练 100 局，评估 10 局")
    parser.add_argument("--num-envs", type=positive, default=1,
                        help="训练时并行采样的环境数，默认 1，所有环境共用总局数")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=positive, default=10_000, help="学习前收集的决策步数")
    parser.add_argument("--checkpoint", type=Path, help="评估时加载的 .pt 权重")
    args = parser.parse_args()
    if args.num_envs > 1 and args.mode != "train":
        parser.error("--num-envs 大于 1 仅用于 train")
    if args.preset == "tutorial" and (args.mode != "train" or args.warmup != 10_000):
        parser.error("tutorial 仅用于训练，固定预热 10,000 个决策步")
    if args.episodes is None:
        args.episodes = 100 if args.mode == "train" else 10
    if args.mode == "eval" and args.checkpoint is None:
        parser.error("eval 需要 --checkpoint")
    if args.mode != "eval" and args.checkpoint is not None:
        parser.error("--checkpoint 仅用于 eval")
    return args


def save_weights(agent, path):
    temporary = path.with_suffix(".tmp")
    torch.save(agent.online.state_dict(), temporary)
    temporary.replace(path)


class Episode:
    """一个独立环境中正在进行的一局。"""

    def __init__(self, env_id, env, updates, loss_sum):
        self.env_id = env_id
        self.env = env
        self.state = env.reset()
        self.steps = 0
        self.reward = 0.0
        self.start_updates = updates
        self.start_loss = loss_sum

    def step(self, action):
        state = self.state
        self.state, reward, terminal, truncated, success = self.env.step(action)
        self.steps += 1
        self.reward += reward
        transition = (state, action, reward, self.state, terminal)
        return transition, terminal or truncated, success

    def metrics(self, success, epsilon, updates, loss_sum):
        # 回放采样由所有环境共享，统计本局期间发生的全部梯度更新。
        count = updates - self.start_updates
        return {
            "steps": self.steps,
            "reward": self.reward,
            "max_x": self.env.max_x,
            "success": int(success),
            "epsilon": round(epsilon, 6),
            "updates": updates,
            "loss": round((loss_sum - self.start_loss) / count, 6) if count else "",
        }


def run_episodes(envs, agent, args, output):
    training = args.mode == "train"
    loss_sum = 0.0
    active = [Episode(i, env, agent.updates, loss_sum) for i, env in enumerate(envs, 1)]
    started = len(active)
    parallel = len(envs) > 1
    executor = ThreadPoolExecutor(max_workers=len(envs)) if parallel else nullcontext()
    with executor as pool:
        step_map = pool.map if parallel else map
        while active:
            if training:
                epsilons = [agent.epsilon(args.warmup, i) for i in range(len(active))]
            else:
                epsilons = [1.0 if args.mode == "random" else 0.0]
            actions = agent.act_batch([game.state for game in active], epsilons)
            # map 按提交顺序返回，只有主线程写回放池、更新网络和保存权重。
            results = step_map(Episode.step, active, actions)
            next_active = []
            for game, epsilon, result in zip(active, epsilons, results):
                transition, done, success = result
                if training:
                    agent.steps += 1
                    agent.memory.append(transition)
                    if agent.tutorial and agent.steps % agent.tutorial_save_steps == 0:
                        save_weights(agent, output / f"step_{agent.steps:09d}.pt")
                    loss = agent.learn(args.warmup)
                    if loss is not None:
                        loss_sum += loss

                if not done:
                    next_active.append(game)
                    continue
                if agent.tutorial:
                    epsilon = agent.epsilon(args.warmup)
                row = game.metrics(success, epsilon, agent.updates, loss_sum)
                if parallel:
                    row["env_id"] = game.env_id
                if training:
                    row["total_steps"] = agent.steps
                yield row

                # 按已启动的局数分配名额，收尾时让剩余环境自然结束。
                if started < args.episodes:
                    next_active.append(Episode(game.env_id, game.env, agent.updates, loss_sum))
                    started += 1
            active = next_active


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    num_envs = min(args.num_envs, args.episodes)
    print(f"mode={args.mode} device={device} seed={args.seed} preset={args.preset} "
          f"num_envs={num_envs}", flush=True)
    with ExitStack() as stack:
        # make_game 临时修改 ROM 路径解析函数，必须串行构建环境。
        envs = [stack.enter_context(closing(MarioEnv())) for _ in range(num_envs)]
        agent = MarioAgent(envs[0].actions, device, tutorial=args.preset == "tutorial")
        if args.mode == "eval":
            weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
            agent.online.load_state_dict(weights)
            agent.online.eval()

        output = Path("runs") / datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.mode}")
        output.mkdir(parents=True)
        print(f"output={output}", flush=True)
        if agent.tutorial:
            config = {
                "preset": args.preset, "episodes": args.episodes, "seed": args.seed,
                "num_envs": num_envs,
                "device": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
                "torch": torch.__version__, "replay_capacity": agent.memory.maxlen,
                "batch_size": agent.batch_size, "gamma": agent.gamma,
                "learning_rate": agent.optimizer.param_groups[0]["lr"],
                "epsilon_decay": agent.tutorial_decay, "epsilon_min": agent.epsilon_min,
                "warmup_steps": args.warmup, "learn_every_steps": agent.learn_every,
                "sync_every_steps": agent.tutorial_sync_steps,
                "save_every_steps": agent.tutorial_save_steps,
            }
            (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        positions = []
        wins = 0
        episodes = stack.enter_context(closing(run_episodes(envs, agent, args, output)))
        start = perf_counter()
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            for episode, metrics in enumerate(episodes, 1):
                row = {"episode": episode, **metrics}
                if args.mode == "train":
                    elapsed = perf_counter() - start
                    row["elapsed_seconds"] = round(elapsed, 3)
                    row["steps_per_second"] = round(agent.steps / elapsed, 1)
                if episode == 1:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                positions.append(row["max_x"])
                wins += row["success"]
                print(" ".join(f"{key}={value}" for key, value in row.items()), flush=True)

                if args.mode == "train" and agent.updates and (episode % 100 == 0 or episode == args.episodes):
                    save_weights(agent, output / "model.pt")

        if args.mode == "train" and agent.updates == 0:
            print("本次只收集了经验，尚未更新或保存模型。请增加训练局数。")
        print(f"mean_max_x={np.mean(positions):.1f} wins={wins}/{args.episodes}")


if __name__ == "__main__":
    main()
