"""第一关的训练、随机基线和贪心评估入口。"""

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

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
    parser.add_argument("--episodes", type=positive, help="默认训练 100 局，评估 10 局")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=positive, default=10_000, help="学习前收集的决策步数")
    parser.add_argument("--checkpoint", type=Path, help="评估时加载的 .pt 权重")
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = 100 if args.mode == "train" else 10
    if args.mode == "eval" and args.checkpoint is None:
        parser.error("eval 需要 --checkpoint")
    if args.mode != "eval" and args.checkpoint is not None:
        parser.error("--checkpoint 仅用于 eval")
    return args


def run_episode(env, agent, args):
    state = env.reset()
    total_reward = 0.0
    losses = []
    steps = 0
    while True:
        if args.mode == "train":
            # 热身阶段全随机，然后在 10 万个决策步内线性下降至 0.1。
            progress = max(0, agent.steps - args.warmup) / 100_000
            epsilon = max(0.1, 1.0 - 0.9 * progress)
        else:
            epsilon = 1.0 if args.mode == "random" else 0.0

        action = agent.act(state, epsilon)
        following, reward, terminal, truncated, success = env.step(action)
        steps += 1
        total_reward += reward

        if args.mode == "train":
            agent.steps += 1
            agent.memory.append((state, action, reward, following, terminal))
            loss = agent.learn(args.warmup)
            if loss is not None:
                losses.append(loss)

        state = following
        if terminal or truncated:
            break

    return {
        "steps": steps,
        "reward": total_reward,
        "max_x": env.max_x,
        "success": int(success),
        "epsilon": round(epsilon, 6),
        "updates": agent.updates,
        "loss": round(float(np.mean(losses)), 6) if losses else "",
    }


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(f"mode={args.mode} device={device} seed={args.seed}", flush=True)
    env = MarioEnv()
    try:
        agent = MarioAgent(env.actions, device)
        if args.mode == "eval":
            weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
            agent.online.load_state_dict(weights)
            agent.online.eval()

        output = Path("runs") / datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.mode}")
        output.mkdir(parents=True)
        print(f"output={output}", flush=True)
        positions = []
        wins = 0
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            for episode in range(1, args.episodes + 1):
                row = {"episode": episode, **run_episode(env, agent, args)}
                if episode == 1:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                positions.append(row["max_x"])
                wins += row["success"]
                print(" ".join(f"{key}={value}" for key, value in row.items()), flush=True)

                if args.mode == "train" and (episode % 100 == 0 or episode == args.episodes):
                    if agent.updates:
                        temporary = output / "model.tmp"
                        torch.save(agent.online.state_dict(), temporary)
                        temporary.replace(output / "model.pt")

        if args.mode == "train" and agent.updates == 0:
            print("本次只收集了经验。增加局数或降低 --warmup 后再训练，当前未保存模型。")
        print(f"mean_max_x={np.mean(positions):.1f} wins={wins}/{args.episodes}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
