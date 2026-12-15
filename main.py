"""第一关的训练、随机基线和贪心评估入口。"""

import argparse
import csv
import json
import random
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path
from time import perf_counter

from process_env import process_envs
from sampling import collect_samples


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
    parser.add_argument("--async-train", action="store_true",
                        help="训练时提前一轮采样，让环境执行与网络更新重叠")
    parser.add_argument("--sampler", choices=["thread", "process"], default="thread",
                        help="采样方式，thread 沿用线程池，process 为每个环境创建独立进程")
    parser.add_argument("--num-envs", type=positive,
                        help="并行环境数，异步训练默认 12，其他模式默认 1")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=positive, default=10_000, help="学习前收集的决策步数")
    parser.add_argument("--checkpoint", type=Path, help="评估时加载的 .pt 权重")
    args = parser.parse_args()
    if args.async_train and args.mode != "train":
        parser.error("--async-train 仅用于 train")
    if args.sampler == "process" and args.mode != "train":
        parser.error("--sampler process 仅用于 train")
    if args.num_envs is None:
        args.num_envs = 12 if args.async_train else 1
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
    import torch

    temporary = path.with_suffix(".tmp")
    torch.save(agent.online.state_dict(), temporary)
    temporary.replace(path)


def run_episodes(envs, agent, args, output):
    """只在主线程提交经验，按提交的决策步触发 DDQN 更新和快照。"""
    import torch

    training = args.mode == "train"
    loss_sum = 0.0
    pending_losses = []
    # 各环境的损失统计区间可重叠，以提交上一局末步时的累计值为起点。
    starts = {i: (agent.updates, loss_sum) for i in range(1, len(envs) + 1)}
    learning_start = None
    with closing(collect_samples(envs, agent, args)) as samples:
        for sample in samples:
            if training:
                agent.steps += 1
                agent.memory.append(sample.transition)
                if agent.tutorial and agent.steps % agent.tutorial_save_steps == 0:
                    save_weights(agent, output / f"step_{agent.steps:09d}.pt")
                if learning_start is None and agent.steps >= args.warmup:
                    learning_start = perf_counter()
                loss = agent.learn(args.warmup)
                if torch.is_tensor(loss):
                    pending_losses.append(loss)
                elif loss is not None:
                    loss_sum += loss

                # 长局也要限制未读回的 CUDA 标量数。
                if pending_losses and (sample.summary is not None or len(pending_losses) >= 128):
                    loss_sum += torch.stack(pending_losses).sum().item()
                    pending_losses.clear()

            if sample.summary is None:
                continue
            start_updates, start_loss = starts[sample.env_id]
            starts[sample.env_id] = agent.updates, loss_sum
            count = agent.updates - start_updates
            epsilon = agent.epsilon(args.warmup) if agent.tutorial else sample.epsilon
            row = {
                **sample.summary,
                "epsilon": round(epsilon, 6),
                "updates": agent.updates,
                "loss": round((loss_sum - start_loss) / count, 6) if count else "",
            }
            if len(envs) > 1:
                row["env_id"] = sample.env_id
            if training:
                row["total_steps"] = agent.steps
                row["updates_per_second"] = (
                    round(agent.updates / (perf_counter() - learning_start), 2)
                    if learning_start is not None else 0.0
                )
            yield row


def main():
    args = parse_args()
    # spawn 会重新导入入口文件。只在学习进程加载 PyTorch 和网络。
    import numpy as np
    import torch
    from agent import MarioAgent, choose_device

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    num_envs = min(args.num_envs, args.episodes)
    print(f"mode={args.mode} device={device} seed={args.seed} preset={args.preset} "
          f"num_envs={num_envs} async_train={args.async_train} sampler={args.sampler}", flush=True)
    with ExitStack() as stack:
        if args.sampler == "process":
            envs = stack.enter_context(process_envs(num_envs, args.seed))
        else:
            from environment import MarioEnv

            # 同一进程内 make_game 临时修改 ROM 路径解析函数，必须串行构建环境。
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
                "num_envs": num_envs, "async_train": args.async_train, "sampler": args.sampler,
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
