"""DDQN 训练、随机基线和贪心评估入口。"""

import argparse
import csv
import json
import math
import os
import random
import signal
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

from mario_ddqn.checkpoints import atomic_save, learner_settings, load_source, restore_agent, save_checkpoint
from mario_ddqn.process_env import process_envs
from mario_ddqn.sampling import collect_samples


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("参数必须为正整数")
    return number


def learning_rate(value):
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("学习率须为有限正数")
    return rate


def configure_run(args):
    """把追加局数或断点内的原定目标换算成本次还需执行的局数。"""
    source = args.resume or args.warm_start
    args.initial = load_source(source, resume=bool(args.resume)) if source else {}
    config = args.initial.get("config", {})
    if args.resume and args.stages and args.stages != config.get("stages"):
        raise ValueError("断点恢复须保持原关卡及顺序。换关卡请用 --init-weights 加载推理权重。")
    args.stages = args.stages or config.get("stages")
    if args.stages:
        if len(set(args.stages)) != len(args.stages) or any(s not in (1, 2, 3, 4) for s in args.stages):
            raise ValueError("世界 1 的关卡编号为 1 至 4，每关只填一次")
        if args.keep_every is None:
            args.keep_every = config.get("keep_every")
    for key, field, default in (("preset", "preset", "local"), ("warmup", "warmup_steps", 10_000),
                                ("seed", "seed", 42)):
        value = getattr(args, key)
        if value is not None and field in config and value != config[field]:
            raise ValueError(f"续训沿用原配置 --{key} {config[field]}")
        if value is None:
            setattr(args, key, config.get(field, default))
    if args.async_train is None:
        args.async_train = config.get("async_train", False)
    args.sampler = args.sampler or config.get("sampler", "thread")
    args.num_envs = args.num_envs or config.get("num_envs", 12 if args.async_train else 1)
    args.checkpoint_every = args.checkpoint_every or config.get("checkpoint_every", 1000)
    args.start_episode = args.initial.get("episode", 0)
    args.warmup_until = args.initial.get("steps", 0) + args.warmup
    if args.resume:
        args.warmup_until = config["warmup_until"]
        remaining = config["target_episode"] - args.start_episode
        if remaining > 0:
            if args.episodes is not None:
                raise ValueError("断点中已有未完成的目标，请去掉 --episodes 以继续剩余局数")
            args.episodes = remaining
        elif remaining < 0:
            raise ValueError("断点中的已完成局数超过目标，请检查文件")
        elif args.episodes is None:
            raise ValueError("断点已达到目标。如需追加训练，请指定 --episodes 追加局数")
    if args.episodes is None:
        args.episodes = 20_000 if args.warm_start else (100 if args.mode == "train" else 10)
    args.target_episode = args.start_episode + args.episodes


def add_run_arguments(parser):
    """单关入口和多关任务共用训练、采样与断点参数。"""
    parser.add_argument("--preset", choices=["local", "tutorial"],
                        help="local 为笔记本配置，tutorial 使用 PyTorch 教程超参数")
    parser.add_argument("--episodes", type=positive, help="总局数。已完成的断点用此参数追加局数")
    parser.add_argument("--async-train", action=argparse.BooleanOptionalAction, default=None,
                        help="训练时提前一轮采样，让环境执行与网络更新重叠")
    parser.add_argument("--sampler", choices=["thread", "process"],
                        help="采样方式，thread 沿用线程池，process 为每个环境创建独立进程")
    parser.add_argument("--num-envs", type=positive,
                        help="并行环境数，实际启用数量不超过本次局数和断点间隔")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--warmup", type=positive, help="学习前收集的决策步数，默认 10000")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="从完整断点 last.pt 或其目录继续剩余局数")
    parser.add_argument("--checkpoint-every", type=positive, help="每多少局更新一次完整断点 last.pt")
    parser.add_argument("--learning-rate", type=learning_rate,
                        help="指定 Adam 学习率。省略时延续断点学习率或从默认 0.00025 开始")
    parser.add_argument("--keep-every", type=positive,
                        help="每隔指定局数保留一份按累计局号命名的纯权重，供固定策略复测")
    parser.set_defaults(checkpoint=None, stages=None, init_weights=None, warm_start=None)
    return source


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "random", "eval"])
    parser.add_argument("--checkpoint", type=Path, help="评估时加载的 .pt 权重")
    source = add_run_arguments(parser)
    source.add_argument("--warm-start", type=Path, help="从旧训练目录或其中的 model.pt 追加训练")
    return validate_args(parser, parser.parse_args())


def validate_args(parser, args):
    if args.mode != "train" and (args.learning_rate is not None or args.keep_every):
        parser.error("--learning-rate 和 --keep-every 仅用于 train")
    if args.mode != "train" and (args.warm_start or args.resume or args.checkpoint_every):
        parser.error("--warm-start、--resume 和 --checkpoint-every 仅用于 train")
    try:
        configure_run(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(f"无法读取续训配置或模型，请检查训练目录。{error}")
    if args.async_train and args.mode != "train":
        parser.error("--async-train 仅用于 train")
    if args.sampler == "process" and args.mode != "train":
        parser.error("--sampler process 仅用于 train")
    if args.num_envs > 1 and args.mode != "train":
        parser.error("--num-envs 大于 1 仅用于 train")
    if args.preset == "tutorial" and (args.mode != "train" or args.warmup != 10_000):
        parser.error("tutorial 仅用于训练，固定预热 10,000 个决策步")
    if args.mode == "eval" and args.checkpoint is None:
        parser.error("eval 需要 --checkpoint")
    if args.mode != "eval" and args.checkpoint is not None:
        parser.error("--checkpoint 仅用于 eval")
    return args


def save_weights(agent, path):
    atomic_save(agent.online.state_dict(), path)


@dataclass
class UpdateRate:
    initial_updates: int
    start: float | None = None


def run_episodes(envs, agent, args, output, *, limit=None, rate=None, episode_offset=0):
    """只在主线程提交经验，按提交的决策步触发 DDQN 更新和快照。"""
    import torch

    training = args.mode == "train"
    loss_sum = 0.0
    pending_losses = []
    # 各环境的损失统计区间可重叠，以提交上一局末步时的累计值为起点。
    starts = {i: (agent.updates, loss_sum) for i in range(1, len(envs) + 1)}
    rate = rate or UpdateRate(agent.updates)
    warmup_until = getattr(args, "warmup_until", args.warmup) if training else 0
    with closing(collect_samples(envs, agent, args, limit=limit, episode_offset=episode_offset)) as samples:
        for sample in samples:
            if training:
                agent.steps += 1
                agent.memory.append(sample.transition)
                if agent.tutorial and agent.steps % agent.tutorial_save_steps == 0:
                    save_weights(agent, output / f"step_{agent.steps:09d}.pt")
                if rate.start is None and agent.steps >= warmup_until:
                    rate.start = perf_counter()
                loss = agent.learn(warmup_until)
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
            if len(envs) > 1 or getattr(args, "num_envs", 1) > 1:
                row["env_id"] = sample.env_id
            if training:
                row["total_steps"] = agent.steps
                row["updates_per_second"] = (
                    round((agent.updates - rate.initial_updates) / (perf_counter() - rate.start), 2)
                    if rate.start is not None else 0.0
                )
            yield row


def handle_stop(args, stack):
    """第一次请求停止开新局，第二次立即中断，只保留此前写完的断点。"""
    args.stop_requested = False

    def stop(signum, frame):
        if args.stop_requested:
            raise KeyboardInterrupt
        args.stop_requested = True
        os.write(2, "正在结束已开始的局并保存断点，请等待 checkpoint= 日志。\n".encode())

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(sig, stop)
        stack.callback(signal.signal, sig, previous)


def training_config(args, agent):
    import torch

    device = agent.device
    config = {
        "preset": args.preset, "episodes": args.episodes, "seed": args.seed,
        "num_envs": args.num_envs, "async_train": args.async_train, "sampler": args.sampler,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
        "torch": str(torch.__version__), "warmup_steps": args.warmup,
        "warmup_until": args.warmup_until, "checkpoint_every": args.checkpoint_every,
        "start_episode": args.start_episode, "target_episode": args.target_episode,
        "start_steps": agent.steps, "start_updates": agent.updates,
        "keep_every": args.keep_every,
        "warm_start": str(args.warm_start) if args.warm_start else None,
        "resume": str(args.resume) if args.resume else None,
        **learner_settings(agent),
    }
    if args.stages:
        config["stages"] = args.stages
        config["init_weights"] = str(args.init_weights) if args.init_weights else None
    return config


def scheduled_episodes(envs, agent, args, output, config):
    """分段派发局数。段末不再开新局，等所有环境完成并提交最后一轮才保存。"""
    training = args.mode == "train"
    episode = args.start_episode
    rate = UpdateRate(agent.updates)
    while episode < args.target_episode:
        count = args.target_episode - episode
        if training:
            count = min(count, args.checkpoint_every)
        batch = run_episodes(envs[:count], agent, args, output, limit=count, rate=rate,
                             episode_offset=episode)
        with closing(batch):
            for metrics in batch:
                episode += 1
                yield episode, metrics
                if training and agent.updates and episode % 100 == 0:
                    save_weights(agent, output / "model.pt")
                if training and agent.updates and args.keep_every and episode % args.keep_every == 0:
                    save_weights(agent, output / f"episode_{episode:06d}.pt")
        if training:
            if agent.updates and episode % 100:
                save_weights(agent, output / "model.pt")
            path = output / "last.pt"
            save_checkpoint(agent, path, config, episode)
            print(f"checkpoint={path} completed={episode} target={args.target_episode}", flush=True)
            if args.stop_requested:
                break


def write_level_summary(output, totals):
    """仅统计本次运行的训练局，按关卡汇总步数以及含探索的通关率。"""
    temp = output / "level_summary.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["level", "episodes", "steps", "wins", "win_rate", "mean_max_x"])
        writer.writeheader()
        for level, stats in totals.items():
            n = stats["episodes"]
            writer.writerow(dict(level=level, episodes=n, steps=stats["steps"], wins=stats["wins"],
                                 win_rate=round(stats["wins"] / n, 6) if n else "",
                                 mean_max_x=round(stats["sum_x"] / n, 2) if n else ""))
    temp.replace(output / "level_summary.csv")


def run(args):
    # spawn 会重新导入入口文件。只在学习进程加载 PyTorch 和网络。
    import numpy as np
    import torch
    from mario_ddqn.agent import MarioAgent, choose_device

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    num_envs = min(args.num_envs, args.episodes)
    if args.mode == "train":
        num_envs = min(num_envs, args.checkpoint_every)
    print(f"mode={args.mode} device={device} seed={args.seed} preset={args.preset} "
          f"num_envs={num_envs} async_train={args.async_train} sampler={args.sampler}", flush=True)
    with ExitStack() as stack:
        if args.sampler == "process":
            envs = stack.enter_context(process_envs(num_envs, args.seed))
        else:
            from mario_ddqn.environment import MarioEnv

            # 同一进程内 make_game 临时修改 ROM 路径解析函数，必须串行构建环境。
            envs = [stack.enter_context(closing(MarioEnv())) for _ in range(num_envs)]
        agent = MarioAgent(envs[0].actions, device, tutorial=args.preset == "tutorial")
        if args.mode == "eval" or args.init_weights:
            weights = torch.load(args.checkpoint or args.init_weights, map_location="cpu", weights_only=True)
            if args.init_weights and "optimizer" in weights:
                raise ValueError("--init-weights 需要推理权重 model.pt 或 episode_*.pt，完整断点请用 --resume")
            agent.online.load_state_dict(weights)
            if args.mode == "eval":
                agent.online.eval()
            else:
                agent.target.load_state_dict(weights)
                print(f"init_weights={args.init_weights} 从第 1 局开始，重建 Adam 和经验池", flush=True)
            del weights

        if args.initial:
            # 恢复时先匹配旧配置，然后恢复 Adam 的全部动量和步数。
            previous_lr = args.initial["config"].get("learning_rate")
            if previous_lr is not None:
                for group in agent.optimizer.param_groups:
                    group["lr"] = learning_rate(previous_lr)
            restore_agent(agent, args.initial)
        del args.initial  # 及时释放已还原的回放帧快照。
        if args.learning_rate is not None:
            for group in agent.optimizer.param_groups:
                group["lr"] = args.learning_rate

        parent = Path("runs/multistage") if args.stages else Path("runs")
        output = parent / datetime.now().strftime(f"%Y%m%d-%H%M%S-%f-{args.mode}")
        output.mkdir(parents=True)
        print(f"output={output}", flush=True)
        training = args.mode == "train"
        config = None
        if training:
            handle_stop(args, stack)
            config = training_config(args, agent)
            print(f"learning_rate={config['learning_rate']} keep_every={args.keep_every}", flush=True)
            (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            if args.warm_start:
                print("已导入旧权重并同步目标网络，Adam 和经验池重新初始化。", flush=True)
            print(f"start_episode={args.start_episode} target_episode={args.target_episode} "
                  f"total_steps={agent.steps} updates={agent.updates} replay={len(agent.memory)} "
                  f"epsilon={agent.epsilon(args.warmup):.6f} warmup_until={args.warmup_until} "
                  f"checkpoint_every={args.checkpoint_every}", flush=True)

        positions = []
        wins = 0
        totals = {f"1-{s}": dict(episodes=0, steps=0, wins=0, sum_x=0) for s in args.stages or []}
        episodes = stack.enter_context(closing(scheduled_episodes(envs, agent, args, output, config)))
        start = perf_counter()
        start_steps = agent.steps
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            for episode, metrics in episodes:
                row = {"episode": episode, **metrics}
                if training:
                    elapsed = perf_counter() - start
                    row["elapsed_seconds"] = round(elapsed, 3)
                    row["steps_per_second"] = round((agent.steps - start_steps) / elapsed, 1)
                if not positions:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                positions.append(row["max_x"])
                wins += row["success"]
                if totals:
                    stats = totals[row["level"]]
                    stats["episodes"] += 1
                    stats["steps"] += row["steps"]
                    stats["wins"] += row["success"]
                    stats["sum_x"] += row["max_x"]
                    if len(positions) % args.checkpoint_every == 0 and episode < args.target_episode:
                        write_level_summary(output, totals)
                print(" ".join(f"{key}={value}" for key, value in row.items()), flush=True)

        if totals:
            write_level_summary(output, totals)
            for level, stats in totals.items():
                if stats["episodes"]:
                    print(f"level={level} steps={stats['steps']} wins={stats['wins']}/{stats['episodes']}")
        else:
            print(f"mean_max_x={np.mean(positions):.1f} wins={wins}/{len(positions)}")
        if training and agent.updates == 0:
            print("尚未更新模型。可用 --resume 从 last.pt 接着收集经验。")


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
