"""世界 1 多关联合训练。默认 1-1 至 1-4 各 5,000 局，四进程共享一个 DDQN。"""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import add_run_arguments, run, validate_args


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "新任务默认用 tutorial、4 个异步采样进程，每 500 局保存完整断点和编号权重。"
        "恢复未完成任务时省略 --episodes。"))
    source = add_run_arguments(parser)
    parser.set_defaults(mode="train")
    source.add_argument("--init-weights", type=Path, help="仅导入在线权重，重新开始探索和计步")
    parser.add_argument("--stages", nargs="+", type=int, choices=(1, 2, 3, 4),
                        help="按开局顺序循环的关卡编号，默认 1 2 3 4")
    parser.add_argument("--dry-run", action="store_true", help="预览分配，不创建环境和训练目录")
    args = parser.parse_args(argv)
    if args.init_weights and not args.init_weights.is_file():
        parser.error(f"找不到初始权重 {args.init_weights}")
    if not args.resume:
        # 恢复时以断点内的剩余局数、关卡顺序和超参数为准。
        args.stages = args.stages or [1, 2, 3, 4]
        args.episodes = args.episodes or 20_000
        args.preset = args.preset or "tutorial"
        args.sampler = args.sampler or "process"
        args.num_envs = args.num_envs or 4
        if args.async_train is None:
            args.async_train = True
        args.checkpoint_every = args.checkpoint_every or 500
        args.keep_every = args.keep_every or 500
    validate_args(parser, args)
    if not args.stages:
        parser.error("此断点没有多关训练配置。迁移单关策略请用 --init-weights 指定单独的网络权重。")
    return args


def main(argv=None):
    args = parse_args(argv)
    cycles, extra = divmod(args.episodes, len(args.stages))
    quota = {stage: cycles for stage in args.stages}
    for i in range(extra):
        quota[args.stages[(args.start_episode + i) % len(args.stages)]] += 1
    print(f"episodes={args.episodes} start_episode={args.start_episode} target_episode={args.target_episode} "
          f"preset={args.preset} device={args.device} sampler={args.sampler} "
          f"num_envs={args.num_envs} async_train={args.async_train}", flush=True)
    print("本次各关局数 " + " ".join(f"1-{s}={n}" for s, n in quota.items()), flush=True)
    if args.dry_run:
        print(f"checkpoint_every={args.checkpoint_every} keep_every={args.keep_every} "
              f"source={args.resume or args.init_weights or 'scratch'}")
        return
    run(args)


if __name__ == "__main__":
    main()
