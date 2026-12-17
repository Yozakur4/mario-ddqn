"""复测固定的 DDQN 权重，复用项目环境、预测网络与演示端的随机动作顺序。"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter
from contextlib import ExitStack, closing
from functools import partial

PROJECT = Path(__file__).resolve().parents[1]
WEIGHTS = PROJECT / "artifacts" / "overnight-20261217" / "weights"
if not __package__:
    sys.path.insert(0, str(PROJECT))


def run_set(agent, envs, use_workers, epsilon, start, count, emit):
    # 一个固定起点、同一关卡，纯贪心不重复计样本。每个带探索的种子独立初始化。
    seeds = iter(range(start, start + (1 if epsilon == 0 else count)))
    def new_run(env):
        seed = next(seeds, None)
        if seed is None:
            return None
        return dict(seed=seed, env=env, rng=random.Random(seed), state=env.reset(),
                    steps=0, reward=0.0, jump=0, hold=0, longest=0, idle=0, stall=0,
                    explore=0, changed=0, pos=0)

    active = [item for e in envs if (item := new_run(e)) is not None]
    results = []
    while active:
        choices = agent.act_batch([item["state"] for item in active], [0.] * len(active))
        for item, choice in zip(active, choices):
            rng = item["rng"]
            action = choice
            if epsilon > 0 and rng.random() < epsilon:
                item["explore"] += 1
                action = rng.randrange(agent.actions)
                item["changed"] += int(choice != action)
            item["action"] = action
            if use_workers:
                item["env"].send_step(action)
        following = []
        for item in active:
            env, action = item["env"], item["action"]
            state, reward, done, truncated, win = env.recv_step() if use_workers else env.step(action)
            item["state"] = state
            item["steps"] += 1
            item["reward"] += float(reward)
            item["jump"] += int(action == 1)
            item["hold"] = item["hold"] + 1 if action == 1 else 0
            item["longest"] = max(item["hold"], item["longest"])
            item["idle"] = 0 if env.max_x > item["pos"] else item["idle"] + 1
            item["stall"] = max(item["stall"], item["idle"])
            item["pos"] = env.max_x
            if done or truncated or win:
                row = {k: item[k] for k in ("seed", "steps", "reward", "jump", "longest",
                                             "stall", "explore", "changed")}
                row.update(epsilon=epsilon, max_x=env.max_x, success=int(win), truncated=int(truncated))
                emit(row)
                results.append(row)
                item = new_run(env)
            if item is not None:
                following.append(item)
        active = following
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", help="权重文件路径或 weights 中的文件名（省略 .pt）")
    parser.add_argument("--name", required=True, help="结果批次名，每次使用新名称")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3, 4), default=1, help="世界 1 的关卡编号")
    parser.add_argument("--epsilon", nargs="+", type=float, default=[0.0])
    parser.add_argument("--start", type=int, default=10001)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if any(not 0 <= e <= 1 for e in args.epsilon) or len(set(args.epsilon)) != len(args.epsilon):
        parser.error("请输入不同的 0 到 1 之间的 ε")
    if min(args.processes, args.count, args.threads) < 1:
        parser.error("进程、线程及种子数应为正数")
    if Path(args.name).name != args.name or not args.name:
        parser.error("批次名不能包含路径")
    files = [Path(x).resolve() if Path(x).is_file() else WEIGHTS / (x + ".pt")
             for x in args.weights]
    if len({p.stem for p in files}) != len(files) or not all(p.is_file() for p in files):
        parser.error("权重路径缺失或样本名称重复")
    out = PROJECT / "runs" / "checks" / (args.name + ".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix(".json").exists():
        parser.error("该批次已有记录，请指定不同的 --name")
    os.chdir(PROJECT)
    import torch
    from mario_ddqn.agent import MarioAgent
    from mario_ddqn.environment import MarioEnv
    from mario_ddqn.process_env import process_envs
    torch.set_num_threads(args.threads)
    model = MarioAgent(2, torch.device(args.device), tutorial=True)
    model.online.eval()
    meta = dict(vars(args), torch=str(torch.__version__), models={})
    with ExitStack() as stack, torch.inference_mode():
        factory = partial(MarioEnv, stage=args.stage)
        if args.processes == 1:
            envs = [stack.enter_context(closing(factory()))]
        else:
            envs = stack.enter_context(process_envs(args.processes, args.start, factory=factory))
        f = stack.enter_context(out.open("x", encoding="utf-8", newline=""))
        writer = None
        for p in files:
            data = p.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            model.online.load_state_dict(state)
            if not all(torch.isfinite(v).all() for v in state.values()):
                raise ValueError("权重包含非有限值")
            meta["models"][p.stem] = {"path":str(p), "sha256":digest}
            out.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            def emit(row):
                nonlocal writer
                record = {"level": f"1-{args.stage}", "model": p.stem, **row}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                f.flush()

            for eps in args.epsilon:
                before = perf_counter()
                rows = run_set(model, envs, args.processes > 1, eps, args.start, args.count, emit)
                duration = perf_counter() - before
                n = len(rows)
                assert n == (1 if eps == 0 else args.count)
                mean = lambda k: statistics.mean(r[k] for r in rows)
                print(f"{p.stem} e={eps:g} win={sum(r['success'] for r in rows)}/{n} "
                      f"x={mean('max_x'):.1f} reward={mean('reward'):.1f} "
                      f"steps={mean('steps'):.0f} longest_jump={mean('longest'):.1f} "
                      f"max_stall={mean('stall'):.1f} sps={n*mean('steps')/duration:.1f} "
                      f"elapsed={duration:.1f}", flush=True)
        assert model.updates == 0
    print(out, flush=True)


if __name__ == "__main__":
    main()
