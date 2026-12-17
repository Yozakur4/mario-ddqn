"""在 mario-ddqn 根目录运行。只比较采样，不加载 PyTorch、训练或写入模型。"""
import argparse
import contextlib
import multiprocessing as mp
import random
import statistics
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mario_ddqn.environment import MarioEnv


def step(env, action):
    state, reward, terminal, truncated, success = env.step(action)
    # 采样器只需向主进程交付新增帧。终局时另传新一局初始帧。
    first = env.reset()[-1] if terminal or truncated else None
    return state[-1], reward, terminal, truncated, success, first


def worker(pipe):
    with pipe, contextlib.closing(MarioEnv()) as env:
        env.reset()
        pipe.send(True)
        while True:
            try:
                action = pipe.recv()
            except EOFError:
                return
            if action is None:
                return
            pipe.send(step(env, action))


@contextlib.contextmanager
def processes(n):
    ctx = mp.get_context("spawn")
    workers = []
    try:
        for _ in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child,))
            p.start()
            child.close()
            workers.append((parent, p))
        for pipe, _ in workers:
            if not pipe.poll(60) or not pipe.recv():
                raise TimeoutError("模拟器启动超时")

        def advance(actions):
            for (pipe, _), action in zip(workers, actions):
                pipe.send(action)
            return [pipe.recv() for pipe, _ in workers]

        yield advance
    finally:
        for pipe, _ in workers:
            with contextlib.suppress(OSError):
                pipe.send(None)
            pipe.close()
        for _, p in workers:
            p.join(3)
            if p.is_alive():
                p.terminate()
                p.join()


@contextlib.contextmanager
def threads(n):
    with contextlib.ExitStack() as stack:
        envs = [stack.enter_context(contextlib.closing(MarioEnv())) for _ in range(n)]
        for env in envs:
            env.reset()
        with ThreadPoolExecutor(max_workers=n) as pool:
            yield lambda actions: list(pool.map(step, envs, actions))


def measure(factory, n, rounds, repeats):
    rng = random.Random(42)
    checksum = 0
    speeds = []
    with factory(n) as advance:
        for _ in range(10):
            advance([rng.randrange(2) for _ in range(n)])
        for _ in range(repeats):
            batches = [[rng.randrange(2) for _ in range(n)] for _ in range(rounds)]
            start = time.perf_counter()
            for actions in batches:
                for frame, r, terminal, truncated, success, first in advance(actions):
                    checksum = zlib.crc32(frame, checksum)
                    checksum = zlib.crc32(repr((r, terminal, truncated, success)).encode(), checksum)
                    if first is not None:
                        checksum = zlib.crc32(first, checksum)
            speeds.append(n * rounds / (time.perf_counter() - start))
    rate = statistics.median(speeds)
    print(f"{factory.__name__} n={n} median={rate:.1f} steps/s, runs={[round(s, 1) for s in speeds]}, crc={checksum:08x}", flush=True)
    return rate, checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.num_envs, args.rounds, args.repeats) < 1:
        parser.error("参数均需为正数")
    a, x = measure(threads, args.num_envs, args.rounds, args.repeats)
    b, y = measure(processes, args.num_envs, args.rounds, args.repeats)
    if x != y:
        raise SystemExit("两种采样结果不一致，需要核查")
    print(f"Same samples. Processes / threads = {b/a:.2f}x (sampling only)")
