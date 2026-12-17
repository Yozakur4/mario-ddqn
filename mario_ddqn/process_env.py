"""每个模拟器独占一个 CPU 子进程，通过共享内存交付新增灰度帧。"""

import multiprocessing as mp
import os
import random
import signal
import traceback
import warnings
from contextlib import closing, contextmanager, nullcontext, redirect_stderr, suppress
from io import StringIO


FRAME_SIZE = 84


def _frame_view(buffer):
    import numpy as np

    return np.frombuffer(buffer, dtype=np.uint8).reshape(FRAME_SIZE, FRAME_SIZE)


def _worker(pipe, buffer, seed, env_id, factory):
    # 主进程处理整个进程组收到的停止信号，子进程需要继续完成正在采样的局。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # 避免每个模拟器再启动一组数值计算线程。
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    with pipe:
        try:
            import numpy as np

            random.seed(seed)
            np.random.seed(seed % 2**32)
            if factory is None:
                # Gym 的导入提示和环境版本提示只需显示一次。
                if env_id > 1:
                    warnings.filterwarnings("ignore", module=r"gym\.envs\.registration")
                    warnings.filterwarnings("ignore", category=DeprecationWarning,
                                            module=r"gym\.utils\.passive_env_checker")
                with redirect_stderr(StringIO()) if env_id > 1 else nullcontext():
                    from mario_ddqn.environment import MarioEnv
                factory = MarioEnv
            shared = _frame_view(buffer)
            with closing(factory()) as env:
                pipe.send((True, env.actions))
                while True:
                    command = pipe.recv()
                    if command is None:
                        return
                    if isinstance(command, tuple) and command[0] == "reset":
                        stage = command[1]
                        state = env.reset() if stage is None else env.reset(stage=stage)
                        shared[:] = state[-1]
                        pipe.send((True, None))
                    else:
                        state, reward, terminal, truncated, success = env.step(command)
                        shared[:] = state[-1]
                        pipe.send((True, (reward, terminal, truncated, success, env.max_x)))
        except (EOFError, BrokenPipeError):
            return
        except Exception:
            with suppress(OSError):
                pipe.send((False, traceback.format_exc()))


class _ProcessEnv:
    def __init__(self, ctx, env_id, seed, factory):
        self.env_id = env_id
        self._waiting = False
        self._frames = ()
        buffer = ctx.RawArray("B", FRAME_SIZE * FRAME_SIZE)
        self._shared = _frame_view(buffer)
        self._pipe, child = ctx.Pipe()
        self._process = ctx.Process(
            target=_worker, args=(child, buffer, seed, env_id, factory),
            name=f"mario-env-{env_id}", daemon=True,
        )
        try:
            self._process.start()
        except BaseException:
            self._pipe.close()
            raise
        finally:
            child.close()
        self.pid = self._process.pid

    def _receive(self):
        try:
            if not self._pipe.poll(60):
                raise RuntimeError(f"采样进程 {self.env_id} 超过 60 秒未响应，PID={self.pid}")
            ok, result = self._pipe.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"采样进程 {self.env_id} 意外断开，PID={self.pid}") from exc
        if not ok:
            raise RuntimeError(f"采样进程 {self.env_id} 运行失败\n{result}")
        return result

    def _send(self, command):
        if self._waiting:
            raise RuntimeError("上一个动作的结果尚未接收")
        try:
            self._pipe.send(command)
        except OSError as exc:
            raise RuntimeError(f"采样进程 {self.env_id} 无法接收指令，PID={self.pid}") from exc

    def _snapshot(self):
        # 子进程收到下一条指令后会覆写共享区。回放池需要独立且不可变的帧。
        image = self._shared.copy()
        image.flags.writeable = False
        return image

    def reset(self, *, stage=None):
        self._send(("reset", stage))
        self._receive()
        self.max_x = 0
        self._frames = (self._snapshot(),) * 4
        return self._frames

    def send_step(self, action):
        self._send(int(action))
        self._waiting = True

    def recv_step(self):
        if not self._waiting:
            raise RuntimeError("尚未派发动作")
        reward, terminal, truncated, success, self.max_x = self._receive()
        self._frames = self._frames[1:] + (self._snapshot(),)
        self._waiting = False
        return self._frames, reward, terminal, truncated, success

    def stop(self):
        with suppress(OSError):
            self._pipe.send(None)
        self._pipe.close()

    def join(self):
        self._process.join(timeout=3)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=2)
        self._process.close()


@contextmanager
def process_envs(count, seed, factory=None):
    """使用 spawn 隔离 CUDA。先并发启动全部环境，再逐个确认初始化结果。"""
    ctx = mp.get_context("spawn")
    envs = []
    try:
        for i in range(count):
            envs.append(_ProcessEnv(ctx, i + 1, seed + i, factory))
        for env in envs:
            env.actions = env._receive()
        yield envs
    finally:
        for env in envs:
            env.stop()
        for env in envs:
            env.join()
