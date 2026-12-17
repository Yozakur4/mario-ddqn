"""在现有 1-1 模拟器中查看已训练模型的单局推理。"""

import argparse
import random
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from mario_ddqn.agent import MarioAgent, choose_device
from mario_ddqn.environment import MarioEnv


def parse_epsilon(value):
    try:
        epsilon = float(value)
        if 0 <= epsilon <= 1:
            return epsilon
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("探索率 ε 需为 0 到 1 之间的数字")


def parse_seed(value):
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("随机种子需为整数") from None


class Episode:
    """每次推进一次决策，保留本步选动作时的 Q 值和执行后的结果。"""

    def __init__(self, env, agent, seed, epsilon=0.0):
        self.env = env
        self.agent = agent
        self.seed = seed
        self.epsilon = parse_epsilon(epsilon)
        self.reset()

    @property
    def active_epsilon(self):
        return 1.0 if self.baseline else self.epsilon

    def reset(self, baseline=False):
        self.baseline = baseline
        self.rng = random.Random(self.seed)
        self.exploring = False
        self.explorations = 0
        self.state = self.env.reset()
        self.steps = 0
        self.reward = 0.0
        self.counts = [0, 0]
        self.action = self.values = None
        self.result = ""

    def advance(self):
        if self.result:
            return
        # 与训练时的 ε-greedy 顺序一致，探索可能恰好选中贪心动作。
        eps = self.active_epsilon
        self.exploring = eps > 0 and self.rng.random() < eps
        if not self.baseline:
            self.values = self.agent.q_values(self.state).tolist()
        if self.exploring:
            self.action = self.rng.randrange(self.agent.actions)
            self.explorations += 1
        else:
            self.action = max(range(self.agent.actions), key=self.values.__getitem__)
        self.state, reward, terminal, truncated, success = self.env.step(self.action)
        self.reward += reward
        self.steps += 1
        self.counts[self.action] += 1
        if success:
            self.result = "已通关"
        elif terminal or truncated:
            self.result = "未通关" if terminal else "本局截断"


BG, PANEL, INK = "#eff3f6", "#142c40", "#102538"
MUTED, MINT = "#b3c9d9", "#63e2c0"
FONT = "Microsoft YaHei UI"


class Viewer:
    def __init__(self, root, episode, checkpoint):
        import tkinter as tk

        self.root = root
        self.episode = episode
        self.timer = None
        self.running = False
        self.speed = 0.25
        root.title("DDQN  ·  关卡 1-1  ·  " + checkpoint.parent.name)
        root.configure(bg=BG, padx=18, pady=14)
        root.resizable(False, False)
        self.header = tk.Label(root, bg=BG, fg=INK, font=(FONT, -21, "bold"))
        self.header.grid(row=0, column=0, sticky="w", pady=(0, 12))
        self.switch = self.button(root, "切换到随机对照", self.swap)
        self.switch.grid(row=0, column=1, sticky="e", pady=(0, 12))
        settings = tk.Frame(root, bg=BG)
        settings.grid(row=1, columnspan=2, sticky="ew", pady=(0, 12))
        self.epsilon_text = tk.StringVar(root, str(episode.epsilon))
        self.seed_text = tk.StringVar(root, str(episode.seed))
        self.fields = []
        for label, var in (("探索率 ε", self.epsilon_text), ("随机种子", self.seed_text)):
            tk.Label(settings, text=label, bg=BG, fg=INK, font=(FONT, -15)).pack(side="left")
            field = tk.Entry(settings, textvariable=var, width=10, font=(FONT, -16),
                             justify="center", bg="white", fg=INK, insertbackground=INK)
            field.pack(side="left", padx=(6, 16), ipady=3)
            field.bind("<FocusIn>", self.edit)
            field.bind("<Return>", lambda event: self.restart())
            field.bind("<Escape>", self.cancel_edit)
            self.fields.append(field)
        self.apply_button = self.button(settings, "应用并重置", self.restart)
        self.apply_button.pack(side="left")
        self.hint = tk.Label(settings, bg=BG, font=(FONT, -13), anchor="e")
        self.hint.pack(side="right")
        self.sync_fields()

        self.screen = tk.Label(root, bd=0, highlightthickness=0, bg=PANEL)
        self.screen.grid(row=2, column=0)
        self.panel = tk.Canvas(root, width=304, height=480, bg=PANEL, highlightthickness=0)
        self.panel.grid(row=2, column=1)
        controls = tk.Frame(root, bg=BG)
        controls.grid(row=3, columnspan=2, sticky="ew", pady=(14, 0))
        self.play = self.button(controls, "开始", self.toggle, True)
        self.play.pack(side="left")
        for title, fn in [("单步", self.step), ("重新开始", self.restart)]:
            self.button(controls, title, fn).pack(side="left", padx=(10, 0))
        self.rate = self.button(controls, "速度  0.25×", self.cycle_speed)
        self.rate.pack(side="right")
        tk.Label(controls, text="空格  播放 / 暂停     →  单步     R  重置",
                 bg=BG, fg="#445f74", font=(FONT, -13)).pack(side="right", padx=18)
        for key, fn in [("<space>", self.toggle), ("<Right>", self.step),
                        ("r", self.restart), ("<Escape>", root.destroy)]:
            root.bind(key, lambda event, callback=fn:
                      callback() if event.widget not in self.fields else None)
        self.draw()

    @staticmethod
    def button(parent, title, command, primary=False):
        import tkinter as tk

        return tk.Button(parent, text=title, command=command, bd=0, padx=17, pady=8,
                         bg="#006855" if primary else "white", cursor="hand2",
                         activebackground="#cee6e1", takefocus=False,
                         fg="white" if primary else INK, font=(FONT, -15, "bold"))

    def edit(self, event):
        if self.running:
            self.pause()
            self.draw()
        self.hint.configure(text="回车应用并重置，Esc 取消编辑", fg="#445f74")

    def sync_fields(self):
        e = self.episode
        self.epsilon_text.set(str(e.active_epsilon))
        self.fields[0].configure(state="disabled" if e.baseline else "normal")
        self.seed_text.set(str(e.seed))
        self.hint.configure(text="对照模式固定为完全随机" if e.baseline else "ε = 0 纯贪心，ε = 1 完全随机",
                            fg="#445f74")

    def cancel_edit(self, event):
        self.sync_fields()
        self.root.focus_set()
        return "break"

    def apply_settings(self, *, reset=False, swap=False):
        e = self.episode
        try:
            epsilon = e.epsilon if e.baseline else parse_epsilon(self.epsilon_text.get())
            seed = parse_seed(self.seed_text.get())
        except argparse.ArgumentTypeError as exc:
            self.hint.configure(text=str(exc), fg="#af3526")
            return False
        if reset or swap or (epsilon, seed) != (e.epsilon, e.seed):
            e.epsilon, e.seed = epsilon, seed
            e.reset(not e.baseline if swap else e.baseline)
        self.sync_fields()
        self.root.focus_set()
        return True

    def draw(self):
        from PIL import ImageTk

        e = self.episode
        image = Image.fromarray(e.env.rgb).resize((512, 480), Image.Resampling.NEAREST)
        self.frame = ImageTk.PhotoImage(image, master=self.root)
        self.screen.configure(image=self.frame)
        tag = "随机对照" if e.baseline else "DDQN"
        self.header.configure(text=f"1-1    /    {tag}   ·   ε = {e.active_epsilon:g}   ·   种子 {e.seed}")
        self.switch.configure(text="切换到模型" if e.baseline else "切换到随机对照")
        self.play.configure(text="再演示一次" if e.result else "暂停" if self.running
                            else "继续" if e.steps else "开始")
        panel = self.panel
        panel.delete("all")

        def label(x, y, text, size=15, shade=MUTED, right=False, bold=False):
            panel.create_text(x, y, text=text, fill=shade, anchor="e" if right else "w",
                              font=(FONT, -size, "bold" if bold else "normal"))

        status = e.result or ("推理中" if self.running else "已暂停" if e.steps else "准备就绪")
        label(22, 33, status, 20, MINT if e.result != "未通关" else "#ffb28a", bold=True)
        label(282, 33, str(e.agent.device).upper(), 14, right=True)
        panel.create_line(22, 63, 282, 63, fill="#36526a")
        for i, (title, value) in enumerate([("决策步数", e.steps),
                                            ("最远横坐标", e.env.max_x if e.steps else "—"),
                                            ("累计奖励", f"{e.reward:.1f}")]):
            y = 96 + 47 * i
            label(22, y, title)
            label(282, y, value, 23, "white", right=True, bold=True)
        panel.create_line(22, 225, 282, 225, fill="#36526a")
        label(22, 257, "上一步的动作", 16, "white", bold=True)
        label(282, 257, "执行次数" if e.baseline else "Q 值", right=True)
        for i, name in enumerate(("向右", "向右 + A")):
            y = 305 + 53 * i
            selected = e.action == i
            color = MINT if selected else MUTED
            panel.create_rectangle(18, y-22, 286, y+22, width=0,
                                   fill="#184c4b" if selected else "#203c52")
            value = str(e.counts[i]) if e.baseline else f"{e.values[i]:.3f}" if e.values else "—"
            label(30, y, name, 16, color, bold=selected)
            label(274, y, value, 16, color, right=True, bold=selected)
        label(22, 416, f"向右 {e.counts[0]} 次    ·    向右 + A {e.counts[1]} 次", 14, "white")
        source = "随机探索" if e.exploring else "贪心选择"
        if e.steps:
            label(22, 449, f"上一步{source}    ·    累计探索 {e.explorations} 次", 14,
                  "#ffbf82" if e.exploring else MUTED)
        else:
            label(22, 449, f"每步随机选择的概率为 {e.active_epsilon:.1%}", 14)

    def pause(self):
        self.running = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def tick(self):
        self.timer = None
        start = perf_counter()
        self.episode.advance()
        if self.episode.result:
            self.running = False
        self.draw()
        if self.running:
            # 每次决策至多推进 4 帧，以 60 帧/秒为原速。
            delay = 4 / (60 * self.speed) - (perf_counter() - start)
            self.timer = self.root.after(max(1, round(1000 * delay)), self.tick)

    def toggle(self):
        if self.running:
            self.pause()
            self.draw()
        elif self.apply_settings(reset=bool(self.episode.result)):
            self.running = True
            self.tick()

    def step(self):
        self.pause()
        if self.apply_settings():
            self.tick()

    def restart(self):
        self.pause()
        self.apply_settings(reset=True)
        self.draw()

    def swap(self):
        self.pause()
        self.apply_settings(swap=True)
        self.draw()

    def cycle_speed(self):
        self.speed = {0.25: 0.5, 0.5: 1, 1: 0.25}[self.speed]
        self.rate.configure(text=f"速度  {self.speed}×")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="指定模型，默认选择最近写入的训练权重")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--epsilon", type=parse_epsilon, default=0.0, help="探索率 0～1，默认纯贪心")
    parser.add_argument("--seed", type=parse_seed, default=2026, help="模型探索和随机对照的动作种子")
    args = parser.parse_args()
    import tkinter as tk

    path = args.checkpoint
    if path is None:
        runs = Path(__file__).resolve().parent / "runs"
        path = max(runs.glob("*-train/model.pt"), key=lambda p: p.stat().st_mtime, default=None)
    if path is None or not path.is_file():
        parser.error("找不到训练权重，请用 --checkpoint 指定已有的 model.pt")
    device = choose_device(args.device)
    env = MarioEnv()
    try:
        agent = MarioAgent(env.actions, device)
        agent.online.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        agent.online.eval()
        print(f"checkpoint={path.resolve()} device={device}", flush=True)
        root = tk.Tk()
        Viewer(root, Episode(env, agent, args.seed, args.epsilon), path.resolve())
        root.mainloop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
