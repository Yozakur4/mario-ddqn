# Mario Double DQN

用 PyTorch 训练 Double DQN 智能体。默认单关训练使用 `SuperMarioBros-1-1-v0`，多关训练与复测可选 1-1 至 1-4。参考 [PyTorch 官方 Mario 教程](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)。

## 从这里开始

所有命令都在 `mario-ddqn/` 根目录执行。训练、评估和演示沿用原入口。

| 位置 | 用途 |
| --- | --- |
| [main.py](main.py) · [demo.py](demo.py) | 训练、恢复、评估与交互演示 |
| [mario_ddqn/](mario_ddqn/) | DDQN、游戏环境、采样、经验回放与断点 |
| [scripts/](scripts/) | 多关联合训练、复测与采样性能比较 |
| [tests/](tests/) | 单元测试、多进程和断点恢复测试 |
| [docs/training.md](docs/training.md) | 4090 D 配置、并行训练、追加局数、恢复和指标说明 |
| `runs/` | 本机训练目录、实时输出和新复测结果 |
| `artifacts/` | 本机历史报告、权重、完整断点、原始压缩包和日志 |

本机的 `artifacts/README.md` 列出了各阶段的报告、演示和断点，`artifacts/模型索引.csv` 可按局号和决策步查找权重。Git 只同步代码、测试和文档。换设备时单独复制需要的模型或完整断点。

## 安装

推荐 Python 3.10。从项目根目录运行。已在本机创建并安装依赖的环境可以直接激活。

**macOS**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell / RTX 4070 Laptop**

```powershell
git clone https://github.com/Yozakur4/mario-ddqn.git
cd mario-ddqn
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

CUDA 检查应显示 `True`。如需其他 CUDA 版本，可查阅 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。编译 nes-py 需要 C++ 工具链，macOS 可安装 Xcode Command Line Tools，Windows 可安装 Visual Studio Build Tools 的 C++ 桌面开发组件。项目固定 NumPy 1.26.4 以兼容旧版 Gym。运行时可能看到 Gym 维护状态和 v0 版本提示。

## 运行

```bash
python -m unittest -v
python main.py random --episodes 10
python main.py train --episodes 2 --warmup 32
```

最后一条命令用于快速验证。检查 `updates` 是否大于零、`loss` 是否有值。正式实验可从以下设置开始。

```bash
python main.py train --episodes 1000 --seed 42
```

训练默认先积累 10,000 个决策步，再每 3 步更新一次在线网络。每 100 局及保存断点时将已更新的模型写入本次输出目录的 `model.pt`。省略 `--warm-start` 和 `--resume` 时从头开始。默认按 CUDA、MPS、CPU 的顺序选择可用设备，也可通过 `--device cpu`、`--device mps` 或 `--device cuda` 指定设备。

把下方的 `<训练目录>` 替换为训练时控制台打印的 `output` 路径。

```bash
python main.py eval --checkpoint "<训练目录>/model.pt" --episodes 10
```

每次运行都会在 `runs/` 下生成独立目录。打开 `metrics.csv` 可查看每局决策步数、累计奖励、最远横坐标 `max_x`、是否通关、局末探索率、累计更新次数和当局平均损失。评估采用纯贪心动作，固定关卡可能重复产生相同轨迹。比较 `mean_max_x` 时应使用相同关卡和动作集合，并记录重复轨迹。训练产物保留在本机，不随 Git 同步。

多进程训练、调整学习率、保存指定局号的权重和断点恢复详见[训练指南](docs/training.md)。

## 多关联合训练

[任务脚本](scripts/train_multistage.py) 把四个关卡的经验交给同一个 DDQN 学习。先预览局数分配，去掉 `--dry-run` 后开始训练。

```bash
python -m scripts.train_multistage --stages 1 2 3 4 --episodes 20000 --dry-run
```

默认从头训练，每关 5,000 局。输出独立保存到 `runs/multistage/`，保留现有的单关权重和演示选择。加载旧权重、断点恢复、分关统计以及 4090 D 命令见[多关训练指南](docs/multistage.md)。

## 复测与采样测速

在同一组种子上复测指定权重。以下命令在 1-2 运行，换成 `--stage 1` 可在训练关卡复测。将权重路径替换为实际文件，每次使用新的批次名。

```bash
python -m scripts.evaluate "<训练目录>/model.pt" --name test-1-2 --stage 2 --epsilon 0 0.005 --start 20001 --count 100 --processes 2
```

固定起点时，ε 为 0 只跑一局，ε 大于 0 时每个种子跑一局。结果保存到 `runs/checks/<批次名>.csv` 和同名 JSON，包含关卡、种子、动作统计和权重摘要。

以下命令对比多线程与多进程采样速度，并核对两种方式采集的帧和奖励。它不加载训练模型。

```bash
python -m scripts.benchmark_sampling --num-envs 4 --rounds 60 --repeats 3
```

## 现场演示

在有桌面和 Tk 支持的 Python 环境中运行。默认读取 `runs/*-train/model.pt` 中最近写入的权重，也可以指定某次训练。演示只做推理，不更新网络或写入训练文件。

```bash
python demo.py
python demo.py --device cpu --epsilon 0.1 --seed 88
python demo.py --checkpoint "<训练目录>/model.pt" --device cuda
```

窗口打开后按空格开始或暂停，按右方向键执行一次决策，按 R 重置，按 Esc 退出。默认速度为 0.25 倍，可切换到 0.5 倍或原速。左侧是执行动作后的模拟器画面，右侧显示选择该动作时两个动作的 Q 值、执行次数和本局指标。每次决策最多推进 4 帧。

在窗口上方填写**探索率 ε** 和**随机种子**，按回车或点击“应用并重置”，再按空格开始。编辑时自动暂停，按 Esc 可放弃编辑。也可在启动时传入 `--epsilon` 和 `--seed`，默认分别为 0 和 2026。

- ε 取值范围为 0 到 1。0 表示每步选择 Q 值最大的动作。0.1 表示每步有 10% 的概率从全部动作中随机选择，可能恰好选到 Q 值最大的动作。1 表示完全随机。
- 种子是控制动作探索的整数。重置会重建同一随机序列。纯贪心时改变种子不会改变动作。右侧会显示上一步的选择方式和累计探索次数。
- 点击“切换到随机对照”时固定 ε 为 1，切回模型会恢复原来的 ε。相同权重、参数和运行环境便于复测，跨设备或不同推理批量下的轨迹可能有差异。

演示设置只影响本次窗口，不改动模型文件或训练配置。多局统计仍使用 `main.py random` 和 `main.py eval`。

## 代码阅读顺序

1. [environment.py](mario_ddqn/environment.py) 将动作限制为向右或向右跳，重复至多 4 帧并累积奖励。连续 4 张 84×84 灰度图构成状态。
2. [agent.py](mario_ddqn/agent.py) 用卷积网络输出两个 Q 值。`act_batch` 负责批量 ε-greedy 探索，`learn` 从回放池随机抽样，`ddqn_target` 用在线网络选择下一动作、目标网络计算该动作的价值。真正终止时只保留即时奖励。
3. [sampling.py](mario_ddqn/sampling.py) 管理环境调度和异步采样。[process_env.py](mario_ddqn/process_env.py) 负责进程通信、共享帧和退出清理。[replay.py](mario_ddqn/replay.py) 按写入顺序管理环形回放池。
4. [main.py](main.py) 负责训练、评估和保存数据。笔记本默认配置保留 20,000 条经验。热身后探索率在 100,000 个决策步内从 1 降至 0.1，每 1,000 次梯度更新同步一次目标网络。
5. [checkpoints.py](mario_ddqn/checkpoints.py) 读取旧权重和训练进度，保存并恢复完整断点。
