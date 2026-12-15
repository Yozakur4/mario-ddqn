# Mario Double DQN

用 PyTorch 在 `SuperMarioBros-1-1-v0` 训练智能体，比较随机操作和训练后贪心策略的每局最远横坐标、回报及通关率。参考 [PyTorch 官方 Mario 教程](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)。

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

训练默认先积累 10,000 个决策步，再每 3 步更新一次在线网络。每 100 局及训练结束时将已更新的模型写入本次输出目录的 `model.pt`。每次训练从头开始，权重用于评估。默认按 CUDA、MPS、CPU 的顺序选择可用设备，也可通过 `--device cpu`、`--device mps` 或 `--device cuda` 指定设备。

把下方的 `<训练目录>` 替换为训练时控制台打印的 `output` 路径。

```bash
python main.py eval --checkpoint "<训练目录>/model.pt" --episodes 10
```

每次运行都会在 `runs/` 下生成独立目录。打开 `metrics.csv` 可查看每局决策步数、累计奖励、最远横坐标 `max_x`、是否通关、局末探索率、累计更新次数和当局平均损失。评估采用纯贪心动作，固定关卡可能重复产生相同轨迹。比较 `mean_max_x` 时应使用相同关卡和动作集合，并记录重复轨迹。训练产物保留在本机，不随 Git 同步。

## 现场演示

在有桌面和 Tk 支持的 Python 环境中运行。默认读取 `runs/*-train/model.pt` 中最近写入的权重，也可以指定某次训练。演示只做推理，不更新网络或写入训练文件。

```bash
python demo.py
python demo.py --checkpoint "<训练目录>/model.pt" --device cuda
```

窗口打开后按空格开始或暂停，按右方向键执行一次决策，按 R 重置，按 Esc 退出。默认速度为 0.25 倍，可切换到 0.5 倍或原速。左侧是执行动作后的模拟器画面，右侧显示选择该动作时两个动作的 Q 值、执行次数和本局指标。每次决策最多推进 4 帧。

模型始终选择 Q 值最大的动作。点击“切换到随机对照”后按空格，可查看同一关卡下的随机策略。每次重置都使用同一个随机种子（默认 2026），方便重复讲解。多局统计仍使用 `main.py random` 和 `main.py eval`。

## 代码阅读顺序

1. [environment.py](environment.py) 将动作限制为向右或向右跳，重复至多 4 帧并累积奖励。连续 4 张 84×84 灰度图构成状态。
2. [agent.py](agent.py) 用卷积网络输出两个 Q 值。`act` 负责 ε-greedy 探索，`learn` 从回放池随机抽样，`ddqn_target` 用在线网络选择下一动作、目标网络计算该动作的价值。真正终止时只保留即时奖励。
3. [main.py](main.py) 负责交互、训练、评估和保存数据。为适配 8 GB Mac，回放池使用 20,000 条共享灰度帧的经验。热身后探索率在 100,000 个决策步内从 1 降至 0.1，每 1,000 次梯度更新同步一次目标网络。这些设置可按实验需求调整。
