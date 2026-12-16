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

训练默认先积累 10,000 个决策步，再每 3 步更新一次在线网络。每 100 局及保存断点时将已更新的模型写入本次输出目录的 `model.pt`。省略 `--warm-start` 和 `--resume` 时从头开始。默认按 CUDA、MPS、CPU 的顺序选择可用设备，也可通过 `--device cpu`、`--device mps` 或 `--device cuda` 指定设备。

把下方的 `<训练目录>` 替换为训练时控制台打印的 `output` 路径。

```bash
python main.py eval --checkpoint "<训练目录>/model.pt" --episodes 10
```

每次运行都会在 `runs/` 下生成独立目录。打开 `metrics.csv` 可查看每局决策步数、累计奖励、最远横坐标 `max_x`、是否通关、局末探索率、累计更新次数和当局平均损失。评估采用纯贪心动作，固定关卡可能重复产生相同轨迹。比较 `mean_max_x` 时应使用相同关卡和动作集合，并记录重复轨迹。训练产物保留在本机，不随 Git 同步。

## 4090D 上运行 PyTorch 教程参数

在装有 NVIDIA 驱动、Python 3.10 和 C++ 编译器的 Linux 主机上，进入项目根目录，使用独立环境。下面采用 CUDA 12.8 版 PyTorch。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(0))"
python -m unittest -v
```

核对设备名为 RTX 4090 D 后，从头开始训练。教程演示为 40 局，以下按其长训练建议设置 40,000 局。请在持久终端中运行，确保输出目录位于持久磁盘。

```bash
python -u main.py train --preset tutorial --device cuda --episodes 40000 --seed 42
```

`tutorial` 采用 Adam，学习率 0.00025，折扣因子 0.9，批量 32，回放容量 100,000。探索率从 1 开始，每个决策步乘以 0.99999975，下限 0.1。预热 10,000 步，每 3 步学习一次，每 10,000 决策步同步目标网络。沿用项目的 Pillow 预处理和共享帧回放实现。省略 `--preset` 时使用此前的笔记本参数。

每次运行将实际参数写入 `runs/<时间戳>-train/config.json`，在 `metrics.csv` 增加累计决策步 `total_steps`。每 500,000 步单独保留一份在线网络权重，另按原有周期更新 `model.pt`。这些权重用于评估，无法恢复优化器与经验池。可在另一个终端按以下命令评估第一份快照，将路径替换为实际目录。

```bash
python main.py eval --device cpu --episodes 1 --checkpoint "runs/<时间戳>-train/step_000500000.pt"
```

### 16 核 CPU 与单张 4090 D 多进程异步训练

已有可用的 CUDA 环境时，沿用当前环境和 PyTorch 版本即可。以下命令在服务器的仓库目录执行，从头开始新实验。建议等上一轮训练结束，避免两个任务争用同一张显卡。

```bash
git pull --ff-only
python -u main.py train --preset tutorial --device cuda --async-train --sampler process --num-envs 12 --episodes 40000 --seed 42 2>&1 | tee -i training-process.log
```

启动日志应显示 `device=cuda`、`num_envs=12`、`async_train=True`、`sampler=process`。教程模式的 `config.json` 也会记录采样方式、环境数和种子。

`--sampler process` 使用 `spawn` 为每个环境启动一个常驻 CPU 子进程。子进程独立运行模拟器和图像预处理，Python 和 NumPy 的随机种子按环境编号从 `--seed` 开始递增。只有主进程加载 PyTorch，统一选择探索和贪心动作，维护一套在线网络、目标网络、优化器和回放池。

1. 每个子进程通过管道接收动作、返回奖励和终局信息。每个环境有独立的共享内存，单次只写一张 84×84 灰度帧。主进程复制新帧并复用前三帧，旧经验不会随共享内存被覆盖。
2. `--async-train` 让主进程先派发下一轮动作，再将上一轮经验按环境编号写入回放池并训练。子进程可以同时推进游戏。最多提前一轮，12 个活跃环境下动作所用的权重最多比同步方案少 4 次更新。
3. 最后一轮不再派发动作，全部剩余经验仍会用于学习。达到保存条件后，主线程保存更新后的 `model.pt`。

环形回放池只保存共享帧引用，可按下标直接抽样。当前和下一状态一起传输。CUDA 上的损失在有一局结束或已积累 128 次更新时批量读回。贪心选动作仍然需要读回网络预测。

将 `--sampler process` 换成 `--sampler thread`，并换用不同的日志文件名，就能做相同环境数的多线程对照。省略 `--sampler` 仍沿用线程版。去掉 `--async-train` 可关闭提前采样。`--num-envs` 在异步模式下默认 12，同步模式下默认 1。随机基线与评估沿用同步单环境。

## 追加训练与断点恢复

### 从旧版 40,000 局模型追加 20,000 局

将原训练目录中的 `model.pt`、`metrics.csv`、`config.json` 放在同一目录。下面以 AutoDL 数据盘中的一次训练为例，目录名按实际情况替换。旧的 `step_*.pt` 缺少对应局数，不能用于此命令。

```bash
cd ~/autodl-tmp/mario-ddqn
git pull --ff-only
python -u main.py train --device cuda \
  --warm-start runs/20261215-215918-180733-train/model.pt \
  --episodes 20000 2>&1 | tee -i training-continue.log
```

`--warm-start` 的 `--episodes` 表示**追加局数**，默认 20,000。启动时请核对 `start_episode=40000 target_episode=60000`。程序继承原配置的训练预设、种子、采样方式、并行环境数和异步开关。局号、累计决策步和累计更新次数从原日志末行接续，探索率仍按累计步数衰减。

旧的 `model.pt` 只有在线网络权重。导入时目标网络同步为同一份权重，Adam 和经验池重新初始化。教程配置会先用原策略再采集 10,000 个决策步，这期间 `updates` 保持不变，`loss` 为空。这些局计入追加的 20,000 局。

### 暂停、保存和恢复

训练每 1,000 局及结束时更新一次 `last.pt`，可用 `--checkpoint-every 500` 改为每 500 局。每个保存点会等待所有并行环境结束当前局，并提交异步队列里的经验。手动暂停时**按一次 Ctrl+C，等看到新的 `checkpoint=.../last.pt` 日志再关机**。Linux 上的 `tee -i` 会在此期间继续接收输出。强制杀进程或突然断电时，只能用最近一次写完的断点。

在服务器上用日志中最新的 `checkpoint=` 路径恢复。下方示例从首次追加训练的日志中读取路径，之后再次恢复时应改用最近那次训练的日志或直接指定文件。

```bash
last=$(sed -n 's/^checkpoint=\([^ ]*\).*/\1/p' training-continue.log | tail -1)
test -f "$last" && python -u main.py train --device cuda --resume "$last" 2>&1 | tee -i training-resume.log
```

- `--resume` 只需完整的 `last.pt`。例如从第 47,000 局恢复，目标仍为 60,000，程序只跑剩余 13,000 局。目标未完成时省略 `--episodes`。已完成的断点可用 `--resume <路径> --episodes 20000` 再追加 20,000 局。
- 断点包含两套网络、Adam、经验池、累计进度、预热截止步、目标局数、配置及学习进程的随机数状态。恢复时不会重复预热。模拟器从新一局开始，改变设备或并行设置可能改变动作轨迹。
- 每次启动都会写入新的 `output=` 目录，保留旧模型和日志。新 `metrics.csv` 只记录本次执行的局，局号和累计步数接续，耗时与速度按本次进程计算。若非正常中断，合并日志时以上次成功保存的局数为界，避免重复统计。
- 同一目录只保留最新的完整断点。写入临时文件成功后才替换旧文件。教程经验池存满后，按共享帧估算单个断点约 0.75 GB，建议为本次运行预留至少 2 GB 磁盘空间。仅演示或评估时下载 `model.pt` 即可。

## 比较训练速度与结果

- 40,000 局由全部环境合计完成。每个环境的一次决策计 1 步，8 个活跃环境一轮计 8 步。预热、探索率衰减、学习、目标网络同步和权重快照仍按累计决策步触发。
- `updates_per_second` 为从预热结束开始计算的平均每秒梯度更新次数。教程配置在第 10,002 步首次更新。对比时应在预热后选取相近的累计步数，同时观察评估时的 `max_x` 和通关率。异步模式会改变动作选择时机，即使种子相同也可能产生不同轨迹。
- `metrics.csv` 按结束顺序记录各局，`env_id` 标识并行环境。`steps` 仅统计本局，`total_steps` 包含其他尚未结束的局已经提交的经验。`loss` 是本局期间共享网络的平均更新损失，并行各局的统计区间可能重叠。
- `steps_per_second` 是本次运行至今平均每秒完成的决策步数。可以对比 4、8、12 个环境的速度。选择预热结束后的两条记录，用 `total_steps` 的增量除以 `elapsed_seconds` 的增量，可以排除预热对测速的影响。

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

1. [environment.py](environment.py) 将动作限制为向右或向右跳，重复至多 4 帧并累积奖励。连续 4 张 84×84 灰度图构成状态。
2. [agent.py](agent.py) 用卷积网络输出两个 Q 值。`act_batch` 负责批量 ε-greedy 探索，`learn` 从回放池随机抽样，`ddqn_target` 用在线网络选择下一动作、目标网络计算该动作的价值。真正终止时只保留即时奖励。
3. [sampling.py](sampling.py) 管理环境调度和异步采样。[process_env.py](process_env.py) 负责进程通信、共享帧和退出清理。[replay.py](replay.py) 按写入顺序管理环形回放池。
4. [main.py](main.py) 负责训练、评估和保存数据。笔记本默认配置保留 20,000 条经验。热身后探索率在 100,000 个决策步内从 1 降至 0.1，每 1,000 次梯度更新同步一次目标网络。
5. [checkpoints.py](checkpoints.py) 读取旧权重和训练进度，保存并恢复完整断点。
