# 训练与断点恢复

[返回项目首页](../README.md)

以下单关命令从 `mario-ddqn/` 根目录执行。世界 1 的多关任务见[多关训练指南](multistage.md)。

## 在 RTX 4090 D 上使用教程参数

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

### 学习率和权重快照

- `--learning-rate` 设置 Adam 学习率。从头训练时默认 0.00025。使用 `--resume` 时默认保留断点中的学习率，显式指定新值会在恢复动量和步数后调整学习率。
- `--keep-every 50` 每 50 局额外保存一份 `episode_XXXXXX.pt`，按累计局号命名。这个选项要在本次启动时指定，默认关闭。该文件用于演示和复测。
- `--checkpoint-every` 控制完整断点 `last.pt` 的保存频率。恢复训练时使用这个断点，保留经验池和优化器状态。

## 比较训练速度与结果

- 40,000 局由全部环境合计完成。每个环境的一次决策计 1 步，8 个活跃环境一轮计 8 步。预热、探索率衰减、学习、目标网络同步和权重快照仍按累计决策步触发。
- `updates_per_second` 为从预热结束开始计算的平均每秒梯度更新次数。教程配置在第 10,002 步首次更新。对比时应在预热后选取相近的累计步数，同时观察评估时的 `max_x` 和通关率。异步模式会改变动作选择时机，即使种子相同也可能产生不同轨迹。
- `metrics.csv` 按结束顺序记录各局，`env_id` 标识并行环境。`steps` 仅统计本局，`total_steps` 包含其他尚未结束的局已经提交的经验。`loss` 是本局期间共享网络的平均更新损失，并行各局的统计区间可能重叠。
- `steps_per_second` 是本次运行至今平均每秒完成的决策步数。可以对比 4、8、12 个环境的速度。选择预热结束后的两条记录，用 `total_steps` 的增量除以 `elapsed_seconds` 的增量，可以排除预热对测速的影响。
