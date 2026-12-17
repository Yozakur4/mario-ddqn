# 世界 1 多关联合训练

[项目首页](../README.md) · [训练脚本](../scripts/train_multistage.py) · [单关训练与恢复](training.md)

在项目根目录执行命令，使用已安装依赖的 Python。Mac 上可以先运行 `source .venv/bin/activate`。已有单关训练继续使用 `main.py train`。

## 预览任务

```bash
python -m scripts.train_multistage --dry-run
```

默认按 1-1、1-2、1-3、1-4 的顺序循环开局，合计 20,000 局，每关 5,000 局。四个采样进程共用一个学习进程、一套在线网络和目标网络、一个 Adam 优化器及一个经验池。输入仍为四帧灰度图，动作仍为向右或向右跳，奖励和折扣因子保持原设置。

`--stages 1 2 3` 可将 1-4 留作未参与这次训练的测试关卡。总局数无法整除时，按轮转顺序分配余下的局数。每关局数近似相等，长局会产生更多决策步和回放样本。

## 开始一次新实验

**从头训练**使用教程参数、种子 42、异步多进程和自动设备选择。每 500 局更新完整断点，并在已有梯度更新时保存带局号的权重。

```bash
python -u -m scripts.train_multistage
```

**在 16 核、单张 RTX 4090 D 上训练**可以把并行环境增至 12 个。以下命令也会从头训练。

```bash
python -u -m scripts.train_multistage --device cuda --num-envs 12 \
  --stages 1 2 3 4 --episodes 20000 --seed 42
```

**使用单关策略初始化**时，以下示例加载本机第 62,200 局权重，并显式设置学习率。换设备时单独复制该文件，按实际位置修改路径。

```bash
python -u -m scripts.train_multistage \
  --init-weights artifacts/overnight-20261217/weights/extended-62200.pt \
  --learning-rate 0.0001 --episodes 20000
```

`--init-weights` 将同一份推理权重载入在线网络和目标网络。新任务从第 1 局开始，探索率从 1 开始衰减，重新初始化 Adam 和经验池。教程预设先收集 10,000 个决策步，此前 `updates=0`，尚未生成训练后的 `model.pt`。脚本不会改写原权重。

## 暂停与恢复

按一次 Ctrl+C 后等待所有已开局的环境结束，看到 `checkpoint=` 再关闭终端。把下面的目录换成控制台输出的实际路径。

```bash
python -u -m scripts.train_multistage --resume "runs/multistage/<时间戳>-train/last.pt"
```

未达到原目标时省略 `--episodes`，达到目标后可用 `--episodes 4000` 追加 4,000 局。恢复时继承关卡顺序、局数进度、网络、优化器和经验池。单关断点不含多关轮转配置，换关卡时使用 `--init-weights` 和纯权重文件。每次恢复会创建新的输出目录。

## 检查结果

终端的 `output=` 指向 `runs/multistage/<时间戳>-train/`。这一目录与原来的单关训练目录分开，演示时请显式指定权重路径。

| 文件 | 含义 |
| --- | --- |
| `config.json` | 实际训练参数、关卡顺序和初始权重或断点来源 |
| `metrics.csv` | 每局结束时写入。`episode` 为累计完成序号，`start_id` 为累计开局序号，`level` 标记关卡 |
| `level_summary.csv` | 每个断点周期和退出时汇总本次运行各关的局数、决策步、通关次数、通关率与平均最远位置 |
| `last.pt` | 用于恢复训练的完整断点 |
| `model.pt`、`episode_*.pt` | 更新后的共享网络权重，供固定策略复测 |

训练通关率包含探索动作。评估时固定同一份权重，在每关独立运行，按需更换批次名。

```bash
model="runs/multistage/<时间戳>-train/model.pt"
for stage in 1 2 3 4; do
  python -m scripts.evaluate "$model" --stage "$stage" --name "multi-1-$stage" \
    --epsilon 0 0.005 --start 20001 --count 100 --processes 4
done
```

纯贪心在固定起点只测一局，ε = 0.005 时每关测 100 个动作种子。训练过的关卡用于衡量联合训练效果。只有未参与训练和选模的关卡才能用于检验零样本泛化。
