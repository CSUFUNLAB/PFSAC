# PFSAC

[PFSAC（Personalized Federated Soft Actor-Critic）](https://doi.org/10.1109/TMC.2025.3559123) 用于异构无人机网络中的抗干扰通信。每对无人机根据信道状态和传输反馈选择信道与发射功率。训练时，各通信对共享价值网络参数，并结合本地经验学习适合自身任务的通信策略。

## 目录结构

```text
PFSAC/
├── run.py               # 统一仿真入口
├── experiments.csv      # 实验名称、参数和入口脚本
├── requirements.txt     # Python 依赖
└── experiments/
    ├── comparison/      # 不同抗干扰算法的收益对比
    ├── pairs/           # 无人机通信对数量
    ├── jammers/         # 干扰机数量
    ├── channels/        # 通信对数量与可用信道数
    ├── height/          # 飞行高度
    └── weights/         # 个性化权重
```

每个实验都有独立的仿真目录。以 [PFSAC 主实验](experiments/comparison/pfsac) 为例，`agent/` 实现学习算法，`net/` 定义通信节点，`linklayer/` 和 `phylayer/` 负责链路与信道仿真，`examples/` 包含运行脚本。

## 环境与安装

使用 Python 3.9、TensorFlow 2.15 和 Keras 2.15。在项目根目录安装[依赖](requirements.txt)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 快速开始

先列出可用实验，再用 `--check` 检查所选脚本及其依赖。检查通过后运行主实验。

```bash
python run.py --list
python run.py comparison/pfsac --check
python run.py comparison/pfsac
```

直接运行 `python run.py` 也会启动 PFSAC 主实验。默认场景包含 6 对无人机、7 条信道和 1 台采用 DQN 的干扰机。每个通信对可选择 5 档发射功率。主实验运行 50 次仿真，每次 4,000 个时隙。

## 实验配置与常用命令

[实验清单](experiments.csv) 列出了 76 个可用配置。将第一列的实验名传给 `run.py`，即可加载对应目录下的脚本。下列命令可单独运行。

### 算法对比

```bash
python run.py comparison/pfsac
python run.py comparison/fsac
python run.py comparison/fd3pg
python run.py comparison/isac
python run.py comparison/idqn
python run.py comparison/random
```

### 场景变化与个性化权重

```bash
# 8 对无人机
python run.py pairs/uav8/pfsac

# 3 台干扰机
python run.py jammers/k3/pfsac

# 8 对无人机，9 条可用信道
python run.py channels/uav8/c9

# 飞行高度为 20 米
python run.py height/h20

# 个性化权重 a = 0.5
python run.py weights/a05
```

| 选项 | 用途 |
| --- | --- |
| `--list` | 查看实验名、通信对数、干扰机数、信道数、高度、权重和仿真次数 |
| `--check` | 仅加载指定的实验入口，检查依赖 |
| `--output` | 指定结果根目录，默认使用项目下的 `results/` |

## 输出结构

每次运行的结果保存在 `results/<实验名>/<时间戳>/`。终端会打印本次运行目录。PFSAC 主实验按仿真序号分别保存三类收益记录。

```text
results/comparison/pfsac/<时间戳>/data/PFSAC/
├── UAV_reward_1.json       # 每个时隙内所有通信对的平均收益
├── jammer_reward_1.json    # 干扰机的逐时隙收益
└── simu_reward_1.json      # 各通信对在本次仿真中的平均收益
```
