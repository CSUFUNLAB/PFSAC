# PFSAC

[PFSAC（Personalized Federated Soft Actor-Critic）](https://doi.org/10.1109/TMC.2025.3559123) 用于异构无人机网络中的抗干扰通信。每对无人机根据信道状态和传输反馈选择信道与发射功率。各通信对保留本地策略，并通过共享价值网络交换学习经验。

## 目录结构

```text
PFSAC/
├── run.py              # 选择实验、设置种子和输出目录
├── experiments.csv     # 76 组仿真参数
├── simulation.py       # 场景初始化、节点移动、调度和结果保存
├── radio.py            # 链路、信道、频谱感知、干扰与收益
├── agents.py           # 六种通信策略、DQN 干扰机与联邦更新
├── requirements.txt    # Python 依赖
└── LICENSE             # GNU GPL v3
```

## 环境与安装

使用 Python 3.9、TensorFlow 2.15 和 Keras 2.15，在项目根目录执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 快速开始

仿真器生成通信场景与干扰信号，无需外部数据集。先查看实验列表、检查依赖，再以固定种子运行一次短程仿真。

```bash
python run.py --list
python run.py comparison/pfsac --check
python run.py comparison/pfsac --runs 1 --slots 262 --seed 42
```

直接运行 `python run.py` 使用 PFSAC 主配置，共 6 对无人机、7 条信道、5 档发射功率和 1 台 DQN 干扰机。默认运行 50 次仿真，每次 4,000 个时隙。每两个时隙决策一次，积累 128 条经验后开始更新。

## 实验配置与常用命令

[实验清单](experiments.csv) 的每一行对应一个可独立运行的实验。`experiment` 为实验名，`algorithm` 为通信策略，`pairs`、`jammers`、`channels` 分别为通信对数、干扰机数和信道数。`h_i` 指定高度参数，`a` 指定个性化权重，`simulations` 和 `simu_times` 分别控制仿真次数和单次时隙数。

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

# 8 对无人机，9 条信道
python run.py channels/uav8/c9

# 飞行高度为 20 米
python run.py height/h20

# 个性化权重 a = 0.5
python run.py weights/a05
```

| 选项 | 用途 |
| --- | --- |
| `--list` | 查看可用实验及参数 |
| `--check` | 加载依赖并检查所选配置 |
| `--runs`、`--slots` | 本次运行使用的仿真次数与时隙数，默认读取实验清单 |
| `--seed` | 同时设置 Python、NumPy 和 TensorFlow 的随机种子 |
| `--output` | 指定结果根目录，默认为 `results/` |

## 输出结构

每次运行都在 `results/<实验名>/<时间戳>/` 下创建独立目录。`config.json` 记录实际运行参数和随机种子。PFSAC 主实验按仿真序号保存收益记录。

```text
results/comparison/pfsac/<时间戳>/
├── config.json
└── data/PFSAC/
    ├── UAV_reward_1.json       # 每个决策时刻所有通信对的平均收益
    ├── jammer_reward_1.json    # 每个决策时刻的干扰机收益
    └── simu_reward_1.json      # 每对无人机在本次仿真中的平均收益
```

ISAC 的结果保存在本次运行目录的 `examples/` 下，FD3PG 使用 `data/PFSAC/`，其余方法使用 `data/` 下相应的算法目录。
