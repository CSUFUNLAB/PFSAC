# PFSAC · 异构无人机抗干扰通信

## 算法介绍

[PFSAC（Personalized Federated Soft Actor-Critic）](https://doi.org/10.1109/TMC.2025.3559123) 用于异构无人机网络的抗干扰通信。各无人机通信对根据本地信道状态和传输反馈，联合选择信道与发射功率。训练时，各通信对共享价值网络参数，并结合本地经验学习适合自身任务的通信策略。

## 环境依赖

使用 Python 3.9。依赖版本见 [requirements.txt](requirements.txt)。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 实验配置

PFSAC 主实验包含 6 对无人机、7 条信道和 1 台采用 DQN 的干扰机。共运行 50 次仿真，每次 4,000 个时隙。各实验参数见 [experiments.csv](experiments.csv)。

| 论文图号 | 实验内容 | 实验名示例 |
| --- | --- | --- |
| 图 5、6 | 比较 PFSAC、FSAC、FD3PG、ISAC、IDQN 和 Random 的通信对及干扰机平均收益 | `comparison/pfsac` |
| 图 7 | 无人机通信对数量 | `pairs/uav8/pfsac` |
| 图 8 | 干扰机数量 | `jammers/k3/pfsac` |
| 图 9 | 不同通信对数量下的信道配置 | `channels/uav8/c9` |
| 图 10 | 飞行高度 | `height/h20` |
| 图 11 | 个性化权重消融实验 | `weights/a05` |

## 运行命令

在项目根目录运行 PFSAC 主实验。

```bash
python run.py comparison/pfsac
```

运行其他实验时，用 `--list` 查看可选实验名，再将实验名传给 `run.py`。

```bash
python run.py --list
python run.py comparison/fsac
python run.py weights/a05
```

结果保存在 `results/<实验名>/<时间戳>/`。
