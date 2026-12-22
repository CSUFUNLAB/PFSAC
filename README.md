# PFSAC · 异构无人机抗干扰通信

**Multi-Agent Reinforcement Learning in Adversarial Game Environments: Personalized Anti-Interference Strategies for Heterogeneous UAV Communication**

IEEE Transactions on Mobile Computing, 2025 · [论文 DOI](https://doi.org/10.1109/TMC.2025.3559123)

`experiments/` 中的训练脚本、模块及许可证取自服务器的 `PFSAC_xiu`，逐文件核对过 SHA-256。整理时增加了启动脚本、实验索引和依赖文件。算法、参数和奖励计算保持原样。

## 运行

推荐在 Python 3.9 虚拟环境中运行。依赖按服务器 qin 环境整理，已在 macOS arm64、Python 3.9.25 下测试。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --check
python run.py comparison/pfsac
```

`--check` 只检查入口和依赖导入。主实验按原脚本执行 50 次仿真，每次 4,000 个时隙，存档中每次有 2,000 个奖励采样点。原程序使用随机初始化和随机移动，未统一固定种子。运行期间，终端会输出每个时隙的日志。

每次运行都会创建 `results/<实验名>/<时间戳>/`。通信对和干扰机的逐次收益分别保存在 `UAV_reward_*.json` 和 `jammer_reward_*.json`。ISAC 将结果写入该次运行的 `examples/`，其余方法写入 `data/` 下的子目录。FD3PG 沿用原程序的 `data/PFSAC/` 路径。

## 选择实验

用 `python run.py --list` 查看 76 个可启动的原始入口。将下表中的实验名接在 `python run.py` 后运行。[experiments.csv](experiments.csv) 列出各入口的原始路径、代码参数、运行次数和存档文件数量。

| 论文图号 | 实验 | 实验名示例 |
|---|---|---|
| 5、6 | 通信对和干扰机平均收益 | `comparison/pfsac`、`comparison/fsac`、`comparison/fd3pg`、`comparison/isac`、`comparison/idqn`、`comparison/random` |
| 7 | 通信对数量 | `pairs/uav8/pfsac`、`pairs/uav12/fd3pg` |
| 8 | 干扰机数量 | 单干扰机用 `comparison/pfsac`，多干扰机如 `jammers/k3/pfsac` |
| 9 | 6、8、10 对无人机与 5 至 10 条信道 | `channels/uav8/c9` |
| 10 | 高度实验 | `comparison/pfsac`、`height/h20`、`height/h35` |
| 11 | 权重实验 | `weights/a03`、`weights/a05`、`weights/a07`、`weights/a09`，对照为 `comparison/fsac` |

主程序见 [simu_pfsac.py](experiments/comparison/pfsac/examples/simu_pfsac.py)，个性化更新见 [PFSAC.py](experiments/comparison/pfsac/agent/PFSAC.py)。原式为 `(1-a) * local + a * (global - local)`，主实验 `a=0.3` 对应本地项与差量项之比 7∶3。目录后缀中的数字表示源程序参数。

## 阅读实验索引

- `pairs`、`jammers`、`channels`、`h_i` 和 `a` 取自脚本中的实际设置。默认 IDQN 脚本使用 7 对无人机，图 5 和图 6 标为 6 对。部分 ISAC 规模实验有两台干扰机。高度目录 `h15` 的脚本中 `h_i` 仍为 10。此次取回的版本中只找到 FSAC 的默认高度入口。
- `simulations` 为脚本计划次数，`single_uav_logs`、`single_jammer_logs` 为存档内具有独立编号且长度一致的日志数。部分实验只有合并记录，部分目录中的记录数与计划次数不同。
- 代码内 `a=0.9` 对应本地项与差量项之比 1∶9。图 11 标为 9∶1 的分支需要另行核对，两个数值不能直接等同。

各实验目录保留原工程的 GNU GPL v3 许可证。
