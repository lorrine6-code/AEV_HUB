# AEV 与公交竞争的交通枢纽环境

| 目录 | 内容 | 常用入口 |
| --- | --- | --- |
| [environment](environment/) | 交通枢纽仿真、乘客数据、环境测试 | [运行仿真](environment/TransportHub_BUS_ENV.ipynb) |
| [models](models/) | Beta-PPO、训练评估、模型测试 | [开始训练](models/TransportHub_BUS_TRAIN.ipynb) |

以下命令均在仓库根目录执行。

Python 3.10+。在仓库目录安装并运行验证，避免使用 Python 的 -O 参数，以保留守恒断言。

```bash
python -m pip install -r requirements.txt
python environment/TransportHub_BUS_TEST.py
```

## 运行一次决策

```python
from environment.TransportHub_BUS_ENV import EnvConfig, GameManager
env = GameManager(config=EnvConfig(debug=True))
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step([0.2, 0.4])
print(info["stage"], info["state"])
env.export("episode.json")
```

动作依次为加价比例、充电阈值。默认连续区间均为 [0,1]，levels=5 改用两个 0 到 4 的档位。每次决策保持 30 分钟，默认推进 6 次物理步。默认 1440 分钟截断，期末仍在车上或候车的乘客保留在快照中。收入在登乘时确认。Gymnasium 的 step 和旧式 update 都推进时间，同一阶段只调用其一。直接构造 TransportHub 时默认使用 v3 近似，EnvConfig 默认使用 projection，按冻结队列和当前充电策略推进车辆副本，不预测未来需求或同批选择。公交按班次、容量、回流时间及当前排位预测。

观测顺序见 GameManager.features。车队数量按各自车队规模归一化，空闲车 SoC 分四个等宽区间，人数与平均等待分钟使用 x/(30+x)，时间按一天的正余弦编码。info 中 physical、stage、total 分别为物理步、决策阶段、累计统计，未发生事件的计数可用 .get(key, 0) 读取。debug=True 逐步检查个体和集合一致性。逐事件核对可运行 `python -c "from environment.TransportHub_BUS_TEST import demo; demo()"`。

reward_mode 默认 revenue，仅计 AEV 收入。service 扣除 AEV 等待人分钟、从 AEV 队列直接退出人数及加价变化绝对值对应的成本。system 使用全系统等待与退出，另扣运行消耗。wait_cost、exit_cost、change_cost 和 cost_per_soc 默认均为零，需按实验设定。能量是归一化 SoC，cost_per_soc 为每整块电池对应的能耗成本。首次加价变化相对于 0。

## 替换演示客流

```python
from environment.TransportHub_BUS_DATA import read_counts, synthetic
from environment.TransportHub_BUS_ENV import GameManager, EnvConfig
counts = read_counts("counts.csv")
env = GameManager(config=EnvConfig(horizon=30*len(counts)),
                  factory=lambda hub, seed: synthetic(hub, seed, counts))
obs, info = env.reset(seed=42)
```

CSV 含 count 列，每行依次为一个半小时的双方式潜在总人数。仅替换人数时，阶段内时刻、出行时间、SoC 和偏好仍为合成值。可在 factory 中改用 StageArrivalProvider 输入旧概率数组，或用 FixedArrivals 传入分钟到乘客列表的映射。每个乘客 ID 全局唯一。自定义有状态需求源请用 factory 每回合重建。旧 AEV 已成交订单量不能直接当作双方式总需求。默认参数仅供调试，未用实测数据标定。

## 用 Jupyter 运行

保留完整项目目录。在项目目录执行以下命令，或使用已有的 Jupyter 环境。

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

任选一本并点击“运行全部”。调整末尾的运行参数后，重跑参数和结果两个单元即可。

- [ENV 仿真](environment/TransportHub_BUS_ENV.ipynb) 默认运行 120 分钟，逐阶段显示登乘、退出和收入。
- [DATA 客流](environment/TransportHub_BUS_DATA.ipynb) 可替换半小时人数并核对每 5 分钟的分配。
- [TEST 验证](environment/TransportHub_BUS_TEST.ipynb) 运行完整测试，可开启 trace 查看固定算例。

各本包含对应脚本的定义，跨模块引用读取磁盘上的 .py 文件。仅修改某本的单元不会更新其他本引用的模块。

## 基础 Beta-PPO 快速验证

Python 3.10+，使用 CPU。安装项目依赖后直接运行 [训练 Notebook](models/TransportHub_BUS_TRAIN.ipynb)，或在项目目录执行

```bash
python -m pip install -r requirements.txt
python environment/TransportHub_BUS_TEST.py
python models/TransportHub_BUS_PPO_TEST.py
python models/TransportHub_BUS_TRAIN.py --updates 2 --days 2 --seed 42
```

默认每轮用同一策略收集两天，每天独立重置。训练种子依次为 42 至 45，最后重载权重，使用种子 46 和分布均值动作做一天评估。每次新建 runs/ 下的目录，training.csv 记录每轮平均日收入（元）与训练指标，policy.pt 保存网络配置和权重，供推理使用，不含优化器状态。单独评估时替换下方示例路径。

```bash
python models/TransportHub_BUS_TRAIN.py --eval runs/对应目录/policy.pt --seed 46
```

[核心模型](models/TransportHub_BUS_PPO.ipynb) 使用 27 维观测和默认连续动作空间，输出加价比例、充电阈值。独立 Actor 与 Critic 各有两层 128 单元 Tanh 隐藏层。Actor 输出两组 Beta 参数，按联合对数概率计算 PPO-Clip。方案二在采样时将阶段 AEV 收入除以全部 AEV 数量，GAE 直接使用单车奖励。默认 30 辆，训练可用 --ev-count 12 调整，评估沿用保存的车队规模。旧权重按原默认 30 辆加载。时间截断使用最后状态的价值自举，GAE 递推不跨日。每次更新后弃用旧轨迹。默认值只用于测试，短期收入变化不能证明收敛。

[模型测试](models/TransportHub_BUS_PPO_TEST.ipynb) 覆盖 GAE 边界、动作范围、联合概率比、随机种子、双网络更新和权重重载。测试及训练均使用模拟需求。


### 单车回报与车队收入

- episodes.csv 每个模拟日一行。episode_reward 是未折扣单车日收入（元/辆），moving_average_reward 取最近 20 个运营日的均值，初期按已有天数计算。
- training.csv 每轮一行。average_episode_reward 是本轮平均单车日回报，average_step_reward 是单车每 30 分钟平均回报。两份 CSV 的 daily_revenue 均保留车队总收入（元），按日或按轮日均记录。
- 分母包含空闲、运行、充电和排队车辆。只允许正数车队。默认训练奖励是原先除以 100 后的 100/30 倍，跨版本比较请使用同一测试客流下的原始收入，避免直接比较价值损失。

训练结束自动将单车累计回报曲线保存到本次运行目录的 episode_reward.png，训练 Notebook 同时内嵌显示。蓝线表示每回合回报，橙线表示最近 20 回合均值，前 20 回合按已有数据计算。
