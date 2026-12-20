"""按完整运营日采样，保存策略后用独立客流验证。"""

import argparse
import csv
from collections import deque
from pathlib import Path
from tempfile import mkdtemp
import torch

# 兼容直接按文件路径运行以及 python -m 两种入口。
if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from environment.TransportHub_BUS_ENV import GameManager, EnvConfig
from models.TransportHub_BUS_PPO import PPOAgent, PPOConfig


def episode(agent, seed, training=True):
    env = GameManager(config=EnvConfig(ev_count=agent.config.ev_count))
    obs, _ = env.reset(seed=seed)
    fleet_size = len(env.hub.evs)  # 含运行、空闲、充电及排队车辆
    trajectory = []
    while True:
        action, logp = agent.act(obs, deterministic=not training)
        nxt, revenue, term, trunc, info = env.step(action)
        reward = revenue / fleet_size
        trajectory.append((obs, action, logp, reward, nxt, term, trunc))
        obs = nxt
        if term or trunc:
            break
    env.close()
    return trajectory, dict(
        info["total"],
        fleet_size=fleet_size,
        episode_reward=sum(t[3] for t in trajectory),
    )


def plot_rewards(folder):
    """读取逐日训练日志，生成不依赖图形界面的累计回报图。"""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from matplotlib.font_manager import get_font_names

    folder = Path(folder)
    with (folder / "episodes.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    days = [int(row["episode"]) for row in rows]
    rewards = [float(row["episode_reward"]) for row in rows]
    means = [float(row["moving_average_reward"]) for row in rows]

    fonts = get_font_names()
    candidates = ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK JP", "SimHei")
    font = next((name for name in candidates if name in fonts), None)
    labels = ("PPO 训练 · 单车累计回报", "训练回合", "累计回报（元/辆）", "每回合回报", "20 回合滑动平均") if font else (
        "PPO training | Return per AEV", "Episode", "Return (CNY per AEV)", "Episode return", "20-episode moving average"
    )
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    marker = "o" if len(days) <= 30 else None
    ax.plot(days, rewards, color="#528bc4", lw=1.5, marker=marker, label=labels[3])
    ax.plot(days, means, color="#be5018", lw=2.5, marker=marker, ms=4, label=labels[4])
    ax.set_title(labels[0], loc="left", fontfamily=font, fontsize=16, pad=18)
    ax.set_xlabel(labels[1], fontfamily=font)
    ax.set_ylabel(labels[2], fontfamily=font)
    if len(days) <= 10:
        ax.set_xticks(days)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.grid(axis="y", color="#e0e6ed")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, prop={"family": font} if font else None)
    path = folder / "episode_reward.png"
    fig.savefig(path, dpi=200)
    return path


def train(updates=2, days=2, seed=42, root="runs", config=PPOConfig()):
    if min(updates, days) < 1 or seed < 0:
        raise ValueError("check updates, days and seed")
    torch.manual_seed(seed)
    agent = PPOAgent(config)
    Path(root).mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=f"ppo-{seed}-", dir=root))
    recent = deque(maxlen=20)
    with (folder / "training.csv").open("w", newline="", encoding="utf8") as f, (
        folder / "episodes.csv"
    ).open("w", newline="", encoding="utf8") as daily:
        log = csv.DictWriter(
            daily,
            fieldnames=[
                "episode",
                "seed",
                "fleet_size",
                "episode_reward",
                "daily_revenue",
                "moving_average_reward",
            ],
        )
        log.writeheader()
        for i in range(updates):
            rollout = []
            total_revenue = 0.0
            for d in range(days):
                index = i * days + d
                transitions, stats = episode(agent, seed + index)
                total_revenue += stats["aev_revenue"]
                recent.append(stats["episode_reward"])
                log.writerow(
                    dict(
                        episode=index + 1,
                        seed=seed + index,
                        fleet_size=stats["fleet_size"],
                        episode_reward=stats["episode_reward"],
                        daily_revenue=stats["aev_revenue"],
                        moving_average_reward=sum(recent) / len(recent),
                    )
                )
                rollout.extend(transitions)
            daily.flush()
            total_reward = sum(t[3] for t in rollout)
            row = dict(
                update=i + 1,
                steps=len(rollout),
                fleet_size=config.ev_count,
                average_episode_reward=total_reward / days,
                average_step_reward=total_reward / len(rollout),
                daily_revenue=total_revenue / days,
                **agent.update(rollout),
            )
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row)
            agent.save(folder / "policy.pt")
    print("累计回报图", plot_rewards(folder))
    return folder


def evaluate(path, seed):
    model = PPOAgent.load(path)
    steps, stats = episode(model, seed, training=False)
    print(
        "评估种子",
        seed,
        "决策次数",
        len(steps),
        "车队规模",
        stats["fleet_size"],
        "单车累计回报",
        round(stats["episode_reward"], 2),
        "AEV总收入",
        round(stats["aev_revenue"], 2),
        "AEV登乘",
        stats.get("aev_board", 0),
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--days", type=int, default=2, help="每次更新采集的完整天数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval", type=Path, help="仅评估指定的策略文件")
    parser.add_argument(
        "--ev-count", type=int, default=30, help="训练车队规模，评估从权重文件读取"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.eval:
        evaluate(args.eval, args.seed)
    else:
        folder = train(
            args.updates, args.days, args.seed, config=PPOConfig(ev_count=args.ev_count)
        )
        print(folder)
        evaluate(folder / "policy.pt", args.seed + args.days * args.updates)
