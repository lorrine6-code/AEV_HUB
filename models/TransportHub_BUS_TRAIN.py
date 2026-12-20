"""按完整运营日采样，保存策略后用独立客流验证。"""

import argparse
import csv
from pathlib import Path
from tempfile import mkdtemp
import torch
# 兼容直接按文件路径运行以及 python -m 两种入口。
if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from environment.TransportHub_BUS_ENV import GameManager
from models.TransportHub_BUS_PPO import PPOAgent, PPOConfig


def episode(agent, seed, training=True):
    env = GameManager()
    obs, _ = env.reset(seed=seed)
    trajectory = []
    while True:
        action, logp = agent.act(obs, deterministic=not training)
        nxt, reward, term, trunc, info = env.step(action)
        trajectory.append((obs, action, logp, reward, nxt, term, trunc))
        obs = nxt
        if term or trunc:
            break
    env.close()
    return trajectory, info["total"]


def train(updates=2, days=2, seed=42, root="runs", config=PPOConfig()):
    if min(updates, days) < 1 or seed < 0:
        raise ValueError("check updates, days and seed")
    torch.manual_seed(seed)
    agent = PPOAgent(config)
    Path(root).mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=f"ppo-{seed}-", dir=root))
    with (folder / "training.csv").open("w", newline="", encoding="utf8") as f:
        for i in range(updates):
            rollout = []
            for d in range(days):
                transitions, _ = episode(agent, seed + i * days + d)
                rollout.extend(transitions)
            row = dict(
                update=i + 1,
                steps=len(rollout),
                daily_revenue=sum(t[3] for t in rollout) / days,
                **agent.update(rollout),
            )
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row)
            agent.save(folder / "policy.pt")
    return folder


def evaluate(path, seed):
    model = PPOAgent.load(path)
    steps, stats = episode(model, seed, training=False)
    print(
        "评估种子",
        seed,
        "决策次数",
        len(steps),
        "AEV收入",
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
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.eval:
        evaluate(args.eval, args.seed)
    else:
        folder = train(args.updates, args.days, args.seed)
        print(folder)
        evaluate(folder / "policy.pt", args.seed + args.days * args.updates)
