"""基础 PPO-Clip。默认环境的两个动作均在 (0, 1) 内。"""

from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Independent


@dataclass(frozen=True)
class PPOConfig:
    hidden: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    grad_norm: float = 0.5
    epochs: int = 10
    batch: int = 64
    ev_count: int = 30  # 车队总数，随策略保存，供评估还原


def gae(rewards, values, next_values, terminated, truncated, c):
    """截断步仍用最后观测自举，递推在两种回合边界均停止。"""
    advantage = torch.zeros_like(values)
    tail = 0.0
    delta = rewards + c.gamma * (1 - terminated) * next_values - values
    for t in reversed(range(len(values))):
        tail = (
            delta[t]
            + c.gamma * c.gae_lambda * (1 - terminated[t]) * (1 - truncated[t]) * tail
        )
        advantage[t] = tail
    return advantage, advantage + values


def mlp(width, out, gain):
    layers = nn.Sequential(
        nn.Linear(27, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, out),
    )
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain if layer is layers[-1] else 2**0.5)
            nn.init.zeros_(layer.bias)
    return layers


class PPOAgent(nn.Module):
    def __init__(self, config=PPOConfig()):
        super().__init__()
        self.config = c = config
        if min(c.batch, c.epochs, c.ev_count) <= 0:
            raise ValueError("invalid PPO configuration")
        self.actor = mlp(c.hidden, 4, 0.01)
        self.critic = mlp(c.hidden, 1, 1.0)
        self.optimizer = torch.optim.Adam(
            [
                dict(params=self.actor.parameters(), lr=c.actor_lr),
                dict(params=self.critic.parameters(), lr=c.critic_lr),
            ]
        )

    def policy(self, x):
        a, b = (nn.functional.softplus(self.actor(x)) + 1).chunk(2, dim=-1)
        # 将两个动作作为一次联合采样，log_prob 自动对动作维求和。
        return Independent(Beta(a, b), 1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        dist = self.policy(torch.as_tensor(obs, dtype=torch.float32))
        action = dist.mean if deterministic else dist.sample()
        return action.numpy(), dist.log_prob(action).item()

    def update(self, trajectory):
        """每批轨迹仅由当前策略采集，更新后由调用方丢弃。"""
        c = self.config
        x, a, old, r, nxt, term, trunc = [
            torch.as_tensor(np.asarray(col), dtype=torch.float32)
            for col in zip(*trajectory)
        ]
        with torch.no_grad():
            adv, target = gae(
                r,  # 采样时已转换为单车阶段收入
                self.critic(x).flatten(),
                self.critic(nxt).flatten(),
                term,
                trunc,
                c,
            )
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        metrics = []
        for _ in range(c.epochs):
            for ids in torch.randperm(len(x)).split(c.batch):
                dist = self.policy(x[ids])
                ratio = (dist.log_prob(a[ids]) - old[ids]).exp()
                clipped = ratio.clamp(1 - c.clip, 1 + c.clip)
                actor = -torch.minimum(ratio * adv[ids], clipped * adv[ids]).mean()
                critic = (self.critic(x[ids]).flatten() - target[ids]).square().mean()
                entropy = dist.entropy().mean()
                loss = actor + c.value_coef * critic - c.entropy * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite PPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.parameters(), c.grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                metrics.append([actor.item(), critic.item(), entropy.item()])
        return dict(
            zip(
                ("actor_loss", "critic_loss", "entropy"),
                np.mean(metrics, axis=0).tolist(),
            )
        )

    def save(self, path):
        torch.save(dict(config=asdict(self.config), weights=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        data["config"].pop("reward_scale", None)  # 旧版默认30辆策略可继续推理
        model = cls(PPOConfig(**data["config"]))
        model.load_state_dict(data["weights"])
        return model.eval()
