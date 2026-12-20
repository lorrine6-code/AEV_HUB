"""基础 PPO 数值及环境集成测试。"""

import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

# 兼容直接按文件路径运行以及 python -m 两种入口。
if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.TransportHub_BUS_PPO import PPOAgent, PPOConfig, gae
from models.TransportHub_BUS_TRAIN import episode


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.agent = PPOAgent()

    def test_per_vehicle(self):
        from unittest.mock import patch

        with self.assertRaises(ValueError):
            PPOAgent(PPOConfig(ev_count=0))
        for n in (12, 30):
            agent = PPOAgent(PPOConfig(ev_count=n, epochs=1))
            steps, stats = episode(agent, 42)
            self.assertEqual(stats["fleet_size"], n)
            self.assertGreater(stats["aev_revenue"], 0)
            self.assertAlmostEqual(stats["episode_reward"] * n, stats["aev_revenue"])
            with patch("models.TransportHub_BUS_PPO.gae", wraps=gae) as spy:
                agent.update(steps)
                rewards = spy.call_args.args[0]
                np.testing.assert_allclose(
                    rewards.numpy(), [t[3] for t in steps], rtol=1e-6
                )
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "test.pt"
                agent.save(path)
                self.assertEqual(PPOAgent.load(path).config.ev_count, n)

    def test_gae(self):
        args = [
            torch.tensor(v, dtype=torch.float32)
            for v in ([1, 2, 3], [1, 2, 1], [2, 4, 9], [0, 0, 1], [0, 1, 0])
        ]
        adv, ret = gae(*args, PPOConfig(gamma=0.5, gae_lambda=0.5))
        torch.testing.assert_close(adv, torch.tensor([1.5, 2.0, 2.0]))
        torch.testing.assert_close(ret, torch.tensor([2.5, 4.0, 3.0]))

    def test_policy(self):
        x = torch.zeros(64, 27)
        dist = self.agent.policy(x)
        a = dist.sample()
        self.assertEqual(a.shape, (64, 2))
        self.assertTrue(((a > 0) & (a < 1)).all())
        old = dist.base_dist.log_prob(a).sum(-1).detach()
        torch.testing.assert_close(
            (self.agent.policy(x).log_prob(a) - old).exp(), torch.ones(64)
        )
        torch.manual_seed(3)
        first = self.agent.act(x[0])[0]
        torch.manual_seed(3)
        np.testing.assert_array_equal(first, self.agent.act(x[0])[0])

    def test_daily_update(self):
        model = self.agent
        steps, _ = episode(model, 42)
        self.assertEqual(len(steps), 48)
        self.assertEqual(steps[-1][-2:], (False, True))
        before = {k: v.clone() for k, v in model.named_parameters()}
        losses = model.update(steps)
        self.assertTrue(np.isfinite(list(losses.values())).all())
        for net in ("actor", "critic"):
            self.assertTrue(
                any(
                    not torch.equal(v, before[k])
                    for k, v in model.named_parameters()
                    if k.startswith(net)
                )
            )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            model.save(path)
            loaded = PPOAgent.load(path)
            for obs, *_ in steps:
                np.testing.assert_array_equal(
                    model.act(obs, True)[0], loaded.act(obs, True)[0]
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
