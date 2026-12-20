import unittest, math, random
# 兼容直接按文件路径运行以及 python -m 两种入口。
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from environment.TransportHub_BUS_ENV import (
    EPS,
    ElectricVehicle,
    Passenger,
    Bus,
    TransportHub,
    GameManager,
    EnvConfig,
)
from environment.TransportHub_BUS_DATA import StageArrivalProvider


def demo(verbose=True):
    old = [
        Passenger(1, 0.1, 0.1, 30, True, 30, -50, 15, 5, 25, 1, 5, 25),
        Passenger(2, 0.01, 1.0, 30, True, 30, 100, 5, 10, 25, 2, 5, 25),
        Passenger(3, 0.06, 1.0, 60, False, 30, 0, 20, 10, 15, 3, 0, None, 4, 5, 0, 40),
        Passenger(4, 0.1, 1.0, 60, True, 30, 0, 15, 15, 20, 4, 0, None, 2, 5, 0, 2),
    ]
    h = TransportHub(
        [
            ElectricVehicle(1, 0.98, 0),
            ElectricVehicle(2, 0.2),
            ElectricVehicle(3, 0.8),
            ElectricVehicle(4, 0.405, 2, 0.01, 3),
            ElectricVehicle(5, 0.5),
        ],
        [Bus(1, 2, 15), Bus(2, 2, 15, 5, (4,))],
        chargers=2,
        start=30,
        passengers=old,
        verbose=verbose,
    )
    new = [
        Passenger(5, 0.1, 1.0, 60, False, 30, 0, 15, 10),
        Passenger(6, 0.1, 0.1, 30, True, 30, -50, 15, 10),
        Passenger(7, 0.1, 0.1, 0, True, 30, -50, 15, 10),
        Passenger(8, 0.1, 0.1, 30, False, 30, 0, 15, 10),
        Passenger(9, 0.1, 0.1, 30, True, 30, -50, 15, 10),
    ]
    h.audit_enabled = True
    h.step(new, 0.2, 0.4)
    # Independent event-by-event expected counts: EV states 0..3, passenger states 0..7, bus states 0..1.
    expected_events = [
        ((1, 3, 1, 0), (0, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 3, 1, 0), (5, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 2, 1, 1), (5, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 2, 1, 1), (5, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 2, 1, 1), (0, 2, 4, 1, 1, 0, 0, 1), (1, 1)),
        ((1, 2, 1, 1), (0, 2, 4, 1, 1, 0, 0, 1), (1, 1)),
        ((1, 0, 3, 1), (0, 0, 4, 3, 1, 0, 0, 1), (1, 1)),
        ((1, 0, 3, 1), (0, 0, 2, 3, 3, 0, 0, 1), (0, 2)),
        ((2, 0, 3, 0), (0, 0, 2, 3, 3, 0, 0, 1), (0, 2)),
        ((2, 1, 1, 1), (0, 0, 2, 1, 3, 2, 0, 1), (0, 2)),
        ((1, 2, 1, 1), (0, 0, 2, 1, 3, 2, 0, 1), (0, 2)),
        ((1, 2, 1, 1), (0, 0, 2, 1, 1, 2, 2, 1), (1, 1)),
        ((1, 2, 1, 1), (0, 0, 1, 1, 1, 2, 2, 2), (1, 1)),
        ((1, 2, 1, 1), (0, 0, 1, 1, 1, 2, 2, 2), (1, 1)),
    ]
    assert len(h.audit) == 14
    for (n, snap), expected in zip(h.audit, expected_events):
        assert (
            tuple(snap["AEV"].values()),
            tuple(snap["Passenger"].values()),
            tuple(snap["Bus"].values()),
        ) == expected, f"E{n} counts"
    assert [h.p[i].state for i in range(1, 10)] == [6, 5, 5, 6, 3, 4, 7, 7, 2]
    assert [h.evs[i].evstate for i in range(1, 6)] == [1, 0, 1, 3, 2]
    assert h.stage["aev_to_bus"] == h.stage["bus_to_aev"] == 1
    assert (
        h.stage["aev_board"] == h.stage["bus_board"] == 2
        and h.stage["exit_choice"] == h.stage["exit_timeout"] == 1
    )
    assert (
        list(h.cq) == [4]
        and h.buses[1].riders == (6,)
        and h.buses[1].remaining == 10
        and h.buses[2].remaining == 0
    )
    assert math.isclose(h.stage["aev_revenue"], 59.6) and h.stage["bus_revenue"] == 4
    assert h.p[9].queuetime == 5 and h.p[7].exit_reason == "actual_wait"
    expected = [1.0, 0.2 + 1 / 30, 0.79, 0.395, 0.5 - 1 / 60]
    assert all(math.isclose(h.evs[i].soc, expected[i - 1]) for i in range(1, 6))
    assert h.audit[4][1]["ev_queue"] == [1, 5] and h.audit[5][1]["ev_queue"] == [2, 5]
    assert h.audit[5][1]["bus_queue"] == [1, 6, 7, 9] and h.audit[7][1][
        "bus_queue"
    ] == [7, 9]
    assert h.audit[8][1]["BCS"]["used"] == 2 and h.audit[10][1]["BCS"]["used"] == 1
    assert (
        h.p[1].switches == h.p[2].switches == 1
        and h.p[1].queuetime == h.p[2].queuetime == 5
    )
    print("PASS: 14项事件集合属性及固定算例最终个体属性与手工预期一致")
    return h


def edge_tests():
    h = demo(False)
    h.audit_enabled = False
    for _ in range(2):
        h.step()
    assert (
        h.time == 45
        and h.p[5].state == 5
        and h.evs[5].evstate == 2
        and h.evs[5].passenger is None
    )
    for _ in range(3):
        h.step()
    assert h.time == 60 and h.evs[5].evstate == 1
    # Missed bus departure, then no bus scenario; exact SoC equality allowed.
    h = TransportHub(
        [ElectricVehicle(1, 0.01)], [Bus(1, 2, 20, 5)], chargers=0, verbose=False
    )
    _, s = h.step([Passenger(1, 0.01, bus_access=False)], 0, 0)
    assert s["missed_departures"] == 1 and h.p[1].state == 5 and h.evs[1].soc == 0
    h = TransportHub([ElectricVehicle(1)], [], verbose=False, horizon=30)
    gm = GameManager(
        h,
        lambda minute: (
            [Passenger(1, 0.1, bus_access=True, ev_travel_time=15)]
            if minute == 0
            else []
        ),
    )
    _, s, done = gm.update(0.2, 0.4, False)
    assert done and s["arrivals"] == 1 and s["aev_board"] == 1 and h.p[1].state == 5
    print(
        "PASS: separate passenger arrival/vehicle return, missed bus, exact SoC, no bus, 30-min wrapper"
    )


def stress():
    for seed in range(5):
        r = random.Random(seed)
        h = TransportHub(
            [ElectricVehicle(i, r.uniform(0.1, 1)) for i in range(15)],
            [Bus(1, 5, 20), Bus(2, 5, 20)],
            verbose=False,
        )
        pid = 0
        for k in range(120):
            ps = []
            for _ in range(r.randrange(8)):
                pid += 1
                e = r.uniform(0.02, 0.7)
                full = math.ceil(e / h.work - EPS)
                trip = max(1, full // 2) * h.dt
                ps.append(
                    Passenger(
                        pid,
                        e,
                        r.random(),
                        r.randrange(1, 13) * 5,
                        r.random() < 0.8,
                        r.uniform(10, 100),
                        r.uniform(-30, 40),
                        trip,
                        r.choice([5, 10, 15, 20]),
                    )
                )
            h.step(
                ps,
                r.random() if k % 6 == 0 else None,
                r.random() * 0.8 if k % 6 == 0 else None,
            )
    print("PASS: 5 seeds x 120 physical steps = 600 steps")


def adapter():
    # Synthetic demonstration of input format, not calibrated demand.
    h = TransportHub(
        [ElectricVehicle(i) for i in range(1, 6)],
        [Bus(1, 4, 20), Bus(2, 4, 20)],
        verbose=False,
        horizon=60,
    )
    data = StageArrivalProvider(
        [6, 7],
        [0.1, 0.5, 1.0],
        [[0.2, 0.5, 0.3]] * 2,
        [0.1, 0.2],
        [[0.5, 0.5]] * 2,
        h,
        bus_access_probability=0.7,
        vot_range=(20, 80),
        bus_bias_range=(-10, 20),
        bus_time_function=lambda soc: 10,
        seed=42,
    )
    gm = GameManager(h, data)
    _, s1, done1 = gm.update(0.2, 0.4, False)
    _, s2, done2 = gm.update(0.3, 0.4, False)
    assert (s1["arrivals"], s2["arrivals"], done1, done2) == (6, 7, False, True)
    print(
        "PASS: legacy 30-min array adapter preserves stage arrivals (6,7); 13 passengers total"
    )


class EnvironmentTests(unittest.TestCase):
    def test_v3(self):
        edge_tests()

    def test_adapter(self):
        adapter()

    def test_random(self):
        stress()

    def test_gym(self):
        from gymnasium.utils.env_checker import check_env

        for levels in (0, 5):
            check_env(
                GameManager(config=EnvConfig(levels=levels)), skip_render_check=True
            )

    def test_projection(self):
        # 先充EV1，再充EV2。首单占用EV1，第二名等待10分钟。
        h = TransportHub(
            [ElectricVehicle(1, 0.98, 0), ElectricVehicle(2, 0.98, 3)],
            [],
            chargers=1,
            prediction="projection",
        )
        q = Passenger(1, 0.1, state=1, entered=0)
        before = h.snapshot()
        self.assertEqual(h.project_wait(Passenger(2, 0.1), [q]), 10)
        self.assertEqual(h.snapshot(), before)
        self.assertEqual(q.state, 1)
        h = TransportHub(
            [ElectricVehicle(1, 0.2, 3)], [], chargers=0, prediction="projection"
        )
        self.assertTrue(math.isinf(h.project_wait(Passenger(2, 0.1), [])))

    def test_limits(self):
        h = TransportHub([], [], chargers=0)
        snap, s = h.step([Passenger(1, 0.2)], 0, 0)
        self.assertEqual(s["exit_total"], 1)
        self.assertEqual(snap["BCS"]["util"], 0)
        h = TransportHub([], [Bus(1, 1, 30)])
        _, s = h.step([Passenger(i, 0.1, max_queuetime=0) for i in (1, 2)], 0, 0)
        self.assertEqual((s["bus_board"], s["exit_timeout"]), (1, 1))
        h = TransportHub([ElectricVehicle(1, 0.5)], [])
        self.assertEqual(h.step([Passenger(1, 0.5)], 0, 0.5)[1]["aev_board"], 1)

    def test_day(self):
        env = GameManager(config=EnvConfig(debug=True))
        env.reset(seed=21)
        rng = random.Random(2)
        for i in range(48):
            obs, r, done, end, info = env.step([rng.random(), rng.random()])
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(end, i == 47)
            self.assertFalse(done)
            self.assertEqual(len(info["physical"]), 6)
            self.assertEqual(r, info["stage"].get("aev_revenue", 0))
        self.assertEqual(info["state"]["time"], 1440)
        with self.assertRaises(RuntimeError):
            env.step([0, 0])
        passengers = [(p.arrival_time, p.need_serveSOC) for p in env.hub.p.values()]
        env.reset(seed=21)
        for _ in range(48):
            env.step([0, 0.3])
        self.assertEqual(
            passengers, [(p.arrival_time, p.need_serveSOC) for p in env.hub.p.values()]
        )

    def test_rewards(self):
        env = GameManager(
            config=EnvConfig(
                reward_mode="system",
                wait_cost=1,
                change_cost=2,
                exit_cost=3,
                cost_per_soc=10,
            )
        )
        env.stats.update(
            aev_revenue=100,
            energy_used=0.5,
            aev_wait_minutes=2,
            bus_wait_minutes=3,
            exit_total=2,
        )
        env.change = 0.5
        self.assertEqual(env.compute_reward(), 83)
        with self.assertRaises(ValueError):
            env.step([2, 0])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请勿使用 -O 运行断言测试")
    unittest.main(verbosity=2)
