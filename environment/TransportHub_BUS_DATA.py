"""Optional adapter from legacy 30-minute demand arrays to V3 minute-level arrivals.
No real data bundled; all behavioral settings must be supplied by caller.
"""

import random, math
from environment.TransportHub_BUS_ENV import Passenger


class StageArrivalProvider:
    def __init__(
        self,
        counts,
        price_values,
        price_weights,
        soc_values,
        soc_weights,
        hub,
        *,
        bus_access_probability,
        vot_range,
        bus_bias_range,
        bus_time_function,
        wait_minutes=(30, 60),
        seed=0,
        first_id=1
    ):
        """counts and row weights use one row per 30-min legacy stage.
        bus_time_function(need_soc) -> minutes, a positive multiple of hub.dt.
        Preserve each stage's count by uniformly allocating individual arrivals
        to its substeps. This is a synthetic within-stage timing assumption.
        """
        assert hub.decision == 30 and 0 <= bus_access_probability <= 1
        assert len(counts) == len(price_weights) == len(soc_weights)
        assert all(int(n) == n and n >= 0 for n in counts)
        assert (
            0 <= vot_range[0] <= vot_range[1] and bus_bias_range[0] <= bus_bias_range[1]
        )
        assert wait_minutes and min(wait_minutes) >= 0
        self.rng = random.Random(seed)
        self.by_minute = {}
        self.next_id = first_id
        self.last_requested = -1
        assert first_id > max(hub.p, default=0)
        r = self.rng
        substeps = 30 // hub.dt
        for stage, n in enumerate(counts):
            stage_records = []
            for _ in range(int(n)):
                minute = stage * 30 + r.randrange(substeps) * hub.dt
                price = float(
                    r.choices(list(price_values), weights=list(price_weights[stage]))[0]
                )
                soc = float(
                    r.choices(list(soc_values), weights=list(soc_weights[stage]))[0]
                )
                assert 0 < soc <= 1
                # Same symmetric-trip approximation as old price model (outbound ~ half round-trip).
                full_steps = math.ceil(soc / hub.work - 1e-9)
                outbound_steps = max(1, math.ceil(full_steps / 2))
                p = Passenger(
                    0,
                    soc,
                    price,
                    r.choice(wait_minutes),
                    r.random() < bus_access_probability,
                    r.uniform(*vot_range),
                    r.uniform(*bus_bias_range),
                    outbound_steps * hub.dt,
                    bus_time_function(soc),
                )
                hub.check_passenger(p)
                stage_records.append((minute, p))
            for minute, p in sorted(stage_records, key=lambda x: x[0]):
                p.ID = self.next_id
                self.next_id += 1
                self.by_minute.setdefault(minute, []).append(p)
        self.counts = list(counts)

    def __call__(self, minute):
        assert (
            minute > self.last_requested
        ), "Demand provider is single-episode; reinitialize for each reset."
        self.last_requested = minute
        return self.by_minute.pop(minute, [])


def read_counts(path):
    """CSV 每行一个30分钟阶段，count 列为双方式潜在人数。"""
    import csv

    with open(path, encoding="utf-8-sig", newline="") as f:
        counts = [int(row["count"]) for row in csv.DictReader(f)]
    if not counts or min(counts) < 0:
        raise ValueError("invalid count")
    return counts


def synthetic(hub, seed, counts=None, access=0.75, vot=(20, 100), bias=(-10, 25)):
    """演示用连续 SoC 分布。可传入实际阶段人数，行为仍为模拟值。"""
    r = random.Random(seed)
    n = hub.horizon // 30
    if counts is None:
        counts = [r.randint(6, 18) for _ in range(n)]
    if len(counts) != n or not 0 <= access <= 1:
        raise ValueError("check counts or accessibility")
    cycle = min((b.cycle_time for b in hub.buses.values()), default=30)
    data = {}
    pid = 0
    for stage, count in enumerate(counts):
        if count < 0:
            raise ValueError("negative demand")
        for t in sorted(
            stage * 30 + r.randrange(30 // hub.dt) * hub.dt for _ in range(count)
        ):
            pid += 1
            e = r.uniform(0.02, 0.35)
            ride = math.ceil(e / hub.work / 2) * hub.dt
            data.setdefault(t, []).append(
                Passenger(
                    pid,
                    e,
                    r.random(),
                    r.choice([30, 60]),
                    r.random() < access,
                    r.uniform(*vot),
                    r.uniform(*bias),
                    ride,
                    min(cycle, ride + hub.dt),
                )
            )
    return FixedArrivals(data)


class FixedArrivals:
    """固定算例按分钟取独立副本，允许跨策略复用。"""

    def __init__(self, data):
        from copy import deepcopy

        self.data = deepcopy(data)

    def __call__(self, minute):
        from copy import deepcopy

        return deepcopy(self.data.get(minute, []))
