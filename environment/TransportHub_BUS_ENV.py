"""交通枢纽双方式环境。基于论文工作稿 V3 附录 A，时间单位为分钟。"""

import gymnasium as gym
import numpy as np
from copy import copy, deepcopy
from dataclasses import dataclass, asdict
from collections import Counter, deque
import math, json

EPS = 1e-9


@dataclass
class ElectricVehicle:
    ID: int
    soc: float = 1.0
    evstate: int = 1  # 0 charging, 1 idle, 2 serving/returning, 3 charge wait
    needservesoc: float = 0.0
    passenger: int | None = None  # active rider only; cleared at destination
    total_orders: int = 0
    total_consumption: float = 0
    total_charge: float = 0
    charge_wait_time: int = 0


@dataclass
class Passenger:
    ID: int
    need_serveSOC: float
    accept_addprice: float = 1.0
    max_queuetime: int = 60  # minutes
    bus_access: bool = True
    vot: float = 30.0  # yuan/hour
    bus_bias: float = 0.0  # yuan-equivalent disutility
    ev_travel_time: int = 5
    bus_travel_time: int = 10
    arrival_time: int = 0
    state: int = 0  # 0 new,1 wait E,2 wait B,3 ride E,4 ride B,5 done E,6 done B,7 exit
    queuetime: int = 0
    entered: int | None = None
    carrier: int | None = None
    remaining_travel_time: int = 0
    switches: int = 0
    fare: float = 0.0
    completion_time: int | None = None
    exit_reason: str | None = None


@dataclass
class Bus:
    ID: int
    capacity: int = 40
    cycle_time: int = 30
    remaining: int = 0
    riders: tuple = ()

    @property
    def state(self):
        return int(self.remaining > 0)


class AEVFleet:
    def __init__(self, evs):
        self.vehicles = {v.ID: v for v in evs}
        self.idle = deque(v.ID for v in evs if v.evstate == 1)

    def counts(self):
        return Counter(v.evstate for v in self.vehicles.values())


class BatteryChargingStation:
    def __init__(self, capacity, evs):
        self.capacity = capacity
        self.queue = deque(v.ID for v in evs if v.evstate == 3)

    def allocate(self, evs):
        free = self.capacity - sum(v.evstate == 0 for v in evs.values())
        for _ in range(min(free, len(self.queue))):
            evs[self.queue.popleft()].evstate = 0


class BusFleet:
    def __init__(self, buses):
        self.vehicles = {b.ID: b for b in sorted(buses, key=lambda b: b.ID)}

    def available(self):
        return next((b for b in self.vehicles.values() if not b.state), None)


class PassengerPool:
    def __init__(self, passengers):
        self.p = {p.ID: p for p in passengers}

    def queue(self, mode):
        return sorted(
            (p for p in self.p.values() if p.state == mode),
            key=lambda p: (p.entered, p.ID),
        )


class ModeChoiceModel:
    def fare(self, p):
        return 10 + 300 * p.need_serveSOC * (1 + self.markup)

    def estimate(self, p, qe, qb):
        # Frozen queue snapshot. AEV estimate: project current idle/serving/charging vehicles
        # independently; ignore future arrivals, charge-queue delays, and order-specific reuse.
        # With no currently/projectedly feasible EV, wait=inf. Approximation, not a reservation.
        rank = sum(
            q.ID != p.ID and (p.state != 1 or (q.entered, q.ID) < (p.entered, p.ID))
            for q in qe
        )
        ready = []
        for v in self.evs.values():
            if v.evstate == 1 and v.soc + EPS >= p.need_serveSOC:
                ready.append(0)
            elif v.evstate == 2:
                end = v.soc - v.needservesoc
                if end + EPS >= max(self.beta, p.need_serveSOC):
                    ready.append(math.ceil(v.needservesoc / self.work - EPS) * self.dt)
            elif v.evstate == 0:
                ready.append(math.ceil((1 - v.soc) / self.charge - EPS) * self.dt)
        aw = math.inf
        if ready:
            ready.sort()
            aw = ready[min(rank, len(ready) - 1)] + (rank // len(ready)) * self.dt
        if self.prediction == "projection":
            aw = self.project_wait(p, qe)
        bw = math.inf
        if p.bus_access and self.buses:
            rank = sum(
                q.ID != p.ID and (p.state != 2 or (q.entered, q.ID) < (p.entered, p.ID))
                for q in qb
            )
            ready = {b.ID: self.time + b.remaining for b in self.buses.values()}
            # one bus per scheduled departure, same selection rule as E8
            for t in range(
                self.time,
                self.time + max(0, p.max_queuetime - p.queuetime) + 1,
                self.dt,
            ):
                if t % self.headway:
                    continue
                b = next(
                    (
                        b
                        for b in sorted(self.buses.values(), key=lambda b: b.ID)
                        if ready[b.ID] <= t
                    ),
                    None,
                )
                if b is None:
                    continue
                rank -= b.capacity
                ready[b.ID] = t + b.cycle_time
                if rank < 0:
                    bw = t - self.time
                    break
        return aw, bw

    def choose(self, p, waits):
        aw, bw = waits
        left = p.max_queuetime - p.queuetime
        a = (
            self.fare(p) + p.vot * (aw + p.ev_travel_time) / 60
            if self.markup <= p.accept_addprice and aw <= left
            else math.inf
        )
        b = (
            self.bus_fare + p.vot * (bw + p.bus_travel_time) / 60 + p.bus_bias
            if p.bus_access and bw <= left
            else math.inf
        )
        raw = (a, b)
        if p.state == 1:
            b += self.switching_cost
        if p.state == 2:
            a += self.switching_cost
        mode = (
            7
            if min(a, b) == math.inf
            else (p.state if a == b and p.state in (1, 2) else 1 if a <= b else 2)
        )
        reason = None
        if mode == 7:
            reason = (
                "price_or_access_and_wait"
                if self.markup > p.accept_addprice
                else "estimated_wait_or_access"
            )
        return mode, reason, raw, (a, b)

    def apply_choice(self, p, result, initial):
        mode, reason, raw, cost = result
        old = p.state
        if initial:
            self.stage[
                {1: "initial_aev", 2: "initial_bus", 7: "initial_exit"}[mode]
            ] += 1
        elif old != mode and mode in (1, 2):
            p.switches += 1
            self.stage["aev_to_bus" if old == 1 else "bus_to_aev"] += 1
        if mode == 7:
            p.exit_reason = reason
            self.stage["exit_choice"] += 1
            self.stage[f"exit_from_{old}"] += 1
        if mode != old:
            p.state = mode
            p.entered = self.time if mode in (1, 2) else None
        self.log(
            f"  P{p.ID}: {old}->{mode}; G(E,B)={raw}; 含转换成本={cost}; 累计等待={p.queuetime}; 队列时刻={p.entered}; 转换={p.switches}; 退出原因={reason}"
        )

    def project_wait(self, p, qe):
        """冻结现有订单与阈值，复用真实事件推进副本，不读取未来到达或同批选择。"""
        if not self.evs:
            return math.inf
        if not qe and any(self.evs[i].soc + EPS >= p.need_serveSOC for i in self.idle):
            return 0
        h = copy(self)
        h.verbose = h.audit_enabled = False
        h.stage = Counter()
        h.evs = {i: copy(v) for i, v in self.evs.items()}
        h.idle = self.idle.copy()
        h.station = deepcopy(self.station)
        h.cq = h.station.queue
        h.pool = PassengerPool(copy(q) for q in qe)
        h.p = h.pool.p
        for v in h.evs.values():
            v.passenger = None
        if p.state != 1:
            q = copy(p)
            q.state = 1
            q.entered = self.time
            h.p[q.ID] = q
        for delay in range(0, p.max_queuetime - p.queuetime + 1, self.dt):
            h.match_aev_orders()
            if h.p[p.ID].state == 3:
                return delay
            h.allocate_chargers()
            h.update_aev_service([v for v in h.evs.values() if v.evstate == 2])
            h.update_charging([v for v in h.evs.values() if v.evstate == 0])
            h.update_waiting_passengers()
            h.time += self.dt
        return math.inf


class TransportHub(ModeChoiceModel):
    def __init__(
        self,
        evs,
        buses,
        chargers=3,
        dt=5,
        decision=30,
        headway=10,
        bus_fare=2.0,
        switching_cost=3.0,
        work30=0.1,
        charge30=0.2,
        verbose=False,
        start=0,
        passengers=(),
        horizon=1440,
        prediction="v3",
        debug=True,
    ):
        if min(dt, decision, headway, horizon) <= 0:
            raise ValueError("invalid time")
        assert (
            dt > 0
            and decision % dt == 0
            and headway % dt == 0
            and start % dt == 0
            and horizon % decision == 0
        )
        assert (
            chargers >= 0
            and work30 > 0
            and charge30 > 0
            and bus_fare >= 0
            and switching_cost >= 0
        )
        evs = list(evs)
        buses = list(buses)
        passengers = list(passengers)

        if (
            prediction not in ("v3", "projection")
            or min(dt, decision, headway, horizon) <= 0
        ):
            raise ValueError("invalid mode or time")
        self.prediction = prediction
        self.debug = debug
        self.fleet = AEVFleet(evs)
        self.station = BatteryChargingStation(chargers, evs)
        self.pool = PassengerPool(passengers)
        self.bus_fleet = BusFleet(buses)
        self.evs = self.fleet.vehicles
        self.buses = self.bus_fleet.vehicles
        self.p = self.pool.p
        self.idle = self.fleet.idle
        self.cq = self.station.queue
        assert (
            len(self.evs) == len(evs)
            and len(self.buses) == len(buses)
            and len(self.p) == len(passengers)
        )
        self.chargers = chargers
        self.dt = dt
        self.decision = decision
        self.headway = headway
        self.bus_fare = bus_fare
        self.switching_cost = switching_cost
        self.work = work30 * dt / 30
        self.charge = charge30 * dt / 30
        self.time = start
        self.horizon = horizon
        self.verbose = verbose
        self.markup = 0.0
        self.beta = 0.0
        self.stage = Counter()
        self.total = Counter(arrivals=len(passengers))
        self.total["aev_revenue"] = sum(p.fare for p in passengers if p.state in (3, 5))
        self.total["bus_revenue"] = sum(p.fare for p in passengers if p.state in (4, 6))
        self.audit = []
        self.validate()

    def log(self, *args):
        if self.verbose:
            print(*args)

    def queue(self, mode):
        return self.pool.queue(mode)

    def event(self, n, name):
        self.log(f"\n[E{n:02d}] {name}")

    def snapshot(self):
        e = self.fleet.counts()
        p = Counter(p.state for p in self.p.values())
        b = Counter(v.state for v in self.buses.values())
        return dict(
            time=self.time,
            AEV={s: e[s] for s in range(4)},
            BCS=dict(
                total=self.chargers,
                used=e[0],
                free=self.chargers - e[0],
                util=e[0] / self.chargers if self.chargers else 0.0,
                queue=list(self.cq),
            ),
            Passenger={s: p[s] for s in range(8)},
            Bus={s: b[s] for s in range(2)},
            ev_queue=[p.ID for p in self.queue(1)],
            bus_queue=[p.ID for p in self.queue(2)],
            idle=list(self.idle),
            bus_capacity=sum(v.capacity for v in self.buses.values() if v.state == 0),
            next_scheduled_wait=(-self.time) % self.headway,
            total_soc=sum(v.soc for v in self.evs.values()),
        )

    def record(self, n):
        if not (self.verbose or getattr(self, "audit_enabled", False)):
            return
        snap = self.snapshot()
        self.audit.append((n, snap))
        self.log("  集合状态:", json.dumps(snap, ensure_ascii=False))

    def dump(self):
        if not self.verbose:
            return
        for name, objects in [
            ("AEV", self.evs),
            ("Passenger", self.p),
            ("Bus", self.buses),
        ]:
            for obj in objects.values():
                self.log(name, asdict(obj))

    def check_passenger(self, p):
        assert (
            0 < p.need_serveSOC <= 1
            and p.accept_addprice >= 0
            and p.max_queuetime >= 0
            and p.vot >= 0
        )
        assert p.ev_travel_time > 0 and p.ev_travel_time % self.dt == 0
        assert (
            p.ev_travel_time <= math.ceil(p.need_serveSOC / self.work - EPS) * self.dt
        )
        assert p.bus_travel_time > 0 and p.bus_travel_time % self.dt == 0
        if p.bus_access and self.buses:
            assert p.bus_travel_time <= min(b.cycle_time for b in self.buses.values())

    def validate(self):
        assert len(self.idle) == len(set(self.idle)) and set(self.idle) == {
            v.ID for v in self.evs.values() if v.evstate == 1
        }
        assert len(self.cq) == len(set(self.cq)) and set(self.cq) == {
            v.ID for v in self.evs.values() if v.evstate == 3
        }
        assert sum(v.evstate == 0 for v in self.evs.values()) <= self.chargers
        er = []
        br = []
        for v in self.evs.values():
            assert (
                v.evstate in range(4)
                and -EPS <= v.soc <= 1 + EPS
                and -EPS <= v.needservesoc <= v.soc + EPS
            )
            if v.evstate == 2:
                assert v.needservesoc > EPS
                if v.passenger is not None:
                    p = self.p[v.passenger]
                    assert p.state == 3 and p.carrier == v.ID
                    assert (
                        0
                        < p.remaining_travel_time
                        <= math.ceil(v.needservesoc / self.work - EPS) * self.dt
                    )
                    er.append(p.ID)
            else:
                assert v.passenger is None and v.needservesoc <= EPS
        for b in self.buses.values():
            assert (
                b.capacity > 0
                and b.cycle_time > 0
                and b.cycle_time % self.dt == 0
                and 0 <= b.remaining <= b.cycle_time
                and b.remaining % self.dt == 0
            )
            assert len(b.riders) <= b.capacity and len(b.riders) == len(set(b.riders))
            for pid in b.riders:
                p = self.p[pid]
                assert (
                    p.state == 4
                    and p.carrier == b.ID
                    and 0 < p.remaining_travel_time <= b.remaining
                )
                br.append(pid)
        assert len(er + br) == len(set(er + br))
        assert set(er) == {p.ID for p in self.p.values() if p.state == 3}
        assert set(br) == {p.ID for p in self.p.values() if p.state == 4}
        for p in self.p.values():
            self.check_passenger(p)
            assert p.state in range(8) and p.queuetime >= 0
            if p.state in (1, 2):
                assert p.entered is not None and p.queuetime <= p.max_queuetime
            if p.state not in (3, 4):
                assert p.carrier is None and p.remaining_travel_time == 0
            if p.state in (0, 1, 2, 7):
                assert p.fare == 0
        assert len(self.p) == self.total["arrivals"]
        assert math.isclose(
            sum(p.fare for p in self.p.values() if p.state in (3, 5)),
            self.total["aev_revenue"],
            abs_tol=1e-7,
        )
        assert math.isclose(
            sum(p.fare for p in self.p.values() if p.state in (4, 6)),
            self.total["bus_revenue"],
            abs_tol=1e-7,
        )

    def step(self, arrivals=(), markup=None, beta=None):
        assert self.time < self.horizon
        arrivals = list(arrivals)
        assert len({p.ID for p in arrivals}) == len(arrivals)
        assert all(p.ID not in self.p and p.state == 0 for p in arrivals)
        for p in arrivals:
            self.check_passenger(p)
        if self.time % self.decision == 0:
            assert (
                markup is not None
                and beta is not None
                and 0 <= markup
                and 0 <= beta <= 1
            )
        else:
            assert markup is None and beta is None, "动作只能在决策边界更新"
        self.stage = Counter()
        self.audit = []
        initial_energy = sum(v.soc for v in self.evs.values())
        n0 = len(self.p)
        start = self.time
        self.log(f"\n========== {start} -> {start+self.dt} min ==========")
        self.log("初始状态", self.snapshot())
        self.dump()
        self.update_action(start, markup, beta)
        self.add_new_passengers(start, arrivals)
        self.check_idle_vehicles()
        candidates, choices = self.update_service_information()
        self.initial_mode_choice(arrivals, choices)
        self.reselect_mode(arrivals, candidates, choices)
        self.match_aev_orders()
        self.dispatch_bus(start)
        self.allocate_chargers()
        # Freeze disjoint cohorts before physical time advance; returning EVs cannot charge this interval.
        serving = [v for v in self.evs.values() if v.evstate == 2]
        charging = [v for v in self.evs.values() if v.evstate == 0]
        running = [b for b in self.buses.values() if b.state == 1]
        self.update_aev_service(serving)
        self.update_charging(charging)
        self.update_bus_service(running)
        self.update_waiting_passengers()
        self.update_environment_state(n0, arrivals, initial_energy)
        return self.snapshot(), dict(self.stage)

    def update_action(self, start, markup, beta):
        self.event(1, "决策更新")
        if start % self.decision == 0:
            self.log("  (markup,beta)", (self.markup, self.beta), "->", (markup, beta))
            self.markup = markup
            self.beta = beta
        else:
            self.log("  非决策时刻，保持动作", self.markup, self.beta)
        self.record(1)

    def add_new_passengers(self, start, arrivals):
        self.event(2, "乘客到达")
        for p in arrivals:
            p.arrival_time = start
            self.p[p.ID] = p
            self.stage["arrivals"] += 1
            self.log("  新增", asdict(p))
        self.log("  新增人数", len(arrivals))
        self.record(2)

    def check_idle_vehicles(self):
        self.event(3, "AEV能源检查")
        for vid in list(self.idle):
            v = self.evs[vid]
            self.log(f"  EV{vid} SoC={v.soc:.6f}, 阈值={self.beta}")
            if v.soc < self.beta - EPS:
                v.evstate = 3
                self.idle.remove(vid)
                self.cq.append(vid)
                self.log("  1->3")
        self.record(3)

    def update_service_information(self):
        self.event(4, "服务信息快照及预计等待")
        qe, qb = self.queue(1), self.queue(2)
        candidates = [p for p in self.p.values() if p.state in (0, 1, 2)]
        waits = {p.ID: self.estimate(p, qe, qb) for p in candidates}
        choices = {p.ID: self.choose(p, waits[p.ID]) for p in candidates}
        for p in candidates:
            aw, bw = waits[p.ID]
            self.log(
                f"  P{p.ID}: 预计等待 E={aw} B={bw} min; AEV报价={self.fare(p):.4f}; 公交={self.bus_fare}"
            )
        self.record(4)
        return candidates, choices

    def initial_mode_choice(self, arrivals, choices):
        self.event(5, "新增乘客初始选择（使用E4冻结结果）")
        for p in arrivals:
            self.apply_choice(p, choices[p.ID], True)
        self.record(5)

    def reselect_mode(self, arrivals, candidates, choices):
        self.event(6, "原候车乘客重新选择（使用同一快照）")
        new_ids = {p.ID for p in arrivals}
        for p in candidates:
            if p.ID not in new_ids:
                self.apply_choice(p, choices[p.ID], False)
        self.record(6)

    def match_aev_orders(self):
        self.event(7, "AEV匹配：原代码车辆队列优先，最早能源可行订单")
        pending = self.queue(1)
        for vid in list(self.idle):
            if not pending:
                break
            v = self.evs[vid]
            p = next((p for p in pending if p.need_serveSOC <= v.soc + EPS), None)
            if p is None:
                self.log(f"  EV{vid}: 无可行订单")
                continue
            pending.remove(p)
            self.idle.remove(vid)
            v.evstate = 2
            v.needservesoc = p.need_serveSOC
            v.passenger = p.ID
            p.state = 3
            p.carrier = vid
            p.entered = None
            p.remaining_travel_time = p.ev_travel_time
            p.fare = self.fare(p)
            v.total_orders += 1
            self.stage["aev_board"] += 1
            self.stage["aev_revenue"] += p.fare
            self.log(
                f"  EV{vid} -> P{p.ID}: SoC={v.soc:.6f}, 需求={v.needservesoc}, 收入={p.fare:.4f}, 乘车剩余={p.remaining_travel_time}"
            )
        self.record(7)

    def dispatch_bus(self, start):
        self.event(8, "公交发车与FCFS登乘")
        if start % self.headway == 0 and self.buses:
            b = self.bus_fleet.available()
            if b is None:
                self.stage["missed_departures"] += 1
                self.log("  班次取消：无可用公交")
            else:
                riders = self.queue(2)[: b.capacity]
                b.remaining = b.cycle_time
                b.riders = tuple(p.ID for p in riders)
                for p in riders:
                    p.state = 4
                    p.carrier = b.ID
                    p.entered = None
                    p.remaining_travel_time = p.bus_travel_time
                    p.fare = self.bus_fare
                    self.stage["bus_board"] += 1
                    self.stage["bus_revenue"] += p.fare
                    self.log(
                        f"  B{b.ID} 登乘 P{p.ID}: 票价={p.fare}, 乘车剩余={p.remaining_travel_time}"
                    )
                self.stage["seats_offered"] += b.capacity
                self.stage["bus_departures"] += 1
                self.log(
                    "  发车",
                    b.ID,
                    "载客",
                    b.riders,
                    "容量",
                    b.capacity,
                    "滞留",
                    [p.ID for p in self.queue(2)],
                )
        else:
            self.log("  无计划发车或公交关闭")
        self.record(8)

    def allocate_chargers(self):
        self.event(9, "充电桩分配")
        self.station.allocate(self.evs)
        self.stage["charger_minutes"] += self.dt * sum(
            v.evstate == 0 for v in self.evs.values()
        )
        self.stage["service_minutes"] += self.dt * sum(
            v.evstate == 2 for v in self.evs.values()
        )
        self.stage["charge_wait_minutes"] += len(self.cq) * self.dt
        for vid in self.cq:
            self.evs[vid].charge_wait_time += self.dt
        self.record(9)

    def update_aev_service(self, serving):
        self.event(10, "AEV运行、乘客到达与车辆回流")
        for v in serving:
            old = v.soc
            rem = v.needservesoc
            used = min(self.work, rem)
            v.soc = max(0.0, old - used)
            v.needservesoc = max(0.0, rem - used)
            v.total_consumption += used
            self.stage["energy_used"] += used
            self.log(
                f"  EV{v.ID}: SoC {old:.6f}->{v.soc:.6f}, 服务需求 {rem:.6f}->{v.needservesoc:.6f}"
            )
            if v.passenger is not None:
                p = self.p[v.passenger]
                p.remaining_travel_time = max(0, p.remaining_travel_time - self.dt)
                self.log(f"  P{p.ID} 剩余乘车={p.remaining_travel_time}")
                if not p.remaining_travel_time:
                    p.completion_time = self.time + self.dt
                    p.state = 5
                    p.carrier = None
                    v.passenger = None
                    self.stage["aev_done"] += 1
                    self.log(f"  P{p.ID}: 3->5")
            if v.needservesoc <= EPS:
                assert v.passenger is None
                v.needservesoc = 0.0
                v.evstate = 3 if v.soc < self.beta - EPS else 1
                (self.cq if v.evstate == 3 else self.idle).append(v.ID)
                self.stage["aev_return"] += 1
                self.log(f"  EV{v.ID} 回流: 2->{v.evstate}")
        self.record(10)

    def update_charging(self, charging):
        self.event(11, "充电推进（仅E9结束时充电的车辆）")
        for v in charging:
            old = v.soc
            v.soc = min(1.0, old + self.charge)
            v.total_charge += v.soc - old
            self.stage["energy_charged"] += v.soc - old
            if v.soc >= 1 - EPS:
                v.soc = 1.0
                v.evstate = 1
                self.idle.append(v.ID)
                self.stage["charge_done"] += 1
            self.log(f"  EV{v.ID}: {old:.6f}->{v.soc:.6f}, state={v.evstate}")
        self.record(11)

    def update_bus_service(self, running):
        self.event(12, "公交运行、乘客下车与回场")
        for b in running:
            old = b.remaining
            remain = []
            for pid in b.riders:
                p = self.p[pid]
                p.remaining_travel_time = max(0, p.remaining_travel_time - self.dt)
                if not p.remaining_travel_time:
                    p.completion_time = self.time + self.dt
                    p.state = 6
                    p.carrier = None
                    self.stage["bus_done"] += 1
                else:
                    remain.append(pid)
                self.log(
                    f"  B{b.ID}/P{pid}: state={p.state}, 乘车剩余={p.remaining_travel_time}"
                )
            b.riders = tuple(remain)
            b.remaining -= self.dt
            if not b.remaining:
                assert not b.riders
                self.stage["bus_return"] += 1
            self.log(
                f"  B{b.ID}: 周转 {old}->{b.remaining}; 载客={b.riders}; state={b.state}"
            )
        self.record(12)

    def update_waiting_passengers(self):
        self.event(13, "候车时间更新与超时退出")
        for p in self.queue(1) + self.queue(2):
            self.stage[
                "aev_wait_minutes" if p.state == 1 else "bus_wait_minutes"
            ] += self.dt
            old = p.queuetime
            p.queuetime += self.dt
            if p.queuetime > p.max_queuetime:
                self.stage[f"exit_timeout_from_{p.state}"] += 1
                p.state = 7
                p.entered = None
                p.exit_reason = "actual_wait"
                self.stage["exit_timeout"] += 1
            self.log(
                f"  P{p.ID}: 等待 {old}->{p.queuetime}, 上限={p.max_queuetime}, state={p.state}"
            )
        self.record(13)

    def update_environment_state(self, n0, arrivals, initial_energy):
        self.event(14, "统计刷新、时钟推进及一致性检查")
        self.stage["exit_total"] = (
            self.stage["exit_choice"] + self.stage["exit_timeout"]
        )
        self.total.update(self.stage)
        self.time += self.dt
        assert len(self.p) == n0 + len(arrivals)
        assert len(arrivals) == sum(
            self.stage[k] for k in ("initial_aev", "initial_bus", "initial_exit")
        )
        assert math.isclose(
            sum(v.soc for v in self.evs.values()),
            initial_energy + self.stage["energy_charged"] - self.stage["energy_used"],
            abs_tol=1e-8,
        )

        if self.debug:
            self.validate()
        self.log("  阶段统计", dict(self.stage))
        self.record(14)
        self.dump()


@dataclass(frozen=True)
class EnvConfig:
    """示例参数，价格单位元，能量为归一化 SoC。"""

    ev_count: int = 30
    initial_soc: float = 1.0
    bus_count: int = 3
    capacity: int = 40
    cycle: int = 30
    chargers: int = 5
    headway: int = 10
    dt: int = 5
    horizon: int = 1440
    bus_fare: float = 2.0
    switching_cost: float = 3.0
    work30: float = 0.1
    charge30: float = 0.2
    prediction: str = "projection"
    debug: bool = False
    reward_mode: str = "revenue"
    wait_cost: float = 0.0
    exit_cost: float = 0.0
    change_cost: float = 0.0
    cost_per_soc: float = 0.0
    max_markup: float = 1.0
    levels: int = 0  # 0 连续动作，>=2 各动作等间距档位数

    def build(self):
        if (
            self.headway <= 0
            or self.horizon <= 0
            or min(self.ev_count, self.bus_count, self.chargers) < 0
            or self.capacity <= 0
            or self.cycle <= 0
            or self.dt <= 0
            or 30 % self.dt
            or self.cycle % self.dt
            or self.horizon % 30
            or not 0 <= self.initial_soc <= 1
        ):
            raise ValueError("invalid fleet or timing")
        return TransportHub(
            [ElectricVehicle(i + 1, self.initial_soc) for i in range(self.ev_count)],
            [Bus(i + 1, self.capacity, self.cycle) for i in range(self.bus_count)],
            chargers=self.chargers,
            dt=self.dt,
            horizon=self.horizon,
            headway=self.headway,
            bus_fare=self.bus_fare,
            switching_cost=self.switching_cost,
            work30=self.work30,
            charge30=self.charge30,
            prediction=self.prediction,
            debug=self.debug,
        )


class GameManager(gym.Env):
    """每次 step 推进30分钟。factory(hub,seed) 每回合创建独立需求源。"""

    metadata = {"render_modes": []}
    features = "sin cos idle working charging waiting_charge idle_soc mean_soc soc0 soc1 soc2 soc3 aev_queue aev_wait need utilization bus_ready bus_running next_bus bus_queue bus_wait arrivals initial_aev aev_to_bus bus_to_aev markup beta".split()

    def __init__(self, hub=None, arrival_provider=None, *, config=None, factory=None):
        self.config = c = config or EnvConfig()
        if (
            c.reward_mode not in ("revenue", "service", "system")
            or c.max_markup <= 0
            or c.levels < 0
            or c.levels == 1
        ):
            raise ValueError("invalid reward or action configuration")
        if (hub is None) != (arrival_provider is None) or (
            hub is not None and factory is not None
        ):
            raise ValueError("use hub + provider or config + factory")
        self.template = deepcopy((hub, arrival_provider))
        self.factory = factory
        self.action_space = (
            gym.spaces.MultiDiscrete([c.levels] * 2)
            if c.levels
            else gym.spaces.Box(0.0, np.array([c.max_markup, 1], np.float32))
        )
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (27,), np.float32)
        self.reset()
        if hub is not None:
            self.hub, self.arrival_provider = hub, arrival_provider

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hub, self.arrival_provider = deepcopy(self.template)
        if self.hub is None:
            from environment.TransportHub_BUS_DATA import synthetic

            self.hub = self.config.build()
            self.arrival_provider = (self.factory or synthetic)(
                self.hub, int(self.np_random.integers(2**32))
            )
        self.stats = Counter()
        self.history = []
        self.physical = []
        self.change = 0.0
        return self.get_observation(), self.get_info()

    def ENVstate(self):
        return self.hub.snapshot()

    def get_info(self):
        return dict(
            state=self.ENVstate(),
            stage=dict(self.stats),
            total=dict(self.hub.total),
            physical=list(self.physical),
            markup=self.hub.markup,
            beta=self.hub.beta,
            price_change=self.change,
        )

    def get_observation(self):
        h = self.hub
        s = h.snapshot()
        e, b = s["AEV"], s["Bus"]
        n = max(1, len(h.evs))
        m = max(1, len(h.buses))
        idle = [h.evs[i].soc for i in h.idle]
        bins = Counter(min(3, int(x * 4)) for x in idle)
        a, q = h.queue(1), h.queue(2)
        angle = h.time * math.tau / 1440

        def mean(xs):
            return sum(xs) / max(1, len(xs))

        def scale(x):
            return x / (30 + x)

        values = [
            math.sin(angle),
            math.cos(angle),
            *[e[i] / n for i in (1, 2, 0, 3)],
            mean(idle),
            s["total_soc"] / n,
            *[bins[i] / n for i in range(4)],
            scale(len(a)),
            scale(mean([p.queuetime for p in a])),
            mean([p.need_serveSOC for p in a]),
            s["BCS"]["util"],
            b[0] / m,
            b[1] / m,
            s["next_scheduled_wait"] / h.headway if h.buses else 0,
            scale(len(q)),
            scale(mean([p.queuetime for p in q])),
            *[
                scale(self.stats[k])
                for k in ("arrivals", "initial_aev", "aev_to_bus", "bus_to_aev")
            ],
            h.markup / self.config.max_markup,
            h.beta,
        ]
        return np.asarray(values, dtype=np.float32)

    def compute_reward(self):
        c, s = self.config, self.stats
        r = s["aev_revenue"]
        if c.reward_mode == "revenue":
            return float(r)
        wait = s["aev_wait_minutes"]
        exits = s["exit_from_1"] + s["exit_timeout_from_1"]
        if c.reward_mode == "system":
            wait += s["bus_wait_minutes"]
            exits = s["exit_total"]
            r -= c.cost_per_soc * s["energy_used"]
        return float(
            r - c.wait_cost * wait - c.exit_cost * exits - c.change_cost * self.change
        )

    def update(self, dynamicaddprice, chargingsoc, showmessage=False):
        h = self.hub
        if h.time % h.decision or h.time + h.decision > h.horizon:
            raise RuntimeError("reset required or invalid decision time")
        if not (
            0
            <= dynamicaddprice
            <= max(self.config.max_markup, float(np.float32(self.config.max_markup)))
            and 0 <= chargingsoc <= 1
        ):
            raise ValueError("action out of bounds")
        self.change = abs(dynamicaddprice - h.markup)
        self.stats = Counter()
        self.physical = []
        h.verbose = showmessage
        for i in range(h.decision // h.dt):
            snap, s = h.step(
                self.arrival_provider(h.time),
                dynamicaddprice if i == 0 else None,
                chargingsoc if i == 0 else None,
            )
            self.stats.update(s)
            self.physical.append(dict(time=h.time, **s))
        self.history.append(
            dict(
                time=h.time,
                markup=h.markup,
                beta=h.beta,
                reward=self.compute_reward(),
                **self.stats,
            )
        )
        return snap, dict(self.stats), h.time >= h.horizon

    def step(self, action):
        a = np.asarray(action)
        if a.shape != (2,) or not np.isfinite(a).all():
            raise ValueError("expected two finite actions")
        if self.config.levels:
            if not self.action_space.contains(a) or not np.issubdtype(
                a.dtype, np.integer
            ):
                raise ValueError("invalid levels")
            a = a / (self.config.levels - 1) * [self.config.max_markup, 1.0]
        _, _, end = self.update(float(a[0]), float(a[1]))
        return (
            self.get_observation(),
            self.compute_reward(),
            False,
            end,
            self.get_info(),
        )

    def export(self, path):
        with open(path, "w", encoding="utf8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
