"""Algorithm 1. Change of the station set at the boundary of six-hour intervals.

The program expects standardized readings, masks and normalized coordinates
in the frame of the training stations. Equation numbers follow the manuscript of 21 Dec 2026.
The only dependency is NumPy.
"""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Integral
from typing import Iterable, Mapping
import numpy as np
from readout import NIOVS
from grouped import Grouped24
from stream import Strict24
from reserve import restore, EPS


@dataclass(frozen=True)
class Packet:
    station: str
    s: int                  # measurement time, h
    a: int                  # arrival (reception) time, h
    channel: int            # 0 or 1
    x: np.ndarray           # 6 or 7 components
    mask: np.ndarray        # 1 = observed


@dataclass(frozen=True)
class Decision:
    stations: tuple[str, ...]
    time: int
    raw: np.ndarray
    estimate: np.ndarray
    anchor: np.ndarray
    coverage: np.ndarray
    age: np.ndarray
    unique_hours: int
    reserve_weights: dict[str, np.ndarray]


class AdaptiveNIOVS:
    """Public interface for one ordered stream of events.

    The same fixed model coefficients are used for all stations.
    A registry of links (without samples) is kept for reconnection.
    """
    def __init__(self, model_file, ids, rho0, *, grouped=True, t0=0):
        ids = tuple(ids)
        self.op = NIOVS.from_npz(model_file)
        if len(ids) != self.op.M or len(set(ids)) != len(ids) or not all(
                isinstance(i, str) and i for i in ids):
            raise ValueError("All model stations need distinct names")
        if not -1 <= rho0 <= 1:
            raise ValueError("Invalid correlation")
        if not isinstance(t0, Integral) or t0 < 0 or t0 % 6:
            raise ValueError("The start must lie on an interval boundary")
        with np.load(model_file, allow_pickle=False) as f:
            self.xy = f["pos"].copy()
            self.ls, self.lc, self.gamma = f["hp"]
        self.rho0 = float(rho0)
        self.registry = {v: j for j, v in enumerate(ids)}
        self.first = dict.fromkeys(ids, 0)
        self.graph = self.op.K.copy()
        self.op.W.setflags(write=False)
        self.op.b.setflags(write=False)
        self.ids = ids
        self.idx = self.registry.copy()
        self.buffer = (Grouped24 if grouped else Strict24)(len(ids))
        self.buffer.close(int(t0))

    def change(self, active, new: Mapping[str, np.ndarray] | None = None):
        """Steps 01-03. active: ordered station set after the change.
        new: normalized coordinates of one previously unknown station.
        A known node returns without restoring its earlier packets.
        """
        old = self.buffer
        if old.closed != old.clock:
            raise ValueError("Close the current interval first")
        active = tuple(active)
        if not active or len(set(active)) != len(active) or not all(
                isinstance(i, str) and i for i in active):
            raise ValueError("The station set is empty or contains invalid names")
        new = {} if new is None else dict(new)
        if set(new) != set(active).difference(self.registry) or len(new) > 1:
            raise ValueError("Coordinates are expected for exactly one new node")
        if active == self.ids:
            return
        if new:
            name, pos = next(iter(new.items()))
            pos = np.asarray(pos, dtype=float)
            if pos.shape != self.xy.shape[1:] or not np.isfinite(pos).all():
                raise ValueError("Check the normalized coordinates")
            # (14). Known, temporarily inactive nodes of the registry are included.
            row = np.exp(-np.sum((self.xy-pos)**2, axis=1)/(2*self.ls**2)
                         -(1-self.rho0)/self.lc**2)
            enlarged = np.zeros((len(row)+1, len(row)+1), dtype=float)
            enlarged[:-1, :-1] = self.graph
            enlarged[:-1, -1] = row
            enlarged[-1, :-1] = row
            self.graph = enlarged
            self.registry[name] = len(row)
            self.xy = np.vstack([self.xy, pos])
            self.first[name] = old.closed

        # Whatever the station order, only the retained columns are copied.
        target = type(old)(len(active))
        target._hour[:] = old._hour
        target.closed, target.clock = old.closed, old.clock
        dst = np.asarray([k for k, i in enumerate(active) if i in self.idx], dtype=int)
        src = np.asarray([self.idx[active[k]] for k in dst], dtype=int)
        target.acc[dst] = old.acc[src]
        for key in ("a", "z", "n", "rem"):
            getattr(target, key)[:, dst] = getattr(old, key)[:, src]
        sel = [self.registry[i] for i in active]
        self.op.K = self.graph[np.ix_(sel, sel)]
        self.op.M = len(sel)
        self.op.tod = np.broadcast_to(self.op.clock[:, None, :], (24, len(sel), 2))
        self.buffer = target
        self.ids = active
        self.idx = {name: k for k, name in enumerate(active)}

    def receive(self, msg: Packet) -> bool:
        """Step 04. a must lie in the current interval; s may be earlier.
        To send a packet with a=t, first close the interval that ends at t.
        """
        if msg.station not in self.idx:
            return False
        if not all(isinstance(u, Integral) for u in (msg.s, msg.a, msg.channel)):
            raise TypeError("The packet header must contain integers")
        if not 0 <= msg.s <= msg.a or not self.buffer.closed <= msg.a < self.buffer.closed+6:
            raise ValueError("Time outside the current interval or in the future")
        if msg.s < self.first[msg.station]:
            return False
        return self.buffer.push(msg.s, self.idx[msg.station], msg.channel,
                                msg.a, msg.x, msg.mask)

    def close(self):
        """Steps 05-08. Time also advances when no packets arrive."""
        b = self.buffer
        b.close(b.closed + 6)
        a = b.arrays()                                  # (5)-(7), (25), (26)
        raw = self.op.predict_arrays(a)                 # (2), (8)-(13)
        result = restore(self.op, a, raw)               # (15), (16)
        s = a["s_star_p0"][0]
        k = a["k_avail_bin"][0]
        age = a["age_p0"][0].astype(int)
        # Normalized weights are returned only to explain fallback estimates.
        weights = {}
        for r in np.flatnonzero((s < 0) & (k == 0)):
            row = self.op.K[r] * (self.op.gamma[age] * (s >= 0))
            if row.sum() > EPS:
                weights[self.ids[r]] = row / row.sum()
        return Decision(self.ids, b.closed, raw.copy(), result.copy(), s, k,
                        age, len(np.unique(s)), weights)

    def step(self, events: Iterable[Packet], *, active=None, new=None):
        """Full cycle for an independent stream without access to future data."""
        if active is not None:
            self.change(active, new)
        elif new:
            raise ValueError("Give the full station set after the connection")
        for msg in events:
            self.receive(msg)
        return self.close()

