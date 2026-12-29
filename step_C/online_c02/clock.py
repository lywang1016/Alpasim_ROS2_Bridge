"""Time-only protocol. Non-oracle groups never need the traffic payload."""
from dataclasses import dataclass
from numbers import Integral

DT_US = 100_000
N = 64
H_US = N * DT_US


class ProtocolError(ValueError):
    """A clock, session, source or input error. Do not classify it as tail."""


class OutsideWindow(IndexError):
    """No query or evaluation for this node under the common protocol."""


def us(t):
    if isinstance(t, bool) or not isinstance(t, Integral):
        raise ProtocolError("expected integer microseconds")
    t = int(t)
    if not 0 <= t < 2**63 - H_US:
        raise ProtocolError("timestamp out of range")
    return t


@dataclass(frozen=True)
class Clock:
    """All bounds are inclusive. Bind them to the source scene before driving.

    first is the first common decision after warm-up. planned_last is the
    original (unshortened) last allowed request, independent of the driver.
    source_last is the last supported traffic instant, inclusive. A run ending
    early cannot supply any of these limits. Interior gaps are data errors.
    """
    first: int
    planned_last: int
    source_last: int

    def __post_init__(self):
        for key in ('first', 'planned_last', 'source_last'):
            object.__setattr__(self, key, us(getattr(self, key)))
        if self.planned_last < self.first or (self.planned_last - self.first) % DT_US:
            raise ProtocolError("invalid decision grid")
        if self.last < self.first:
            raise OutsideWindow("no full 6.4 s horizon in the planned scene")

    @property
    def last(self):
        stop = min(self.planned_last, self.source_last - H_US)
        return self.first + (stop - self.first) // DT_US * DT_US

    @property
    def nodes(self):
        return 1 + (self.last - self.first) // DT_US

    @property
    def intervals(self):
        return self.nodes - 1

    @property
    def tail(self):
        return (self.planned_last - self.last) // DT_US

    def index(self, t):
        t = us(t)
        if (t - self.first) % DT_US:
            raise ProtocolError("unaligned request")
        if t < self.first or t > self.last:
            raise OutsideWindow("outside common decision window")
        return (t - self.first) // DT_US

    def ticks(self, t):
        i = self.index(t)
        t = self.first + i * DT_US
        return range(t + DT_US, t + H_US + 1, DT_US)

    def count_state(self, t):
        # Supports higher rate event streams. Do not round a later event down.
        return self.first <= us(t) <= self.last

    def issue_control(self, t):
        # A terminal decision may be evaluated but cannot advance past last.
        return self.index(t) < self.intervals
