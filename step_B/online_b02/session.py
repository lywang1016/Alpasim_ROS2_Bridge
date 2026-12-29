"""One causal B01 planner and one decision per simulator tick.

This module never samples traffic, reads logs or issues a control request.
The host supplies only an already committed complete Frame and the live SDK
decision. The requested index is an intent. Check actual delivery separately.
"""
from dataclasses import dataclass
from numbers import Integral

from step_B.cv_b01.cv import Frame, HISTORY
from step_B.cv_b01.planner import Decision, Planner
from step_C.online_c02.clock import DT_US, ProtocolError
from step_C.online_c02.world import RearAxle


@dataclass(frozen=True)
class Choice:
    step: int
    edge: int
    decision: Decision
    intended: int | None  # None only at the end of the common window


class Session:
    """For FIRST5, whose recorded warm-up includes the full 20 prior ticks."""
    def __init__(self, planner: Planner, mode: str):
        if mode not in ("shadow", "B"):
            raise ProtocolError("mode must be shadow or B")
        self._planner = planner
        self._mode = mode
        self.scope = planner.history.scope
        self.clock = planner.history.clock
        self._start = self.clock.first - HISTORY * DT_US
        self._due = self._start
        self._pending = None
        self._index = 0

    def observe(self, frame: Frame) -> bool:
        """Call at frame commit. Early pre-roll is ignored, missing frames fail."""
        if not isinstance(frame, Frame) or frame.scope != self.scope:
            raise ProtocolError("missing frame or cross-session traffic")
        if frame.t_us < self._start and self._due == self._start:
            return False
        if (frame.t_us != self._due or frame.t_us > self.clock.last
                or self._pending is not None):
            raise ProtocolError("unexpected frame time or unconsumed decision")
        self._planner.observe(frame)
        self._due += DT_US
        if frame.t_us >= self.clock.first:
            self._pending = frame.t_us
        return True

    def choose(self, rig: RearAxle, xyz, rot, edge_idx, v0, delta, a0, route) -> Choice:
        """Invoke after Edge and the traffic frame are both ready for this t."""
        if (not isinstance(rig, RearAxle) or rig.scope != self.scope
                or self._pending != rig.t_us or self.clock.index(rig.t_us) != self._index):
            raise ProtocolError("missing or stale observation, rig or decision")
        if (isinstance(edge_idx, bool) or not isinstance(edge_idx, Integral)
                or not 0 <= edge_idx < 6):
            raise ProtocolError("invalid original candidate")
        d = self._planner.choose(rig, xyz, rot, int(edge_idx), v0, delta, a0, route)
        f = d.forecast
        if (f.frames_available != HISTORY+1 or f.snapshot.current.t_us != rig.t_us
                or f.snapshot.current.scope != self.scope
                or tuple(f.snapshot.times) != tuple(self.clock.ticks(rig.t_us))
                or f.issue_control != self.clock.issue_control(rig.t_us)
                or d.winner not in range(6)):
            raise ProtocolError("invalid B01 result or clock")
        index = int(edge_idx if self._mode == "shadow" else d.winner)
        answer = Choice(self._index, int(edge_idx), d, index if f.issue_control else None)
        self._pending = None
        self._index += 1
        return answer

    def verify_complete(self):
        if self._pending is not None or self._index != self.clock.nodes:
            raise ProtocolError("incomplete session, record any early termination separately")
