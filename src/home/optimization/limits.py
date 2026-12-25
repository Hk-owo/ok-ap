# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/util/time_limit.h and ortools/util/time_limit.cc
# (TimeLimit::CurrentState, TimeLimit::GetTimeLeft, NestedTimeLimit).
"""Cooperative monotonic deadline shared across nested searches."""

from collections import deque
from collections.abc import Callable
from enum import Enum
from math import isfinite
from time import perf_counter_ns

_SAFETY_BUFFER_NS = 100_000  # 1e-4 s, matching TimeLimit::kSafetyBufferSeconds


class LimitState(Enum):
    RUNNING = "running"
    EXTERNAL = "external"
    TIME = "time"


class TimeLimit:
    def __init__(
        self,
        milliseconds: float | None = None,
        cancel: Callable[[], bool] | None = None,
        *,
        _parent: "TimeLimit | None" = None,
    ):
        if milliseconds is not None and (not isfinite(milliseconds) or milliseconds < 0):
            raise ValueError("invalid time limit")
        self.last = perf_counter_ns()
        self.deadline = None if milliseconds is None else self.last + int(milliseconds * 1_000_000)
        self.gaps: deque[int] = deque(maxlen=16)
        self.cancel = cancel
        self._parent = _parent
        self.stopped = False
        self._state = LimitState.RUNNING

    def remaining_ms(self) -> float | None:
        if self.stopped:
            return 0.0
        if self.deadline is None:
            return None
        return max(0.0, (self.deadline - perf_counter_ns()) / 1_000_000)

    def nested(self, milliseconds: float | None = None, *, share: float = 1.0) -> "TimeLimit":
        """Create a child limit bounded by both this limit and an optional local cap."""
        if not isfinite(share) or share < 0:
            raise ValueError("invalid budget share")
        remaining = self.remaining_ms()
        if remaining is None:
            cap = milliseconds
        else:
            scaled = remaining * share
            cap = scaled if milliseconds is None else min(milliseconds, scaled)
        return TimeLimit(cap, cancel=self.hard_reached, _parent=self)

    def sync_clock(self) -> None:
        """Advance ``last`` on this limit and ancestors without appending to ``gaps``.

        Native C++ solvers (e.g. HiGHS) enforce their own ``time_limit`` directly;
        advancing the cursor after they return prevents cooperative gap
        extrapolation from counting the native call duration and aborting early
        while substantial wall budget remains.
        """
        now = perf_counter_ns()
        cur: TimeLimit | None = self
        while cur is not None:
            if now > cur.last:
                cur.last = now
            cur = cur._parent

    def _external_cancelled(self) -> bool:
        if self._parent is not None:
            return self._parent.hard_reached()
        return self.cancel is not None and self.cancel()

    def hard_reached(self) -> bool:
        """Check external cancel and true wall deadline without gap extrapolation.

        Native C++ solvers (e.g. HiGHS) enforce ``time_limit`` directly, so one
        slow solve must not trip cooperative gap extrapolation on a parent limit
        and misclassify a child's local timeout as external cancellation.
        """
        if self.stopped:
            if self._state is LimitState.RUNNING:
                self._state = LimitState.EXTERNAL if self._external_cancelled() else LimitState.TIME
            return True
        if self._external_cancelled():
            self.stopped = True
            self._state = LimitState.EXTERNAL
            return True
        if self.deadline is not None and perf_counter_ns() + _SAFETY_BUFFER_NS >= self.deadline:
            self.stopped = True
            self._state = LimitState.TIME
            return True
        return False

    def mark_timeout(self) -> None:
        """Latch timeout state without triggering parent cooperative gap extrapolation."""
        self.stopped = True
        if self._state is LimitState.RUNNING:
            self._state = LimitState.EXTERNAL if self._external_cancelled() else LimitState.TIME

    def current_state(self) -> LimitState:
        if self.stopped:
            if self._state is LimitState.RUNNING:
                self._state = LimitState.EXTERNAL if self._external_cancelled() else LimitState.TIME
            return self._state
        if self.cancel is not None and self.cancel():
            self.stopped = True
            self._state = LimitState.EXTERNAL
            return self._state
        if self.deadline is not None:
            now = perf_counter_ns()
            self.gaps.append(max(_SAFETY_BUFFER_NS, now - self.last))
            self.last = now
            if now + max(self.gaps) >= self.deadline:
                self.stopped = True
                self._state = LimitState.TIME
        return self._state

    @property
    def local_timeout(self) -> bool:
        """True when this limit stopped on its own deadline rather than parent/external cancel."""
        return self.stopped and self.current_state() is LimitState.TIME

    def reached(self) -> bool:
        return self.current_state() is not LimitState.RUNNING
