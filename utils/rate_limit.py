# In plain words: this file stops people from starting too many investigations too quickly. Each investigation
# makes many paid API calls, so app.py keeps two of these limiters: one shared by the whole server and one per
# browser session, each counting investigations over the last 60 seconds. The limits themselves come from
# SCAMSENTRY_RATE_LIMIT_GLOBAL and SCAMSENTRY_RATE_LIMIT_SESSION in config.py (0 turns a limit off).
# The counts live only in this running process's memory: they are lost on restart and not shared between processes.

"""In-process sliding-window rate limiter for expensive actions (one investigation = many paid API calls).

Process-local by design: ScamSentry runs as a single Streamlit server process. A multi-process deployment needs a
shared store (for example Redis) instead.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable


# The sliding-window idea, in everyday words: for each key (a session, or "all" for the whole server) the limiter
# keeps a list of the times of recent investigations. When a new one is asked for, it first crosses off every time
# older than the window. If the number still on the list has reached the limit, the request is refused and the
# caller is told how long until the oldest entry drops off. Otherwise the new time is added and the request is
# allowed. Because the window moves with the clock instead of resetting at fixed times, the limit holds over any
# stretch of window_s seconds.
class SlidingWindowLimiter:
    """Allow at most `max_events` per `window_s` seconds per key. `max_events <= 0` disables the limit."""

    # `clock` defaults to time.monotonic, a timer that only moves forward and ignores changes to the computer's
    # date and time; another clock (for example a fake one) can be passed in. The lock makes sure that when several
    # sessions ask at the same moment (Streamlit runs them in separate threads), only one updates the lists at a time.
    def __init__(self, max_events: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_events = max_events
        self.window_s = window_s
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def acquire(self, key: str) -> float:
        """Record an event for `key` if allowed. Returns 0 when allowed, else the seconds to wait before retrying."""
        if self.max_events <= 0:
            return 0.0
        now = self._clock()
        with self._lock:
            # This key's list of times, oldest first. Cross off the ones that have left the window.
            events = self._events.setdefault(key, deque())
            while events and now - events[0] >= self.window_s:
                events.popleft()
            # Full: refuse, and say how many seconds until the oldest entry leaves the window.
            if len(events) >= self.max_events:
                return max(0.0, self.window_s - (now - events[0]))
            # Room left: record this one and allow it (0.0 means "go ahead").
            events.append(now)
            if len(self._events) > 10_000:  # drop idle keys so abandoned sessions don't accumulate
                self._events = {k: v for k, v in self._events.items() if v and now - v[-1] < self.window_s}
            return 0.0
