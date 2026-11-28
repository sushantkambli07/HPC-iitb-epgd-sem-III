"""Live "still running" indicator for long commands.

A run on the full augmented data spends hours in stages that log nothing while they work
(RFE, cross-validation, inference). This module keeps one status line at the bottom of the
terminal, redrawn a few times per second::

    ⠹ 00:03:12 | train.selection 00:01:47
    ⠼ 00:00:41 | extract.train 00:00:39 [########----------------]  112/326 images  2.9/s  ETA 01:15

* the spinner moves while the process is alive, so a frozen spinner means a hung process;
* the first clock is the whole command, the second the current stage;
* during feature extraction a bar, a counter, the rate and an ETA are shown.

Log lines are still printed as usual: every write to the wrapped stream first clears the
status line, writes the text, and the line is redrawn on the next tick.

The indicator is drawn only when the stream is an interactive terminal. In a pipe or a
file (CI, ``> log.txt``, the profiling scripts) it is either off or, with
``heartbeat_s``, prints a plain "still running" line every ``heartbeat_s`` seconds, so
log files never fill up with carriage returns.

It costs nothing measurable: one daemon thread that sleeps 0.2 s between redraws, in the
main process only. Stage timings in ``run.json`` are unaffected.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import TextIO

DISABLE_ENV = "CRICKET_NO_PROGRESS"  # set to 1 to switch the indicator off everywhere

_BRAILLE = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_ASCII = "|/-\\"


def _clock(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _short_clock(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    if seconds >= 3600:
        return _clock(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def enabled_for(stream: TextIO) -> bool:
    """True when ``stream`` is an interactive terminal and the user did not opt out."""
    if os.environ.get(DISABLE_ENV, "").strip() not in ("", "0"):
        return False
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        return False


@dataclass
class _Stage:
    name: str
    t0: float = field(default_factory=time.perf_counter)
    done: int = 0
    total: int = 0
    unit: str = ""
    t_first: float | None = None  # when the counter first moved (rate excludes start-up)
    first_done: int = 0  # counter value at t_first


class StatusLine:
    """One self-redrawing status line on ``stream`` (see the module docstring).

    Use as a context manager. ``write`` / ``flush`` make the object usable as the stream
    of a ``logging.StreamHandler`` (see :meth:`proxy`).
    """

    def __init__(self, stream: TextIO | None = None, *, label: str = "",
                 interval: float = 0.2, heartbeat_s: float | None = None,
                 animate: bool | None = None) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.label = label
        self.interval = interval
        self.heartbeat_s = heartbeat_s
        self.animate = enabled_for(self.stream) if animate is None else animate
        self.frames = _BRAILLE if self._can_encode(_BRAILLE) else _ASCII
        self._lock = threading.RLock()
        self._stages: list[_Stage] = []
        self._t0 = time.perf_counter()
        self._shown = 0  # characters of the status line currently on screen
        self._frame = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_beat = self._t0

    # ------------------------------------------------------------------ lifecycle
    def _can_encode(self, text: str) -> bool:
        try:
            text.encode(getattr(self.stream, "encoding", None) or "ascii")
            return True
        except (UnicodeEncodeError, LookupError):
            return False

    def start(self) -> StatusLine:
        if (self.animate or self.heartbeat_s) and self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="status-line", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            self._clear()
            self.stream.flush()

    def __enter__(self) -> StatusLine:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ state updates
    def stage_enter(self, name: str) -> None:
        with self._lock:
            self._stages.append(_Stage(name))

    def stage_exit(self, name: str | None = None) -> None:
        with self._lock:
            # Pop up to and including ``name`` (tolerates a missed exit of a nested stage).
            while self._stages:
                top = self._stages.pop()
                if name is None or top.name == name:
                    break

    def update(self, done: int, total: int, unit: str = "items") -> None:
        """Report a counter for the current stage (draws a bar with rate and ETA)."""
        with self._lock:
            if not self._stages:
                self._stages.append(_Stage(""))
            st = self._stages[-1]
            if st.t_first is None and done > 0:
                st.t_first = time.perf_counter()
                st.first_done = done
            st.done, st.total, st.unit = done, total, unit

    # ------------------------------------------------------------------ stream protocol
    def write(self, text: str) -> int:
        with self._lock:
            self._clear()
            n = self.stream.write(text)
            self.stream.flush()
            return n if n is not None else len(text)

    def flush(self) -> None:
        with self._lock:
            self.stream.flush()

    def isatty(self) -> bool:
        return False  # anyone writing through us must not draw their own animation

    @property
    def encoding(self) -> str:
        return getattr(self.stream, "encoding", None) or "utf-8"

    # ------------------------------------------------------------------ drawing
    def render(self, now: float | None = None) -> str:
        now = time.perf_counter() if now is None else now
        parts = [f"{self.frames[self._frame % len(self.frames)]} {_clock(now - self._t0)}"]
        if self.label:
            parts.append(self.label)
        with self._lock:
            st = self._stages[-1] if self._stages else None
        if st is not None:
            text = f"{st.name} {_short_clock(now - st.t0)}" if st.name else ""
            if st.total:
                text += " " + self._bar(st, now)
            if text:
                parts.append(text.strip())
        return " | ".join(parts)

    def _bar(self, st: _Stage, now: float, width: int = 24) -> str:
        frac = min(st.done / st.total, 1.0) if st.total else 0.0
        filled = int(round(frac * width))
        bar = "#" * filled + "-" * (width - filled)
        text = f"[{bar}] {st.done:>{len(str(st.total))}}/{st.total} {st.unit}"
        if st.t_first is not None and st.done > st.first_done and now > st.t_first:
            rate = (st.done - st.first_done) / (now - st.t_first)
            text += f"  {rate:.1f}/s"
            if rate > 0 and st.done < st.total:
                text += f"  ETA {_short_clock((st.total - st.done) / rate)}"
        return text

    def _clear(self) -> None:
        if self._shown:
            self.stream.write("\r" + " " * self._shown + "\r")
            self._shown = 0

    def _draw(self) -> None:
        width = max(shutil.get_terminal_size((100, 20)).columns - 1, 20)
        line = self.render()[:width]  # never wrap: "\r" only returns within one row
        with self._lock:
            self._clear()
            self.stream.write(line)
            self.stream.flush()
            self._shown = len(line)

    def _beat(self) -> None:
        line = self.render()[2:]  # drop the spinner frame in plain-text mode
        with self._lock:
            self.stream.write(f"    ... still running: {line}\n")
            self.stream.flush()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._frame += 1
            try:
                if self.animate:
                    self._draw()
                elif self.heartbeat_s and time.perf_counter() - self._last_beat >= self.heartbeat_s:
                    self._last_beat = time.perf_counter()
                    self._beat()
            except (OSError, ValueError):  # console closed / stream gone: stop quietly
                return


# ---------------------------------------------------------------------- process-wide hook
# The pipeline does not pass the status line around: RunRecorder.stage and the feature
# extractors call these functions, which do nothing unless the CLI activated a line.
_active: StatusLine | None = None


def activate(line: StatusLine | None) -> None:
    global _active
    _active = line


def stage_enter(name: str) -> None:
    if _active is not None:
        _active.stage_enter(name)


def stage_exit(name: str) -> None:
    if _active is not None:
        _active.stage_exit(name)


def update(done: int, total: int, unit: str = "items") -> None:
    if _active is not None:
        _active.update(done, total, unit)
