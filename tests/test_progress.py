"""Live status line: drawing, log interleaving, and staying silent where it must."""

from __future__ import annotations

import io
import time

from cricket_detector import progress
from cricket_detector.progress import StatusLine


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_render_shows_stage_bar_and_eta():
    line = StatusLine(io.StringIO(), label="tool 1/3 monitor", animate=False)
    line.stage_enter("extract.train")
    now = time.perf_counter()
    line.update(10, 100, "images")
    st = line._stages[-1]
    st.t_first, st.first_done = now - 10, 0  # 10 images in 10 s -> 1/s, 90 left
    text = line.render(now)
    assert "tool 1/3 monitor" in text and "extract.train" in text
    assert " 10/100 images" in text and "1.0/s" in text and "ETA 01:30" in text


def test_nested_stages_pop_to_the_named_one():
    line = StatusLine(io.StringIO(), animate=False)
    line.stage_enter("extract.train")
    line.stage_enter("extract.train.write")
    line.stage_exit("extract.train")  # inner exit missed: still pops both
    assert line._stages == []


def test_write_clears_the_status_line_first():
    stream = _Tty()
    line = StatusLine(stream, animate=True)
    line._draw()
    shown = line._shown
    assert shown > 0
    line.write("log message\n")
    assert stream.getvalue().endswith("\r" + " " * shown + "\r" + "log message\n")
    assert line._shown == 0


def test_not_drawn_in_a_pipe_or_when_disabled(monkeypatch):
    assert not progress.enabled_for(io.StringIO())
    monkeypatch.setenv(progress.DISABLE_ENV, "1")
    assert not progress.enabled_for(_Tty())


def test_heartbeat_mode_prints_plain_lines():
    stream = io.StringIO()
    with StatusLine(stream, animate=False, heartbeat_s=0.05, interval=0.02) as line:
        line.stage_enter("train.selection")
        time.sleep(0.2)
    out = stream.getvalue()
    assert "still running" in out and "train.selection" in out and "\r" not in out


def test_module_hooks_are_noops_without_an_active_line():
    progress.activate(None)
    progress.stage_enter("x")
    progress.update(1, 2)
    progress.stage_exit("x")  # nothing to assert: must simply not fail
