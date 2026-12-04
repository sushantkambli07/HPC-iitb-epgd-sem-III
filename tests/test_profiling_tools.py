"""Tests for the baseline-profiling additions (docs/hpc/PROFILING_PLAN.md sections 10-11).

None of these features may change a pipeline result; they only measure and display.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import pytest

from cricket_detector import progress
from cricket_detector.observability import STEP_LOG_COLUMNS, RunRecorder

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- step log
def test_every_stage_appends_a_row_to_steps_csv_and_the_history(tmp_path):
    history = tmp_path / "timings" / "step_log.csv"
    rec = RunRecorder("run-all", tmp_path / "runs", {}, workload="W1",
                      overrides=["data.train_subset=40"], timings_file=history)
    with rec.stage("extract.train") as st:
        st["n_images"] = 4
    with rec.stage("train.selection"):
        pass
    rec.finalize("success")

    rows = list(csv.DictReader((rec.run_dir / "steps.csv").open(encoding="utf-8")))
    assert [r["stage"] for r in rows] == ["extract.train", "train.selection", "TOTAL"]
    assert list(rows[0]) == list(STEP_LOG_COLUMNS)
    assert rows[0]["workload"] == "W1" and rows[0]["n_items"] == "4"
    assert float(rows[0]["ended_epoch"]) >= float(rows[0]["started_epoch"])
    assert rows[-1]["status"] == "success"
    history_rows = list(csv.DictReader(history.open(encoding="utf-8")))
    assert len(history_rows) == 3 and history_rows[0]["run_id"] == rec.run_id
    record = json.loads((rec.run_dir / "run.json").read_text(encoding="utf-8"))
    assert "started_at" in record["stages"][0] and "ended_at" in record["stages"][0]


def test_a_failed_stage_is_still_logged(tmp_path):
    rec = RunRecorder("train", tmp_path / "runs", {}, timings_file=tmp_path / "log.csv")
    with pytest.raises(RuntimeError):
        with rec.stage("train.selection"):
            raise RuntimeError("boom")
    rows = list(csv.DictReader((rec.run_dir / "steps.csv").open(encoding="utf-8")))
    assert rows[0]["status"] == "failed"


def test_disabled_recorder_writes_nothing(tmp_path):
    rec = RunRecorder("train", tmp_path / "runs", {}, enabled=False, timings_file=tmp_path / "log.csv")
    with rec.stage("x"):
        pass
    rec.finalize("success")
    assert not (tmp_path / "log.csv").exists()


# --------------------------------------------------------------------------- progress
@pytest.fixture
def active_line():
    line = progress.StatusLine(io.StringIO(), animate=False)
    progress.activate(line)
    line.stage_enter("train.selection")
    yield line
    progress.activate(None)


def test_rfe_messages_become_a_step_counter(active_line):
    with progress.rfe_progress(500, 250, 20):  # ceil(250 / 20) = 13 steps
        print("Fitting estimator with 500 features.")
        print("Fitting estimator with 480 features.")
    st = active_line._stages[-1]
    assert (st.done, st.total, st.unit) == (2, 13, "RFE steps")
    assert "480" in st.note


def test_joblib_messages_become_a_fold_counter(active_line):
    with progress.joblib_progress(5, "CV folds"):
        print("[Parallel(n_jobs=-1)]: Done   3 out of   5 | elapsed:    1.0s remaining:    0.7s",
              file=sys.stderr)
    st = active_line._stages[-1]
    assert (st.done, st.total) == (3, 5)


def test_library_hooks_do_nothing_without_a_status_line(capsys):
    progress.activate(None)
    assert not progress.is_active()
    with progress.rfe_progress(500, 250, 20):
        print("Fitting estimator with 500 features.")
    assert "Fitting estimator" in capsys.readouterr().out  # stdout left alone


def test_watch_file_shows_the_growing_size(tmp_path, active_line):
    target = tmp_path / "features_train.csv"
    target.write_bytes(b"x" * 2_000_000)
    progress.watch_file(target)
    assert "written 2.0 MB" in active_line.render()


# --------------------------------------------------------------------------- PCM join
def _fake_pcm(folder: Path, start: float, n: int, interval_ms: int = 1000) -> None:
    folder.mkdir(parents=True)
    header = "Retired SSE/AVX Flops(GFLOPs),L2 fills from local DRAM (GB/s),IPC (Sys + User),"
    rows = [f"{1.0 + i},{2.0},{1.5}," for i in range(n)]
    text = "\n".join(["AMDuProfPcm Report", f"Sample interval (ms):,{interval_ms}", "CORE METRICS,,",
                      "System (Aggregated),,", header, *rows, "", "Abbreviation"])
    (folder / "pcm-timeseries.csv").write_text(text, encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(
        {"start_epoch": start, "end_epoch": start + n * interval_ms / 1000,
         "requested_interval_ms": interval_ms}), encoding="utf-8")


def test_pcm_samples_are_weighted_by_their_overlap_with_each_stage(tmp_path):
    sys.path.insert(0, str(ROOT / "tools" / "profiling"))
    import pandas as pd
    from pcm_stage_join import join, read_pcm

    _fake_pcm(tmp_path / "pcm", start=1000.0, n=10)  # GFLOP/s 1, 2, ..., 10 per second
    pcm, meta = read_pcm(tmp_path / "pcm")
    steps = pd.DataFrame([
        {"stage": "a", "started_epoch": 1000.0, "ended_epoch": 1004.0, "wall_s": 4.0},
        {"stage": "b", "started_epoch": 1004.0, "ended_epoch": 1010.0, "wall_s": 6.0},
        {"stage": "TOTAL", "started_epoch": 1000.0, "ended_epoch": 1010.0, "wall_s": 10.0},
    ])
    out = join(pcm, steps, meta["interval_s"]).set_index("stage")
    assert out.loc["a", "gflops"] == pytest.approx(2.5)        # mean of 1..4
    assert out.loc["b", "gflops"] == pytest.approx(7.5)        # mean of 5..10
    assert out.loc["a", "intensity_flop_per_byte"] == pytest.approx(1.25)
    assert "TOTAL" not in out.index


# --------------------------------------------------------------------------- uProf report.csv
_UPROF_ASSESS = r'''"AMD uProf (Version:6.0.1520.0)"
EXECUTION
CPU Details:,"Family(0x1a), Model(0x60), Number of Cores(12)"

"10 HOTTEST FUNCTIONS (Sort Event - CYCLES_NOT_IN_HALT)"
FUNCTION,"CYCLES_NOT_IN_HALT","RETIRED_INST","IPC","%RETIRED_BR_INST_MISP","%L1_DC_MISSES",Module
"_sorting.cp313-win_amd64.pyd!0x1",4415.0000,4489.0000,1.0168,12.1,0.04,"c:\x\sklearn\utils\_sorting.cp313-win_amd64.pyd"

"10 HOTTEST MODULES (Sort Event - CYCLES_NOT_IN_HALT)"
MODULE,"CYCLES_NOT_IN_HALT","RETIRED_INST","IPC","CPI","%RETIRED_BR_INST_MISP","RETIRED_BR_INST_MISP (PTI)","L1_DC_ACCESSES (PTI)","%L1_DC_MISSES","L1_DC_MISSES (PTI)"
"c:\py\python313.dll",300.0000,700.0000,2.3333,0.43,0.9,2.0,412.0,1.9,7.8
"c:\x\sklearn\utils\_sorting.cp313-win_amd64.pyd",100.0000,115.0000,1.15,0.87,11.0,18.6,1314.9,0.04,0.57

"10 HOTTEST THREADS (Sort Event - CYCLES_NOT_IN_HALT)"
'''
_UPROF_HOTSPOTS = r'''"10 HOTTEST MODULES (Sort Event - CPU_TIME)"
MODULE,"CPU_TIME" (seconds)
"c:\py\python313.dll",12.3900
"c:\x\sklearn\utils\_sorting.cp313-win_amd64.pyd",10.0800
"c:\x\PIL\_imaging.cp313-win_amd64.pyd",1.0400

'''


def test_uprof_report_tables_are_parsed_and_merged_per_library(tmp_path):
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import uprof_charts

    for name, text in (("assess", _UPROF_ASSESS), ("hotspots", _UPROF_HOTSPOTS)):
        (tmp_path / f"uprof_{name}").mkdir()
        (tmp_path / f"uprof_{name}" / "report.csv").write_text(text, encoding="utf-8")

    funcs = uprof_charts.read_table(tmp_path / "uprof_assess" / "report.csv", "FUNCTIONS")
    assert funcs["module"].tolist() == ["_sorting"] and funcs["IPC"].iloc[0] == pytest.approx(1.0168)

    mods = uprof_charts.merged_modules(tmp_path)
    assert mods["module"].tolist() == ["python313.dll", "_sorting", "_imaging"]  # by CPU time
    assert mods["library"].tolist() == ["CPython interpreter", "sklearn trees: sort", "Pillow"]
    row = mods.set_index("module").loc["_sorting"]
    assert row["IPC"] == pytest.approx(1.15) and row["cycles_share_pct"] == pytest.approx(25.0)
    assert mods.set_index("module")["IPC"].isna().loc["_imaging"]  # only in hotspots
    assert uprof_charts.cpu_name(uprof_charts.session_meta(tmp_path / "uprof_assess" / "report.csv")) \
        == "AMD family 1Ah (Zen 5), 12 cores"
