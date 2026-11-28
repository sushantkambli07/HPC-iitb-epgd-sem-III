"""Run summaries, the run ledger and final/RESULTS.md (no pipeline run needed)."""

import json
from pathlib import Path

import pytest

from cricket_detector import reporting
from cricket_detector.observability import RunRecorder


def make_record(run_id: str, *, started: str, wall: float, dataset="default", n_train=326, n_test=64,
                profiler="none", f1=0.9014, command="run-all", status="success", **extra) -> dict:
    scale = n_train / 326
    stages = [
        {"name": "extract.train", "wall_s": 180 * scale, "cpu_s": 200 * scale, "n_images": n_train,
         "compute_s": 179 * scale, "images_per_s": 1.8},
        {"name": "extract.train.write", "wall_s": 57 * scale, "cpu_s": 55 * scale},
        {"name": "extract.test", "wall_s": 49 * scale, "cpu_s": 52 * scale, "n_images": n_test},
        {"name": "label.write", "wall_s": 74 * scale, "cpu_s": 72 * scale},
        {"name": "train.selection", "wall_s": 250 * scale, "cpu_s": 245 * scale},
        {"name": "train.cv.SVC-RBF", "wall_s": 41 * scale, "cpu_s": 0.5},
        {"name": "predict.test.infer", "wall_s": 5 * scale, "cpu_s": 5 * scale},
        {"name": "mark.test", "wall_s": 6 * scale, "cpu_s": 6 * scale},
    ]
    record = {
        "run_id": run_id, "command": command, "argv": ["cricket-detector", command],
        "cli": f"cricket-detector {command}", "profiler": profiler,
        "dataset": {"name": dataset, "img": "all", "n_train": n_train, "n_test": n_test,
                    "available_train": n_train, "available_test": n_test, "tag": f"{dataset}_all"},
        "config_file": "configs/default.yaml", "overrides": [],
        "status": status, "error": None, "started_utc": started, "total_wall_s": wall,
        "peak_rss_mb": 10.0 * n_train, "stages": stages,
        "metrics": {"training": {"best_model": "SVC-RBF", "holdout_f1_weighted": f1,
                                 "cv": {"RandomForest": 0.85, "SVC-RBF": 0.88}}},
        "environment": {"processor": "Test CPU", "cpu_physical_cores": 10, "cpu_logical_cores": 12,
                        "ram_total_gb": 15.7, "python": "3.13.5", "git_commit": "abc1234"},
    }
    record.update(extra)
    return record


def write_run(root: Path, record: dict) -> Path:
    run_dir = root / "results" / "runs" / record["run_id"]
    run_dir.mkdir(parents=True)
    path = run_dir / "run.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_detect_profiler(monkeypatch):
    monkeypatch.delenv(reporting.PROFILER_ENV, raising=False)
    assert reporting.detect_profiler(None, "C:/x/cricket-detector.exe") == "none"
    assert reporting.detect_profiler(None, "tools/profiling/profile_cprofile.py") == "cprofile"
    assert reporting.detect_profiler("VTune", "anything") == "vtune"
    monkeypatch.setenv(reporting.PROFILER_ENV, "py-spy")
    assert reporting.detect_profiler(None, "cricket-detector") == "py-spy"
    assert reporting.detect_profiler("vtune") == "vtune"  # the flag wins over the environment


def test_command_lines_keep_no_machine_paths(tmp_path):
    root = tmp_path / "repo"
    cli = (f"cricket-detector extract -o paths.processed={root / 'data' / 'scratch'} "
           "--train-source C:\\Users\\someone\\photos\\train -o paths.results=results/x")
    short = reporting._portable_cli(cli, root)
    assert "paths.processed=data/scratch" in short
    assert "--train-source …/photos/train" in short and "someone" not in short
    assert "paths.results=results/x" in short


def test_stage_groups():
    assert reporting.stage_group("extract.train") == "Feature extraction"
    assert reporting.stage_group("extract.train.write") == "File write / read"
    assert reporting.stage_group("label.merge") == "File write / read"
    assert reporting.stage_group("train.selection") == "Feature selection"
    assert reporting.stage_group("train.cv.SVC-RBF") == "Model CV + fits"
    assert reporting.stage_group("mark.test") == "Predict, evaluate, mark"
    assert reporting.stage_group("train.save") == "Other"


def test_ledger_entry_of_a_new_record(tmp_path):
    record = make_record("r1", started="2026-11-27T10:00:00+00:00", wall=700.0)
    entry = reporting.ledger_entry(record, tmp_path, write_run(tmp_path, record))
    assert entry["dataset"] == "default" and entry["images"] == {"train": 326, "test": 64}
    assert entry["stages_run"] == ["extract", "label", "train", "predict", "mark"]
    assert entry["groups"]["Feature selection"] == pytest.approx(250)
    assert entry["f1"] == 0.9014 and entry["profiler"] == "none"
    assert entry["run_dir"] == "results/runs/r1"


def test_ledger_entry_infers_old_records(tmp_path):
    old = make_record("old", started="2026-11-21T13:35:22+00:00", wall=1010.4)
    for key in ("cli", "profiler", "dataset", "config_file", "overrides"):
        old.pop(key)
    old["argv"] = ["tools/profiling/profile_cprofile.py", "--name", "x", "--", "run-all"]
    old["config"] = {"paths": {"train_images": "C:\\repo\\data\\raw\\train"},
                     "data": {"train_subset": None, "test_subset": None}}
    entry = reporting.ledger_entry(old)
    assert entry["dataset"] == "default" and entry["img"] == "all"
    assert entry["profiler"] == "cprofile" and entry["cli"] == "cricket-detector run-all"
    old["argv"] = ["cricket-detector", "run-all"]
    assert reporting.ledger_entry(old)["profiler"] == reporting.NOT_RECORDED


def test_after_run_writes_summary_ledger_and_report(tmp_path):
    final = tmp_path / "final"
    runs = [
        make_record("r1", started="2026-11-27T10:00:00+00:00", wall=700.0),
        make_record("r2", started="2026-11-27T11:00:00+00:00", wall=760.0),
        make_record("r3", started="2026-11-27T12:00:00+00:00", wall=850.0, profiler="py-spy"),
        make_record("r4", started="2026-11-27T13:00:00+00:00", wall=900.0, dataset="augmented",
                    n_train=399, n_test=101),
    ]
    for record in runs:
        written = reporting.after_run(record, write_run(tmp_path, record), tmp_path, final)

    assert (tmp_path / "results/runs/r4/summary.md").read_text(encoding="utf-8").startswith("# Run `r4`")
    ledger = reporting.read_ledger(final / reporting.LEDGER_NAME)
    assert [e["run_id"] for e in ledger] == ["r1", "r2", "r3", "r4"]
    report = written["report"].read_text(encoding="utf-8")
    assert "| **default** | default | 326 + 64 | 2 | 730.0 |" in report       # median of r1, r2
    assert "| **augmented** | default | 399 + 101 | 1 |" in report
    assert "×1.16" in report                                                 # py-spy: 850 / 730
    assert "default vs augmented" in report                                  # scaling bullet
    assert "Amdahl" in report
    assert "(../results/runs/r1/summary.md)" in report                       # link to the run page


def test_rebuild_keeps_hand_written_learnings(tmp_path):
    final = tmp_path / "final"
    record = make_record("r1", started="2026-11-27T10:00:00+00:00", wall=700.0)
    reporting.after_run(record, write_run(tmp_path, record), tmp_path, final)
    report = final / reporting.REPORT_NAME
    text = report.read_text(encoding="utf-8")
    start, end = text.index(reporting.LEARNINGS_START), text.index(reporting.LEARNINGS_END)
    mine = "* RFE on one core is the biggest serial block."
    report.write_text(text[:start + len(reporting.LEARNINGS_START)] + "\n" + mine + "\n" + text[end:],
                      encoding="utf-8")

    record2 = make_record("r2", started="2026-11-27T11:00:00+00:00", wall=710.0)
    reporting.after_run(record2, write_run(tmp_path, record2), tmp_path, final)
    rebuilt = report.read_text(encoding="utf-8")
    assert mine in rebuilt and "r2" in rebuilt
    assert not (final / (reporting.REPORT_NAME + ".bak")).exists()


def test_report_names_the_machine_and_links_hardware_page(tmp_path):
    final = tmp_path / "final"
    record = make_record("r1", started="2026-11-27T10:00:00+00:00", wall=700.0)
    reporting.after_run(record, write_run(tmp_path, record), tmp_path, final)
    report = final / reporting.REPORT_NAME
    text = report.read_text(encoding="utf-8")
    assert "**Machine:** 10 cores / 12 threads, 15.7 GB RAM, Python 3.13.5" in text
    assert reporting.HARDWARE_NAME not in text and "different machines" not in text

    (final / reporting.HARDWARE_NAME).write_text("# Hardware\n", encoding="utf-8")
    other = make_record("r2", started="2026-11-27T11:00:00+00:00", wall=710.0)
    other["environment"]["cpu_logical_cores"] = 16
    reporting.after_run(other, write_run(tmp_path, other), tmp_path, final)
    text = report.read_text(encoding="utf-8")
    assert f"[{reporting.HARDWARE_NAME}]({reporting.HARDWARE_NAME})" in text
    assert "10 cores / 16 threads" in text and "2 different machines" in text


def test_upsert_replaces_by_run_id(tmp_path):
    ledger = tmp_path / reporting.LEDGER_NAME
    reporting.upsert_ledger(ledger, [{"run_id": "a", "started_utc": "2"}, {"run_id": "b", "started_utc": "1"}])
    entries = reporting.upsert_ledger(ledger, [{"run_id": "a", "started_utc": "2", "status": "x"}])
    assert [e["run_id"] for e in entries] == ["b", "a"] and entries[1]["status"] == "x"


def test_import_runs_adds_only_new_records(tmp_path):
    final = tmp_path / "final"
    for i in range(2):
        write_run(tmp_path, make_record(f"r{i}", started=f"2026-11-2{i}T10:00:00+00:00", wall=700.0))
    assert reporting.import_runs(tmp_path / "results", tmp_path, final) == 2
    assert reporting.import_runs(tmp_path / "results", tmp_path, final) == 0
    assert (tmp_path / "results/runs/r0/summary.md").is_file()


def test_recorder_writes_metadata_into_run_json(tmp_path):
    recorder = RunRecorder("extract", tmp_path / "runs", {},
                           metadata={"cli": "cricket-detector extract --augmented --img 25",
                                     "profiler": "cprofile", "dataset": {"name": "augmented"}})
    with recorder.stage("extract.train") as st:
        st["n_images"] = 20
    path = recorder.finalize("success")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["profiler"] == "cprofile" and record["dataset"]["name"] == "augmented"
    assert recorder.record["cli"].endswith("--img 25")
