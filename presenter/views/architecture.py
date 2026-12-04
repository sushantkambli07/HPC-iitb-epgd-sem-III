import streamlit as st

from showcase import data, paths, ui

FILE = "views/architecture.py"

ui.header("1 · The problem", "Architecture & code",
          "The Semester-1 notebooks became a tested Python package with one command per stage, a run record for "
          "every command, and switches for each optimisation. Defaults reproduce the baseline; presets turn the "
          "optimisations on and write to their own folders.")

ui.talking_points([
    "Five stages, each a command with a file contract between them, so any stage can be timed, profiled, "
    "replaced (Python → C++) or parallelised on its own.",
    "Every optimisation is a configuration switch that is <b>off by default</b>; a preset turns a set of them on "
    "and writes to its own output folders, so earlier results are never overwritten.",
    "Data are frozen with a SHA-256 manifest, so every run uses exactly the same images.",
])

tab1, tab2, tab3, tab4 = st.tabs(["System architecture", "HPC target architecture", "Configuration & presets",
                                  "Repository & commands"])
with tab1:
    ui.image("docs/architecture/diagrams/system_architecture.png", "System architecture (docs/architecture)")
    ui.doc("docs/architecture/ARCHITECTURE.md", "## 3. Stage contracts", title="Read: stage contracts and data flow")
    ui.doc("docs/architecture/ARCHITECTURE.md", "## 4. Cross-cutting design decisions",
           title="Read: cross-cutting design decisions")
    ui.doc("docs/architecture/ARCHITECTURE.md", "## 5. Extension points (used by the HPC work)",
           title="Read: extension points used by the HPC work")
with tab2:
    ui.image("docs/hpc/diagrams/hpc_target_architecture.png", "HPC target architecture (docs/hpc)")
    st.caption("The design drawn before the work started (22 Nov). What was built is on the journey pages: C++/OpenMP "
               "threads instead of a process pool for extraction, process pools for training and inference, MPI in "
               "progress.")
    ui.doc("docs/hpc/HPC_ARCHITECTURE.md", title="Read: the HPC target architecture (docs/hpc/HPC_ARCHITECTURE.md)")
with tab3:
    st.markdown("Every run takes `-c <preset>` plus any `-o key=value` overrides. The presets stack: each "
                "`extends` the one before and adds its own switches.")
    presets = [
        ("configs/default.yaml", "Baseline: the Semester-1 settings, every optimisation off"),
        ("configs/experiments/augmented_optimised.yaml", "Step 1 + Phase A switches, full augmented set"),
        ("configs/experiments/augmented_phase_b.yaml", "Phase B on top of Phase A"),
        ("configs/smoke.yaml", "Small set (≈ 10 min) for quick checks"),
        ("configs/experiments/smoke_phase_b.yaml", "Phase B on the small set"),
    ]
    choice = st.selectbox("Preset", [p[0] for p in presets],
                          format_func=lambda p: f"{p} — {dict(presets)[p]}")
    text = data.read_text(choice)
    if text:
        st.code(text, language="yaml")
    else:
        ui.missing(f"`{choice}`")
    ui.doc("docs/CONFIGURATION.md", title="Read: every configuration key (docs/CONFIGURATION.md)")
with tab4:
    st.code("""configs/            default.yaml (Sem-1 baseline settings), smoke.yaml, experiments/*.yaml presets
cpp/                C++/OpenMP descriptor library (cricket_features.dll), parity test, benchmark
data/annotations/   tile labels (committed)        data/manifest.json  SHA-256 data freeze (committed)
src/cricket_detector/
    features/       tiling + 7 descriptors, C++ backend loader, prefetch, cache
    data/           annotations, labelling, preparation, atomic I/O (.csv / .npz / .npy)
    modeling/       selection (SelectKBest + RFE), sampling, models, trainer, calibration (B1), bundle
    inference/      predictor (margin rule, chunked parallel), evaluation, grid output, overlays
    pipeline.py     stage orchestration         cli.py   command line
    observability.py  run.json + run_history.jsonl + RESULTS.md
tools/              profiling, monitoring, benchmarking, analysis (performance report, quality gate), mpi
docker/mpi/         Open MPI on Docker: 3-node lab and 4-node pipeline cluster (compose)
runbook/            step-by-step guides 01-09, plans, RESULTS_LOG.md
final/              RESULTS.md, PERFORMANCE_REPORT.md, HARDWARE.md, run_history.jsonl, figures/
presenter/          this app""", language=None)
    st.markdown("""| Command | Purpose |
|---|---|
| `cricket-detector run-all` | extract → label → train → predict → mark |
| `cricket-detector extract / label / train / predict / mark` | one stage at a time |
| `cricket-detector prepare-data` / `verify-data` | build the frozen dataset and its SHA-256 manifest / check it |
| `cricket-detector report` | rebuild `final/RESULTS.md` from the run ledger |
| `run.bat smoke --opt` | one-click runner with optimisation flags (Windows) |""")
    n_tests = sum(1 for p in (paths.REPO / "tests").glob("test_*.py"))
    st.caption(f"{n_tests} test modules in tests/ (pytest), including a synthetic end-to-end run, C++ parity, "
               "bit-identity of every Phase A switch, and Phase B checks.")
ui.footer(FILE)
