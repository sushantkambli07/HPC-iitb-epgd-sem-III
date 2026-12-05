# Presenter app: the whole HPC capstone in one place

A Streamlit app for walking stakeholders through the project end to end: the problem, how we measured, where the
time went, the three optimisation steps (14,862 s → 1,706 s, **8.71×**), the evidence (correctness, VTune, MPI on
Docker), a live run of the detector, lessons and next steps. It also shows the presentation deck, with speaker notes.

Every number and chart is computed from the committed run ledger (`final/run_history.jsonl`) and the reports in
`final/`, so the app shows the same figures as the reports. Nothing is typed in by hand twice.

```powershell
.\presenter\run.ps1            # then open http://localhost:8501
```

---

## 1. What you need

| To show | Needs | Where it comes from |
|---|---|---|
| Every chart, every number, the deck, the documents | a clone of this repository | committed in Git |
| Live detector, ground-truth example, before / after gallery | images in `data/raw/`, model bundles in `artifacts/`, run outputs in `results/` | created by the pipeline (sections 3–5); git-ignored |
| The C++ side of the live race | `cpp/build/…/cricket_features.dll` | `cpp\build.bat` (section 3) |
| Profiler files, confusion matrices, MPI ping-pong files | `results/profiles/`, `artifacts/*/`, `results/system/` | created by the tools; git-ignored |
| MPI pipeline runs (4 Docker nodes) | `results/mpi_docker/`, or its committed copy `presenter/evidence/mpi_docker.json` | `docker\mpi\run_mpi_all.bat`; refresh the copy with `..\.venv\Scripts\python.exe -m showcase.mpi_runs` from `presenter/` |
| Live MPI run | Docker Desktop, the `cricket-mpi:latest` image, `processed_images/processed_images/training_images_50/` and `data/raw/test/` | `cd docker\mpi; docker compose build` once; the page starts Docker Desktop and the four nodes itself |
| MPI scatter & gather | the same Docker nodes and `cricket-mpi:latest` image as Live MPI run; images in `data/raw/test/` | nothing extra (no MPI on Windows): the page runs `mpirun` on node1 and shows a recorded run (`evidence/mpi_scatter_sample.json`) until the first live one; run files go to `results/mpi_scatter/` |

The app works with whatever is present. Missing optional files show a short note with the command that creates
them. *Demo readiness on this machine* (an expander on the home page) lists what is present and what is missing.

## 2. Start the app (the environment already exists)

| Shell | Command |
|---|---|
| PowerShell | `.\presenter\run.ps1` (options: `-Port 8502`, `-Install` to update the packages) |
| cmd / double-click | `presenter\run.bat` (optional port: `presenter\run.bat 8502`) |
| Git Bash, Linux, WSL | `./presenter/run.sh` (optional port: `./presenter/run.sh 8502`) |

The launchers use the project's `.venv` and install the app's two extra packages (`streamlit`, `plotly`) into it
when they are missing. Those two packages add nothing the pipeline imports, so they do not change any timing.
The launchers start Streamlit from `presenter/`, so it picks up `presenter/.streamlit/config.toml` (light theme,
brand colour, dark navy navigation sidebar, no usage statistics).

By hand, the same thing:

```powershell
.\.venv\Scripts\python.exe -m pip install -r presenter\requirements.txt
cd presenter
..\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

In Git Bash, call `.venv/Scripts/python.exe` directly. Activating the venv there breaks PATH on this machine.

## 3. From scratch: environment, C++ library, data

Run these from the repository root. They are the same steps as `runbook/01`–`02`.

```powershell
# Environment: Python 3.11-3.13, creates .venv and installs the pipeline package
.\scripts\setup_env.ps1
.\.venv\Scripts\python.exe -m pip install -r presenter\requirements.txt

# C++/OpenMP descriptor library (needs Visual Studio Build Tools). Must print PARITY OK.
cpp\build.bat
.\.venv\Scripts\python.exe cpp\tests\test_parity.py

# Data: copy the labelled Sem-1 photos (read-only source), check them against the committed manifest
.\.venv\Scripts\cricket-detector.exe prepare-data `
    --train-source <sem1>\group_03\input\train_images `
    --test-source  <sem1>\group_03\input\test_images
.\.venv\Scripts\cricket-detector.exe verify-data

# The augmented set used for every headline number: 2,282 train + 576 test images
.\.venv\Scripts\python.exe tools\data\augment_dataset.py
```

## 4. Reproduce the four key runs

These are the exact commands recorded in the run ledger. Each run takes from 30 minutes to 4 hours of CPU. Start
each one on mains power with other apps closed, and run the preflight first: it records the machine state, and a
WARN means that run's timing is not a benchmark.

```powershell
.\.venv\Scripts\python.exe runbook\scripts\preflight.py

# Python baseline (about 4 h)
.\.venv\Scripts\cricket-detector.exe run-all --augmented --img all
# Step 1 + Phase A: C++/OpenMP, binary tables, parallel RFE, Phase A switches (about 55 min)
.\.venv\Scripts\cricket-detector.exe run-all -c configs\experiments\augmented_optimised.yaml --augmented --img all
# Phase B (about 30 min)
.\.venv\Scripts\cricket-detector.exe run-all -c configs\experiments\augmented_phase_b.yaml --augmented --img all
```

The headline runs were made under VTune (`--profiler vtune`, see `runbook/05a_vtune.md`). They compare with each
other, not with unprofiled runs. Every run appends one line to `final/run_history.jsonl` and rebuilds
`final/RESULTS.md`, and the app picks the new run up on its next start.

Quicker checks: `cricket-detector run-all -c configs\smoke.yaml` (a few minutes), `cricket-detector run-all` (the
original 326 + 64 photos, about 12 min), `.\.venv\Scripts\python.exe -m pytest -q`.

## 5. Rebuild the reports the app reads

```powershell
# final/PERFORMANCE_REPORT.md and final/figures/*.png (run comparison, VTune tables)
.\.venv\Scripts\python.exe tools\analysis\performance_report.py
# Phase B quality gate: Phase A results as the reference
.\.venv\Scripts\python.exe tools\analysis\quality_gate.py `
    --reference results\augmented_optimised\augmented_all `
    --candidate results\augmented_phase_b\augmented_all `
    --out results\augmented_phase_b\augmented_all\quality_gate.md
# final/RESULTS.md from the ledger (also rebuilt after every run)
.\.venv\Scripts\cricket-detector.exe report
```

The app only reads files. It never starts a pipeline run or a profiler on its own, so it is safe to keep open while
you measure. Two buttons are the exceptions. **Live detector** extracts features for a single image, a second or two
of CPU. **Live MPI run** starts the MPI pipeline on the four Docker nodes, about a minute of CPU, and writes to
`results/mpi_live/` (never to `results/mpi_docker/`). Don't press either while a timed run is going.

## 6. The walkthrough

The sidebar follows the story. Each page ends with *previous / next* links, so you can present by clicking *Next*.

| Section | Pages | What it shows |
|---|---|---|
| **Start here** | Executive summary · Presentation deck | 4.1 h → 28 min, 8.71×, same quality; the deck with speaker notes |
| **1 · The problem** | Detector & workload · Architecture & code · The laptop | 8 × 8 tiles, 3,290 features, SVC; the code layout; 2 P + 8 E cores at 15 W |
| **2 · How we measured** | Measurement method · Run ledger | every run records itself; three levels of correctness check; 49 runs |
| **3 · Baseline & bottlenecks** | Where the time went · Profiler evidence | four parts, one core busy; interactive Amdahl; idle threads spinning |
| **4 · Optimisation journey** | The journey · Step 1 · Phase A · Phase B · Efficiency & variance | which method saved how much; before → after per stage; noise |
| **5 · Evidence** | Correctness & quality · VTune deep dive · MPI lab: cost of a message · MPI pipeline on 4 nodes | scores to 10 digits, the quality gate; threads, libraries, spin; shared memory vs TCP; serial vs 4 ranks at three sizes (1.98–2.34×) |
| **6 · Live demo** | Live detector · Live MPI run · MPI scatter & gather · Before / after gallery | run one image live, race Python vs C++; the MPI pipeline on 50 images across 4 Docker nodes, with steps, containers and processes shown live; a small MPI job on the same nodes with its workflow and an animated replay of bcast, scatter, point-to-point messages and Gatherv; overlays from each run |
| **7 · Lessons** | Failures & learnings | what broke |

**Alternate journey · AMD** (hidden until you switch on *Show the alternate journey (AMD)* in the sidebar; it then
appears after *5 · Evidence*): the same Semester-1 pipeline profiled on a second laptop (AMD Ryzen AI 5 340) with
AMD uProf, and the team's Phase B code run on it (8,373 s → 979 s). Five pages: The alternate journey · Baseline on
AMD · Inside the CPU · Scaling laws · Optimised code on AMD. No other page changes when it is on. Plan and design:
`docs/hpc/PRESENTER_ALTERNATE_JOURNEY_PLAN.md`; data: `presenter/showcase/amd.py`. A 5-minute cut: The alternate
journey → Inside the CPU → Optimised code on AMD.

**Suggested cuts.** For 10 minutes: Executive summary → The journey → Live detector → Failures & learnings. For 30 minutes:
add Where the time went, Step 1, Phase A, Phase B and Correctness & quality. For a technical review, show every page.

**Presenting tips**

* **Presentation deck → Keyboard deck**: click into the slide, then ← / → (or Space, Page Up / Down) to move,
  Home / End to jump, **F** for full screen, **N** for the speaker notes. *Slide + speaker notes* shows one slide
  with its notes below it. *All slides* is a thumbnail grid. *Download offline deck* saves a single HTML file
  that runs in any browser, with no app needed.
* **Live detector**: press *Run* once before the audience arrives. The first call loads the model and the C++
  library, so the warm timings come from the second click. *Race both* times the Sem-1 Python descriptors against
  the C++/OpenMP library on the same image. On an augmented **training** image the page also checks the result
  against the hand-made ground truth and against the batch pipeline's own output.
* **Live MPI run**: start Docker Desktop and the four nodes before the audience arrives (the page has a button for
  each), and press *Say hello from every rank* once to check the cluster. *Start the MPI run* then runs
  `docker/mpi/run_pipeline_mpi.sh` on 4 ranks with the 50-image training folder and the 64 test images, the
  smallest set of the 4 Dec study (about 45 s end to end). While it runs, the page shows each step (launch, extract on every
  rank, Gatherv, write), every container's CPU, memory and network, the processes inside each container (SSH, the
  Open MPI daemon, one Python rank per node) and the console. Afterwards it shows per-rank times, load balance,
  gather size and the comparison with the recorded runs. *Serial · 1 process* runs the baseline for a live speedup.
* **Before / after gallery** → *Most changed first* finds the images where Phase B moved tiles, almost always at
  an object's edge.

## 7. The deck

`presenter/deck/` is a byte-for-byte snapshot of the claude.ai Slides artifact *HPC for AI/ML Capstone*
(26 slides, speaker notes included). The app renders it offline. `presenter/deck/SOURCE.md` records the version,
how to refresh the snapshot after the deck changes, and how to add an exported PowerPoint or PDF:

1. Open the live deck (link on the *Presentation deck* page) and export it as PPTX or PDF.
2. Save the file in `presenter/deck/exports/`.
3. The *Presentation deck* page then offers it for download, and shows a PDF inline.

The local copy carries the team's names on the cover and no "Group 03" (edits of 4 Dec, listed in
`presenter/deck/SOURCE.md`); the claude.ai version does not have them yet.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Port 8501 is already in use` | Another Streamlit app is running. Use `.\presenter\run.ps1 -Port 8502`, or stop the other one |
| `Project venv not found` | Run `.\scripts\setup_env.ps1` (section 3) |
| A page says a file is missing | Optional run output; the note names the command. *Demo readiness* on the home page lists every check |
| Live detector: C++ marked ⚠️ | Build the library: `cpp\build.bat`. Python extraction still works |
| Live detector: no model bundles | Run a preset (section 4), or copy `artifacts/` from the machine that ran it |
| Charts look unstyled or fonts differ | Fonts load from Google Fonts when online; offline they fall back to Segoe UI / Arial |
| A new run doesn't appear | Restart the app, or press **C** then **Enter** in the app to clear its cache |
| Git Bash: `streamlit: command not found` | Use `.venv/Scripts/python.exe -m streamlit …` (activation breaks PATH here) |

## 9. How the app is built

```
presenter/
  app.py                 entry point: st.navigation over the sections in showcase/registry.py
  run.ps1 / run.bat / run.sh, requirements.txt, .streamlit/config.toml
  showcase/
    paths.py             repository paths; puts src/ on sys.path for the live demo
    data.py              run ledger, stage maths, method credits, throughput, Markdown section reader
    charts.py            Plotly figures (one palette: runs = grey + indigo ramp; parts = fixed categorical order)
    ui.py                page header, KPI tiles, cards, document expanders, footer links
    registry.py          the walkthrough: sections, page order, previous / next
    deck.py              renders the deck snapshot (single slide, keyboard deck, thumbnails, offline HTML)
    live.py              the live demo: calls cricket_detector's own extractor, predictor and overlay
    steps.py             before → after block shared by the three step pages
    readiness.py         what this machine can show
    mpi_runs.py          MPI on Docker: reads results/mpi_docker (or evidence/mpi_docker.json), speedup maths
    mpi_live.py          the live MPI run: starts run_pipeline_mpi.sh on the Docker nodes, samples docker stats and ps
    mpi_scatter.py       MPI scatter & gather: tools/mpi/mpi_live_demo.py via mpirun on the Docker nodes, workflow, animation
  views/                 one file per page
  evidence/              committed copies of git-ignored results (mpi_docker.json)
  deck/                  the deck snapshot (see SOURCE.md); exports/ for PPTX / PDF
```

To add a page, create `views/<name>.py` that ends with `ui.footer(FILE)`, and add it to `showcase/registry.py`.
The navigation and the previous / next links pick it up from there.
