# Plan: the AMD "alternate journey" in the presenter app

Status (4 Dec 2026): **decided and built** as a separate section; see §10 for the decisions, which replace parts
of §3 and §6.1. Branch: `feature/profiling-outputs` (based on `develop`).
Data: the baseline profiling of 3–4 Dec ([PROFILING_PLAN.md](PROFILING_PLAN.md) §16,
[PROFILING_OUTPUTS.md](PROFILING_OUTPUTS.md)).

---

## 1. The idea in one paragraph

The app tells one story today: the team's **Intel journey**. The Semester-1 pipeline ran on an i7-1355U laptop,
was profiled with Intel VTune, and was optimised in three steps (14,862 s → 1,706 s, 8.71×). My profiling is a
second, independent journey from the **same starting code**:

- **Machine:** an AMD Ryzen AI 5 340 laptop (Zen 5, 6 cores / 12 threads).
- **Tools:** AMD uProf (CLI, GUI and PCM), a roofline built from measured machine limits, and the scaling laws
  (Amdahl, Karp–Flatt, USL, size scaling).
- **Method:** hypotheses written down *before* measuring, then confirmed or rejected.

The app should present it as an **alternate journey**: clearly separate from the team's numbers, shown next to
them wherever the two can be compared. Each comparison either agrees ("two machines, two toolchains, the same
bottlenecks") or explains a difference ("the order of the fixes depends on the machine and the data size").

### What the alternate journey adds to the story

| Point | Team journey (Intel, VTune) | Alternate journey (AMD, uProf) | Message |
|---|---|---|---|
| Same code, full augmented set | 14,862 s (under VTune) | **8,373 s** (under monitor + PCM) | the machine alone is ≈ 1.8× (caveat §8) |
| CPUs busy in the baseline | 1.2 of 12 (VTune) | 1.77 of 12 (W3), 1.21 (W2) | both machines: one core does the work |
| Largest part at full size | Model CV + fits 38 % | Model CV + fits 39 % | same bottleneck |
| CSV text I/O | CPU problem, not disk | ≤ 39 MB/s write while the disk did 792 MB/s | confirmed independently |
| Hardware counters | **read 0** (HVCI blocks the VTune driver) | **work**: IPC, top-down, branch, L1, FLOPs | the alternate journey answers *why* |
| Why extraction is slow | spin + serial Python (thread view) | 4 % of the compute roof, 3 % of DRAM bandwidth, 43 % front-end bound, interpreter + NumPy top the libraries | overhead-bound, not memory-bound |
| RFE | made parallel in Step 1 (5.24×) | strong-scaling sweep: 4.75× on 12 threads, Karp–Flatt 0.11–0.21, USL σ = 0.157 | predicted the Step 1 gain from a config switch |
| Order of fixes | found step by step | size-scaling slopes: SVC grows ∝ n^1.7, extraction ∝ n^0.85 | the order for 326 images ≠ the order for 2,282 |
| After the optimisations | 1,706 s (Phase B) | **not yet measured on AMD** (chart C17) | open slot: develop's code on AMD |

---

## 2. How the app works today (what the plan builds on)

- **Entry and navigation:** [presenter/app.py](../../presenter/app.py) builds the sidebar from
  [showcase/registry.py](../../presenter/showcase/registry.py). Each `SECTIONS` entry is a list of
  `PageDef(file, title, icon, blurb)`; the Back / Next footer and the home-page map come from the same list.
- **Data:** [showcase/data.py](../../presenter/showcase/data.py) reads the committed run ledger
  `final/run_history.jsonl`. `KEY_RUNS` lists the four headline runs (all Intel). `PARTS` and the stage lists
  (`_EXTRACT`, `_IO`, `_MODEL`, `_INFER`) map stages to the six parts of the pipeline. Everything is cached with
  `st.cache_data`; optional files are checked with `exists()` and shown with `ui.missing()`.
- **UI building blocks:** [showcase/ui.py](../../presenter/showcase/ui.py) provides `header`, `kpis`, `card`,
  `flow`, `talking_points`, `source`, `image`, `show_chart`, `doc` (a markdown section in an expander) and `footer`.
- **Charts:** [showcase/charts.py](../../presenter/showcase/charts.py) holds Plotly figures in one palette: runs
  are a grey + indigo ramp, the parts have a fixed categorical order (`PART_COLOURS`).
- **Precedent for contributed data:** the MPI work has its own loader,
  [showcase/mpi_runs.py](../../presenter/showcase/mpi_runs.py), its own page `views/mpi_runs.py` and its own
  chart functions. The alternate journey follows the same pattern.
- The app **only reads files**. My measurements are committed on this branch (`results/profiling`,
  `results/timings`, `results/benchmarks`, `results/system`, `docs/submission/figures`), so a plain clone has
  everything. No snapshot file is needed, unlike `mpi_docker.json`.

---

## 3. Design rules

1. **Separate, never mixed.** The team's KPIs, charts and totals stay exactly as they are. AMD numbers appear only
   inside a visibly different block, with its own colour, an "Alternate journey · AMD Zen 5" label and a source
   line.
2. **One switch.** A sidebar toggle, *Show the alternate journey (AMD)*, on by default. When it is off, every
   in-page block disappears and the app is exactly today's app. The dedicated section stays in the sidebar.
3. **Like with like.** Comparisons use the same stage names and the same six `PARTS` (re-using `data.py`'s stage
   lists), the same dataset (2,282 + 576 images) and the same code (the Semester-1 baseline). Anything that is
   not like with like (different profiler, power plan, one run) carries a visible caveat.
4. **Read from files.** Every AMD number is computed from the committed measurement files. Nothing is typed in,
   except the fixed facts of the machine (as `hardware.py` does for Intel).
5. **Degrade quietly.** If a file is missing, show `ui.missing()` with the command that creates it, as every other
   page does.
6. **Interactive where data exists, screenshots where only the GUI can show it.** Plotly for stage times, parts,
   roofline, scaling and counters. PNGs for the uProf GUI, the PCM HTML report, snakeviz and speedscope.

---

## 4. Data sources

| File (committed) | What it holds | Used for |
|---|---|---|
| `results/timings/step_log.csv` | every stage of every run: wall, CPU, RSS, items/s, workload label (W1, W2, W3, W2-E3a, ...) | W3 stage times and parts, W2/W1 breakdowns, CPU ÷ wall |
| `results/benchmarks/benchmarks.csv` | B0-W2 repeats, E0-scale (40 → 326 images), E3a (RFE threads 1–12) | noise, size scaling, strong scaling |
| `results/profiling/A/machine_roofs.json` | measured bandwidth (L2, L3, DRAM) and GFLOP/s (1 and all threads) | roofline roofs, hardware page |
| `results/profiling/pcm/w2/stage_counters.csv` (+ `w3`, `w1_test`) | PCM counters per stage: GFLOP/s, DRAM GB/s, IPC, top-down, clock | roofline points, top-down per stage |
| `results/profiling/B/w2/`, `F/w3/` (`samples.csv`, `summary.json`) | resource monitor: per-core %, RSS, threads, disk MB/s, with epoch | core heat map, memory and disk timelines |
| `results/profiling/D/uprof_modules.csv` | uProf per library: CPU time, IPC, branch mispredicts, L1, top-down, refill sources | per-library counters chart |
| `results/profiling/D/uprof_*/report.csv` | raw uProf hottest functions / modules / threads | hottest-functions table |
| `results/profiling/C/*` | cProfile text (tottime, cumulative, memory), line_profiler, descriptor benchmark, py-spy JSON | "which functions" tab |
| `results/profiling/suite_log.csv` | every suite step with its duration | "how the measuring was done" |
| `results/system/system_info.json` | the AMD machine as recorded | hardware block |
| `docs/submission/figures/*.png` | C1–C16 charts and 22 screenshots | screenshots; fallback when a chart cannot be rebuilt |
| `docs/submission/Group03_HPC_Profiling.pptx` | the 37-slide profiling deck | download on the deck page |
| `docs/hpc/PROFILING_PLAN.md`, `PROFILING_OUTPUTS.md` | method, hypotheses, results | `ui.doc()` expanders |

W3 is one run: `20261203-191924-run-all-1a8a1f` (8,372.7 s, workload label `W3`).

---

## 5. Code to add

### 5.1 `presenter/showcase/amd.py`: the data module

One module, modelled on `mpi_runs.py`. All functions are cached and return `None` or an empty frame when a file
is missing.

| Function | Returns |
|---|---|
| `MACHINE` | fixed facts: Ryzen AI 5 340, Zen 5, 6 C / 12 T, 4.16 GHz effective, L3 16 MB, 15.3 GB, uProf 6.0 |
| `step_log()` | `step_log.csv` as a DataFrame |
| `stages(workload)` | stage, wall_s, cpu_s, cpu_per_wall for one workload (W1 / W2 / W3), same shape as `data.stages()` |
| `parts(workload)` | seconds per `data.PARTS`, using `data.py`'s own stage lists (so the parts are identical to the team's) |
| `total(workload)` | TOTAL wall, CPU, peak RSS |
| `vs_intel_baseline()` | per stage and per part: Intel baseline s, AMD W3 s, ratio |
| `roofs()` | β (L2, L3, DRAM) and π (1 thread, all threads) from `machine_roofs.json` |
| `stage_counters(workload)` | PCM per stage: GFLOP/s, DRAM GB/s, arithmetic intensity, IPC, top-down, clock, coverage |
| `uprof_modules()` | `uprof_modules.csv` |
| `strong_scaling()` | E3a: threads → median time, speedup, efficiency, Karp–Flatt e(p), USL fit (σ, κ) |
| `size_scaling()` | E0-scale + W3: images → seconds per part, log–log slope per part |
| `noise()` | B0-W2 repeats: totals, spread |
| `monitor(name)` | `samples.csv` + `summary.json` of `B/w2` or `F/w3` |
| `figure(name)` | path of `docs/submission/figures/<name>.png` |

The USL / Karp–Flatt maths already exists in `tools/analysis/make_charts.py`. Either import it (by adding
`tools/analysis` to `sys.path`, as the tests do) or copy the two small formulas. **Recommended:** copy them, so the
app does not depend on the matplotlib tool scripts.

### 5.2 `presenter/showcase/ui.py`: three small additions

- **CSS** `.sc-alt`: a container with a 5 px left border and a soft background in the alternate-journey colour,
  plus a small label chip "Alternate journey · AMD Zen 5".
- `alt_on() -> bool`: reads the sidebar toggle (`st.session_state`), default `True`.
- `alt_section(title, lede=None)`: a context manager that draws the label, the title and the lede in a
  `st.container(border=True)` with the `.sc-alt` style, and renders nothing when `alt_on()` is false. Usage:

  ```python
  with ui.alt_section("Same code on an AMD Zen 5 laptop", "One full run on 3 Dec, profiled with uProf"):
      ui.kpis([...]); ui.show_chart(charts.amd_vs_intel_parts())
  ```

### 5.3 `presenter/showcase/charts.py`: new figures

**Colour:** one alternate-journey hue, used only for AMD marks (proposal: teal `#0E9384`). It must stay
distinguishable from the indigo run ramp and from the six part colours. Check it with the dataviz palette
validator before use, and use it as `ALT` everywhere.

| Function | Chart |
|---|---|
| `amd_vs_intel_parts()` | grouped horizontal bars per part: Intel baseline (grey) vs AMD baseline (teal), seconds plus ratio labels |
| `amd_stage_cpu_wall()` | the existing `cpu_wall` chart fed with AMD W3 stages (re-use, no new code) |
| `roofline(roofs, points)` | log–log roofline: DRAM / L3 / L2 slopes, 1-thread and all-thread compute ceilings, one point per stage |
| `topdown(stage_counters)` | stacked 100 % bars per stage: retiring, front-end, back-end, bad speculation |
| `uprof_libraries(modules)` | CPU time per library, coloured by a warning rule (IPC < 1.5 or mispredicts > 5 %) |
| `strong_scaling(df)` | speedup vs threads with the ideal line, Amdahl fit and USL fit; efficiency as a second panel |
| `size_scaling(df)` | log–log seconds vs images per part, with the slope in the legend |
| `core_heatmap(samples)` | per-core utilisation heat map over time (Plotly version of C4) |

---

## 6. Where the alternate journey appears

### 6.1 In-page blocks (inside existing pages, behind the toggle)

| Page | Block title | Content |
|---|---|---|
| **Executive summary** (`home.py`) | "Alternate journey: the same code on AMD" | one card under "What each step did": 8,373 s vs 14,862 s, link to the new section. The hero and KPIs are unchanged |
| **The laptop** (`hardware.py`) | "The second laptop: AMD Ryzen AI 5 340" | side-by-side spec table (Intel vs AMD), measured roofs (36–38 GB/s DRAM, 63 / 192 GFLOP/s), and the uProf caveats: core counters work, data-fabric counters do not, so the roofline is built by hand |
| **Measurement method** (`method.py`) | "A second measuring kit: hypotheses first" | H1–H8 with verdicts; the suite as a `ui.flow` (A roofs → B where → C which functions → D why → E scaling → F full run → G charts); `suite_log.csv` durations; the step log as a second self-recording mechanism |
| **Where the time went** (`baseline.py`) | "The same baseline on AMD" | parts chart Intel vs AMD (`amd_vs_intel_parts`); CPU ÷ wall of the AMD stages; Amdahl with the AMD f = 0.86 → 7.1×, re-using the existing interactive Amdahl widget with an "AMD" preset |
| **Profiler evidence** (`profiling.py`) | a 5th tab, "AMD uProf (alternate)" | per-library counters chart, hottest functions table, the descriptor benchmark on AMD vs Intel, the speedscope left-heavy screenshot (RFE trees fitted one after another) |
| **The journey** (`journey.py`) | "What the alternate journey predicted" | the RFE strong-scaling curve (4.75× on 12 threads) next to Step 1's measured 5.24× for "RFE on all cores"; the size-scaling slopes explaining why model CV + fits became the bottleneck |
| **Efficiency & variance** (`efficiency.py`) | "Noise on the second laptop" | B0-W2 repeats (spread 22 %) next to the Phase B repeats; the W2 47 % spread from earlier runs |
| **VTune deep dive** (`vtune.py`) | "What VTune could not see, uProf did" | top-down per stage and IPC / branch numbers, answering the "hardware counters read 0" card on the same page |
| **Failures & learnings** (`lessons.py`) | a tab, "Alternate journey" | its own failures (uProf sampled the venv launcher, the monitor died on WinError 1455, PCM kept only the last 25 min of W3, RF CV workers not sampled) and 3–4 learnings |
| **Presentation deck** (`deck.py`) | "The profiling deck (AMD)" | download button for `Group03_HPC_Profiling.pptx`, plus a slide list |

### 6.2 A dedicated sidebar section: "Alternate journey · AMD"

Placed after "5 · Evidence" and before "6 · Live demo", **without a number**, so the existing sections and their
eyebrows are not renumbered. Four pages:

| Page | File | Content |
|---|---|---|
| **The alternate journey** | `views/amd_overview.py` | hero-style header; how the journey differs (machine, tools, method) as a `ui.flow`; KPIs (8,373 s, 1.77 CPUs busy, f = 0.86 → 7.1×, 4.75× RFE, 8.0 GB peak); the comparison table of §1; the stage-by-stage table Intel vs AMD |
| **Inside the CPU** | `views/amd_counters.py` | roofline (interactive), top-down per stage, uProf per library, L1 refill sources; tabs with the uProf GUI screenshots (function hotspots, call graph, flame graph, per-stage timelines) and the PCM HTML screenshots |
| **Scaling laws** | `views/amd_scaling.py` | strong scaling of RFE with Amdahl, Karp–Flatt and USL; size scaling 40 → 2,282 images with slopes; Gustafson note; what this predicts for the optimisation order |
| **From profile to plan** | `views/amd_next.py` | the hypotheses scorecard (H1–H8 confirmed / rejected); which of the team's steps each finding would have predicted; the open slot: develop's optimised code profiled on AMD (C17); the command to fill it (`profile_suite.ps1` on this branch) |

The home page's section map picks up the new section automatically from `registry.SECTIONS`.

### 6.3 Not changed

`data.KEY_RUNS`, the run ledger, every team KPI and chart, the section numbering, the live demo, the MPI pages
and the deck snapshot.

---

## 7. Talking points the pages will carry

- "Same Semester-1 code, a second laptop and a second profiler: the bottlenecks are the same four parts, so the
  diagnosis does not depend on the machine."
- "On AMD the hardware counters work, so we can say *why* extraction is slow: it reaches 4 % of the compute roof
  and 3 % of memory bandwidth, and 43 % of the pipeline slots wait on the front end. It is interpreter overhead,
  not memory, which is why the C++ port was the right first move."
- "The RFE sweep predicted Step 1's gain before it was built: 4.75× from one configuration switch."
- "Size changes the order: the SVC grows as n^1.7, extraction as n^0.85. At 326 images extraction and RFE lead;
  at 2,282 images model CV + fits lead."
- "The newer chip ran the unchanged code about 1.8× faster. That is a machine effect, so it is kept apart from
  the 8.71× the optimisations gave."

---

## 8. Caveats to show, and to check before presenting

| # | Caveat | Action |
|---|---|---|
| 1 | Intel baseline ran **under VTune**, AMD W3 under the **resource monitor + PCM**. Profiler overhead differs, so the 1.78× is indicative | caption on every Intel-vs-AMD chart |
| 2 | Hold-out F1 differs: **0.9692** (Intel) vs **0.9710** (AMD), same code. Possible causes: augmented images regenerated (random augmentations), the annotations path (`paths.annotations=data/raw/augmented_annotations`) or the commit | **check before presenting**: compare `data/manifest.json` / image counts and the commit (`375ac4e` vs the team's baseline commit); say "same code, data regenerated" if that is the cause |
| 3 | One W3 run, Windows power plan *Balanced* | caption; the W2 repeats (22 % spread) show the noise level |
| 4 | PCM kept only the last 25 min of W3 (18 % coverage) | roofline uses the W2 counters; say so |
| 5 | uProf sessions are W1 (40 images); RF CV workers are separate processes, not sampled in launch mode | caption on the library chart |
| 6 | Develop's optimised code has **not** been profiled on AMD | "open slot" card, not a missing chart |

---

## 9. Work plan

| Step | Work | Estimate |
|---|---|---|
| 1 | `showcase/amd.py` loaders + a self-check (`python -m showcase.amd` prints the key numbers of §1) | 1.5 h |
| 2 | `ui.alt_section`, toggle, CSS; `charts.ALT` colour checked with the dataviz validator | 0.5 h |
| 3 | New charts (§5.3) | 2 h |
| 4 | Dedicated section: 4 pages + registry entries | 2.5 h |
| 5 | In-page blocks on the 10 existing pages (§6.1) | 2 h |
| 6 | Checks: `ruff`; a Streamlit `AppTest` smoke test that opens every page with the toggle on and off; run the app and look at every page; screenshots for the record | 1 h |
| 7 | `presenter/README.md`: the new section in the walkthrough table and a suggested "alternate journey" cut (5 min: Overview → Inside the CPU → Scaling laws) | 0.3 h |
| | **Total** | **≈ 10 h** |

Order: steps 1–4 first, so the dedicated section is usable on its own. The in-page blocks (step 5) are then
small, because they re-use the same loaders and charts.

---

## 10. Decisions (4 Dec 2026)

| # | Question | Decision | Effect on the plan |
|---|---|---|---|
| 1 | Placement | **After "5 · Evidence"**, unnumbered: "Alternate journey · AMD" | as §6.2 |
| 2 | Sidebar switch | **Off at start** | the switch shows or hides the whole section; nothing else depends on it |
| 3 | Blocks inside the team's pages | **No.** Separate pages only, so no team page breaks or looks different | §6.1 is dropped; its content moved into the section's own pages |
| 4 | F1 difference | **Not investigated**; shown as a caveat | caveat 2 stays as a caption |
| 5 | AMD "after" run | **Yes**: the team's Phase B code on the AMD laptop | a fifth page, *Optimised code on AMD* |

### 10.1 As built

| File | What |
|---|---|
| `presenter/app.py` | the sidebar switch *Show the alternate journey (AMD)* (off); when on, the section is inserted after Evidence |
| `presenter/showcase/registry.py` | `ALT_AFTER`, `ALT_SECTION` (5 pages) and `alt_neighbours()`. `SECTIONS` / `ORDER` unchanged, so the team's pages, their numbering and their Back / Next links are exactly as before |
| `presenter/showcase/amd.py` | loaders and maths (§5.1), plus the snapshot `presenter/evidence/amd_runs.json` (scores of the two AMD runs) |
| `presenter/showcase/amd_charts.py` | the AMD figures (§5.3), in their own module so `charts.py` is unchanged |
| `presenter/showcase/amd_ui.py` | the teal page furniture (strip, eyebrow, KPI tiles, cards, talking points, own footer) |
| `presenter/views/amd_overview.py` | *The alternate journey*: KPIs, four full runs, how the journey ran, the two laptops, agrees / differs, hypotheses H1–H8 with computed evidence, deck download |
| `presenter/views/amd_baseline.py` | *Baseline on AMD*: Intel vs AMD part by part and stage by stage, CPU ÷ wall, core heat map, CSV and memory cards |
| `presenter/views/amd_counters.py` | *Inside the CPU*: roofline, top-down, uProf per library, uProf / PCM screenshots, py-spy / snakeviz / descriptors |
| `presenter/views/amd_scaling.py` | *Scaling laws*: RFE strong scaling with Amdahl / USL / Karp–Flatt, size scaling, noise |
| `presenter/views/amd_after.py` | *Optimised code on AMD*: before → after on AMD, speedup per part on both laptops, Phase B Intel vs AMD, cores busy, roofline after |

Not changed: every file under `presenter/views/` other than `amd_*.py`, `charts.py`, `data.py`, `ui.py`, the deck
snapshot, `final/`.

Colours, checked with the dataviz validator: AMD teal `#0E9384` vs the team's indigo `#444CE7` passes every
categorical check (CVD ΔE 22, normal ΔE 26). AMD before → after is a single-hue ramp `#5EC2B5` → `#0B6E63`
(validated as ordinal; light end 2.1:1, so those bars always carry axis labels).

---

## 11. The AMD "after" run (4 Dec 2026)

`develop`'s pipeline code is unchanged since the merge into `feature/baseline-profiling`, so that branch's code is
exactly the team's optimised code plus the step log (measurement only, results unchanged). It was run from a
worktree of that branch, with the C++ library built on this laptop (`cpp\build.bat`, PARITY OK), under the same
resource monitor + PCM as the AMD baseline (Phase F):

```powershell
# repository root; worktree of feature/baseline-profiling at ..\hpc-run-stepLog
$env:PYTHONPATH = "..\hpc-run-stepLog\src"           # the pipeline with the step log
$env:CRICKET_FEATURES_LIB = "cpp\build\cricket_features.dll"
$env:CRICKET_WORKLOAD = "W3-phaseB"
.\.venv\Scripts\python.exe tools/monitoring/resource_monitor.py --name w3_phase_b --interval 2 --out results/profiling/G -- `
  .\.venv\Scripts\python.exe tools/profiling/pcm_run.py --name w3_phase_b --metrics "ipc,fp,cache_fills" --interval 8000 -- `
  .\.venv\Scripts\python.exe -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml --no-progress `
    -o paths.train_images=data/raw/train -o paths.test_images=data/raw/test `
    -o paths.annotations=data/raw/augmented_annotations `
    -o paths.processed=data/processed/w3_phase_b -o paths.artifacts=artifacts/w3_phase_b `
    -o paths.results=results/w3_phase_b -o paths.final=results/w3_phase_b/final
.\.venv\Scripts\python.exe tools/profiling/pcm_stage_join.py results/profiling/pcm/w3_phase_b results/w3_phase_b/runs/<run id>
cd presenter; ..\.venv\Scripts\python.exe -m showcase.amd     # refresh presenter/evidence/amd_runs.json
```

`paths.final` points away from `final/`, so the team's run ledger and `RESULTS.md` are not touched. The data
paths are overridden because the augmented images on this laptop are in `data/raw/train` and `data/raw/test`
(the preset expects `data/raw/augmented/`).
