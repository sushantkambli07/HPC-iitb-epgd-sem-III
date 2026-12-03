# Results log

The record of every rerun and HPC experiment, newest first. One row per experiment in the tracker, then
a short entry per rerun. Times are wall-clock seconds. *Indicative* means a single run or an uncontrolled machine
state (see [step 4.1](04_measure_baseline.md#41-put-the-machine-in-benchmark-condition)). Only *controlled* numbers
(1 warm-up + 3 repeats, median, `preflight.py` clean) go into the report.

**Since 27 Nov 2026 the numbers of every run are recorded automatically** in [`final/RESULTS.md`](../final/RESULTS.md)
(rebuilt after each run from `final/run_history.jsonl`), with the dataset (`--default` / `--augmented`), the image count
and the profiler. This log keeps what a run record cannot know: the purpose of a run, the machine state, and the
experiment decisions.

## Experiment tracker

| Date | ID | Change | Stage | T_ref (s) | T_new (s) | Speedup | F1 | Gate | Status | Notes |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| 2026-11-30 | B1–B4 | Phase B of [OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md): calibration from the CV folds, label from the probabilities, RFE on a background sample, float32 tables (B5 off) | TOTAL | 3,235.6 | 1,706.2 | 1.90× | 0.9759 | PASS (±0.01: CV −0.0008 / +0.0011, hold-out +0.0067, in-sample +0.0078); 5,500 of 182,912 tiles change label | indicative (under VTune; repeat 1,722.3 s, same scores) | 8.71× against the Python run (14,862.4 s); [entry below](#2026-11-30-phase-b-on-all-augmented-images-3236--1706-s-within-the-gate) |
| 2026-11-30 | B1 | Phase B: SVC probabilities from the CV folds (pairwise Platt, libsvm's method); final SVC one plain fit | Model CV + fits | 1,652.4 (Phase A) | 890.8 | 1.85× | 0.9759 | PASS (same run) | indicative | `svc.calibration: cv_folds`; final SVC fit 1,616.0 → 442.7 s (3.65×); critical path now the slowest SVC fold, 851.8 s |
| 2026-11-30 | B2 | label = argmax of the probabilities; one kernel pass | predict infer | 317.1 (Phase A) | 152.2 | 2.08× | | PASS (same run) | indicative | `inference.label_from: proba`; train 2.10×, test 2.00×; margin-rule moves 7,854 → 3,805 |
| 2026-11-30 | B3 | RFE on every object tile + 35,000 background tiles | train.selection | 695.3 (Phase A) | 158.9 | 4.38× | | PASS; 181 of 250 features kept | indicative | `rfe_background_sample: 35000`: 50,897 of 146,048 tiles; CPU 6,199 → 1,442 s |
| 2026-11-30 | B4 | float32 feature tables (= E1a) | file write / read, memory | 55.0 (Phase A) | 19.4 | 2.84× | | PASS (same run) | indicative | `storage.dtype: float32`; `features_train.npz` 3.68 → 1.85 GB; peak RSS 8.7 → 7.3 GB |
| 2026-11-29 | B5 | Intel oneDAL SVC (scikit-learn-intelex 2026.3.0, installed 29 Nov) | Model CV + fits, predict | | | | | gate | code ready, to measure | works with scikit-learn 1.9.1 (accelerated, no fallback); synthetic fit with probabilities 5.2× faster, same accuracy |
| 2026-11-29 | A1–A7 | Phase A of [OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md): CV without calibration, concurrent training tasks, parallel inference and overlays, OpenCV serial, final-fit cache (A6 off) | TOTAL | 7,557.0 | 3,235.6 | 2.34× | 0.9692 | PASS (bit-identical: CV, hold-out, support vectors, grid MD5) | indicative (both under VTune, 1 run each) | 4.59× against the Python run (14,862.4 s); [entry below](#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results) |
| 2026-11-29 | A1 + A2 + A7 | (same run) | Model CV + fits | 5,209.3 | 1,652.4 | 3.15× | | | indicative | critical path now the final SVC fit, 1,616 s |
| 2026-11-29 | A3 | (same run) | predict infer (train + test) | 1,028.9 | 317.1 | 3.24× | | | indicative | `train.evaluate` only 1.12× (31.5 → 28.2 s) |
| 2026-11-29 | A4 | (same run) | mark.test | 47.0 | 12.7 | 3.70× | | | indicative | |
| 2026-11-29 | A5 | (same run) | extract (train + test) | 492.6 | 459.9 | 1.07× | | | indicative | OpenCV pool gone; OpenMP spin doubled, total spin unchanged |
| 2026-11-28 | opt-all | `augmented_optimised.yaml`: C++/OpenMP extraction (10 threads) + `.npz` + prefetch 2 + RFE on all cores | TOTAL | 14,862.4 | 7,557.0 | 1.97× | 0.9692 | PASS (CV and hold-out identical; 8 of 182,912 tiles differ) | indicative (both under VTune, 1 run each) | all augmented images; entry below |
| 2026-11-28 | opt-all | C++/OpenMP + prefetch (same run) | extract (train + test) | 2,897.8 | 492.6 | 5.88× | | | indicative | CPU time per image 1.27 → 1.45 s |
| 2026-11-28 | opt-all | `.npz` instead of CSV (same run) | file write / read | 1,636.8 | 41.8 | 39× | | | indicative | E1b with `features.storage: npz` |
| 2026-11-28 | opt-all | RFE forest on all cores (same run) | train.selection | 3,629.5 | 692.7 | 5.24× | | | indicative | E3a with `rfe_n_jobs: -1` |
| 2026-11-22 | rerun | none (full rerun of v1.0) | TOTAL | 1,010.4 | 1,183.9 | – | 0.9014 | PASS (bit-identical) | indicative | 0.85× = machine state, not code; see entry below |
| 2026-11-21 | E0 (pre) | baseline v1.0 | TOTAL | – | 1,010.4 | – | 0.9014 | – | indicative | single run, [BASELINE_RESULTS.md](../docs/hpc/BASELINE_RESULTS.md) |
| | E0 | baseline, 1 warm-up + 3 repeats | TOTAL | | | | | | **to do** | step 4 |
| | E3a | `rfe_n_jobs` 1→12 | train.selection | | | | | | to do | step 6.2 |
| | E3b | SVC `cache_size` 200→2000 | train.cv.SVC-RBF | | | | | | partly: A7 (final fit only, 29 Nov) | not separated from A2 |
| | E3c-cost | `probability` true/false | train.cv.SVC-RBF | | | | | | done as A1 (29 Nov) | 3.2× per fold |
| | E3d | `OMP_NUM_THREADS` 1→12 | TOTAL (train) | | | | | | to do | |
| | E4 | cv_n_jobs × rf n_jobs | train.cv.RandomForest | | | | | | to do | |
| | E1c | descriptor loop-invariant hoisting | extract.train | | | | | | needs code | step 6.3 |
| | E1a | float32 feature matrix | extract/label/train | | | | | | measured as B4, together with B1–B3 (30 Nov) | `-o storage.dtype=float32`; not measured on its own |
| | E1b | `.npy` storage instead of CSV | *.write / *.read | | | | | | code ready (28 Nov), to measure | `-o storage.format=npy`; both: `-c configs/experiments/e1_npy_float32.yaml` |
| | E2 | process-pool extraction | extract.train | | | | | | needs code | |
| | E7 | strong / weak scaling | extract.train | | | | | | needs E2 | |
| | E6a/E6b | MPI extraction / HP search | | | | | | | needs code + MS-MPI | plan: [MPI_PLAN.md](MPI_PLAN.md) (D0–D10); two laptops: [08_mpi_two_laptops.md](08_mpi_two_laptops.md) |
| | E5 | best configuration end to end | TOTAL | | | | | | after the above | step 6.7 |

## 2026-11-30: Phase B on all augmented images: 3,236 → 1,706 s, within the gate

**Purpose:** the first full run with Phase B of [OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md) (B1–B4 on top
of Phase A; B5 off), compared with the Phase A run of 29 Nov 00:04 and checked with the quality gate. The preset
`augmented_phase_b.yaml` writes to its own folders, so the Phase A outputs stayed as the gate's reference.

| | |
|---|---|
| Command | `run-all -c configs/experiments/augmented_phase_b.yaml --augmented --img all --profiler vtune` |
| Run | `20261130-165147-run-all-497ea9`, started 30 Nov 16:51; commit 255693b plus the uncommitted Phase B files (`modeling/calibration.py`, the `*_phase_b.yaml` presets) |
| Repeats | three, launched from the VTune GUI with the same command and preset, each under a hardware analysis: `20261130-174207-run-all-c19f24` (17:42, HPC Performance Characterization) 1,722 s; `20261130-183028-run-all-670e54` (18:30, Microarchitecture Exploration) 1,767 s; `20261130-194354-run-all-e49a36` (19:43, Performance Snapshot) 2,078 s. All with the same scores to every digit. None of the three recorded CPU-core counter data (Memory Integrity on); details in [PERFORMANCE_REPORT.md](../final/PERFORMANCE_REPORT.md) 3.7, 4.4 and 6.4 |
| VTune result | `results/profiling/20261130-1649-base/08_vtune/hs_aug_cpp_opt_all`; exports next to it, made 30 Nov 18:06–18:10 from a copy without `data.0`, because the GUI had the result open |
| Time covered by the profile | first 650 s: extract, label, RFE, sampling / scaling / PCA and the first 27 s of `train.models` (data limit again, after 669 s of collection) |
| Machine state (`preflight.txt`) | 2 WARN: 15 % background CPU; VS Code (2.3 GB) and Edge open. **On mains power** (battery 13 %), *Balanced* power plan |
| Quality gate | `results/augmented_phase_b/augmented_all/quality_gate.md` |

Both runs ran under VTune, so the numbers are *indicative*. **The comparison with Phase A is still fair.** Phase B does not
change extraction, and extraction needed the same CPU time as in the Phase A run: 3,181 against 3,170 CPU-seconds for
`extract.train`, and 34.5 against 35 s for the same 365,824 `cv::Sobel` calls. The Phase A rerun of 29 Nov 02:29, which
was 2× slower on the same work, is therefore not the reference here.

**The repeat is a weaker measurement.** Its extraction (17:42–17:50) ran 7 % slower, with 15 % more CPU time (1.63 s per
image against 1.42 s). Its last 4.5 minutes (18:06–18:10, from the end of `train.models` to `predict.test.infer`) ran alongside
the VTune report export of the first run. Those stages were 4–9 % slower than in the first run, inside the noise band.

### Stage times and the share of each run (`run.json`)

| Part of the pipeline | Phase A, 29 Nov (s) | Share | Phase B, 30 Nov (s) | Share | Repeat (s) | Phase B vs Phase A | Phase B vs Python |
|---|---:|---:|---:|---:|---:|---:|---:|
| Model CV + fits | 1,652.4 | 51.1 % | 890.8 | 52.2 % | 839.9 | −46.1 % (1.85×) | −84.2 % (6.33×) |
| Feature extraction | 459.9 | 14.2 % | 443.1 | 26.0 % | 474.1 | −3.7 % (unchanged) | −84.7 % (6.54×) |
| Feature selection (RFE) | 695.3 | 21.5 % | 158.9 | 9.3 % | 176.7 | −77.1 % (4.38×) | −95.6 % (22.8×) |
| Predict, evaluate, mark | 331.5 | 10.2 % | 167.5 | 9.8 % | 175.6 | −49.5 % (1.98×) | −83.5 % (6.06×) |
| File write / read | 55.0 | 1.7 % | 19.4 | 1.1 % | 27.4 | −64.7 % (2.84×) | −98.8 % (84×) |
| Other | 39.7 | 1.2 % | 25.7 | 1.5 % | 27.7 | −35.3 % | −44.6 % |
| **Total** | **3,235.6** (0.90 h) | | **1,706.2** (0.47 h) | | **1,722.3** | **−47.3 % (1.90×)** | **−88.5 % (8.71×)** |

* **Where the 1,529 s saved came from:** the model stage 762 s (50 %), RFE 537 s (35 %), inference and the hold-out
  evaluation 177 s (12 %), and the rest 55 s.
* **At the low end of the plan's estimate** of 1,700–2,200 s. Against the Python run 8.71× (plan: about 7–9×); against the
  first C++/OpenMP run (7,557 s) 4.43× (plan: about 3.5–4.5×).

### Each change

| ID | Stage | Phase A (s) | Phase B (s) | Change | Plan estimate |
|---|---|---:|---:|---:|---|
| B1 | final SVC fit: libsvm with its internal 5-fold calibration (6 fits) → one plain fit | 1,616.0 | 442.7 | −72.6 % (3.65×) | 2,002 → ≈ 500 s |
| B1 (+ A2) | model stage, `train.models` | 1,652.4 | 890.8 | −46.1 % (1.85×) | ≈ 900–1,200 s |
| – | slowest SVC CV fold, now the critical path | 967.0 | 851.8 | −11.9 % | – |
| B2 | `predict.train.infer` (146,048 tiles) | 257.7 | 122.5 | −52.5 % (2.10×) | train + test ≈ 300 → 150–200 s |
| B2 | `predict.test.infer` (36,864 tiles) | 59.4 | 29.7 | −50.0 % (2.00×) | (together: 152 s) |
| B2 | `train.evaluate` (12,718 tiles) | 28.2 | 16.6 | −41.1 % (1.70×) | – |
| B3 | `train.selection`: RFE on 50,897 of 146,048 tiles | 695.3 | 158.9 | −77.1 % (4.38×) | ≈ 200–300 s |
| B4 | feature file write / read | 55.0 | 19.4 | −64.7 % (2.84×) | small |
| B4 | `features_train.npz` | 3,683 MB | 1,850 MB | −49.8 % | half |
| B4 + B3 | peak memory, main process (in feature selection) | 8.7 GB | 7.3 GB | −16.9 % | ≈ 6 GB |

### What we learned

1. **B1 took the final fit off the critical path, as planned.** The final SVC fit went from 1,616 to 443 s: one libsvm fit
   instead of six. The model stage now waits on the slowest SVC CV fold (852 s, 96 % of the stage), as the 29 Nov entry
   predicted. The workers used 5,552 CPU-seconds in 891 s, so 6.2 of the 12 logical CPUs were busy on average instead of
   4.2. No single task runs alone at the end any more.
2. **The slowest fold is now the lever, and it is slower than expected.** A fold fits on 40,696 rows and the final fit on
   50,870, yet the fold took 1.9× as long (852 against 443 s). Each fold also scores its 10,174 held-out rows twice
   (`predict` for the score, and B1's decision values), and the 12 tasks share 2 P-cores and 8 E-cores. The run record keeps
   only the slowest fold, so which of the two explains the gap is not measured. Per-fold times would tell. The next item for
   this stage is B5 (oneDAL: 1.8× per plain fit on synthetic data).
3. **B3 cut RFE by more than its share of rows.** RFE saw 35 % of the tiles (50,897 of 146,048) and took 23 % of the time
   (159 against 695 s), with about 9 logical CPUs busy in both runs. Fitting a tree costs more than linearly in its rows
   (the sort at every node), so a sample of the background gains more than its size.
4. **B2 halved inference, as expected.** One pass over the support vectors instead of two: train 2.10×, test 2.00×. The new
   SVC has 1.2 % more support vectors (19,594 against 19,356), so the gain is not from a smaller model. `train.evaluate`
   gained less (1.70×). Its fixed start-up cost is still unexplained (29 Nov, point 5).
5. **B4 halved the files but not the peak memory.** `features_train.npz` went from 3.68 to 1.85 GB, file write / read from
   55 to 19 s, and the main process's memory after extraction from 4.1 to 2.3 GB. The peak, still in feature selection,
   fell only from 8.7 to 7.3 GB (plan: about 6 GB). The memory that feature selection adds did not shrink (+2.8 GB in
   Phase A, +3.2 GB in Phase B), so it does not come from the stored matrix. A float64 copy inside selection is the likely
   cause; `profile_memory.py` on `train` would show it.
6. **Extraction is now the second largest part (26 %).** It is unchanged at 443 s. In the profiled window its spin is now
   the top hotspot (see VTune below), and A6 is the next extraction item.
7. **Four runs, one answer.** The three repeats gave the same scores to every digit and took 1,722, 1,767 and 2,078 s
   (median of all four 1,745 s: 8.52× against Python, 1.85× against Phase A). Phase B is as deterministic as Phase A. The
   2,078 s run kept only 6.8 CPUs busy in extraction (others: 9.1–9.8) at the lowest CPU time per image, so it had fewer
   cores, not slower ones.

### Results check (`tools/analysis/quality_gate.py`)

Reference: the Phase A outputs in `results/augmented_optimised/augmented_all`, written by the Phase A rerun, whose scores
equal the Phase A run's to every digit. Candidate: the outputs in `results/augmented_phase_b/augmented_all`, written by the
repeat, whose scores equal the first Phase B run's to every digit.

| Score | Phase A | Phase B | Difference | Within ±0.01 |
|---|---:|---:|---:|---|
| CV F1 RandomForest | 0.923674 | 0.924781 | +0.001107 | yes |
| CV F1 SVC-RBF | 0.962396 | 0.961595 | −0.000802 | yes |
| Hold-out F1 | 0.969206 | 0.975928 | +0.006722 | yes |
| In-sample F1 | 0.970211 | 0.977994 | +0.007783 | yes |

**Gate: PASS.** Reported without a threshold:

* **5,500 of 182,912 tiles (3.0 %) change final label** (train 3,780, test 1,720). 5,421 of them (98.6 %) have Background
  on one side: 3,603 go from an object class to Background (Bat 2,056, Stump 1,305, Ball 242), and 1,818 go from Background
  to an object class (Bat 962, Stump 773, Ball 83). Only 79 change between two object classes. In line with this,
  Background's hold-out recall rose from 0.923 to 0.958 and its precision fell from 0.983 to 0.970.
* The raw label changes on 6,107 train and 2,789 test tiles. The margin rule moves 2,574 / 1,231 tiles instead of
  5,264 / 2,590.
* Probabilities: median change 0.0002 (train) and 0.0004 (test), maximum 0.98 and 0.89.
* 181 of the 250 selected features are the same (69 swapped); PCA keeps 118 components instead of 117.
* **B1 alone would keep the CV scores; Phase B as a whole does not.** They moved because B3 selected other features and B4
  changed the precision. The four items ran together, so which one moved which tiles is not measured. One-item runs at 500
  images (plan, section 6) would separate them.

### What VTune shows (first 650 s)

| | Phase A, first 1,233 s | Phase B, first 650 s |
|---|---:|---:|
| CPU time (s) | 10,172 | 5,613 |
| Spin (s), share of the CPU time | 1,753 (17 %) | 1,791 (32 %) |
| Logical CPUs busy (average) | 8.1 | 8.4 |
| scikit-learn trees (RFE) (s) | 5,961 | 1,386 |
| C++ descriptors, `cricket_features.dll` (s) | 1,255 | 1,285 |
| OpenMP workers: CPU / spin (s) | 2,919 / 1,711 | 2,986 / 1,755 |
| Main thread: edge, shape, matrix assembly (s) | 460 | 389 |
| scikit-image + scipy.ndimage, prefetch resize (s) | 533 | 530 |

* Both windows cover the same stages. Phase B's took half the time because RFE was 4.4× shorter.
* RFE's CPU time fell 4.3× and extraction's did not change, so spin became 32 % of the CPU time. `NtDelayExecution` (the
  OpenMP workers waiting) is now the top function at 28.9 %, ahead of RFE's `_sorting` (10.6 %) and scipy.ndimage's resize
  (8.8 %). The 9 OpenMP workers spin 59 % of their CPU time, as in Phase A, waiting for the main thread's serial edge
  and shape step. That step is A6's target.
* **Every full-run profile stops at the same point, whatever its length.** 908 MB of the 1,000 MB is one stream of the main
  thread; the details are in [05a_vtune.md](05a_vtune.md#the-phase-b-run-of-30-nov-2026).

### Next

1. **The SVC folds** (852 s, half of the run): B5 (oneDAL) as a one-item run on top of the preset
   (`-o training.models.svc.engine=sklearnex`), in both thread layouts of the plan.
2. **A6** for extraction (26 % of the run). First `tools/profiling/extraction_split.py` (about 2 min).
3. **Controlled timings without VTune:** the Phase A and Phase B presets on mains power in *Best performance* mode, with a
   clean `preflight.py`, 1 warm-up + 3 repeats. None exist yet.
4. **Record every fold's time** in `train.models` (only the slowest is kept now), so a slow core can be told from slow work.
5. **The peak memory in feature selection** (7.3 GB): find the copy with `profile_memory.py` on `train`.

## 2026-11-29: Phase A on all augmented images: 7,557 → 3,236 s, same results

**Purpose:** the first full run with Phase A of [OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md) (A1–A5 and A7; A6 off), compared with the
optimised run of 28 Nov and the Python run. It used the same command, preset file and profiler as the 28 Nov run, so only the
Phase A switches differ.

| | |
|---|---|
| Command | `run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtune` |
| Run | `20261129-000422-run-all-928c00`, started 29 Nov 00:04; commit 951c78a plus the uncommitted Phase A code |
| VTune result | `results/profiling/20261129-0003-base/08_vtune/hs_aug_cpp_opt_all`; exports next to it (`_summary.txt`, `_modules.csv`, `_functions.csv`, `_threads.csv`, `_processes.csv`, `_thread_module.csv`) |
| Time covered by the profile | first 1,251 s: extract, label, RFE, sampling / scaling / PCA and the first 21 s of `train.models` (data limit again) |
| Machine state (`preflight.txt`) | 3 WARN, including **on battery at 12 %** and 26 % background CPU (VS Code, Chrome, Edge open) |

All three runs ran under VTune, one run each, so the numbers are *indicative*. The gain did not come from a quieter
machine: this run's preflight also had 3 warnings and found the laptop on battery.

### Stage times and the share of each run (`run.json`)

| Part of the pipeline | Python (s) | Share | C++/OpenMP, 28 Nov (s) | Share | Phase A, 29 Nov (s) | Share | Phase A vs C++/OpenMP | Phase A vs Python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model CV + fits | 5,634.8 | 37.9 % | 5,209.3 | 68.9 % | 1,652.4 | 51.1 % | −68.3 % (3.15×) | −70.7 % (3.41×) |
| Feature selection (RFE) | 3,629.5 | 24.4 % | 692.7 | 9.2 % | 695.3 | 21.5 % | +0.4 % (unchanged) | −80.8 % (5.22×) |
| Feature extraction | 2,897.8 | 19.5 % | 492.6 | 6.5 % | 459.9 | 14.2 % | −6.6 % (1.07×) | −84.1 % (6.30×) |
| Predict, evaluate, mark | 1,014.2 | 6.8 % | 1,077.9 | 14.3 % | 331.5 | 10.2 % | −69.2 % (3.25×) | −67.3 % (3.06×) |
| File write / read | 1,636.8 | 11.0 % | 41.8 | 0.6 % | 55.0 | 1.7 % | +31.6 % (+13 s) | −96.6 % (29.8×) |
| Other | 46.4 | 0.3 % | 40.9 | 0.5 % | 39.7 | 1.2 % | −2.9 % | −14.4 % |
| **Total** | **14,862.4** (4.13 h) | | **7,557.0** (2.10 h) | | **3,235.6** (0.90 h) | | **−57.2 % (2.34×)** | **−78.2 % (4.59×)** |

* **Where the 4,321 s saved came from:** model CV + fits 3,557 s (82 %), predict / evaluate / mark 746 s (17 %), extraction
  33 s (1 %).
* **Better than the plan's estimate** of 3,700–4,300 s, because the final SVC fit took 1,616 s, not the 2,000 s the estimate assumed.

### Each change

| ID | Stage | C++/OpenMP (s) | Phase A (s) | Change | Plan estimate |
|---|---|---:|---:|---:|---|
| A1 | SVC CV: all 5 folds on 5 processes → the slowest fold in the 12-task pool | 3,092.1 | 967.0 | −68.7 % (3.20×) | 700–1,000 s |
| A2 | model stage: CV and fits one after another → one task list | 5,209.3 | 1,652.4 | −68.3 % (3.15×) | 2,300–2,700 s |
| A7 + A2 | final SVC fit: alone with a 200 MB cache → in the pool with 2,000 MB | 2,002.1 | 1,616.0 | −19.3 % (1.24×) | unknown |
| A3 | `predict.train.infer` (146,048 tiles) | 872.6 | 257.7 | −70.5 % (3.39×) | train + test 250–350 s |
| A3 | `predict.test.infer` (36,864 tiles) | 156.3 | 59.4 | −62.0 % (2.63×) | (together: 317 s) |
| A3 | `train.evaluate` (12,718 tiles, labels only) | 31.5 | 28.2 | −10.5 % (1.12×) | – |
| A4 | `mark.test` (576 images) | 47.0 | 12.7 | −73.0 % (3.70×) | ≈ 10 s |
| A5 | extraction, train + test | 492.6 | 459.9 | −6.6 % (1.07×) | −5 to −15 % |
| (A2) | RandomForest final fit: 12 threads → 1 thread in the pool | 22.9 | 338.3 | 14.8× slower, off the critical path | – |

### What we learned

1. **The final SVC fit is now the critical path.** `train.models` took 1,652 s, and the final SVC fit was 1,616 s of it
   (98 %). All 10 CV folds were done after 967 s. For the last 650 s or so, one libsvm fit ran on one core while 11 workers
   sat idle. The workers used 6,976 s of CPU time in 1,652 s, so on average 4.2 of the 12 logical CPUs were busy. More
   workers cannot help now; only a cheaper final fit can. That fit still runs libsvm's internal 5-fold calibration, 6 fits in
   one, which is what B1 removes.
2. **A1 made each SVC fold about 3.2× cheaper**, inside the 3–4× estimate, even though a fold now shares the CPU with 11 other
   tasks instead of 4. The CV scores are the same to every digit, as the test predicted.
3. **The bigger kernel cache (A7) helps the single fit.** With 2,000 MB the final fit was 19 % faster than it was alone with
   200 MB, even though it shared the CPU with the folds for its first 967 s. This run mixes the two effects; a
   `final_cache_size` sweep would separate them.
4. **Fixed thread shares cost the RandomForest nothing here.** The pool gives each of the 12 tasks one thread, so the RF final
   fit took 338 s instead of 23 s. It still finished long before the SVC fit. Once B1 shortens the SVC fit, check that the RF
   tasks stay off the critical path.
5. **Parallel inference scales 2.6–3.4× on 12 logical CPUs.** Train inference went from 167 to 567 tiles/s. That fits the
   earlier finding that a parallel worker here runs at about a third to half of serial speed (2 P-cores + 8 E-cores at 15 W).
   The smaller test set gains less (2.6×) because the fixed cost of starting the workers and sending them the model weighs
   more. **`train.evaluate` barely improved (31.5 → 28.2 s), and we do not know why yet.** The first guess is the cost of
   starting worker processes right after training; check it at 500 images. At most about 20 s depend on it.
6. **A5 removed OpenCV's spinning thread pool, but not the spinning (VTune).** OpenCV's 12 threads are gone (922 s of CPU time,
   892 s of it spin). Yet the total spin in the profiled window stayed the same (1,739 → 1,753 s): the 9 OpenMP workers now
   spin 1,711 s instead of 804 s, using the CPU time the OpenCV threads gave up. Both pools spin for the same reason: they
   wait while the main thread computes the edge and shape descriptors in Python. The wall time still fell 6.6 %. The C++
   descriptors needed 1,255 s of CPU time instead of 1,329 s (−5.6 %), probably because fewer busy threads leave more of the
   15 W power budget to the threads doing work. **The next extraction step is A6**, which hides that serial Python step;
   measure it first with `tools/profiling/extraction_split.py`.
7. **Feature selection is now the second largest stage (21.5 %).** At 695 s it is unchanged, since Phase A does not touch it.
   B3 is the item for it.
8. **Small stages are noisy in uncontrolled runs.** File write / read rose 13 s (+32 %), all of it in `label.*`
   (18.7 → 29.6 s), which Phase A did not change.
9. **The run record misses the work done in worker processes.** Stage CPU time and peak memory count only the main process.
   Peak RSS fell from 10.6 to 8.7 GB only because the final fits moved into workers. The CPU time of the inference workers
   is not recorded at all (`train.models` records its own `worker_cpu_s`), and the total memory with 12 workers is unknown.

### Results check

* CV F1 is identical to every digit: SVC-RBF 0.9623962442840426, RandomForest 0.923673856428303.
* Hold-out F1 (0.9692055181930496) and in-sample weighted F1 (0.9702106987579449) are identical.
* SVC support vectors [6884, 2286, 5641, 4545], the same as the 28 Nov optimised run. The saved model still has
  `cache_size` 200 and `probability=True`, because A7 sets the cache back after the fit.
* `group_03_output.csv` has MD5 `b20f54501a88e2ea535daf13f628d104` and is byte-identical to the 28 Nov run. It holds the
  final label of all 182,912 tiles. **Gate: PASS, bit-identical.**
* Not compared: `predictions_*.csv` (probabilities) and the overlays, because this run overwrote the 28 Nov files. The tests
  compare both (`tests/test_phase_a.py`).

### Next

1. **B1, calibrating from the CV folds:** the final fit becomes one plain libsvm fit. The model stage would then wait on the CV
   folds (about 970 s), so the total would be about 2,500–2,600 s (estimate). The probabilities change, so the gate applies.
2. **A6** (`extraction_split.py`, about 2 min) and **B3** (RFE).
3. Controlled timings without VTune: the reference run and the Phase A run are both still to do.

## 2026-11-28: VTune hotspots on all augmented images: Python vs C++/OpenMP

**Purpose:** profile the full augmented workload (2,282 train + 576 test images) before and after the optimisations merged from
`27-11-2026-Swapnil` (C++/OpenMP extraction, `.npz` feature tables, prefetch), with the RFE forest on all cores, and check that the
results stay the same.

**Setup:** VTune 2026.7, Hotspots with software sampling (`-knob sampling-mode=sw`), Memory Integrity **on**. Both runs carry
`--profiler vtune`, so their times include the profiler's overhead and are *indicative* (one run each). The optimised run used
commit 54f91e7 plus the uncommitted fixes to the merge (the `dtype` fix and others). Its machine state was not recorded: there is no `preflight.txt`
in its session folder.

| | Python | Optimised |
|---|---|---|
| Command | `run-all --augmented --img all --profiler vtune` | `run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtune` |
| Run | `20261128-122021-run-all-fd91de` | `20261128-193125-run-all-318c09` |
| VTune result | `results/profiling/20261128-1217-base/08_vtune/hs_aug_all` | `results/profiling/20261128-1913-base/08_vtune/hs_aug_cpp_opt_all` |
| Exports (next to the result) | `hs_aug_all_summary.txt`, `_modules.csv`, `_functions.csv`, `_threads.csv`, `_processes.csv`, `_thread_module.csv` | the same with `hs_aug_cpp_opt_all` |
| Time covered by the profile | first 1,866 s: about ¾ of `extract.train` | first 1,244 s: extract, label, RFE, sampling / scaling / PCA |

**Both profiles stopped early.** VTune's default `-data-limit` of 1,000 MB was reached (logged in `log/perfrun-*.log`). The
pipelines ran to the end, so the stage times are complete, but **neither profile contains the SVC or the predict stages**.
How to profile those: [step 5a.4](05a_vtune.md#profile-the-stages-the-full-run-missed).

### Stage times (`run.json`)

| Part of the pipeline | Python (s) | Optimised (s) | Speedup | What changed |
|---|---:|---:|---:|---|
| Feature extraction (train + test) | 2,897.8 | 492.6 | 5.88× | C++/OpenMP on 10 threads, prefetch 2 |
| Feature file write / read | 1,636.8 | 41.8 | 39× | `.npz` instead of CSV |
| Feature selection (RFE) | 3,629.5 | 692.7 | 5.24× | RFE forest on all cores |
| Model CV + fits | 5,634.8 | 5,209.3 | 1.08× | nothing |
| Predict, evaluate, mark | 1,014.2 | 1,077.9 | 0.94× | nothing |
| Other | 46.4 | 40.9 | | |
| **Total** | **14,862.4** | **7,557.0** | **1.97×** | |

* **Noise:** the unchanged stages moved by up to about 20 % between the two runs (`train.cv.SVC-RBF` 3,530 → 3,092 s,
  `predict.train.infer` 770 → 873 s, `predict.test.infer` 193 → 156 s). The 5–39× speedups are far outside that. The exact total
  speedup needs controlled runs without the profiler.
* **Amdahl:** the three optimised parts were 55 % of the Python run. Even at zero time for them, the run could not go below 6,695 s
  (2.22×). In the optimised run, model CV + fits + prediction are **83 %**, and the SVC alone (CV 3,092 s + fit 2,002 s) is 67 %.
* **Throughput:** `extract.train` 0.98 → 5.94 images/s, `extract.test` 1.01 → 5.32 images/s. The main thread waited for
  prefetched images for only 17.5 s (train) and 7.2 s (test).
* **CPU time per image went up**, from 1.27 s to 1.45 s (`extract.train` CPU 2,898.5 → 3,308.2 s): faster, but not cheaper. See below.
* **Peak memory:** 9.9 → 10.6 GB (in feature selection). **Feature files:** CSV 18.4 GB → `.npz` 8.3 GB.

### Where the CPU time goes (VTune)

**Python run, first 1,866 s:** 2,158 s of CPU time, 1.16 CPUs busy on average. The main thread does all the work (1,746 s):
NumPy 412 s (24 %), scikit-image `_texture` (LBP, GLCM) 338 s (19 %), the interpreter `python313.dll` 242 s (14 %), OpenCV 227 s
(13 %; Gabor `filter2D` 205 s), `ucrtbase.dll` 182 s (10 %), scipy.ndimage 176 s (10 %, scikit-image's anti-aliased
`resize`), HOG 39 s (2 %). The other 410 s (19 %) is **OpenCV's thread pool spinning**: 11 threads, 1 s of work between them.

**Optimised run, first 1,244 s:** 10,218 s of CPU time, 8.2 CPUs busy on average; spin 1,739 s (17 %).

* The RFE forests are 58 % of it (5,938 s in scikit-learn's `_sorting`, `_criterion`, `_partitioner`, `_splitter`; the top function
  sorts feature values at each split node). It runs on 199 joblib threads.
* Extraction, about 4,150 s of CPU time for 2,858 images, by thread:

  | Where | CPU (s) | Share |
  |---|---:|---:|
  | C++ descriptors (`cricket_features.dll`, mostly the 9 OpenMP workers) | 1,329 | 32 % |
  | OpenCV's thread pool: 12 threads spinning, 22 s of work | 922 | 22 % |
  | OpenMP workers spin-waiting (`ntdll.dll`, 38 % of their CPU time) | 800 | 19 % |
  | 4 prefetch threads: decode (PIL) and anti-aliased resize (scipy.ndimage 598 s) | 755 | 18 % |
  | Main thread except `cricket_features.dll` (whole profile): edge and shape descriptors per tile in Python + OpenCV, matrix assembly | 347 | 8 % |

* The 9 OpenMP workers get almost equal CPU time (214–242 s), so the tiles are balanced among them. Their spin comes from waiting
  for the main thread. The C++ library computes every descriptor except edge and shape (14 of the 3,290 features). Those two still run in
  Python, one tile at a time, on the main thread (`cv2.Canny`, `Sobel`, `threshold`, `findContours`: 2 Sobel calls per tile, 365,824 in all).
* `python313.dll` falls to 61 s (0.6 % of CPU time).

### Results check

* Same 250 selected features, the same CV F1 (RandomForest 0.9237, SVC-RBF 0.9624), the same hold-out F1 (0.9692) and the same
  classification report, to every printed digit.
* **Not bit-identical.** The C++ features match the Python ones to rtol 1e-9 (1e-8 for Gabor; `cpp/tests/test_parity.py`), and the
  fitted scaler and PCA differ by about 1e-9 relative. On these inputs libsvm converges to a slightly different SVC: 19,356
  support vectors instead of 19,359, and class probabilities that differ by at most 0.0022 (median 1e-6).
* **8 of 182,912 tiles (0.004 %) change label** in `group_03_output.csv` (4 train, 4 test). 3 sit on the margin rule's threshold
  (margin 0.4502 → 0.4498, 0.4500 → 0.4496, 0.4507 → 0.4499), and 5 on the SVC's own decision boundary.
  In-sample weighted F1: 0.97021086 → 0.97021070. **Gate: PASS.**
* So: compare optimised runs with each other bit for bit, and with the Python baseline through the F1 gate.

### What to change next (not done yet)

| Change | Expected effect | Results |
|---|---|---|
| `cv2.setNumThreads(0)` in the extraction path | removes the idle OpenCV pool: 922 s of spinning CPU time (Python: 410 s) | should be identical; check with the parity test |
| Edge and shape descriptors in C++, inside the OpenMP region | removes the serial step that keeps the 9 workers waiting (800 s spin) | within the parity tolerance |
| E3c: SVC `probability=False` during CV, `True` only for the final fit | SVC CV 3,092 → about 700–1,000 s (estimate) | identical CV scores and model |
| Parallel, chunked inference in `Predictor` | predict infer about 1,030 → 250–350 s (estimate; parallel workers run about 2× slower per worker here) | identical |
| Final SVC fit alongside its CV folds, and fit only the winning model | hides the 2,000 s single-threaded fit behind the CV | identical |
| Profile `train` and `predict` on their own with `-data-limit=0` | the SVC and inference hotspots this profile misses | – |

**Next:** the plan in [OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md): the identical-result changes first, then
the gated ones, then controlled runs without the profiler (E0 against E5, step 4).

## 2026-11-27/28: `--augmented --img all` failed twice: disk full

| Run | Command | Result |
|---|---|---|
| `20261127-193120-run-all-cd2837` | `run-all --augmented --img all --profiler vtune` | failed after 3,406 s in `label.write`: `No space left on device` |
| `20261127-233133-run-all-43f873` | `run-all --augmented --img all` | failed after 2,446 s in `extract.train.write`, same error (the 8.5 GB file of the first attempt was still on disk) |

**Cause:** CSV text takes 3.74 MB per image. The full set needs about 19.3 GB of feature files, and only 1.9 GB was free.
**Actions (28 Nov):** freed 15 GB (failed-run outputs, the partial VTune result, the pip cache; 16 GB free afterwards). Implemented
E1a + E1b (`configs/experiments/e1_npy_float32.yaml`), which should need about 2.4 GB for the full set. Not measured yet.
Learnings: [final/RESULTS.md](../final/RESULTS.md) section 6; hardware: [final/HARDWARE.md](../final/HARDWARE.md).

## 2026-11-22: full rerun of the project (v1.0, branch `sushant`)

**Purpose:** confirm the project reruns end to end from the current branch, and that results reproduce the 21 Nov baseline.

**Machine:** Intel Core i7-1355U (10 cores = 2 P + 8 E, 12 threads), 15.7 GB RAM, Windows 11, Python 3.13.5,
`requirements-lock.txt` versions (numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, OpenCV 5.1.0).

**Machine state: loaded, so the times are indicative only.** Plugged in, but IDEs, browsers and other apps were open,
with **2.6 to 3.5 GB of RAM free** (below the 5 GB guideline) and the pagefile in use. `preflight.py` reported 3 WARN.

| Step | Command | Result |
|---|---|---|
| Environment | `python tools/system/check_environment.py` | 23 checks, **0 FAIL**, 2 WARN (MS-MPI not installed, which is expected until E6) |
| Data freeze | `cricket-detector verify-data` | **Dataset matches the manifest** (326 train + 64 test images) |
| Tests | `python -m pytest -q` | **30 passed**, 4 known `FutureWarning`s, 33.5 s |
| Smoke run | `cricket-detector run-all -c configs/smoke.yaml` | success, **163.5 s** (21 Nov: 84.8 s); hold-out F1 **0.8651806759603959**, identical to 21 Nov |
| Full run | `cricket-detector run-all` | success, **1,183.9 s (19.7 min)**, 21 Nov: 1,010.4 s. Hold-out F1 **0.9014058134159993**, identical. Run id `20261122-192637-run-all-a4fdab` |

### Full run: stage times vs the 21 Nov baseline

Grouped view (Amdahl input):

| Group | 21 Nov (s) | Share | 22 Nov (s) | Share | 22 Nov / 21 Nov |
|---|---:|---:|---:|---:|---:|
| Feature extraction (train + test) | 403.4 | 39.9 % | 502.9 | 42.5 % | 1.25 |
| RFE feature selection | 257.6 | 25.5 % | 295.3 | 24.9 % | 1.15 |
| CSV text I/O (writes + parses) | 238.8 | 23.6 % | 263.4 | 22.2 % | 1.10 |
| Model CV + fits | 73.6 | 7.3 % | 80.7 | 6.8 % | 1.10 |
| Prediction, evaluation, overlays, misc | 36.9 | 3.7 % | 41.6 | 3.5 % | 1.13 |
| **Total** | **1,010.4** | | **1,183.9** | | **1.17** |

Slowest stages of the 22 Nov run (`python runbook/scripts/check_run.py`):

| Stage | Wall (s) | Share | CPU/wall | 21 Nov (s) |
|---|---:|---:|---:|---:|
| `extract.train` | 413.7 | 34.9 % | 1.18 | 317.6 |
| `train.selection` | 295.3 | 24.9 % | 0.98 | 257.6 |
| `extract.train.write` | 110.9 | 9.4 % | 0.95 | 91.0 |
| `label.write` | 96.5 | 8.2 % | 0.97 | 85.8 |
| `extract.test` | 89.2 | 7.5 % | 1.19 | 85.8 |
| `train.cv.SVC-RBF` | 48.2 | 4.1 % | worker processes | 44.3 |
| `predict.train.infer` | 23.1 | 2.0 % | 0.98 | 23.6 |
| `extract.test.write` | 18.6 | 1.6 % | 0.98 | 16.0 |

Full per-stage comparison: `python tools/analysis/stage_breakdown.py results/runs/20261121-133522-run-all-06eca4/run.json results/runs/20261122-192637-run-all-a4fdab/run.json`

### Findings

1. **The project reproduces bit for bit.** `results/group_03_output.csv` is byte-identical to the 21 Nov file,
   `features_test.csv` has the same SHA-256, and the CV scores, hold-out metrics and classification report are identical.
   The smoke run also reproduced its F1 exactly. The pipeline is deterministic, so any F1 change in a later experiment comes from the change.
2. **The run took 17 % longer (1,183.9 s vs 1,010.4 s) because of the machine state, not the code.** The slowdown is largest in
   the serial compute stages (extraction 1.25×; throughput fell from 0.95 img/s after 60 images to 0.80 img/s at 320 images) and smaller in
   the text-I/O stages (1.10×). That fits a CPU with less clock budget per core: background apps took 20–30 % of the CPU, and only 2.6–3.5 GB of RAM was free.
   The laptop also seems to have been **unplugged during the run**: `preflight.py` showed *plugged in, 87 %* at about 19:30 and *on battery,
   76 %* at about 19:52. This is exactly why step 4 requires a controlled E0.
3. **The bottleneck profile is unchanged.** Extraction, RFE and CSV I/O are still 90 % of the run, and each is serial (CPU/wall ≈ 1.0).
   Amdahl ceilings from this run: extraction only f = 0.425, ceiling **1.74×**; extraction + RFE f = 0.674, ceiling **3.07×**
   (21 Nov: 1.66× / 2.89×). Same conclusion: remove the CSV I/O and parallelise RFE as well as extraction.
4. **Peak RSS read 2,844 MB (21 Nov: 3,216 MB).** On Windows, RSS is the working set, which the OS trims when RAM is scarce.
   Treat the memory numbers from a loaded machine as a lower bound.
5. **Threads:** OpenBLAS and OpenMP pools at 12 threads, and no thread environment variables set (recorded in `run.json`).
6. **Tooling fixed or verified during the rerun:**
   * `tools/profiling/profile_pyspy.ps1` failed for one-word commands such as the documented `-CliArgs "train"`. PowerShell splatted the
     string character by character (`t r a i n`). It also aborted on Python's stderr log lines when its output was captured. Both are fixed,
     and it now prefers the venv interpreter. py-spy itself works without Administrator rights on this laptop.
   * The profiling examples that run `extract ... -o data.train_subset=20` under the default config **overwrite the full
     `features_train.csv`**. The runbook profiles `extract`/`label` with `-c configs/smoke.yaml` instead ([step 5.2](05_profiling.md#52-do-not-overwrite-the-baseline-outputs)).
   * Checked on tiny inputs: `descriptor_benchmark.py`, `profile_cprofile.py`, `profile_lines.py`, `profile_memory.py`,
     `resource_monitor.py`, py-spy, `run_benchmark.py` (incl. `--dry-run` of E0/E3a/E4), `scaling_analysis.py`, `amdahl_calculator.py`,
     and the runbook's own scripts (`rerun_all.ps1` / `.sh` fast path, `preflight.py`, `check_run.py`, `perf_compare.py`).

**Next:** controlled E0 (step 4) on a quiet, plugged-in machine, then the profiling memo (step 5).
