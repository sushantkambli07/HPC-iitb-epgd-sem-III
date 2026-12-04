# Plan: the next optimisations for the full augmented run (from 28 Nov 2026)

**Status (29 Nov 2026): Phase A implemented and measured once.** The full run under VTune took **3,236 s instead of 7,557 s
(−57 %, 2.34×)**, with bit-identical results (`20261129-000422-run-all-928c00`; [RESULTS_LOG.md](RESULTS_LOG.md#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results)).
Every switch has a test that the results stay bit-identical (`tests/test_phase_a.py`; 113 tests pass). The presets
`optimised.yaml`, `augmented_optimised.yaml` and `smoke_optimised.yaml` enable A1–A5 and A7. A6 (`features.overlap_python`)
is implemented but off until `tools/profiling/extraction_split.py` shows which thread split is faster. The keys are in
[docs/CONFIGURATION.md](../docs/CONFIGURATION.md). Still to do: the controlled timings without VTune (section 6) and A6.

**Status (30 Nov 2026): Phase B measured once, plus a repeat.** B1–B4 together took the full run under VTune from
**3,236 s to 1,706 s (−47 %, 1.90×; 8.71× against the Python run)**. The repeat took 1,722 s with the same scores. The quality
gate passes: every F1 is within ±0.01, and 5,500 of 182,912 tiles change label
(`20261130-165147-run-all-497ea9`; [RESULTS_LOG.md](RESULTS_LOG.md#2026-11-30-phase-b-on-all-augmented-images-3236--1706-s-within-the-gate)).
B5 is still to measure.

**Status (29 Nov 2026): Phase B implemented.** B1–B3 and B5 are new config keys; B4 was ready since
28 Nov. The defaults keep the Sem-1 behaviour. The presets `augmented_phase_b.yaml` and `smoke_phase_b.yaml` add B1–B4
to Phase A and write to their own folders, so the Phase A outputs stay as the gate's reference. `tests/test_phase_b.py`
covers every item (127 tests pass). `tools/analysis/quality_gate.py` checks a run against the gate below. B5's package
(`scikit-learn-intelex` 2026.3.0) is installed since 29 Nov and works with scikit-learn 1.9.1.

This plan continues [HPC_TECHNIQUES_PLAN.md](HPC_TECHNIQUES_PLAN.md), which was written for the
326-image default set, where the SVC took about 74 s. On all augmented images (2,282 + 576) the SVC dominates, so the order of
work changes. The experiment IDs follow the older plan where they fit. **Every time below except the measured 28 Nov times is
an estimate to be tested.**

## 1. Starting point

Optimised run `20261128-193125-run-all-318c09` (`configs/experiments/augmented_optimised.yaml`, under VTune, 7,557 s):

| Part of the pipeline | Wall (s) | Share | Largest stage | Parallel today? |
|---|---:|---:|---|---|
| Model CV + fits | 5,209 | 68.9 % | `train.cv.SVC-RBF` 3,092 s, `train.fit.SVC-RBF` 2,002 s | CV: 5 processes; final fit: **1 core** |
| Predict, evaluate, mark | 1,078 | 14.3 % | `predict.train.infer` 873 s, `predict.test.infer` 156 s | **1 core** |
| Feature selection (RFE) | 693 | 9.2 % | `train.selection` | 8.9 cores |
| Feature extraction | 493 | 6.5 % | `extract.train` 384 s | 10 OpenMP threads + 2 loaders |
| File write / read | 42 | 0.6 % | | |
| Other | 41 | 0.5 % | | |

## 2. What limits each part

* **SVC cross-validation does work it throws away.** `probability: true` (`modeling/models.py:32`) makes every libsvm fit run its
  own internal 5-fold cross-validation for the probability calibration, about 3–4× the work of a plain fit. `cross_val_score`
  (`modeling/trainer.py:109`) scores with `predict`, which does not use the calibration. The 5 folds run on 5 worker processes,
  so 7 of the 12 logical CPUs are idle.
* **The final SVC fit is serial and waits for the CV.** `model.fit` (`trainer.py:116`) runs on one core after the CV ends, and it
  also needs the internal calibration, because the margin rule uses `predict_proba`. libsvm cannot spread one fit over cores.
* **Inference uses one core and scores every tile twice.** `Predictor.predict` (`inference/predictor.py:71-72`) calls `predict`
  and then `predict_proba`. Each call evaluates the kernel of every tile against all 19,356 support vectors.
* **RFE is 13 sequential rounds** (500 → 250 features, step 20). Each round fits 50 full-depth trees on all 146,048 tiles. The
  rounds depend on each other, and the trees inside a round already run in parallel. VTune: most of the time is spent sorting
  feature values at each split (`_sorting`).
* **Extraction has a serial step.** The edge and shape descriptors (14 of the 3,290 features) still run in Python, tile by tile, on
  the main thread (`features/cpp_backend.py:155-158`). The 9 OpenMP workers spin-wait meanwhile (38 % of their CPU time).
  OpenCV's own thread pool spins on top of that (922 s of CPU time for 22 s of work), and the 2 prefetch threads are close to their limit.
* **This laptop gives far less than one core's speed per extra worker.** Each of the 5 parallel SVC folds took about 2–2.4× as long
  as it would have taken alone. That estimate comes from the serial final fit, assuming libsvm's cost grows with n^1.5 to n^2.
  The reason is 2 P-cores plus 8 slower E-cores sharing a 15 W power limit. All estimates below assume parallel work runs about
  2× slower per worker than serial work.

## 3. Phase A: faster, same results bit for bit

Check: `group_03_output.csv` byte-identical, CV scores, hold-out F1 and SVC support-vector counts equal to the reference run
(section 6). No F1 gate needed.

| ID | Config key (default = baseline → preset) | Code |
|---|---|---|
| A1 | `training.models.svc.cv_probability: true → false` | `trainer._cv_estimator` |
| A2 | `training.schedule: sequential → concurrent` (workers: `training.cv_n_jobs`) | `trainer._cv_and_fit_concurrently`, stage `train.models` |
| A3 | `inference.n_jobs: null → -1` | `predictor.parallel_predict` (also `train.evaluate`) |
| A4 | `marker.n_jobs: null → -1` | `marker.draw_overlays` |
| A5 | `features.opencv_threads: null → 0` | `extractor.opencv_threads` |
| A6 | `features.overlap_python: false` (preset: still false) | `cpp_backend.python_features`, `extract_dataset(prepare=...)`; measure with `tools/profiling/extraction_split.py` |
| A7 | `training.models.svc.final_cache_size: null → 2000` | `trainer._fit_final` |

| ID | Change | Course | Where | Estimate |
|---|---|---|---|---|
| **A1 = E3c** | SVC folds with `probability=False`; only the final fit keeps `True` | W3: remove work before parallelising | `trainer.py:107-116` (clone the SVC for the CV with `probability=False`) | `train.cv.SVC-RBF` 3,092 → **≈ 700–1,000 s** |
| **A2 = E4b** | **One task list for training**: 5 SVC folds, 5 RF folds, and both final fits start together on one process pool; the final fits are speculative and the loser is discarded | W3: collapsed loops, tasking; W12: critical path | `trainer.py:104-126`; RF `n_jobs` inside a task set to 1–2 to avoid oversubscription | with A1: model stage 5,209 → **≈ 2,300–2,700 s** (critical path: the final SVC fit) |
| **A3 = E8** | **Parallel, chunked inference**: split the tiles into chunks, `predict` + `predict_proba` per chunk on worker processes, concatenate. Also for `train.evaluate` | W1: embarrassingly parallel, granularity; W12: inference batching and throughput | `predictor.py:68-82`, `trainer.py:129` | inference 1,029 → **≈ 250–350 s** |
| A4 | Mark images in parallel (one task per image) | W1: embarrassingly parallel | `pipeline.py:244` (`run_mark`) | `mark.test` 47 → ≈ 10 s |
| **A5** | `cv2.setNumThreads(0)` during extraction: OpenCV's per-tile calls are too small for its pool | W3: controlling the number of threads, oversubscription | `features/cpp_backend.py` (once, when the backend loads) | frees ≈ 900 s of CPU time; extraction −5 to −15 % |
| **A6** | **Hide the serial step**: compute edge + shape in the prefetch loaders (they need only the grayscale image), then rebalance OpenMP threads vs loaders (for example 8 + 4). First measure the per-image split on 25 images: C++ core, edge + shape, load + resize | W3: overlapping computation; Amdahl's serial fraction | `features/extractor.py:99-111` (`_load`), `cpp_backend.py:149-158` | extraction 493 → **≈ 250–300 s** |
| A7 = E3b | Larger libsvm kernel cache for the **final fit only** (single process, so the memory is there): 200 → 2,000 MB | W1: memory hierarchy | `trainer.py:116` | unknown: measure. The full kernel matrix would be 10 GB, so the 200 MB cache recomputes most of it |

**Expected after Phase A:** about 3,700–4,300 s, about 1.9× faster than now and about 3.7× faster than the Python run
(14,862 s). The critical path is then the final SVC fit (about 2,000 s).

**Measured on 29 Nov (under VTune, one run):** 3,236 s, 2.34× faster than the 28 Nov run and 4.59× faster than the Python run.

| ID | Estimate | Measured |
|---|---|---|
| A1 | SVC CV 3,092 → 700–1,000 s | slowest SVC fold 967 s (3.2× cheaper per fold) |
| A2 | model stage 5,209 → 2,300–2,700 s | 1,652 s; the final SVC fit (1,616 s) is 98 % of it |
| A3 | inference 1,029 → 250–350 s | 317 s (train 3.39×, test 2.63×); `train.evaluate` only 1.12× |
| A4 | `mark.test` 47 → ≈ 10 s | 12.7 s |
| A5 | extraction −5 to −15 % | −6.6 %; OpenCV's pool is gone, but the OpenMP workers now spin in its place |
| A7 | unknown | final fit 2,002 → 1,616 s (−19 %) while sharing the CPU; not separated from A2 |

So B1 (the final fit without libsvm's internal calibration) is now the largest single lever, then B3 (RFE, 21.5 % of the
run) and A6 (extraction, 14.2 %). Details: [RESULTS_LOG.md](RESULTS_LOG.md#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results).

## 4. Phase B: faster, results change within the quality gate

Gate: hold-out F1 and CV F1 within ±0.01 of 0.9692 / 0.9624. Report the number of tiles that change label against the reference
run, and the number of tiles the margin rule moves.

| ID | Change | Course | Estimate | Risk |
|---|---|---|---|---|
| **B1 = E9** | **Calibrate from the CV folds instead of libsvm's internal CV.** The model-selection CV already produces out-of-fold decision values. Fit Platt scaling on them, which is what `CalibratedClassifierCV(ensemble=False, method="sigmoid")` does, and make the final SVC a plain fit with `probability=False`. scikit-learn 1.9 deprecates `probability=True` (removed in 1.11), so this migration is due anyway | W3: remove redundant work (algorithmic change) | final fit 2,002 → ≈ 500 s; with A2, model stage ≈ **900–1,200 s** | the probabilities change, so the 0.45 margin rule acts on different numbers. If the gate fails, keep libsvm's calibration (Phase A result) |
| B2 | Take the raw label as the argmax of the probabilities: one kernel pass instead of two | W3: remove redundant work | inference ≈ 300 → 150–200 s | changes the tiles where the one-vs-one vote and the probabilities disagree |
| **B3 = E11** | Cheaper RFE: a stratified subsample of the tiles (all 15,897 non-background + about 35,000 of the 130,151 background), or `rfe_step` 20 → 50 (5 rounds instead of 13) | W1: problem size vs accuracy | RFE 693 → **≈ 200–300 s** | different selected features: gate, and compare the feature lists |
| B4 = E1a | `storage.dtype: float32` end to end | W3: precision as a performance lever | small in time; peak memory 10.6 → ≈ 6 GB, which leaves room for more workers | gate (code ready since 28 Nov) |
| B5 | *(time-boxed spike, 2 h)* Intel Extension for Scikit-learn: multi-threaded SVC (oneDAL) | W3: libraries as the first optimisation | potentially the largest gain on SVC fit and predict | first check support for scikit-learn 1.9.1 and Python 3.13; different solver; new dependency |

**Expected after Phase B:** about 1,700–2,200 s, about 3.5–4.5× faster than now and about 7–9× faster than the Python run.
Model training would still be about half of the run, then extraction and RFE.

**Implemented (29 Nov):**

| ID | Config key (default = Sem-1 → Phase B preset) | Code | Results |
|---|---|---|---|
| B1 | `training.models.svc.calibration: libsvm → cv_folds` | `modeling/calibration.py` (`FoldCalibratedSVC`), `trainer._fold_calibrated`, `_cv_with_decisions` | same CV scores and `predict` labels; probabilities move |
| B2 | `inference.label_from: predict → proba` | `predictor._predict_chunk`, also `train.evaluate` | raw label can change where vote and probabilities disagree |
| B3 | `training.feature_selection.rfe_background_sample: null → 35000` (smoke: 2,000) | `selection.rfe_rows`, `_fit_rfe` | selected features can change |
| B4 | `storage.dtype: float64 → float32` | ready since 28 Nov (`data/io.py`, extractor) | small numeric differences |
| B5 | `training.models.svc.engine: libsvm` (not in the preset) | `models.svc_class` | different solver; needs the package |

* **B1 uses libsvm's own method, not one sigmoid per class.** libsvm fits one Platt sigmoid per *class pair* on out-of-fold
  one-vs-one decision values, then couples the pairs into class probabilities (Wu, Lin and Weng 2004). `calibration.py`
  does the same on the model-selection folds. A test feeds libsvm's own `probA_` / `probB_` into this code and gets
  libsvm's `predict_proba` back to 4e-16, so only the folds differ. A first version with one sigmoid per class
  (`CalibratedClassifierCV` style) moved the probabilities by up to 0.45 on synthetic test data and was dropped: the 0.45 margin rule
  was tuned on libsvm's numbers. With the pairwise method the difference on the same data was 0.06.
* **B1 works with both schedules** (sequential and A2), with the same calibration (tested). The folds return their
  decision values alongside the score, so the CV costs one extra pass over each held-out fold.
* **B1 also removes the dependency on `SVC(probability=True)`**, which scikit-learn deprecated in 1.9 and removes in 1.11.
* **B2** is applied wherever a raw label is made, including the hold-out evaluation, so the gate sees its effect.
* **B5, installed 29 Nov:** `pip install scikit-learn-intelex` added `scikit-learn-intelex` 2026.3.0, `dal` 2026.3.0,
  `tbb` 2023.2.0 and `tcmlib` 1.6.0 (about 100 MB) and changed no installed package (checked with `--dry-run` first).
  It is listed as the optional extra `intel` in `pyproject.toml` and in `requirements-hpc.txt`, not in the lock file.
  Checks on synthetic data (4,800 × 117, 4 classes, the pipeline's SVC settings, one run each):

  | | libsvm | oneDAL | |
  |---|---:|---:|---|
  | fit, `probability=False` | 0.77 s | 0.44 s | 1.8× |
  | fit, `probability=True` | 4.57 s | 0.88 s | 5.2× |
  | predict + `predict_proba`, 1,200 rows | 0.27 s | 0.02 s | about 13× |
  | accuracy, support vectors per class | 0.9367; 838 / 863 / 884 / 854 | the same | |

  * scikit-learn 1.9.1 is supported: every call logged *running accelerated version on CPU*, no fallback to scikit-learn.
  * The oneDAL SVC subclasses scikit-learn's, so A1, A7 and B1 work unchanged (B1 needs `decision_function_shape="ovo"`,
    which it supports). The probabilities are the same from run to run; oneDAL ignores `random_state` (the pipeline no
    longer passes it, which removes a warning per fit). Saved bundles load and predict the same.
  * It has its own thread pool (`n_jobs`). Inference therefore calls it once instead of splitting the tiles over 12 processes
    (`predictor.uses_own_threads`). In the A2 task list, each task gets its thread share like the RandomForest does.
  * To measure: `-o training.models.svc.engine=sklearnex` on top of a preset. Two thread layouts are worth measuring: the
  concurrent schedule as it is (12 training tasks, 1 oneDAL thread each), and
  `-o training.schedule=sequential -o training.cv_n_jobs=1` (folds one after another, each fit on all 12 threads).

**Measured on 30 Nov (under VTune; B1–B4 together, so each item is credited with the stages it acts on):** 1,706 s, 1.90×
faster than the Phase A run and 8.71× faster than the Python run. The repeat took 1,722 s.

| ID | Estimate | Measured |
|---|---|---|
| B1 | final fit 2,002 → ≈ 500 s; model stage ≈ 900–1,200 s | final SVC fit 1,616 → 443 s (3.65×); model stage 1,652 → 891 s (1.85×), now bound by the slowest SVC fold (852 s) |
| B2 | inference ≈ 300 → 150–200 s | 317 → 152 s (train 2.10×, test 2.00×); margin-rule moves halved |
| B3 | RFE 693 → ≈ 200–300 s | 695 → 159 s (4.38×) on 50,897 of 146,048 tiles; 181 of 250 features unchanged |
| B4 | peak memory 10.6 → ≈ 6 GB | feature files halved; file write / read 55 → 19 s; peak 8.7 → 7.3 GB, still in feature selection |
| Gate | F1 within ±0.01 of Phase A | PASS: CV −0.0008 (SVC) / +0.0011 (RF), hold-out +0.0067, in-sample +0.0078; 5,500 tiles (3.0 %) change label, 98.6 % of them to or from Background |

So the slowest SVC CV fold is now the critical path (half of the run), and B5 is the item for it. Extraction (26 %) comes
next, with A6. The four items were not run one at a time, so their separate effects on the labels are not known.
Details: [RESULTS_LOG.md](RESULTS_LOG.md#2026-11-30-phase-b-on-all-augmented-images-3236--1706-s-within-the-gate).

## 5. Phase C: stretch, and what the report needs

| ID | Change | Why |
|---|---|---|
| C1 | Port edge + shape to C++, inside the OpenMP loop | only if A6 leaves the serial step significant. Needs Canny and `findContours` matched within the parity tolerance |
| C2 | Faster loading: scikit-image's anti-aliased resize in C++, or more loader threads | after A6 the loaders limit extraction at about 0.13 s per image (0.26 s of CPU per image on 2 threads) |
| C3 = E6b | MPI task farm over the training tasks (model × fold) | the natural MPI use now that training dominates. On one laptop expect about the A2 time; it shows the distributed-memory model (W9–10) |
| **C4 = E7** | **Strong scaling** of what is parallel now: OpenMP `n_threads` 1…12 (extraction, 100 images), inference workers 1…12, CV workers 1…5 | cheap, and it gives the report its speedup, efficiency and Karp–Flatt curves and the P-/E-core knee (W12) |

## 6. Measurement protocol

* **Reference for the bit-identical checks:** run `20261128-193125-run-all-318c09`: CV 0.9623962442840426 (SVC) / 0.923673856428303 (RF),
  hold-out F1 0.9692055181930496, SVC support vectors [6884, 2286, 5641, 4545], `group_03_output.csv` MD5 `b20f54501a88e2ea535daf13f628d104`.
  Compare optimised runs with this run, not with the Python run: those two differ in 8 tiles ([RESULTS_LOG.md](RESULTS_LOG.md#2026-11-28-vtune-hotspots-on-all-augmented-images-python-vs-copenmp)).
* **Development loop:** `run-all -c configs/experiments/augmented_optimised.yaml --augmented --img 500`. Make one reference run of it
  before the first change. It is quick, but the SVC is a much smaller share at 500 images, so use it for correctness and the full set for timing.
* **Timing:** full runs **without** VTune. There is no unprofiled full run yet, so the first one is the reference (about 2 h).
  One change at a time; `preflight.py` clean; one run at a time on the laptop (rules in [HPC_TECHNIQUES_PLAN.md, section 7](HPC_TECHNIQUES_PLAN.md#7-rules-for-every-experiment)).
* **Commands.** The presets now include Phase A, so the reference ("before") run switches it off with overrides. Both runs
  write to the same folders, so copy `results\augmented_optimised\augmented_<size>\` away after the first one:

  ```powershell
  $PY = ".\.venv\Scripts\python.exe"
  $OFF = "-o","training.schedule=sequential","-o","training.models.svc.cv_probability=true","-o","training.models.svc.final_cache_size=null","-o","inference.n_jobs=null","-o","marker.n_jobs=null","-o","features.opencv_threads=null"
  & $PY -m cricket_detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img 500 @OFF   # before
  & $PY -m cricket_detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img 500        # after: Phase A
  & $PY tools/profiling/extraction_split.py --images 25                                                         # A6: thread split
  ```

  Then compare `group_03_output.csv` (`fc.exe /b before.csv after.csv`) and the CV scores in the two `run.json` files.
  Use `--img all` for the timing runs.
* **Optional before-evidence for the slides:** VTune of `train` and `predict` on their own with `-data-limit=0`
  ([step 5a.4](05a_vtune.md#profile-the-stages-the-full-run-missed)). It shows the libsvm kernel hotspots that the full-run profile missed.
* **Phase B commands.** Each item changes the results, so check every run against the Phase A run of the same size:

  ```powershell
  $PY = ".\.venv\Scripts\python.exe"
  & $PY -m cricket_detector run-all -c configs/experiments/smoke_phase_b.yaml                                  # functional check, smoke size
  & $PY -m cricket_detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img 500    # Phase A reference at 500
  & $PY -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml --augmented --img 500      # all of B1-B4
  & $PY tools/analysis/quality_gate.py --reference results/augmented_optimised/augmented_500 --candidate results/augmented_phase_b/augmented_500
  ```

  One item at a time: the preset with the others switched back, for example B1 only:
  `-o training.feature_selection.rfe_background_sample=null -o inference.label_from=predict -o storage.dtype=float64`.
  Then the full run (`--img all`, about 45–55 min with Phase A) and the gate against `results/augmented_optimised/augmented_all`.
* Record every result, including the ones that did not help, in [RESULTS_LOG.md](RESULTS_LOG.md).

## 7. Schedule (presentation Sun 6 Dec; code freeze Thu 3 Dec)

| Day | Work | Overnight |
|---|---|---|
| Sat 28 Nov | – | reference: unprofiled full optimised run (about 2 h) |
| Sun 29 Nov | reference at 500 images; **A1, A3, A5**; verify bit for bit at 500 | full run with A1 + A3 + A5 |
| Mon 30 Nov | **A2**, A4, A7; A6 micro-benchmark, then A6 if worthwhile | full run with Phase A |
| Tue 1 Dec | **B1** + B2 (gate), B3 at 500 images | full run with Phase B |
| Wed 2 Dec | C4 scaling sweeps; E5 vs E0 (controlled) | E5 full run |
| Thu 3 – Sat 5 Dec | code freeze, slides, rehearsal ([HPC_TECHNIQUES_PLAN.md, section 6](HPC_TECHNIQUES_PLAN.md#6-schedule-and-priorities)) | |

* **Done ahead of the schedule:** the full Phase A run, on the night of 28–29 Nov, and the full Phase B run on Mon 30 Nov
  (both under VTune). No smoke or 500-image Phase B run, and no one-item run, has been made yet.
* **Minimum, never cut:** A1 + A3 + one before/after pair of full unprofiled runs.
* **If behind, cut in this order:** C1–C3 → B5 → B4 → A7 → A4 → A6 → B3 → A2.
