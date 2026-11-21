# Project plan: 2 weeks to the presentation (6 Dec 2026)

Aligned with the *HPC Capstone Project – Submission & Evaluation Guidelines*:

* **Live presentation + oral viva: 6 December 2026**, 10 min per group (7 min talk + 3 min Q&A). Weight **60 %**.
* **Report + code: submitted after the presentation.** Weight **40 %**.
* The PPT may be submitted after the presentation.
* Evaluation rewards depth of analysis and documented attempts, not absolute numbers.

## Status at plan start (21 Nov 2026)

| Done | Evidence |
|---|---|
| Production refactor of the 9 notebooks, end-to-end CLI | `cricket-detector run-all` |
| Feature parity with Sem-1 verified | [NOTEBOOK_MIGRATION.md](../NOTEBOOK_MIGRATION.md) |
| Frozen dataset (326 + 64 images) + manifest | `verify-data` |
| Stage-level instrumentation (`run.json`) | `results/runs/` |
| First baseline run | [BASELINE_RESULTS.md](BASELINE_RESULTS.md) |
| HPC toolkit, docs, architecture diagrams | `tools/`, `docs/` |

The 2 weeks therefore go to **measurement, HPC changes and analysis**, not to setup.

## Team roles

Assign names in the first stand-up.

| Role | Owner | Owns |
|---|---|---|
| M1: Benchmark & analysis lead | _(assign)_ | E0 repeats, `run_benchmark.py` sweeps, scaling analysis, all plots, Karp–Flatt / Amdahl |
| M2: Feature-extraction lead | _(assign)_ | E1c, E1a, E2 (process-pool backend + scheduling study), correctness tests |
| M3: Training lead | _(assign)_ | E3a–E3d, E4, E3c code change, quality gate |
| M4: Distributed + integration lead | _(assign)_ | MS-MPI setup, E1b storage, E6a/E6b MPI, README/report assembly |

Everyone presents their own track (about 1.5 min each) and must be able to answer viva questions on the whole project.

## Day-by-day

| Day | Date | Focus | Tasks (owner) | Exit criterion |
|---|---|---|---|---|
| 0 | Sat 21–Sun 22 Nov | Onboarding | **All:** clone, `setup_env.ps1`, `prepare-data`, `verify-data`, smoke run, `collect_system_info.py` on each laptop | Every member runs `configs/smoke.yaml` successfully |
| 1 | Mon 23 Nov | Baseline E0 | **M1:** `run_benchmark.py --catalog E0` on the benchmark laptop (1 warm-up + 3). **All:** pick the benchmark machine, agree F1 tolerance (±0.01) | `benchmarks.csv` has E0 rows; stage-breakdown table |
| 2 | Tue 24 Nov | Profiling | **M1/M2:** `descriptor_benchmark.py`, `profile_cprofile.py` (extract 20 imgs), `profile_lines.py`. **M3:** py-spy on `train`, resource monitor on `train`. **M4:** `profile_memory.py` on `label` | 1-page bottleneck memo: compute / memory / I/O-bound per stage + Amdahl ceiling |
| 3 | Wed 25 Nov | Serial fixes + ready sweeps | **M2:** E1c (Gabor hoist, uint8 once) + E1a (float32 contiguous assembly) + tests. **M3:** run E3a, E3b, E3d sweeps (no code needed) | E1c/E1a pass the correctness gate; first training sweep results |
| 4 | Thu 26 Nov | Storage | **M4:** E1b binary storage (`.npy` + metadata). **M3:** E4 nested-parallelism sweep | E1 ablation table (one change at a time) |
| 5 | Fri 27 Nov | Shared-memory parallel | **M2:** E2 process-pool backend (`execution.backend=process`, workers, schedule, chunksize) + equality test. **M3:** E3c code (probability only on final refit) | Parallel features identical to serial |
| 6 | Sat 28 Nov | E2 study | **M1/M2:** sweep workers 1–12 × static/dynamic × chunksize; resource-monitor heat maps (P vs E cores) | Speedup / efficiency / Karp–Flatt for extraction |
| 7 | Sun 29 Nov | Checkpoint | **All:** best single-node configuration end-to-end (E5) vs E0; first slide skeleton; catch up | **Minimum met:** baseline + profiling + ≥ 2 measured optimisations + quality check |
| 8 | Mon 30 Nov | MPI extraction | **M4:** MS-MPI install, `mpi_hello.py`, E6a backend (`bcast` → cyclic slice → `gather`, `reduce(MAX/MIN)`) | `mpiexec -n {1,2,4,8}` features identical |
| 9 | Tue 1 Dec | MPI HP search | **M4/M3:** E6b (params × folds task list over ranks) vs `GridSearchCV(n_jobs)` | Same best params, timings compared |
| 10 | Wed 2 Dec | Scaling study | **M1:** E7 strong (326 imgs) + weak (32 imgs × p), process pool and MPI, overnight | Scaling plots + Karp–Flatt table |
| 11 | Thu 3 Dec | Freeze | **M3:** quality gate on every final config. **M4:** README/RUNBOOK update, tag `v2.0-hpc`. Optional E8 | Code freeze |
| 12 | Fri 4 Dec | Slides | **All:** 7-minute deck ([PRESENTATION_OUTLINE.md](../submission/PRESENTATION_OUTLINE.md)); viva Q&A bank | Deck v1 |
| 13 | Sat 5 Dec | Rehearsal | Two timed run-throughs (7:00 + 3:00 viva drill); backup demo video | Deck final |
| 14 | **Sun 6 Dec** | **Presentation** | Present; note the evaluators' questions for the report | – |
| +1…+7 | 7–13 Dec (or as announced) | Report + code | Report from [REPORT_TEMPLATE.md](../submission/REPORT_TEMPLATE.md); push tag / ZIP; submit PPT | Submitted |

**If behind, cut in this order:** E8 → E6b → E4 (keep 2 points) → weak scaling. The minimum is never cut:
E0 + profiling + E1 + E2 + E3a/E3b + quality gate.

## Risks

| Risk | Mitigation |
|---|---|
| MS-MPI install fails on Windows | WSL2 + OpenMPI ([tools/mpi/README.md](../../tools/mpi/README.md)); MPI is in week 2 so week 1 does not depend on it |
| Laptop noise / thermal throttling | Plugged in, repeats, interleaving, report spread |
| Optimisation gives no speedup | A measured and explained negative result is valid and is good viva material |
| Members' laptops differ | One benchmark machine for reported numbers; others for development only |
| scikit-learn deprecation (`SVC(probability=True)` removed in 1.11) | Dependency capped `<1.11`; lock file |
| Running out of time before 6 Dec | Report and code are due after the talk; prioritise slides and analysis for the talk |
