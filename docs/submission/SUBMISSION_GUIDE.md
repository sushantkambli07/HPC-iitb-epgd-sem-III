# Submission & evaluation alignment

Source: *HPC Capstone Project – Submission & Evaluation Guidelines* (course document). This page maps every
requirement to where it is met in this repository and what still has to be produced.

## 1. Deliverables

| Guideline deliverable | What we submit | Where / how | Due |
|---|---|---|---|
| **Project Report**: objective, hardware specs, approaches attempted, analysis, conclusions | PDF built from [REPORT_TEMPLATE.md](REPORT_TEMPLATE.md) | `report/` (or a shared doc), exported to PDF | After the presentation |
| **Project Codebase**: tools, scripts, code (Git repo or ZIP) | This repository at tag `v2.0-hpc` (or a ZIP of it without `data/raw`, `data/processed`, `artifacts`, `results`, `.venv`) | GitHub: `sushantkambli07/HPC-iitb-epgd-sem-III` | After the presentation |
| **Presentation (PPT)**: project, approach, analysis, key findings | 7-minute deck per [PRESENTATION_OUTLINE.md](PRESENTATION_OUTLINE.md) | PPTX/PDF | Live on **6 Dec 2026**; file may be submitted after |

### Codebase checklist (before tagging)

- [ ] `pytest` green; `ruff check src tests tools` clean
- [ ] `README.md` quick start works on a clean clone (try it on a second laptop)
- [ ] `requirements-lock.txt` regenerated from the final environment
- [ ] `data/manifest.json` and `data/annotations/` committed; **no images, CSV features, models or results committed**
- [ ] `tools/benchmarking/experiments.yaml` statuses updated (implemented items → `ready`)
- [ ] `docs/hpc/BASELINE_RESULTS.md` and a `docs/hpc/RESULTS.md` (final numbers) committed
- [ ] No secrets, no personal paths, no host names in committed files
- [ ] Repository visibility agreed with the instructors (public repos expose the code to everyone)
- [ ] ZIP alternative: `git archive --format zip -o group03_hpc.zip v2.0-hpc`

## 2. Marking scheme and what it means for us

| Component | Weight | Implication |
|---|---|---|
| Live presentation incl. **oral viva** | **60 %** | Every member must explain the whole pipeline, the bottleneck analysis and why each optimisation did or did not help. Rehearse with the viva bank below |
| Report + code | 40 % | Reproducibility (one command per experiment) and documented analysis count more than raw speed |

Evaluation considerations from the guidelines and how we address them:

| Guideline statement | Our response |
|---|---|
| "Thoroughness and depth of analysis rather than only absolute performance numbers" | Profiling evidence → hypothesis → change → measured result → explanation, for every approach, including failed ones |
| "Variations in hardware specifications across groups" are considered | `collect_system_info.py` table in the report; all claims are relative to our own baseline on the same machine; P/E-core architecture explained |
| "Clearly demonstrate the analysis performed, approaches attempted and improvements observed" | Experiment catalogue E0–E8, before/after stage tables, scaling plots, Karp–Flatt |

## 3. Report structure (guideline §3) → evidence in this repo

| Report section (guideline) | Content | Evidence / tool |
|---|---|---|
| **Project Objective** | Problem statement (Sem-1 detector), objective: reduce time-to-solution of training with HPC techniques while keeping F1 | README, [ARCHITECTURE.md](../architecture/ARCHITECTURE.md) |
| **Starting Point / Baseline** | Serial pipeline, Sem-1 settings, data, baseline timings per stage | [BASELINE_RESULTS.md](../hpc/BASELINE_RESULTS.md), `stage_breakdown.py`, system diagram |
| **Hardware Specifications** | CPU (P/E cores), RAM, OS, Python + library versions, BLAS, power plan | `tools/system/collect_system_info.py` → `system_info.md` |
| **Approaches Attempted** | E1–E8: concept, implementation, expected effect; include attempts that did not help | [HPC_IMPROVEMENTS.md](../hpc/HPC_IMPROVEMENTS.md), [HPC_ARCHITECTURE.md](../hpc/HPC_ARCHITECTURE.md) |
| **Performance Analysis**: pre-analysis, methodology, post-modification | Profiles (hotspots), bound classification, Amdahl ceiling; method; after-numbers | `tools/profiling/*`, `amdahl_calculator.py`, [BENCHMARKING_METHODOLOGY.md](../hpc/BENCHMARKING_METHODOLOGY.md), `scaling_analysis.py` |
| **Results and Observations** | Speedups, efficiency, memory, quality gate; challenges (Windows spawn, MPI setup, throttling) | `benchmarks.csv`, plots, `run.json` |
| **Conclusion** | What worked, what did not and why, learnings, future work | – |

## 4. Presentation logistics (guideline §5)

* Date: **6 December 2026**, slot assigned by the programme team. Slot swaps only for genuine constraints, with approval.
* 10 minutes total: **7 min presentation + 3 min Q&A / viva**. Plan **≈ 9 slides**, 45 s each.
* Bring: deck (PPTX + PDF backup), a pre-recorded 30 s demo clip (do not run the 10-minute pipeline live),
  and one slide with the hardware table.

## 5. Viva preparation bank (likely questions)

| Question | Key points of a good answer |
|---|---|
| Where does the time go in your pipeline, and how do you know? | Stage table from `run.json` + cProfile/py-spy evidence; extraction and RFE (serial compute), CSV I/O (CPU-bound serialization, not disk: CPU/wall ≈ 0.95), training (partly parallel) |
| Why processes and not threads for feature extraction? | Python GIL: descriptor code mixes Python and C, so threads serialise; processes have separate interpreters (spawn on Windows) |
| Why is your speedup not 12× on 12 logical CPUs? | Amdahl (serial I/O part), only 2 P-cores (+HT) and 8 slower E-cores, 15 W power limit, process start-up and pickling overhead, memory bandwidth; Karp–Flatt shows which |
| What is the difference between strong and weak scaling? Which did you do? | Fixed problem vs fixed work per worker; Amdahl vs Gustafson; show both plots |
| What does Karp–Flatt tell you? | Experimentally measured serial fraction; constant means a true serial part, growing means overhead |
| Why can't RFE iterations run in parallel? | Loop-carried dependency: iteration k uses the ranking of k−1. Parallelism is inside each forest (trees) |
| What is oversubscription and did you see it? | Outer CV processes × inner RF threads × BLAS threads > cores means context switching and cache thrashing; E4 heat map + thread counts |
| What did MPI add on a single laptop? | Same cores, so little speedup and extra communication; the value is the distributed-memory model (scatter/gather) that scales to multi-node; measured latency and bandwidth |
| How do you know the optimised version is still correct? | Correctness gate: identical features, F1 within ±0.01, same output grid |
| Why did CSV storage matter? | Text format/parse of ~68 M floats several times; binary float32 is ~5× smaller and loads without parsing (memory hierarchy / I/O bandwidth) |
| What would you do with a GPU or a cluster? | MPI multi-node extraction (embarrassingly parallel), GPU only for the dense parts; the data pipeline then becomes the bottleneck |
| How did you make results reproducible? | Frozen data + SHA-256 manifest, lock file, seeds, config snapshot in each `run.json`, repeats + median |
