# Report template: HPC Capstone, Group 03

> Follows the "Recommended Project Report Structure" of the submission guidelines (§3).
> Replace every `<…>` with measured values. Keep each claim traceable to a `run.json`, a row of
> `benchmarks.csv`, or a plot in `results/analysis/`. Target length 10–15 pages + appendix.

**Title:** Accelerating training of a hand-crafted-feature cricket object detector with HPC techniques
**Group:** 03 · **Members:** <names, roles M1–M4> · **Repository:** <URL> @ tag `v2.0-hpc`

---

## 1. Project objective

* Problem: tile-level detection (8×8 grid) of ball / bat / stump with hand-crafted features (Sem-1 project).
* Objective: reduce **time-to-solution** (raw images → trained model → predictions) using HPC techniques,
  **without** reducing model quality (weighted F1 within ±0.01).
* Research questions:
  1. Which stages dominate, and are they compute-, memory- or I/O-bound?
  2. How much speedup do data-layout, shared-memory and distributed-memory parallelism give on a 10-core laptop?
  3. Where and why does scaling stop (Amdahl, Karp–Flatt, hardware)?

## 2. Starting point / baseline

* System description and architecture diagram (`docs/architecture/diagrams/system_architecture.png`).
* What was refactored from the notebooks, and that features were verified identical (max diff ≈ 1e-16).
* Dataset: 326 labelled + 64 test images; 20,864 training tiles × 3,290 features.
* Baseline settings (Sem-1): serial extraction, CSV float64 storage, RFE forest on 1 core, RF/CV `n_jobs=-1`.
* **Baseline table** (median of 3, from `stage_breakdown.py`):

| Stage | Wall (s) | Share | CPU/wall | Bound (evidence) |
|---|---|---|---|---|
| extract.train | <> | <> | <> | <compute: 1 core at 100 %> |
| extract.train.write | <> | <> | <> | <I/O: text formatting> |
| … | | | | |
| **Total** | <> | 100 % | | |

* Baseline quality: hold-out weighted F1 <>, per-class recall <>.

## 3. Hardware specifications

Paste `results/system/system_info.md`. Add the vendor P/E core split, base/turbo clock, TDP,
power mode used, and whether the laptop was plugged in. Explain why the hardware matters for the results
(hybrid cores, 15 W limit, no CUDA GPU).

## 4. Approaches attempted

One sub-section per approach, in the same format each time:

### 4.x <E-id>: <title>
* **HPC concept:** <e.g. shared-memory data parallelism, OpenMP-style dynamic scheduling>
* **Hypothesis:** <what we expected and why, with the profiling evidence that motivated it>
* **Implementation:** <files/functions changed, config knob; short code excerpt>
* **Correctness:** <gate result>
* **Result:** <table / plot reference>
* **Interpretation:** <why it behaved this way; link to Amdahl / Karp–Flatt / hardware>
* **Status:** adopted / rejected (and why)

Suggested order: E1 (serial & data layout) → E2 (process pool) → E3/E4 (training threads) → E6 (MPI) → E8.
Include approaches that **did not help**. The guidelines reward documented attempts.

## 5. Performance analysis

### 5.1 Pre-analysis
Profiling evidence (cProfile top functions, py-spy flame graph, line profile, descriptor benchmark), resource
monitor timeline of the baseline (1 core busy), bound classification, **Amdahl ceiling** from
`amdahl_calculator.py` (f = <>, S_max = <>).

### 5.2 Methodology
Summarise [BENCHMARKING_METHODOLOGY.md](../hpc/BENCHMARKING_METHODOLOGY.md): controls, warm-up + 3 repeats,
median and spread, interleaving, correctness gate, formulas.

### 5.3 Post-modification performance
* Before/after stage table (E0 vs best configuration E5).
* Strong-scaling plot (speedup + efficiency) and weak-scaling plot; Karp–Flatt table.
* Memory: peak RSS before/after; float32 vs float64.
* Training knobs: E3a/E3b/E3d/E4 plots.

## 6. Results and observations

* Headline: end-to-end time <> → <> (<>× faster), F1 <> → <>.
* What gave the most and why; what gave nothing and why.
* Challenges: <Windows spawn and pickling, MS-MPI setup, thermal noise, nested parallelism, …>.
* Threats to validity: single machine, laptop thermals, small dataset, optimistic hold-out (inherited from Sem-1).

## 7. Conclusion

Outcomes, learnings (tie back to course concepts), and future work (multi-node MPI, GPU, leakage-free CV pipeline).

## Appendix

* A. Reproduction commands (one per experiment, from `tools/benchmarking/experiments.yaml`)
* B. Software versions (`requirements-lock.txt`), dataset manifest hash
* C. Full benchmark tables
