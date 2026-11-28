# 3. Profiling: tools, findings, and honest measurement

Sources: Profilers deck, Week 5 "Measuring" segment, [PROFILING_RESULTS.md](../hpc/PROFILING_RESULTS.md),
[PROFILING_RUNBOOK.md](../hpc/PROFILING_RUNBOOK.md).

---

## 3.1 Profiler types

### Q: What kinds of profiler are there?
**Answer:**

| Type | How it works | Overhead | Good for | Our tool |
|---|---|---|---|---|
| **Sampling** | interrupts at a fixed rate and records the call stack | low (~1–5 %) | first hotspot search; safe on real runs | **py-spy** (also sees worker processes) |
| **Instrumentation** | adds probes at every function entry/exit (or line) | high (2–20×) | exact call counts; small, targeted code | **cProfile**, **line_profiler** |
| **Hardware counters** | reads the CPU's performance monitoring unit (PMU) | near zero | *why* it is slow: IPC, cache misses, branch misses | **AMD uProf** |
| Timers | wall and CPU time per stage | ≈ 0 | time-to-solution, Amdahl shares | built-in `run.json` |

These are the Python and AMD equivalents of the tools in the lectures. gprof and Callgrind are instrumentation; perf and
VTune Hotspots are sampling; VTune Microarchitecture and Nsight Compute are counters.

### Q: Why did you use several profilers instead of one?
**Answer:** No single tool covers everything (Profilers deck, "common mistakes"). We worked **top-down**, from cheap and
coarse to expensive and detailed:
1. **Stage timers**: which stage, and is it using several cores?
2. **py-spy**: which functions, including the worker processes?
3. **cProfile**: how many calls?
4. **line_profiler**: which line inside a descriptor?
5. **uProf**: is it compute- or memory-bound?

Each tool answers one question. `tools/profiling/profile_run_all.py` runs each one **separately** on the same
pipeline, never stacked, because each profiler distorts the others.

---

## 3.2 What each tool showed

### Q: What did the stage timers show?
**Answer:**
- RFE was 34.5 %, extraction 32 % and CSV I/O 23.9 % of 509.8 s.
- CPU/wall ≈ 1.0 for RFE, CSV and inference: one busy core.
- CPU/wall 1.5 for extraction, because OpenCV uses some internal threads.

The resource monitor showed only **1.41 of 12** logical CPUs busy on average. The machine was mostly idle.

### Q: What did py-spy show?
**Answer:**
- **Extraction (20 images):** `local_binary_pattern` 18 % self time, CSV writing ≈ 19 %, start-up imports 12 %, HSV
  11 %, HOG 10 %, Gabor 8.5 %.
- **Training:** tree building (`BaseDecisionTree._fit`) **80.6 %** of samples, and `f_classif` (SelectKBest) only
  **0.2 %**. So the training time is trees, and a distributed ANOVA would only be a demonstration, not a speed-up.

### Q: What did cProfile show, and was it right?
**Answer:** 51,411 `astype` calls taking 1.53 s in 20 images. That looked like a descriptor problem, but after tracing
the callers, **98 % came from pandas CSV formatting**. So it was more evidence for S4, not a descriptor issue.

cProfile also **distorted** one result: matplotlib text layout was 10.8 % of cProfile time but only 1.1 % in py-spy, and
invisible in the stage timers. Instrumentation inflates functions with many tiny calls. Our rule: **confirm every
cProfile finding with a sampling profiler.**

### Q: What did line_profiler show?
**Answer:**
- **LBP:** 85 % of its time is the one `local_binary_pattern` library call.
- **Gabor:** 65 % is `cv2.filter2D`. Building the kernels is only **4.7 %**.
- **HSV:** 51 % is `rgb2hsv`.

So the redundant work we planned to remove in S1 (≈ 200,000 identical Gabor kernels per run) was real but **cheap**.
We downgraded S1's expected gain to below 5 %. We kept it because it is clean and bit-identical, but promised nothing.

### Q: What did the hardware counters show?
**Answer:** IPC **2.80** and L1D miss **2.5 %** for the whole extraction process. LBP ran at IPC 4.3 from L1, and the
interpreter took 26 % of the cycles. So one worker is **compute-bound**, which is the evidence for P1 (more cores) and
against S2 (cache locality). HOG binning has 8 % branch mispredictions, but HOG is a small share.

### Q: Any practical problems with the profilers?
**Answer:** Yes, on Windows. `.venv\Scripts\python.exe` is only a **launcher** that starts the real interpreter as a
child process. uProf aimed at the launcher sampled a waiting process: 30 samples, all in `ntdll`. The fix was to profile
the base interpreter, with the venv activated through the `__PYVENV_LAUNCHER__` variable. `profile_run_all.py` now
does that automatically.

---

## 3.3 From profile to plan

### Q: Give an example of profiling changing your plan.
**Answer:**

| Item | Before profiling | After profiling |
|---|---|---|
| S1 hoisting | 10–20 % of extraction | < 5 %: the kernels are cheap, the time is inside library calls |
| S2 locality | moderate | small: L1D miss 2.5 % |
| P1 process pool | main lever | confirmed: compute-bound, coarse-grained |
| P4 parallel RFE | main lever | confirmed: 172 s on one core, all tree building |
| S4 binary storage | big | confirmed: ≈ 19–24 % is text formatting |
| S5 lazy imports | not in the plan | **new**: 1.8 s per process, 27 % of samples |
| Parallel speed-up | 5× | **3.5×**: the GEMM roof scaled only 2.7× on 12 threads |

### Q: How do you link a profile *after* a change to the change?
**Answer:** Profile → change one thing → re-profile with the **same tool, same data**. Each item has a "number that should
move" (HPC_CONCEPTS_IN_CODE.md §3):
- **P4:** py-spy's `_fit` frames should spread over 6 threads, and `train.selection` should be ≈ 3.5–4× shorter.
- **S4:** the "Feature storage I/O" group should drop to almost zero, and `to_csv`/`read_csv` should vanish from the
  flame graph.
- **P3:** `worker_cv2_threads` should be `[1]`, and the peak thread count should fall from **173**.

### Q: Which new measurements did you add to the code for this?
**Answer:** `run.json` now records:
- for extraction: `workers_used`, `busy_s_per_image` and `imbalance_max_over_mean` (load balance and stragglers);
- for the pool: `pool_start_s` (the measured c(p)), `worker_heavy_modules` (must be empty) and `worker_cv2_threads`;
- for MPI: `t_compute_max_s`, `t_compute_min_s` and `t_gather_s`.

These turn course concepts into numbers in every run.

---

## 3.4 Timing correctly and honest numbers

### Q: How do you time correctly?
**Answer:** Week 5's rules, applied to a CPU:
- **warm up** first: caches, imports and turbo state;
- **repeat**: 1 warm-up plus 3 measured runs, and report the **median** and the spread;
- don't time under a profiler;
- **fix the conditions**: power mode, AC power, background programs;
- **interleave** before and after runs in one session.

`tools/benchmarking/run_benchmark.py` does this. `time.perf_counter` gives wall time and `process_time` gives CPU time.

### Q: Why do you insist on repeats? Show me the evidence.
**Answer:** The same code on the same data gave **510 s, 698 s and 748 s**, a 47 % spread with identical F1. Every stage
moved by about the same factor, compute and I/O alike, so it was the **machine** that was slower (power plan,
temperature, background load), not the code. A 47 % noise band is bigger than several of our planned gains. The course
rule: if two configurations differ by less than the run-to-run spread, you have not shown a difference.

### Q: Do profilers change what they measure?
**Answer:** Yes: the observer effect. Instrumentation adds overhead per call (the cProfile matplotlib example above);
sampling adds a little; counters almost nothing. So we quote **times only from the plain monitor run**, and use the
profilers to explain *where* the time goes.

### Q: Does your new live progress line affect the measurements?
**Answer:** No. It is one daemon thread in the main process that redraws one terminal line every 0.2 s. It is never
written into `run.json` or the logs, and it switches itself off when output goes to a file.
