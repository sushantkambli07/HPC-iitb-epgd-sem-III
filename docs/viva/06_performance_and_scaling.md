# 6. Performance models and scaling (Week 5, Week 2 parallel concepts)

The formulas are in the plan's Appendix A. Here each law is applied to our own numbers. Examiners like answers that
**predict first and compare with the measurement afterwards**.

---

## 6.1 Speed-up and efficiency

### Q: Define speed-up and efficiency.
**Answer:** `S(p) = T(1) / T(p)` and `E(p) = S(p) / p`. E = 1 is linear (ideal); E > 1 is superlinear, usually a cache
effect or a weak baseline. `p · T(p)` is the core-time you pay for, so efficiency is the fraction of it that did useful
work. T(1) should be the **best serial** code, not the parallel code run with one worker.

**In our project:** extraction gave 3.56× on 6 workers (E = 59 %) and RFE 3.97× (E = 66 %). Our "before" is the original
serial code (B0), and the plan also defines **B1**, the lean serial code, as the fair T(1) for the parallel items.

### Q: Why report efficiency and not only speed-up?
**Answer:** "32× on 64 GPUs" sounds good, but it is 50 % efficiency: half the allocation was wasted. Speed-up alone hides
that. We also always give absolute seconds, because a speed-up over a slow baseline is easy to fake (Week 5, "how to fool
the masses").

---

## 6.2 Amdahl's law

### Q: State Amdahl's law and apply it to your project.
**Answer:** With a serial fraction s, `S(p) = 1 / (s + (1 − s) / p)`, and the ceiling as p → ∞ is `1 / s`. The problem
size is fixed, so it is the law of **strong scaling**.

**In our project** (baseline shares, original data):

| What is parallelised | parallel fraction | Ceiling | At p = 6 |
|---|---:|---:|---:|
| extraction only | 0.32 | **1.47×** | 1.36× |
| extraction + RFE | 0.665 | 2.98× | 2.24× |
| extraction + RFE + CV | 0.726 | 3.65× | 2.53× |
| after removing CSV I/O first | ≈ 0.94 | ≈ 17× (of the new total) | ≈ 6× vs the old 510 s |

So the **order** of the work came from Amdahl: remove the serial I/O first, then parallelise both big stages.

### Q: Did the measurement confirm the Amdahl argument?
**Answer:** Yes. On the 80-image subset, S4 alone removed 36.5 s of serial time out of 153 s (24 %). Without it, the
6 workers could never have given more than about 1 / 0.24 ≈ 4× even with infinite cores. With S4, P1 and P4 together the
whole run went 153 s → 39 s = 3.9×.

### Q: What is "Amdahl with overhead", and where is your overhead?
**Answer:** `T(p) = T₁ (s + (1 − s) / p) + c(p)`. A cost c(p) that grows with p (start-up, communication,
synchronisation) means there is an **optimal p**, and beyond it adding workers makes the run slower.

**In our project:** c(p) is mainly the **worker start-up**. With Windows `spawn`, each worker re-imports Python
libraries, ≈ 1.8 s each in the baseline. S5 (lazy imports plus one persistent pool) brought the pool start to **0.70 s**
for 6 workers. The run records it as the `extract.pool_start` stage, so c(p) is measured, not guessed. The `S5` sweep
measures it as a function of p.

### Q: What is still serial in your pipeline after the optimisations?
**Answer:**
- Label merge, SMOTE, scaling, PCA, the evaluation figures and overlays: small.
- **The final SVC fit.** Its `probability=True` runs an internal 5-fold calibration on one core.

On the original data that is small. On the augmented data the plan predicts it becomes ≈ **28 %** of the optimised run,
the next Amdahl wall. We deliberately did not replace it with a parallel `CalibratedClassifierCV`: that is a different
Platt calibration, which changes the probabilities, and through the margin rule it changes labels.

---

## 6.3 Gustafson's law, strong and weak scaling

### Q: State Gustafson's law. How does it differ from Amdahl?
**Answer:** `S(p) = p − s (p − 1)`. Here the time is fixed and the problem grows with the machine, so the serial part's
share shrinks. It is the law of **weak scaling**. Amdahl asks "how much faster can I solve *this* problem?"; Gustafson
asks "how much bigger a problem can I solve in the same time?" They do not contradict each other: they answer different
questions, and the `s` in each formula means something different.

### Q: Strong vs weak scaling: which did you do?
**Answer:**
- **Strong scaling** (fixed total work, more workers) is what P1 and P4 measure: the same image set, p = 1 … 12 (study
  A1). Its efficiency is `T(1) / (p · T(p))`.
- **Weak scaling** (fixed work per worker, the problem grows with p) is planned as study A2: 32 images per worker, so
  `train_subset = 32 · p`. Its efficiency is `T(1, N) / T(p, p · N)`. **Not yet run.**

When we quote a speed-up we always say which kind it is.

### Q: What does the augmented dataset show, if it is not weak scaling?
**Answer:** It is a **problem-size study** (A7): the same code with 7× the data. Stages grew at different rates:

| Group | Original (s) | Augmented (s) | Growth | Expected from the algorithm |
|---|---:|---:|---:|---|
| SVC (CV + fit + inference) | ≈ 35 | 3,831 | 110× | n² … n³ for libsvm SMO |
| Extraction | 163 | 3,234 | 20× | linear in images: 7.3× |
| RFE | 176 | 2,687 | 15× | trees ≈ n log n |
| CSV I/O | 122 | 1,943 | 16× | linear in rows |

The augmented run also ran at about half speed (power and thermal state: CPU-seconds per image 1.26 against 0.645), so
dividing by ≈ 2 gives the algorithmic growth. The lesson: the SVC grows super-linearly and **becomes the largest group
(32 %)**. A plan tuned only on the small data would optimise the wrong thing at scale. That is why P5, S6 and I1 moved up
in priority.

---

## 6.4 Karp–Flatt and the Universal Scalability Law

### Q: What is the Karp–Flatt metric? Compute it for your result.
**Answer:** The experimentally determined serial fraction: `e(p) = (1/S − 1/p) / (1 − 1/p)`.
- If e is **constant** as p grows, the limit is real serial code.
- If e **rises** with p, an overhead is growing with p: communication, contention, power.

**Our numbers at p = 6:**
- extraction: `(1/3.56 − 1/6) / (5/6)` = **0.14**;
- RFE: `(1/3.97 − 1/6) / (5/6)` = **0.10**.

That looks like 10–14 % serial code, but the extraction loop has almost no serial code. The per-image **busy time**
explains it: each image cost **0.96 s** of CPU in parallel against **0.60 s** alone (×1.6). The laptop cannot run 6 cores
at full clock (power limit, shared L3). Corrected for that, 3.56 × 1.6 ≈ 5.7 of 6, about 95 % efficiency. So
Karp–Flatt's "serial fraction" here is really **frequency loss**. We could only tell the two apart because we measured
the busy time per image.

### Q: What is the Universal Scalability Law?
**Answer:** `C(p) = p / (1 + σ (p − 1) + κ p (p − 1))`.
- σ is **contention**: Amdahl-like serialisation.
- κ is **coherency**: a pairwise exchange cost that makes throughput *fall* beyond a peak at `p* = √((1 − σ) / κ)`.

You fit σ and κ to a few measurements and extrapolate. Study A3 fits it to the P1 sweep (p = 1 … 12). We expect a flat
or falling curve beyond p = 6 because of SMT and shared L3. **Not yet run**; `tools/analysis/scaling_analysis.py` does
the fit.

### Q: Why should scaling flatten between 6 and 12 workers on your laptop?
**Answer:** SMT. The 7th–12th workers share execution units with the first six. The GEMM roof showed it: 12 threads =
2.7× one thread. On top of that, each image's ≈ 15 MB working set is about the size of the whole 16 MB L3, so more
workers compete for the cache. The plan predicts that time per image **rises** with p, which the parallel uProf run
would confirm or refute.

---

## 6.5 Load imbalance and stragglers

### Q: How did you measure load imbalance?
**Answer:** Each worker reports its busy time per task. The run records `imbalance_max_over_mean` = max ÷ mean of the
worker busy times. It was **1.04** for the 80-image train split, which is well balanced. For the 16-image test split it
was **1.38**: only 8 tasks for 6 workers (granularity), so its speed-up was only 2.8×. In MPI it is
`imbalance_max_over_min` from `Reduce(MAX)` and `Reduce(MIN)`.

### Q: What is a straggler, and why does the slowest worker matter?
**Answer:** In a synchronised step the whole team waits for the slowest member. One slow core, a throttled CPU or one
expensive image sets the finish time. Dynamic scheduling reduces it, because the idle workers take the remaining tasks.

---

## 6.6 Predicted vs measured: the summary table

| Prediction (made before the change) | Measured | Verdict |
|---|---|---|
| Extraction alone ≤ 1.47× end-to-end (Amdahl) | S4 had to come first; whole run 3.9× only with S4 + P1 + P4 | confirmed |
| Parallel stages ≈ 3.5× on 6 cores (GEMM roof 2.7×) | extraction 3.56×, RFE 3.97× | confirmed |
| End-to-end ≈ 3.8× (range 3–5×) | 3.9× (subset, single run) | confirmed, indicative |
| S1 < 5 % (line_profiler) | small; bit-identical | consistent |
| S2 < 5 % (L1D miss 2.5 %) | to quantify with `--catalog S2` | open |
| SVC grows super-linearly with data | 110× for 7× data | confirmed |
| Communication negligible for image tasks (0.3 %) | imbalance 1.04, no message bottleneck seen | consistent |
| Dynamic beats static on mixed cores | P1 sweep not yet run | open |
| Without P3, parallel runs get slower | 173 threads seen; P3 sweep not yet run | open |

The guidelines reward exactly this kind of table: a falsifiable prediction, a measurement, and an explanation of every
gap.
