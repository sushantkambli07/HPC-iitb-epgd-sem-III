# Intel VTune: the steps in short (augmented images)

This is the short version. For the full procedure, how to read each metric, what it means for this project's experiments and fixes
for common errors, see [runbook/05a_vtune.md](../runbook/05a_vtune.md).

**Status (30 Nov 2026):** the small workloads below (`aug_extract25`, `aug_train500`) have not been run yet. Hotspots of the
**full** augmented run were collected for the Python and the optimised C++/OpenMP pipeline (28 Nov), for the optimised
pipeline with Phase A (29 Nov), and with Phase B (30 Nov). All of them stopped at VTune's default 1,000 MB data limit, so they
cover extraction (and RFE for the optimised runs) but not the SVC or predict stages. The C++ runs always stop as training
starts, however short the earlier stages are, because the limit fills with main-thread data, not with time
([why](../runbook/05a_vtune.md#the-phase-b-run-of-30-nov-2026)). To see the SVC, add `-data-limit=0` or profile `train` on its own. Results:
[runbook/RESULTS_LOG.md](../runbook/RESULTS_LOG.md#2026-11-28-vtune-hotspots-on-all-augmented-images-python-vs-copenmp),
[the Phase A entry](../runbook/RESULTS_LOG.md#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results) and
[the Phase B entry](../runbook/RESULTS_LOG.md#2026-11-30-phase-b-on-all-augmented-images-3236--1706-s-within-the-gate).
The commands follow Intel's docs. After installing, run `vtune -help collect hotspots` once to confirm the options for your version.

## The steps

1. **Install (once, as Administrator).** Use VTune for Windows 2026.0 or newer, the first version that supports Python 3.13, and keep the
   sampling driver selected. Add `...\oneAPI\vtune\latest\bin64` to the PATH, then run `vtune-self-checker.bat`. While Memory Integrity is on,
   expect software sampling to pass and driver-based sampling to fail.
2. **Prepare.** Put the machine in benchmark condition, create the session folder `results\profiling\<date>-aug\08_vtune\`, and save the VTune
   version and the preflight output there. Then run the reference workload once **without** VTune. It writes the features `aug_train500` reads,
   and gives the unprofiled time that `final/RESULTS.md` uses for the overhead:
   ```powershell
   cricket-detector run-all --augmented --img 500      # 399 + 101 augmented images, ≈ 15–20 min
   cricket-detector extract --augmented --img 25       # ≈ 20 s
   ```
   The two workloads:
   - `aug_extract25`: 20 + 5 augmented images. Every image is 800 × 600 with 64 tiles, so 25 images show the same per-image hotspots as all 2,858.
   - `aug_train500`: 399 training images (25,536 tiles, 1.2× the default set), because memory behaviour depends on the size of the feature matrix.

   Each size writes only to its own folders (`data/processed/augmented_25`, `.../augmented_500`), so the baseline features are never touched.
3. **Part A, Memory Integrity stays on.** This finds the slow functions, Python and native, and the CPU time per module:
   ```powershell
   vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_aug_extract25" -- $PY -m cricket_detector extract --augmented --img 25 --profiler vtune
   vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_aug_train500"  -- $PY -m cricket_detector train --augmented --img 500 --profiler vtune
   ```
   Then export a summary plus CSVs by function and by module. `--profiler vtune` labels both runs: they appear in the *Profiled runs* table of
   [`final/RESULTS.md`](RESULTS.md) with their overhead. Nothing needs to be copied by hand.
4. **Part B, Memory Integrity off for this session only.**
   - Turn it off under Windows Security → Device security → Core isolation, restart, check it's off, and run the self-checker again.
   - Run `vtune -collect uarch-exploration` on both workloads (same commands, result folders `ue_aug_extract25` and `ue_aug_train500`). This gives
     the compute- vs memory-bound split for P-cores and E-cores separately.
   - On `train`, VTune may stop collecting early when it hits its data limit. That's fine: the CSV read and RFE run first, so they're still covered.
5. **Turn Memory Integrity back on**, restart, and check it's running again.
6. **Record the results.** Add one line per stage to the bottleneck memo. Write the compute- vs memory-bound conclusion into section 6
   (*Learnings*) of [`final/RESULTS.md`](RESULTS.md), which is kept when the file is rebuilt. Take a GUI screenshot of the CPU breakdown for
   the slides, and add an entry to `runbook/RESULTS_LOG.md` (VTune version, Memory Integrity state).

## Two things to know before you start

- **The venv's `python.exe` is only a launcher.** It starts the real Python as a child process. VTune follows child processes, so your work
  shows up under the child `python.exe`, and the launcher shows almost no CPU time.
- **Run one profile at a time.** A VTune collection next to a py-spy run, a benchmark or another pipeline run distorts both.
