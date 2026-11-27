None of the VTune commands have been run. VTune isn't installed on this laptop. The commands follow Intel's docs, so after installing, run vtune -help collect hotspots once to confirm the options for your version.

The steps in short

1. Install (once, as Administrator). Use VTune for Windows 2026.0 or newer, the first version that supports Python 3.13, and keep the sampling driver selected. Add ...\oneAPI\vtune\latest\bin64 to the PATH, then run           
   vtune-self-checker.bat. While Memory Integrity is on, expect software sampling to pass and driver-based sampling to fail.
2. Prepare. Put the machine in benchmark condition, create the session folder results\profiling\<date>-base\08_vtune\, and save the VTune version and the preflight output there. There are two workloads:
    - extract20: 20 images with the smoke config, writing to a scratch folder so the baseline features aren't touched. Every image is the same size, so 20 behave like 326.
    - train: at full size, because memory behaviour depends on the size of the feature matrix.
3. Part A, Memory Integrity stays on. This finds the slow functions, Python and native, and the CPU time per module:                                                                                                              
   vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_extract20" -- $PY -m cricket_detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling          
   vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_train" -- $PY -m cricket_detector train                                                                                                                        
   Then export a summary plus CSVs by function and by module. Copy the two run.json files into the session folder.
4. Part B, Memory Integrity off for this session only.
    - Turn it off under Windows Security → Device security → Core isolation, restart, check it's off, and run the self-checker again.
    - Run vtune -collect uarch-exploration on both workloads. This gives the compute- vs memory-bound split for P-cores and E-cores separately.
    - On train, VTune may stop collecting early when it hits its data limit. That's fine: the CSV read and RFE run first, so they're still covered.
5. Turn Memory Integrity back on, restart, and check it's running again.
6. Record the results. Add one line per stage to the bottleneck memo, take a GUI screenshot of the CPU breakdown for the slides, and add an entry to RESULTS_LOG.md.

The page also explains how to read each metric, what it means for this project's experiments, and fixes for common errors.

Two things to know before you start

- The venv's python.exe is only a launcher. It starts the real Python as a child process. VTune follows child processes, so your work shows up under the child python.exe and the launcher shows almost no CPU time.

────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
❯ 