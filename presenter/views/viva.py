import random

import streamlit as st

from showcase import ui

FILE = "views/viva.py"

# Curated from the run ledger, final/PERFORMANCE_REPORT.md, final/RESULTS.md and runbook/RESULTS_LOG.md (30 Nov 2026).
QA: dict[str, list[tuple[str, str, str]]] = {
    "The headline": [
        ("What exactly is the result?",
         "One full run on all 2,858 augmented images (2,282 train + 576 test) went from **14,862 s (4.13 h)** in the "
         "Python baseline to **1,706 s (28 min)** in Phase B: **8.71×**, −88.5 % wall time. The median of the four "
         "Phase B runs (1,745 s) still gives **8.52×**. Hold-out F1 0.9692 → 0.9759, inside the ±0.01 gate.",
         "Executive summary"),
        ("How much should we trust the timings?",
         "They are single runs, all four under the VTune profiler, on a laptop. They compare with each other, not "
         "with unprofiled runs. Unchanged stages vary by up to ≈ 20 % between runs, and one Phase A rerun took 2× as "
         "long on battery. Speedups of 2× per step are far above that noise; small ones are not claimed. Controlled "
         "repeats without VTune (1 warm-up + 3, median) are the next step.",
         "Efficiency & variance"),
        ("Why 8.7× and not 12× with 12 logical CPUs?",
         "The i7 has 2 P-cores (4 threads) and 8 E-cores sharing a 15 W budget: worth about 6–7 P-cores, not 12. "
         "Parallel parts reached ≈ 6× each, at that ceiling. Serial work (one SVC fold, the edge + shape step) and "
         "spin-waiting take the rest. The bigger ratios (file I/O 84×, RFE 23×) came from removing work.",
         "The laptop"),
        ("Did the model change?",
         "Not the method: same descriptors, same selector → RFE → rebalancing → scaler → PCA → SVC/RandomForest chain "
         "and hyper-parameters. Step 1 and Phase A give the same answers (Phase A bit for bit). Phase B changed how "
         "probabilities are calibrated, which background tiles RFE sees and that labels come from the probabilities; "
         "every score stayed within ±0.01, and 181 of 250 selected features are the same.",
         "Correctness & quality"),
    ],
    "Method": [
        ("How did you decide what to optimise first?",
         "Measure, then let Amdahl choose. The baseline was spread over four parts (model 38 %, RFE 24 %, extraction "
         "20 %, CSV 11 %), all on one core, so no single fix could be enough. We attacked the serial parts with the "
         "biggest share first, and after each step the run ledger showed the new critical path: extraction and RFE, "
         "then the SVC folds, then one final fit, now one CV fold.",
         "Where the time went"),
        ("How did you prove the answers did not change?",
         "A bar chosen before each change: numerical parity (C++ features within a relative 1e-9 of Python) for Step 1; "
         "bit-identical outputs (same scores to every digit, same 19,356 support vectors, same output-file MD5, a test "
         "per switch) for Phase A; a ±0.01 quality gate on CV, hold-out and in-sample F1 for Phase B, checked by "
         "tools/analysis/quality_gate.py.",
         "Measurement method"),
        ("Why is the hold-out F1 optimistic?",
         "Feature selection, SMOTE and PCA are fitted before the hold-out split, exactly as in Semester 1, and "
         "augmented copies of one photo are correlated while the split is per tile. We kept it on purpose so every "
         "run is comparable with the baseline; it is documented in docs/NOTEBOOK_MIGRATION.md.",
         "Correctness & quality"),
        ("Which profilers did you use, and what did each tell you?",
         "A descriptor micro-benchmark (which descriptor costs most), cProfile and line_profiler (which functions and "
         "lines: Gabor kernel building was only 4.5 %, so we did not optimise it), py-spy (flame graphs with native "
         "frames), tracemalloc (memory), and VTune Hotspots (CPU by thread and library: OpenCV's idle pool spinning, "
         "then OpenMP workers waiting). We also measured their cost: cProfile ×1.07, tracemalloc ×3.46.",
         "Profiler evidence"),
    ],
    "The techniques": [
        ("Why write C++ instead of running Python extraction in parallel processes?",
         "The C++ library does two things at once: it runs the 64 tiles of an image on OpenMP threads that share "
         "memory (ctypes releases the GIL, nothing is copied between processes), and it makes the kernels themselves "
         "cheaper (Gabor via FFT 22.6 → 2.5 ms per tile, LBP lookup tables, nth_element statistics). Two prefetch "
         "threads overlap image decoding. Extraction went 2,898 → 493 s (5.88×) with features equal to 1e-9.",
         "Step 1 · C++, I/O & RFE"),
        ("RFE is iterative: how did you parallelise it?",
         "Its 13 rounds cannot run in parallel: each needs the previous round's ranking (a loop-carried dependency). "
         "Inside each round the forest's 50 trees are independent, so the forest got every core: 8.9 CPUs busy, "
         "3,630 → 693 s, the same 250 features. Phase B then ran RFE on all object tiles plus 35,000 background "
         "tiles: 159 s.",
         "Step 1 · C++, I/O & RFE"),
        ("What was the single biggest insight?",
         "A1: probability=True makes libsvm run its own internal 5-fold cross-validation in every fit, just to "
         "calibrate probabilities, and the CV score never uses them. Switching it off inside the folds made each "
         "fold 3.2× cheaper with bit-identical scores. Removing unused work beat adding workers.",
         "Step 2 · Phase A"),
        ("What does B1 do, exactly?",
         "The final SVC needs probabilities; libsvm gets them by five extra internal fits. We already run five CV "
         "folds, so each fold returns its one-vs-one decision values and we fit libsvm's own pairwise Platt sigmoids "
         "on them (our version matches libsvm's to 4 × 10⁻¹⁶ on the same inputs). The final fit is then one plain fit: "
         "1,616 → 443 s. A first version with one sigmoid per class moved probabilities by up to 0.45 and was dropped.",
         "Step 3 · Phase B"),
        ("Isn't sampling the background in RFE (B3) cutting corners?",
         "Every object tile is kept; only background tiles are sampled (35,000 of 130,151). It uses 35 % of the rows "
         "for 23 % of the time because tree cost grows faster than the rows. 181 of the 250 selected features stay "
         "the same, all scores are within the gate and the hold-out F1 rose.",
         "Step 3 · Phase B"),
        ("Why did CSV cost so much? Isn't that just the disk?",
         "No: the CSV files were written at 13–16 MB/s on a disk that writes ≈ 400 MB/s. The cost was turning 600 "
         "million floats into text on one core, and it filled the disk twice (18.4 GB). Binary .npz: 1,637 → 42 s; "
         "float32 later: 19 s, 84× in total.",
         "Step 1 · C++, I/O & RFE"),
    ],
    "Threads, spin and the hardware": [
        ("What is 'spin' and why does it matter?",
         "Threads that wait for work by busy-looping instead of sleeping. They use CPU time but do nothing useful. "
         "In the Python run 19 % of the CPU time was OpenCV's idle pool spinning; after C++ the 9 OpenMP workers spin "
         "59 % of their time, waiting for the serial edge + shape step on the main thread.",
         "VTune deep dive"),
        ("Why did spin move instead of disappearing?",
         "Making OpenCV serial (A5) removed ≈ 900 s of its pool's spin, but OpenMP's spin doubled (804 → 1,711 s): "
         "the waiting moved from one pool to the other, because the cause, a serial step between parallel regions, "
         "was still there. The fix is to remove that step (A6, built and still to be measured), not to tune the pools.",
         "VTune deep dive"),
        ("Is the OpenMP loop well balanced?",
         "Yes: with schedule(dynamic, 1) over the 64 tiles the nine workers used 214–242 s of CPU each in VTune. "
         "Dynamic scheduling matters here because P-cores and E-cores run at different speeds.",
         "Step 1 · C++, I/O & RFE"),
        ("Why not use the GPU?",
         "The laptop has only an integrated Iris Xe GPU sharing system memory, and the stages that matter (libsvm's "
         "SVC, scikit-learn's forest) are CPU code. The course and the plan focus on CPU parallelism (OpenMP, "
         "processes, MPI). The next accelerated path is oneDAL's CPU SVC (B5).",
         "The laptop"),
    ],
    "Limits and next steps": [
        ("What is the bottleneck now?",
         "One SVC cross-validation fold of 852 s inside the 891 s model stage. Unless that fold gets faster, the run "
         "cannot drop below ≈ 891 s: at most 1.9× more. Next: B5 (oneDAL SVC, faster on synthetic data, not yet "
         "measured on ours), A6 for extraction, clean repeats without VTune.",
         "What's next"),
        ("What will MPI add?",
         "On one laptop, extraction across ranks (hybrid MPI × OpenMP): expected 443 → ≈ 250–320 s because the "
         "serial Python step then runs in every rank. Across two laptops, the CV folds can be split: the only way past "
         "the one-fold floor. We measured the cost first: across Docker nodes latency is ≈ 10× higher and 1 MB "
         "bandwidth 2.7× lower than shared memory, so only large, rare messages.",
         "MPI lab"),
        ("Did memory get worse with all this parallelism?",
         "Better: peak memory of the main process fell from 9.9 to 7.3 GB, and the training feature file from 8.5 GB "
         "of CSV text to 1.85 GB of float32. We had planned ≈ 6 GB; other copies of the data still dominate.",
         "Efficiency & variance"),
        ("What would you do differently?",
         "Write down the machine state and repeat runs from day one (a laptop is a noisy lab), run the headline "
         "timings without a profiler, raise VTune's data limit before long profiles, and take control of every "
         "thread pool (OpenMP, OpenCV, BLAS, joblib) from the start.",
         "Failures & learnings"),
    ],
}

ui.header("Reference", "Questions to expect, answers grounded in the runs",
          "The questions a reviewer is likely to ask, each with a short answer built from the measured results and "
          "the page that shows the evidence. Practise with a random question, or read them by theme.")

total = sum(len(v) for v in QA.values())
flat = [(theme, q, a, page) for theme, items in QA.items() for q, a, page in items]

with st.container(border=True):
    st.markdown(f"**Practice** · {total} questions")
    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("Ask me a question", icon=":material/casino:", key="viva_ask", type="primary"):
            st.session_state["viva_q"] = random.randrange(total)
            st.session_state["viva_show"] = False
    idx = st.session_state.get("viva_q")
    with c2:
        if idx is not None:
            theme, q, a, page = flat[idx]
            st.markdown(f"<div class='sc-eyebrow'>{ui.esc(theme)}</div><h3 style='margin:.1rem 0 .4rem'>{ui.esc(q)}</h3>",
                        unsafe_allow_html=True)
            if st.toggle("Show the answer", key="viva_show"):
                st.markdown(a)
                st.caption(f"Evidence: the “{page}” page.")
        else:
            st.caption("Press the button for a random question; answer out loud, then reveal.")

search = st.text_input("Find a question", placeholder="e.g. spin, calibration, GPU, memory", key="viva_find",
                       icon=":material/search:")
for theme, items in QA.items():
    shown = [(q, a, p) for q, a, p in items if not search or search.lower() in (q + a).lower()]
    if not shown:
        continue
    st.subheader(theme)
    for q, a, page in shown:
        with st.expander(q):
            st.markdown(a)
            st.caption(f"Evidence: the “{page}” page.")
ui.doc("docs/submission/PRESENTATION_OUTLINE.md", title="Read: the presentation outline (docs/submission)")
ui.footer(FILE)
