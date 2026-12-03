import streamlit as st

from showcase import data, steps, ui

FILE = "views/phase_a.py"
s1, a = data.key_run("step1"), data.key_run("phaseA")

ui.header("4 · Optimisation journey · Step 2 · Phase A · 29 Nov", "Same answers bit for bit, 2.34× faster",
          "Phase A attacked training and inference under one rule: the output must not change by a single bit. "
          "The biggest win came from noticing work that nobody used.")
steps.summary("phaseA", "bit-identical")

ui.talking_points([
    "<b>A1, the big insight:</b> <code>probability=True</code> makes libsvm run its own internal 5-fold CV in every "
    "fit, only to calibrate probabilities. The CV score uses <code>predict</code>, which never looks at them. Turning "
    "it off inside the folds made each fold 3.2× cheaper.",
    "<b>A2:</b> all ten folds and both final fits as one task list on a process pool, longest first.",
    "Result: bit-identical. Same scores to every digit, same 19,356 support vectors, byte-identical output file; a "
    "test checks it for every switch.",
])

st.subheader("The seven changes")
st.markdown("""| ID | Change | Stage | Before → after | Speedup |
|---|---|---|---:|---:|
| **A1** | CV folds skip libsvm's internal calibration (their score never uses it) | slowest SVC fold | 3,092 → 967 s | 3.20× |
| **A2** | One task list for all CV folds and both final fits, longest first | model stage | 5,209 → 1,652 s | 3.15× |
| **A7** | 2 GB libsvm kernel cache for the single final fit | final SVC fit | 2,002 → 1,616 s | 1.24× |
| **A3** | Inference in chunks on 12 worker processes (libsvm predicts each row on its own) | inference | 1,029 → 317 s | 3.24× |
| **A4** | One overlay image per worker task | overlays | 47 → 13 s | 3.70× |
| **A5** | OpenCV serial inside extraction, so its idle pool stops spinning | extraction | 493 → 460 s | 1.07× |
| **A6** | Edge + shape descriptors in the loader threads | extraction | built, switched off | – |""")
st.caption("Per-change numbers: runbook/RESULTS_LOG.md (29 Nov), from each run's run.json details.")

c1, c2 = st.columns(2)
with c1:
    same_cv = s1["cv"] == a["cv"]
    same_f1 = s1["f1"] == a["f1"]
    ui.card("Bit-identical, checked here from the ledger", f"""<ul>
<li>CV F1 SVC: {s1['cv']['SVC-RBF']:.10f} → {a['cv']['SVC-RBF']:.10f}
 <span class="{'sc-ok' if same_cv else 'sc-bad'}">{'identical' if same_cv else 'different'}</span></li>
<li>CV F1 RandomForest: {s1['cv']['RandomForest']:.10f} → {a['cv']['RandomForest']:.10f}</li>
<li>Hold-out F1: {s1['f1']:.10f} → {a['f1']:.10f}
 <span class="{'sc-ok' if same_f1 else 'sc-bad'}">{'identical' if same_f1 else 'different'}</span></li>
<li>Same 19,356 support vectors; byte-identical <code>group_03_output.csv</code> (MD5)</li></ul>""")
with c2:
    ui.card("The new critical path", """<p>The final SVC fit took <b>1,616 s of the 1,652 s</b> model stage. For its
last ≈ 650 s it ran alone while 11 workers sat idle: only <b>4.2 of 12</b> logical CPUs busy on average. More
parallelism could not help; making that one fit cheaper could. That set the target of Phase B (B1).</p>""",
            kind="warn")

tp_s1, tp_a = data.throughput("step1"), data.throughput("phaseA")
ui.kpis([
    (f"{tp_s1['Train inference (tiles/s)']:,.0f} → {tp_a['Train inference (tiles/s)']:,.0f}", "train inference, tiles/s (A3)"),
    (f"{tp_s1['Test inference (tiles/s)']:,.0f} → {tp_a['Test inference (tiles/s)']:,.0f}", "test inference, tiles/s (A3)"),
    (f"{tp_s1['Overlays (images/s)']:.1f} → {tp_a['Overlays (images/s)']:.1f}", "overlays, images/s (A4)"),
    ("3–3.4×", "what 12 workers give on this laptop: 2 P-cores + 8 E-cores sharing 15 W"),
], columns=4)

steps.credits("phaseA")
st.info("**Removing work beat adding workers.** A1 removed about two thirds of the CV work. Parallel workers give "
        "only 3–3.4× on this chip, so the work that is never done is the cheapest speedup.", icon=":material/lightbulb:")
ui.doc("runbook/RESULTS_LOG.md", "### What we learned", after="## 2026-11-29",
       title="Read: what Phase A taught us (results log, 29 Nov)")
ui.doc("runbook/OPTIMISATION_PLAN_AUGMENTED.md", "## 3. Phase A: faster, same results bit for bit",
       title="Read: the Phase A plan, with each item's estimate")
ui.footer(FILE)
