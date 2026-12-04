import streamlit as st

from showcase import charts, data, readiness, registry, ui

FILE = "views/home.py"
base, a, b, s1 = data.key_run("base"), data.key_run("phaseA"), data.key_run("phaseB"), data.key_run("step1")

if not base or not b:
    st.error("final/run_history.jsonl is missing or does not contain the key runs; most pages need it.")
    st.stop()

speedup = base["total_wall_s"] / b["total_wall_s"]
st.markdown(
    f"""<div class="sc-hero"><p class="sc-eyebrow">Cricket object detector · HPC for AI/ML capstone</p>
<h1>From {base['total_wall_s'] / 3600:.1f} hours <span>to {b['total_wall_s'] / 60:.0f} minutes</span></h1>
<p>The same classical computer-vision training pipeline, made {speedup:.2f}× faster on one 15 W laptop
in three measured steps, with the model's answers checked at every step.</p>
<p class="sc-team">{" · ".join(ui.TEAM)}</p></div>""",
    unsafe_allow_html=True)

n_runs = len(data.history())
n_full = sum(1 for r in data.history() if r.get("command") == "run-all")
ui.kpis([
    (f"{speedup:.2f}×", "faster end to end on all 2,858 augmented images", True),
    (f"{base['total_wall_s']:,.0f} → {b['total_wall_s']:,.0f} s", "wall time of the full five-stage run"),
    (f"{base['f1']:.4f} → {b['f1']:.4f}", "hold-out F1; every score stayed inside the ±0.01 gate"),
    (f"{base['peak_rss_mb'] / 1000:.1f} → {b['peak_rss_mb'] / 1000:.1f} GB", "peak memory of the main process"),
    (f"{n_runs}", f"recorded runs in ten days ({n_full} full pipelines), every number traceable"),
], columns=5)

ui.talking_points([
    "The detector is our Semester-1 project; in this capstone we did not change <i>what</i> it learns, only "
    "<i>how fast</i> the whole pipeline runs.",
    f"Python baseline {base['total_wall_s']:,.0f} s (4.1 h) → Phase B {b['total_wall_s']:,.0f} s (28 min) on the "
    "same laptop: three steps, each measured and each checked for correctness.",
    "Every number in this app is read from the run ledger the pipeline writes itself; nothing was copied by hand.",
])

left, right = st.columns([1.35, 1])
with left:
    st.subheader("Three steps, four full runs")
    ui.show_chart(charts.totals())
    ui.source("final/run_history.jsonl")
with right:
    st.subheader("What each step did")
    steps = [
        ("Step 1 · 28 Nov", f"{base['total_wall_s'] / s1['total_wall_s']:.2f}×",
         "C++/OpenMP feature extraction, binary .npz tables instead of CSV, RFE forest on all cores."),
        ("Step 2 · Phase A · 29 Nov", f"{s1['total_wall_s'] / a['total_wall_s']:.2f}×",
         "Less SVC work, every CV fold and fit as one task list, parallel inference and overlays. "
         "Bit-identical results."),
        ("Step 3 · Phase B · 30 Nov", f"{a['total_wall_s'] / b['total_wall_s']:.2f}×",
         "Remove work: calibrate from the CV folds, one kernel pass, RFE on a background sample, float32. "
         "Within the ±0.01 quality gate."),
    ]
    for title, x, text in steps:
        ui.card(f"{title} — {x} vs the run before", f"<p>{text}</p>")
        st.write("")

st.subheader("How this walkthrough is organised")
st.caption("Follow the sidebar top to bottom, or jump to any page. Every page ends with Back / Next links.")
for section, pages in registry.SECTIONS[1:]:
    with st.container(border=True):
        st.markdown(f"**{section}**")
        cols = st.columns(len(pages))
        for col, p in zip(cols, pages):
            with col:
                st.page_link(p.file, label=p.title, icon=p.icon)
                st.caption(p.blurb)

with st.expander("Demo readiness on this machine", icon=":material/fact_check:"):
    for c in readiness.checks():
        st.markdown(f"{'✅' if c.ok else '⚠️'} **{c.name}** — {c.detail}  \n"
                    f"<span class='sc-source'>Needed for: {c.needed_for}"
                    f"{'' if c.ok else ' · Fix: ' + c.fix}</span>", unsafe_allow_html=True)

ui.footer(FILE)
