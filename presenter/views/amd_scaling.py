import numpy as np
import pandas as pd
import streamlit as st
from showcase import amd, amd_charts, amd_ui, ui

FILE = "views/amd_scaling.py"

amd_ui.header("Scaling laws: what to fix first, predicted before fixing it",
              "Two sweeps on the AMD laptop: RFE on 1 to 12 threads (strong scaling), and the whole pipeline on "
              "40 → 2,282 training images (problem size). Amdahl, Karp–Flatt, the Universal Scalability Law and "
              "log–log slopes turn them into predictions, which the team's optimisation steps can be checked against.")

s = amd.strong_scaling()
size_df, slopes = amd.size_scaling()
noise = amd.noise()

items = []
if s:
    items += [(f"{s['speedup'][-1]:.2f}×", f"RFE on {int(s['p'][-1])} threads vs 1 ({s['t1']:.0f} s → "
               f"{s['seconds'][-1]:.0f} s, W2): one configuration switch", True),
              (f"{s['efficiency'][-1]:.2f}", f"parallel efficiency at {int(s['p'][-1])} threads (6 cores + SMT)")]
    if not np.isnan(s["sigma"]):
        items.append((f"σ = {s['sigma']:.3f}", f"USL contention; κ = {s['kappa']:.4f} (no coherency cost): "
                      "Amdahl-like"))
if slopes:
    items.append((f"n^{slopes.get('Model CV + fits', float('nan')):.2f}", "model CV + fits grow faster than the data: "
                  "the bottleneck at full size"))
if not noise.empty:
    spread = (noise["wall_s"].max() - noise["wall_s"].min()) / noise["wall_s"].median()
    items.append((f"{spread * 100:.0f} %", f"spread of {len(noise)} identical W2 runs: smaller effects are noise"))
if items:
    amd_ui.kpis(items, columns=len(items))

amd_ui.talking_points([
    "RFE fits its trees one after another; giving it all threads is a configuration switch worth ≈ 4.75× here. "
    "The team's Step 1 measured 5.24× for the same switch on the Intel laptop.",
    "Size changes the order of the work: at 326 images extraction and RFE lead; at 2,282 images the SVC's CV and "
    "fit lead, because they grow as n^1.7. So the plan for the real workload had to target the SVC (Phase A, B1, B2).",
    "Two identical runs can differ by tens of percent on a laptop; only effects larger than that spread count.",
])

st.subheader("Strong scaling of RFE (train.selection, W2)")
if s:
    c1, c2 = st.columns([1.4, 1])
    with c1:
        ui.show_chart(amd_charts.strong_scaling(s), alt="RFE speedup against threads with Amdahl and USL fits")
    with c2:
        ui.show_chart(amd_charts.karp_flatt(s), alt="Karp-Flatt experimentally determined serial fraction")
        st.caption("Karp–Flatt e(p): the serial fraction implied by each measurement. Flat = a fixed serial part; "
                   "rising = overhead grows with threads. Not monotonic here: the jump at 8 threads is probably where the "
                   "work spills from the 6 physical cores onto their SMT siblings.")
    st.dataframe(pd.DataFrame({"Threads": s["p"].astype(int), "Median s": s["seconds"], "Speedup": s["speedup"],
                               "Efficiency": s["efficiency"]}), hide_index=True, width="stretch",
                 column_config={"Median s": st.column_config.NumberColumn(format="%.1f"),
                                "Speedup": st.column_config.NumberColumn(format="%.2f×"),
                                "Efficiency": st.column_config.NumberColumn(format="%.2f")})
    st.info("Checked against the team's journey: Step 1 switched RFE to all cores on the Intel laptop and measured "
            "**5.24×** for that stage on the full data. The AMD sweep predicted the same kind of gain from the same "
            "switch, on a smaller workload and before the change was made.", icon=":material/fact_check:")
else:
    ui.missing("the E3a sweep in results/benchmarks/benchmarks.csv", "Phase E of tools/profiling/profile_suite.ps1.")

st.subheader("How each part grows with the data")
if not size_df.empty:
    ui.show_chart(amd_charts.size_scaling(size_df, slopes), alt="Seconds per part against training images, log-log")
    order_small = (size_df[size_df["images"] == size_df["images"].min()].sort_values("seconds", ascending=False)
                   ["part"].tolist())
    order_big = (size_df[size_df["images"] == size_df["images"].max()].sort_values("seconds", ascending=False)
                 ["part"].tolist())
    c1, c2 = st.columns(2)
    with c1:
        amd_ui.card(f"Largest parts at {int(size_df['images'].min())} images", "<p>" + " → ".join(order_small[:4]) + "</p>")
    with c2:
        amd_ui.card(f"Largest parts at {int(size_df['images'].max()):,} images", "<p>" + " → ".join(order_big[:4]) + "</p>")
    st.caption("Slope 1 = grows like the data; above 1 = grows faster and takes over at full size. Points: medians of "
               "the E0-scale sweep (40 → 326 images) and the full W3 run (2,282 images).")
else:
    ui.missing("the E0-scale sweep in results/benchmarks/benchmarks.csv")

st.subheader("Noise: the same run, repeated")
if not noise.empty:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        ui.show_chart(amd_charts.noise(noise), alt="Wall time of repeated identical W2 runs")
    with c2:
        st.markdown(f"""* {len(noise)} timed repeats of W2 after one warm-up run, nothing else changed.
* Median **{noise['wall_s'].median():,.0f} s**, from {noise['wall_s'].min():,.0f} to {noise['wall_s'].max():,.0f} s.
* The team saw the same lesson on Intel: one Phase A rerun took 2.04× as long on battery with apps open.""")
ui.doc(amd.PLAN_DOC, "### 7.3 Karp–Flatt: what kind of serial part?", title="Read: Karp–Flatt (PROFILING_PLAN.md §7.3)")
ui.doc(amd.PLAN_DOC, "### 7.4 USL and POP: why does it stop scaling?", title="Read: USL and POP (PROFILING_PLAN.md §7.4)")
ui.source("results/benchmarks/benchmarks.csv (B0-W2, E3a, E0-scale)", "results/timings/step_log.csv (W3)")
amd_ui.footer(FILE)
