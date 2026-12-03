import numpy as np
import pandas as pd
import streamlit as st

from showcase import charts, data, ui

FILE = "views/efficiency.py"
base = data.key_run("base")

ui.header("4 · Optimisation journey", "Every part of the run is at least 6× faster",
          "Part by part against the Python baseline, as rates, and across repeat runs. The biggest ratios came from "
          "removing work; the ≈ 6× ones sit right at the ceiling this laptop allows for parallel work.")

ui.talking_points([
    "File I/O 84× (text → float32 binary) and RFE 23× (parallel trees + sampling) are mostly <b>removed work</b>.",
    "Extraction, model fitting and prediction are each ≈ 6×: right at the 5–7× we predicted from 2 P-cores + "
    "8 E-cores at 15 W, so those gains are mostly <b>parallelism</b>.",
    "The resource cost went down, not up: peak memory 9.9 → 7.3 GB, the training feature file 8.5 GB of text → "
    "1.85 GB of float32.",
])

c1, c2 = st.columns([1.1, 1])
with c1:
    st.markdown("**Speedup of each part, Phase B against the Python baseline**")
    ui.show_chart(charts.speedup_by_part())
with c2:
    st.markdown("**Speedup against the baseline after each step**")
    rows = []
    for part in list(data.PARTS) + ["Whole run"]:
        row = {"Part": part}
        for k in ("step1", "phaseA", "phaseB"):
            r = data.key_run(k)
            if part == "Whole run":
                row[data.KEY[k].short] = base["total_wall_s"] / r["total_wall_s"]
            else:
                row[data.KEY[k].short] = base["groups"][part] / r["groups"][part] if r["groups"].get(part) else np.nan
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.2f×") for k in ("Step 1", "Phase A", "Phase B")})
    st.caption("Model CV + fits barely moved in Step 1 (1.08×): the SVC was untouched until Phase A.")

st.subheader("The same story as rates")
tp = pd.DataFrame({data.KEY[k].short: data.throughput(k) for k in ("base", "step1", "phaseA", "phaseB")})
fmt = {"Peak memory, main process (GB)": "{:.1f}", "Extraction CPU time per image (s)": "{:.2f}",
       "RFE: logical CPUs busy": "{:.1f}"}
st.dataframe(tp.apply(lambda row: row.map(lambda v: fmt.get(row.name, "{:,.1f}").format(v)), axis=1), width="stretch")
st.caption("Computed from the stage times in the run ledger: images or tiles ÷ stage wall time; CPUs busy = stage CPU "
           "time ÷ wall time. Out of 12 logical CPUs. Worker-process memory is not in the peak figure.")

st.subheader("How far one timing can move")
c1, c2 = st.columns([1.2, 1])
with c1:
    st.markdown("**The Phase B configuration, run four times** (each under a different VTune analysis)")
    ui.show_chart(charts.repeats())
with c2:
    rows = []
    for label, rid, analysis in data.PHASE_B_REPEATS:
        r = data.run(rid)
        if not r:
            continue
        s = data.stages(rid)
        ext = s[s["stage"].isin(["extract.train", "extract.test"])]
        rows.append({"Run": label, "Wall (s)": r["total_wall_s"],
                     "Extraction CPU / image (s)": ext["cpu_s"].sum() / (data.N_TRAIN_AUG + data.N_TEST_AUG),
                     "Extraction CPUs busy": ext["cpu_s"].sum() / ext["wall_s"].sum(),
                     "Hold-out F1": r["f1"]})
    rep = pd.DataFrame(rows)
    st.dataframe(rep, hide_index=True, width="stretch",
                 column_config={"Wall (s)": st.column_config.NumberColumn(format="%,.0f"),
                                "Extraction CPU / image (s)": st.column_config.NumberColumn(format="%.2f"),
                                "Extraction CPUs busy": st.column_config.NumberColumn(format="%.1f"),
                                "Hold-out F1": st.column_config.NumberColumn(format="%.10f")})
    med = float(np.median(rep["Wall (s)"])) if not rep.empty else float("nan")
    st.caption(f"Median {med:,.0f} s → {base['total_wall_s'] / med:.2f}× against the baseline. Same scores to every "
               "digit. Repeat 3 kept fewer CPUs busy in extraction at a lower CPU time per image: it got fewer cores, "
               "not slower ones.")

rerun, a = data.run(data.PHASE_A_RERUN), data.key_run("phaseA")
if rerun and a:
    def cpu_per_image(rid: str) -> float:
        s = data.stages(rid)
        return s[s["stage"].isin(["extract.train", "extract.test"])]["cpu_s"].sum() / (data.N_TRAIN_AUG + data.N_TEST_AUG)

    st.warning(f"**The 2× lesson.** The Phase A preset was run again at 02:29 on 29 Nov: same code, same configuration, "
               f"same scores to every digit — and **{rerun['total_wall_s']:,.0f} s instead of {a['total_wall_s']:,.0f} s** "
               f"({rerun['total_wall_s'] / a['total_wall_s']:.2f}× slower). Extraction needed "
               f"{cpu_per_image(data.PHASE_A_RERUN):.2f} s of CPU per image instead of "
               f"{cpu_per_image(a['run_id']):.2f}: the machine was slower, not the code (on battery, 3.4 GB free RAM, "
               "IDEs open). Since then every run records its machine state, and extraction (unchanged code) serves "
               "as a built-in control.", icon=":material/warning:")

ui.doc("final/PERFORMANCE_REPORT.md", "## 5. How far to trust these numbers", title="Read: how far to trust these numbers")
ui.doc("final/PERFORMANCE_REPORT.md", "### 6.2 The Phase A rerun of 29 Nov 02:29: the same work, twice the time",
       title="Read: the Phase A rerun in detail")
ui.footer(FILE)
