import pandas as pd
import streamlit as st

from showcase import data, readiness, ui

FILE = "views/reproduce.py"

ui.header("Reference", "Reproduce every number in this app",
          "What this machine can show right now, and the commands that rebuild everything from the Semester-1 "
          "photos. Commands are shown, never run from here: each full run takes 30 minutes to 4 hours of CPU.")

checks = readiness.checks()
ok = sum(c.ok for c in checks)
ui.kpis([(f"{ok} of {len(checks)}", "readiness checks pass on this machine", ok == len(checks)),
         (f"{len(data.history())}", "runs in the committed ledger: every chart works from Git alone")], columns=2)
st.dataframe(pd.DataFrame([{"": "✅" if c.ok else "⚠️", "Check": c.name, "Found": c.detail, "Needed for": c.needed_for,
                            "How to get it": c.fix} for c in checks]), hide_index=True, width="stretch")
st.caption("Committed in Git: the run ledger, the reports, the report figures, the deck snapshot, the diagrams. "
           "Git-ignored (copy from the run machine or rebuild): data/raw, results/, artifacts/, the C++ build.")

st.subheader("The end-to-end path")
steps = [
    ("1 · Environment", "Python 3.13 virtual environment with the pipeline package, its tools and the presenter app.",
     """.\\scripts\\setup_env.ps1                                  # creates .venv, installs the package
.\\.venv\\Scripts\\python.exe -m pip install -r presenter\\requirements.txt   # streamlit + plotly"""),
    ("2 · C++/OpenMP library", "Needs Visual Studio Build Tools (cl.exe). The parity test must print PARITY OK.",
     """cpp\\build.bat
.\\.venv\\Scripts\\python.exe cpp\\tests\\test_parity.py"""),
    ("3 · Data", "Copy the labelled Sem-1 photos (read-only source), check them against the committed SHA-256 "
     "manifest, then build the 2,282 + 576 augmented images.",
     """.\\.venv\\Scripts\\cricket-detector.exe prepare-data --train-source <sem1>\\group_03\\input\\train_images --test-source <sem1>\\group_03\\input\\test_images
.\\.venv\\Scripts\\cricket-detector.exe verify-data
.\\.venv\\Scripts\\python.exe tools\\data\\augment_dataset.py"""),
    ("4 · Before every timed run", "Writes down power, free RAM, background CPU and open apps. A WARN means the "
     "timing is not a benchmark.", ".\\.venv\\Scripts\\python.exe runbook\\scripts\\preflight.py"),
    ("5 · The four key runs", "Exactly the commands in the run ledger (add --profiler vtune to repeat them under "
     "VTune, as the headline runs were). Python baseline ≈ 4 h, Phase B ≈ 30 min.",
     """.\\.venv\\Scripts\\cricket-detector.exe run-all --augmented --img all                                             # Python baseline
.\\.venv\\Scripts\\cricket-detector.exe run-all -c configs\\experiments\\augmented_optimised.yaml --augmented --img all   # Step 1 + Phase A
.\\.venv\\Scripts\\cricket-detector.exe run-all -c configs\\experiments\\augmented_phase_b.yaml --augmented --img all     # Phase B"""),
    ("6 · Reports", "Rebuild the comparison report and its figures from the ledger, and run the quality gate.",
     """.\\.venv\\Scripts\\python.exe tools\\analysis\\performance_report.py
.\\.venv\\Scripts\\python.exe tools\\analysis\\quality_gate.py --reference results\\augmented_optimised\\augmented_all --candidate results\\augmented_phase_b\\augmented_all --out results\\augmented_phase_b\\augmented_all\\quality_gate.md
.\\.venv\\Scripts\\cricket-detector.exe report"""),
    ("7 · This app", "Opens on http://localhost:8501.", ".\\presenter\\run.ps1"),
]
for title, why, cmd in steps:
    with st.container(border=True):
        st.markdown(f"**{title}** — {why}")
        st.code(cmd, language="powershell")

st.subheader("Quicker checks")
st.markdown("""| What | Command | Time |
|---|---|---|
| Smoke run of the whole pipeline | `cricket-detector run-all -c configs\\smoke.yaml` | minutes (85–164 s in the ledger) |
| Smoke run with the Phase B settings | `cricket-detector run-all -c configs\\experiments\\smoke_phase_b.yaml` | minutes |
| Original 326 + 64 photos | `cricket-detector run-all` | ≈ 12 min |
| Test suite | `.venv\\Scripts\\python.exe -m pytest -q` | ≈ 1 min |
| One stage only | `cricket-detector run-all -c <preset> --augmented --img all --stages train` | varies |""")
st.caption("Python 3.11–3.13. Use .venv\\Scripts\\python.exe directly from Git Bash: activating the venv there "
           "breaks PATH on this machine. Full guide: presenter/README.md and runbook/README.md.")
ui.doc("runbook/README.md", title="Read: the runbook index (runbook/README.md)")
ui.doc("runbook/03_run_pipeline.md", title="Read: run the pipeline (runbook/03_run_pipeline.md)")
ui.doc("runbook/04_measure_baseline.md", title="Read: measure a baseline properly (runbook/04_measure_baseline.md)")
ui.footer(FILE)
