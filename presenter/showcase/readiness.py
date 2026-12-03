"""What this machine can show: committed evidence is always there; run outputs only where the pipeline ran."""

from __future__ import annotations

from dataclasses import dataclass

from . import data, deck, live, paths


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    needed_for: str
    fix: str


def checks() -> list[Check]:
    out = []
    runs = data.history()
    out.append(Check("Run ledger", bool(runs), f"{len(runs)} runs in final/run_history.jsonl",
                     "every chart and number", "Committed in Git: pull the repository."))
    out.append(Check("Deck snapshot", deck.available(),
                     f"{len(deck.slides()) if deck.available() else 0} slides in presenter/deck",
                     "Presentation deck page", "Committed in Git; see presenter/deck/SOURCE.md."))
    figs = list(paths.FIGURES.glob("*.png")) if paths.FIGURES.is_dir() else []
    out.append(Check("Report figures", bool(figs), f"{len(figs)} PNGs in final/figures", "VTune page",
                     "python tools/analysis/performance_report.py (see README)."))
    ok, msg = live.package_ok()
    out.append(Check("Pipeline package", ok, "cricket_detector importable" if ok else msg, "Live detector",
                     ".\\scripts\\setup_env.ps1 (installs the package into .venv)."))
    if ok:
        cpp_ok, cpp_msg = live.cpp_status()
    else:
        cpp_ok, cpp_msg = False, "needs the package"
    out.append(Check("C++/OpenMP library", cpp_ok, cpp_msg, "Live detector: C++ backend and the race",
                     "cpp\\build.bat (Visual Studio Build Tools), then python cpp\\tests\\test_parity.py."))
    bundles = [m for m in live.MODELS if data.exists(m.bundle)]
    out.append(Check("Trained model bundles", bool(bundles), f"{len(bundles)} of {len(live.MODELS)} found",
                     "Live detector", "Run the presets (README step 5), or copy artifacts/ from the run machine."))
    sets = [s for s in live.IMAGE_SETS if live.list_images(s[1], limit=1)]
    out.append(Check("Images", bool(sets), f"{len(sets)} of {len(live.IMAGE_SETS)} image folders found",
                     "Live detector, Detector & workload", "cricket-detector prepare-data (README step 3)."))
    out.append(Check("Run outputs (results/, artifacts/)", paths.RESULTS.is_dir() and paths.ARTIFACTS.is_dir(),
                     "present" if paths.RESULTS.is_dir() else "absent (git-ignored)",
                     "Gallery, confusion matrices, profiler files, MPI files",
                     "Created by the pipeline runs; copy them from the machine that ran them."))
    return out
