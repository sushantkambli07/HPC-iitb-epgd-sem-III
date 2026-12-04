"""The walkthrough: sections and pages, in presenting order. app.py builds the navigation from this list and
every page's footer uses it for the "Next" button."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageDef:
    file: str      # relative to presenter/
    title: str
    icon: str
    blurb: str     # one line for the home page map


SECTIONS: list[tuple[str, list[PageDef]]] = [
    ("Start here", [
        PageDef("views/home.py", "Executive summary", ":material/home:",
                "The result in one screen: 4.1 hours to 28 minutes, same answers"),
        PageDef("views/deck.py", "Presentation deck", ":material/slideshow:",
                "The 23-slide deck with speaker notes, full-screen and offline copies"),
    ]),
    ("1 · The problem", [
        PageDef("views/problem.py", "Detector & workload", ":material/sports_cricket:",
                "What the pipeline computes: 8 × 8 tiles, 3,290 features, 5 stages, 2,858 images"),
        PageDef("views/architecture.py", "Architecture & code", ":material/account_tree:",
                "System diagram, stage contracts, presets and repository layout"),
        PageDef("views/hardware.py", "The laptop", ":material/memory:",
                "i7-1355U: 2 P-cores + 8 E-cores at 15 W, and why that caps parallel speedup"),
    ]),
    ("2 · How we measured", [
        PageDef("views/method.py", "Measurement method", ":material/straighten:",
                "Self-recording runs, machine-state checks, three levels of correctness, the profiler kit"),
        PageDef("views/ledger.py", "Run ledger", ":material/table_chart:",
                "Every recorded run, filterable, with a per-stage drill-down"),
    ]),
    ("3 · Baseline & bottlenecks", [
        PageDef("views/baseline.py", "Where the time went", ":material/hourglass_bottom:",
                "Baseline stage breakdown, one busy core, and an interactive Amdahl ceiling"),
        PageDef("views/profiling.py", "Profiler evidence", ":material/troubleshoot:",
                "Descriptor timings, cProfile, the py-spy flame graph and the first VTune view"),
    ]),
    ("4 · Optimisation journey", [
        PageDef("views/journey.py", "The journey", ":material/rocket_launch:",
                "Three steps, 14,862 s → 1,706 s: totals, parts, and the method-by-method waterfall"),
        PageDef("views/step1.py", "Step 1 · C++, I/O & RFE", ":material/code:",
                "C++/OpenMP descriptors, .npz tables, RFE on all cores: 1.97×"),
        PageDef("views/phase_a.py", "Step 2 · Phase A", ":material/schedule:",
                "Less SVC work, one task list, parallel inference: 2.34×, bit-identical"),
        PageDef("views/phase_b.py", "Step 3 · Phase B", ":material/content_cut:",
                "Remove work: calibrate from folds, one kernel pass, RFE sample, float32: 1.90×"),
        PageDef("views/efficiency.py", "Efficiency & variance", ":material/speed:",
                "Speedup per part, throughput, repeat runs and the 2× noise lesson"),
    ]),
    ("5 · Evidence", [
        PageDef("views/quality.py", "Correctness & quality", ":material/verified:",
                "F1 at every step, the ±0.01 gate, confusion matrices, tiles that moved"),
        PageDef("views/vtune.py", "VTune deep dive", ":material/monitor_heart:",
                "Threads, libraries, hotspots and spin; what the profiler could not see"),
    ]),
    ("6 · Live demo", [
        PageDef("views/live.py", "Live detector", ":material/play_circle:",
                "Run the trained model on any image, Python vs C++/OpenMP extraction, timed"),
        PageDef("views/gallery.py", "Before / after gallery", ":material/compare:",
                "Overlays of the same image from the baseline, Step 1 / Phase A and Phase B"),
    ]),
    ("7 · Lessons & next steps", [
        PageDef("views/lessons.py", "Failures & learnings", ":material/lightbulb:",
                "What broke, what did not work as planned, and eight lessons"),
        PageDef("views/mpi.py", "MPI lab", ":material/hub:",
                "Three Docker nodes, collectives, and the measured cost of a message"),
        PageDef("views/next.py", "What's next", ":material/flag:",
                "Where the remaining 28 minutes go and the next five steps"),
    ]),
    ("Reference", [
        PageDef("views/reproduce.py", "Reproduce it", ":material/terminal:",
                "Readiness check and every command, from setup to the performance report"),
        PageDef("views/docs.py", "Document library", ":material/menu_book:",
                "Every write-up in the repository, rendered and searchable"),
        PageDef("views/viva.py", "Q&A preparation", ":material/quiz:",
                "Likely stakeholder and viva questions with evidence-backed answers"),
    ]),
]

ORDER: list[PageDef] = [p for _, pages in SECTIONS for p in pages]


def section_of(file: str) -> str:
    for name, pages in SECTIONS:
        if any(p.file == file for p in pages):
            return name
    return ""


def neighbours(file: str) -> tuple[PageDef | None, PageDef | None]:
    idx = next((i for i, p in enumerate(ORDER) if p.file == file), None)
    if idx is None:
        return None, None
    prev_page = ORDER[idx - 1] if idx > 0 else None
    next_page = ORDER[idx + 1] if idx + 1 < len(ORDER) else None
    return prev_page, next_page
