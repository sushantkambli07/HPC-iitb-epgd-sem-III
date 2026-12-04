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
                "The 26-slide deck with speaker notes, full-screen and offline copies"),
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
        PageDef("views/mpi.py", "MPI lab: cost of a message", ":material/hub:",
                "Docker nodes, collectives, and the measured cost of a message inside and between nodes"),
        PageDef("views/mpi_runs.py", "MPI pipeline on 4 nodes", ":material/lan:",
                "Ten runs on 4 Dec: serial vs 4 ranks at three sizes, per-rank balance, containers, hotspots"),
    ]),
    ("6 · Live demo", [
        PageDef("views/live.py", "Live detector", ":material/play_circle:",
                "Run the trained model on any image, Python vs C++/OpenMP extraction, timed"),
        PageDef("views/mpi_live.py", "Live MPI run", ":material/dns:",
                "Start the MPI pipeline on 50 images across 4 Docker nodes and watch the containers work"),
        PageDef("views/mpi_scatter.py", "MPI on the laptop: scatter & gather", ":material/device_hub:",
                "A small MPI job on this laptop, animated: bcast, scatter of images, point-to-point, Gatherv, reduce"),
        PageDef("views/gallery.py", "Before / after gallery", ":material/compare:",
                "Overlays of the same image from the baseline, Step 1 / Phase A and Phase B"),
    ]),
    ("7 · Lessons", [
        PageDef("views/lessons.py", "Failures & learnings", ":material/lightbulb:",
                "What broke, what did not work as planned, and eight lessons"),
    ]),
]

ORDER: list[PageDef] = [p for _, pages in SECTIONS for p in pages]

# The alternate journey (AMD laptop, AMD uProf): a separate section, shown only when the sidebar switch is on, and
# placed after ALT_AFTER. It is not part of SECTIONS / ORDER, so the team's pages, their numbering and their
# Back / Next links stay exactly as they are; its own pages link into the main walkthrough at both ends.
ALT_AFTER = "5 · Evidence"
ALT_SECTION: tuple[str, list[PageDef]] = ("Alternate journey · AMD", [
    PageDef("views/amd_overview.py", "The alternate journey", ":material/alt_route:",
            "Same code, a second laptop (AMD Zen 5) and a second profiler (uProf): what agrees, what differs"),
    PageDef("views/amd_baseline.py", "Baseline on AMD", ":material/hourglass_top:",
            "8,373 s on AMD vs 14,862 s on Intel, part by part; cores busy; memory and disk"),
    PageDef("views/amd_counters.py", "Inside the CPU", ":material/developer_board:",
            "Roofline, top-down, uProf per library: why extraction is slow (overhead, not memory)"),
    PageDef("views/amd_scaling.py", "Scaling laws", ":material/trending_up:",
            "RFE on 1–12 threads (Amdahl, Karp–Flatt, USL), growth with data size, noise"),
    PageDef("views/amd_after.py", "Optimised code on AMD", ":material/bolt:",
            "The team's Phase B code on the AMD laptop: before → after, and against Intel"),
])


def alt_neighbours(file: str) -> tuple[PageDef | None, PageDef | None]:
    """Back / Next for an alternate-journey page: within the section, then out to the main walkthrough."""
    pages = ALT_SECTION[1]
    idx = next(i for i, p in enumerate(pages) if p.file == file)
    after = next(i for i, (name, _) in enumerate(SECTIONS) if name == ALT_AFTER)
    before_page = SECTIONS[after][1][-1]
    after_page = SECTIONS[after + 1][1][0] if after + 1 < len(SECTIONS) else None
    prev_page = pages[idx - 1] if idx > 0 else before_page
    next_page = pages[idx + 1] if idx + 1 < len(pages) else after_page
    return prev_page, next_page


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
