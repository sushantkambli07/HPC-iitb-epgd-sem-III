"""Build the submission report (Markdown + PDF) from docs/hpc/OPTIMISATION_REPORT.md.

The optimisation report stays the single source for methods and measurements. This script
re-orders its sections into the structure the capstone guidelines ask for (objective, baseline,
hardware, approaches, performance analysis, results, conclusion), adds the sections the
optimisation report does not have (objective, hardware, full-dataset run, conclusion) and prints
the result to PDF with headless Chrome or Edge.

    python tools/report/build_report_pdf.py
    -> docs/submission/HPC_Capstone_Report_Group03.md
    -> docs/submission/HPC_Capstone_Report_Group03.html
    -> docs/submission/HPC_Capstone_Report_Group03.pdf
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "hpc" / "OPTIMISATION_REPORT.md"
OUT_DIR = ROOT / "docs" / "submission"
STEM = "HPC_Capstone_Report_Group03"

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "google-chrome",
    "chromium",
    "msedge",
]

# --------------------------------------------------------------------------------------------
# New text (everything else comes from OPTIMISATION_REPORT.md)
# --------------------------------------------------------------------------------------------

TITLE_PAGE = """\
<div class="title-page">
<p class="kicker">HPC Capstone Project &middot; IIT Bombay ePGD &middot; Semester III</p>
<h1 class="doc-title">Accelerating a hand-crafted-feature cricket object detector with HPC techniques</h1>
<p class="subtitle">Project report &middot; Group 03</p>

<p class="abstract">The Sem-1 cricket object detector spent most of its time computing hand-crafted tile
descriptors in Python and writing and re-reading very large CSV feature tables. We profiled the pipeline, then
rebuilt feature extraction and data handling with an optimised C++/OpenMP descriptor library, binary feature
storage, background prefetching, a content-addressed feature cache and parallel trees inside feature selection.
On the full dataset (390 images) one end-to-end run went from <b>1,673 s to 668 s (2.5&times;)</b>; on the
smoke subset the pipeline runs <b>4.9&times;</b> faster, and <b>7.5&times;</b> on a re-run with a warm cache.
Model quality is unchanged: the same hold-out F1 in every run.</p>

{facts}

<p class="date">Report date: {today}</p>
</div>
"""

OBJECTIVE = """\
## 1. Project objective

**Problem.** The Sem-1 project detects the ball, bat and stumps in cricket images. Each image is divided into
an 8 &times; 8 grid of tiles; for every tile the pipeline computes 3,290 hand-crafted features (HOG, LBP, HSV
colour, Gabor, intensity statistics, edge and shape descriptors), selects the most useful ones (SelectKBest and
recursive feature elimination), and classifies each tile with a random forest or an RBF SVM. The dataset has 326
labelled and 64 test images, giving 20,864 training tiles &times; 3,290 features.

One run of the pipeline, from raw images to a trained model and the submission grid, took **about 28 minutes
(1,673 s)** on our laptop, and almost every experiment with features or models needs a full re-run.

**Objective.** Reduce the *time-to-solution* of the whole pipeline (raw images &rarr; features &rarr; trained
model &rarr; predictions) with HPC techniques, **without changing model quality**. The quality gate for every
change was: hold-out weighted F1 within &plusmn;0.01 of the baseline and at most 0.1 % of grid cells changed;
in practice we aimed for identical results.

**Questions we set out to answer**

1. Which stages dominate the run time, and are they bound by compute, memory or I/O?
2. How much do algorithmic changes, data layout, shared-memory parallelism (OpenMP, threads, processes) and
   overlap of I/O with compute give on a 4-core, 15 W laptop?
3. Where and why does scaling stop (Amdahl's law, the Python GIL, process start-up, the power limit)?

**Scope.** Single-node, shared-memory techniques on the laptop described in section 2. Distributed-memory
parallelism (MPI) was designed but left as future work (section 7.3).
"""

HARDWARE = """\
## 2. Hardware and software specifications

All measurements in this report were taken on one machine, plugged in, on the Windows *Balanced* power plan.
Values are from `tools/system/collect_system_info.py`
(`results/full/ryzen-3500u/system/system_info.md`); clock and TDP are from AMD's specification.

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 3500U (Zen+, 12 nm), 4 cores / 8 threads (SMT) |
| Clock | 2.1 GHz base, up to 3.7 GHz boost |
| Power limit (TDP) | 15 W |
| Cache | L2 2 MB (512 KB per core), L3 4 MB shared |
| Memory | 5.9 GB usable RAM |
| GPU | AMD Radeon Vega 8 (integrated; not used, no CUDA) |
| Operating system | Windows 11 (build 26300), Balanced power plan, on mains power |
| Compiler | MSVC 19.52: `/O2 /openmp /fp:precise` |
| Python | 3.13.18 |
| Key packages | NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, scikit-image 0.26.0, OpenCV 5.1.0, imbalanced-learn 0.14.2, joblib 1.6.0 |
| BLAS | OpenBLAS 0.3.34, 8 threads |
| Profilers | py-spy 0.4.4, line_profiler 5.1.0, built-in run recorder, C++ `std::chrono` harness |
| MPI | no MPI launcher installed (mpi4py 4.1.2 present) |

**Why the hardware matters for the results**

* **15 W power limit.** Under sustained all-core load the clock drops well below boost, so 8 busy threads do
  not give 8&times; the work of one, and timings drift by 10&ndash;30 % between sessions as the laptop heats up.
  Section 5.1 explains how we measured around this.
* **4 physical cores.** OpenMP threads, prefetch loader threads and worker processes all compete for the same
  four cores, so adding more workers can make a run slower (section 4, M1 and M7).
* **5.9 GB RAM.** On the full dataset the feature matrix and model training use 2&ndash;2.6 GB; memory
  pressure slowed some training stages on the full run (section 5.4).
* **Windows.** Python worker processes are *spawned*, not forked, so each one starts a new interpreter and
  re-imports scikit-learn. This turned out to be the largest remaining cost (section 5.5).
* **No CUDA GPU and no MPI launcher**, so GPU offload and multi-node runs were out of scope.
"""

FULL_DATA = """\
### 5.4 Full dataset: all 390 images

The smoke subset (66 images) was used for the step-by-step work because one baseline run takes 6 minutes rather
than 28. To check that the gains hold at full size, the baseline and the optimised preset
(`configs/experiments/optimised.yaml`) were run back to back on all 390 images with
`tools/benchmarking/full_comparison.ps1`, on 25 Nov 2026. Raw data: `results/full/ryzen-3500u/`.

![Full dataset: baseline vs optimised](profile/full/profile_stages.png)

| Stage group | Baseline (s) | Optimised (s) | Speed-up | Share of optimised run |
|---|---:|---:|---:|---:|
| Feature extraction | 529.6 | 67.8 | 7.82&times; | 10 % |
| Table I/O (write + read) | 445.2 | 11.7 | 37.96&times; | 2 % |
| Feature selection (RFE) | 336.0 | 112.4 | 2.99&times; | 17 % |
| Model CV + fit | 257.3 | 365.1 | 0.70&times; | 55 % |
| Predict + evaluate | 83.1 | 87.6 | 0.95&times; | 13 % |
| Other (label, mark, save) | 22.3 | 23.4 | 0.95&times; | 4 % |
| **Total** | **1,673.4** | **668.0** | **2.51&times;** | 100 % |

![Full dataset: per-stage speed-up](profile/full/profile_speedup.png)

**Reading the result**

* The methods that were adopted behave as on the smoke subset: extraction 7.8&times;, table I/O 38&times;
  (1.1 GB of CSV per table replaced by 0.5 GB of `.npz`) and feature selection 3.0&times;. RFE ran with
  4 threads here (`rfe_n_jobs=4`) so its memory fits in 5.9 GB.
* The end-to-end gain is smaller than on the smoke subset (2.5&times; vs 3.2&ndash;4.9&times;) because training
  grows faster with data than extraction does. Training (feature selection + CV + fit) is now **72 %** of the
  optimised run, so by Amdahl's law even free extraction and I/O would give at most about 2.9&times;.
* Model CV + fit, which our changes did not touch, ran **slower** (257 &rarr; 365 s). The work was identical, but
  the run was under memory pressure: Windows trimmed the working set and, for example, the final random-forest
  fit used 129 s of CPU instead of 19 s. Peak memory fell from 2.6 GB to 2.1 GB, yet the machine stayed close to
  its 5.9 GB limit.
* **Quality:** hold-out F1 0.9014 in both runs. One of the 24,960 grid cells differs (one tile of
  `image3062.png`). That tile's prediction sits on a decision boundary, and the 1e-4 round-off of the Gabor
  features (section 6.2) moves its score by 4e-5, enough to flip it. This is within the quality gate
  (0.004 % of cells, limit 0.1 %).
"""

CONCLUSION = """\
## 7. Conclusion

### 7.1 Outcome

Starting from a 6-minute smoke run and a 28-minute full run, the optimised pipeline is **4.9&times; faster on
the smoke subset, 7.5&times; on a cached re-run and 2.5&times; on the full dataset**, with the same model, the same
F1 and (on the smoke subset) a byte-identical submission file. Feature extraction became 8&times; faster and
feature-table I/O 38&ndash;52&times; faster. Seven of the nine methods tried were adopted; the two that were not,
and why, are documented in sections 4 and 6.3.

### 7.2 What we learned

1. **Profile before optimising.** 81 % of the baseline was in two places, descriptor computation and CSV I/O.
   Measuring first decided where the effort went.
2. **The biggest single win was not parallelism.** Replacing CSV with binary storage removed text
   formatting of 13 million numbers per table and saved more time than any parallel change.
3. **Amdahl's law limits threads.** With 466 ms of serial Python per image, 8 OpenMP threads gave only 24 %
   efficiency. Reducing the work per tile (LBP lookup tables, vectorised FFT, partial selection) helped at
   every thread count, where adding threads did not.
4. **On a power-limited laptop, overlap beats more workers.** Extra image workers competed with OpenMP for
   four cores and a 15 W budget; prefetching the next images while the current one computes gave a cleaner
   gain, and only for code that releases the GIL.
5. **Parallelise what is independent.** RFE rounds depend on each other, but the trees inside each round do
   not; parallel trees made feature selection 3&times; faster with identical selected features.
6. **Correctness is part of performance work.** Every change was checked against the Python reference
   (bit-identical except Gabor round-off), the trained model and output grid were compared, and the test suite
   now has 61 tests.
7. **Measure the noise.** The same configuration took 74.5 s in one session and 112.2 s in another, so every
   comparison was interleaved within one session and both numbers are reported.

### 7.3 Next bottleneck and future work

"""

MPI_NOTE = """\
5. **Distributed memory (MPI).** The next scaling step is to split images across MPI ranks (`mpi4py`: scatter
   the image list, compute features per rank, gather the feature blocks) and measure strong and weak scaling on
   a multi-node cluster. The design (experiments E6a/E6b, `tools/mpi/`) is in place, but it was parked so the
   remaining time could go to the full-dataset run and the analysis in this report; the laptop also has no MPI
   launcher.
"""

CSS = """\
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
  @bottom-center { content: "Page " counter(page) " of " counter(pages); font: 8pt "Segoe UI", Arial, sans-serif; color: #666; }
  @bottom-left { content: "HPC Capstone · Group 03"; font: 8pt "Segoe UI", Arial, sans-serif; color: #666; }
}
@page :first { @bottom-center { content: none; } @bottom-left { content: none; } }
html { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 9.6pt; line-height: 1.45; color: #1d1d1f; }
body { margin: 0; }
h1, h2, h3, h4 { color: #12355b; line-height: 1.25; break-after: avoid; }
h2 { font-size: 15pt; border-bottom: 2px solid #12355b; padding-bottom: 3pt; margin: 0 0 10pt 0; break-before: page; }
h3 { font-size: 11.5pt; margin: 14pt 0 5pt 0; }
h4 { font-size: 10pt; margin: 11pt 0 4pt 0; }
p, li { orphans: 3; widows: 3; }
p { margin: 0 0 6pt 0; }
ul, ol { margin: 0 0 6pt 0; padding-left: 16pt; }
li { margin-bottom: 2pt; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.6pt; background: #f1f3f6; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f1f3f6; border: 1px solid #dde1e7; border-radius: 3pt; padding: 6pt 8pt; font-size: 8pt;
      line-height: 1.35; white-space: pre-wrap; break-inside: avoid; }
th code { background: none; color: inherit; padding: 0; }
pre code { background: none; padding: 0; font-size: 8pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt 0; font-size: 8.3pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #12355b; color: #fff; font-weight: 600; text-align: left; padding: 3pt 5pt; }
td { padding: 2.5pt 5pt; border-bottom: 1px solid #dde1e7; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f6f8fb; }
img { display: block; max-width: 100%; max-height: 105mm; margin: 6pt auto 8pt auto; break-inside: avoid; }
blockquote { margin: 6pt 0 9pt 0; padding: 5pt 9pt; border-left: 3pt solid #d98e04; background: #fff8ea; break-inside: avoid; }
blockquote p { margin: 0; }
hr { display: none; }

.title-page { break-after: page; padding-top: 38mm; }
.kicker { text-transform: uppercase; letter-spacing: 0.08em; color: #5a6b7d; font-size: 9pt; margin-bottom: 10pt; }
.doc-title { font-size: 25pt; color: #12355b; margin: 0 0 8pt 0; line-height: 1.15; }
.subtitle { font-size: 13pt; color: #333; margin-bottom: 22pt; }
.abstract { font-size: 10.2pt; line-height: 1.55; border-left: 3pt solid #12355b; padding-left: 10pt; margin-bottom: 20pt; }
.title-page table { font-size: 8.8pt; }
.date { color: #5a6b7d; margin-top: 18pt; }
.toc { break-after: page; }
.toc h2 { break-before: auto; }
.toc ul { list-style: none; padding-left: 0; }
.toc ul ul { padding-left: 14pt; }
.toc li { margin: 2pt 0; }
.toc a { color: #1d1d1f; text-decoration: none; }
a { color: #12355b; }
"""


# --------------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------------


def split_sections(text: str) -> tuple[str, dict[int, str]]:
    """Return (preamble, {section number: body without its '## n.' heading})."""
    parts = re.split(r"^## (\d+)\. .*$", text, flags=re.M)
    preamble, rest = parts[0], parts[1:]
    sections = {int(rest[i]): rest[i + 1].strip("\n") for i in range(0, len(rest), 2)}
    return preamble, sections


def demote(body: str, levels: int) -> str:
    """Push ###-and-deeper headings down by `levels`."""
    if not levels:
        return body
    return re.sub(r"^(#{3,6}) ", lambda m: "#" * (len(m.group(1)) + levels) + " ", body, flags=re.M)


def strip_trailing_rule(body: str) -> str:
    return re.sub(r"\n-{3,}\s*$", "", body).rstrip()


def fix_cross_refs(body: str) -> str:
    """Section numbers of the optimisation report -> numbers in this report."""
    repl = [
        (r"\b[Ss]ections 6 and 7\b", "sections 5.3 and 5.5"),
        (r"\(section 2\)", "(section 5.1)"),
        (r"\(section 5\)", "(section 5.2)"),
        (r"\bladder in section 5\b", "ladder in section 5.2"),
        (r"\bin section 11\b", "in Appendix A"),
        (r"\(commits listed in section 11\)", "(commits listed in Appendix A)"),
        (r"\(sections? 6\)", "(section 5.3)"),
    ]
    for pat, new in repl:
        body = re.sub(pat, new, body)
    # relative Markdown links to data files do not work in a PDF; show the path instead
    body = re.sub(r"\[`([^`]+)`\]\((?!https?:)[^)]+\)", r"`docs/hpc/\1`", body)
    body = body.replace("all 57 tests pass", "the full test suite passes")
    body = body.replace(
        "4. **Full dataset and cluster runs.** Repeat the ladder on all 390 images, and with MPI on more cores, for\n"
        "   strong/weak scaling.",
        "4. **Full ladder and scaling study.** Section 5.4 compares baseline and optimised on all 390 images;\n"
        "   repeating every ladder step at full size, and a strong/weak scaling study, are still to do.",
    )
    body = body.replace("| `3b9496c` | This report |",
                        "| `3b9496c` | Optimisation report (`docs/hpc/OPTIMISATION_REPORT.md`), the source of this report |")
    return body


def take_table(preamble: str, after: str) -> str:
    """First Markdown table that follows the line containing `after`."""
    lines = preamble.splitlines()
    start = next(i for i, ln in enumerate(lines) if after in ln)
    table, seen = [], False
    for ln in lines[start + 1 :]:
        if ln.startswith("|"):
            table.append(ln)
            seen = True
        elif seen:
            break
    return "\n".join(table)


def build_markdown() -> str:
    text = SOURCE.read_text(encoding="utf-8")
    preamble, s = split_sections(text)
    sec = {n: fix_cross_refs(strip_trailing_rule(b)) for n, b in s.items()}

    # facts table on the title page: machine table + headline numbers, plus the full-data row
    machine = take_table(preamble, "# Speeding up")
    machine = "\n".join(ln for ln in machine.splitlines() if not ln.startswith("| Date"))
    machine = machine.replace("(commits listed in section 11)", "(commits listed in Appendix A)")
    headline = take_table(preamble, "**Headline numbers**")
    headline_rows = headline.splitlines()
    headline_rows.insert(
        2, "| End-to-end pipeline, full dataset (390 images) | 1,673.4 s → 668.0 s, **2.51×** |"
    )
    headline_rows = [
        r.replace("**none**: same F1 in all 9 runs, `group_03_output.csv` byte-identical",
                  "**none** on the smoke subset (same F1 in all 9 runs, byte-identical output); "
                  "1 of 24,960 grid cells on the full dataset, same F1")
        for r in headline_rows
    ]
    headline = "\n".join(headline_rows)

    # appendix: add the full-data commit to the commit table
    appendix = sec[11].replace(
        "| follow-up | Parallel RFE trees (M9), optimised presets, `features` keys in CONFIGURATION.md |",
        "| `fc08c0d` | Parallel RFE trees (M9) and optimised config presets |\n"
        "| `dfece47` | Full-dataset benchmark tooling, portable thread count, full-data results (section 5.4) |",
    )
    appendix += (
        "\n\nFull-dataset comparison (section 5.4), one command per machine:\n\n"
        "```powershell\n"
        "powershell -ExecutionPolicy Bypass -File tools/benchmarking/full_comparison.ps1\n"
        "```"
    )

    next_steps = sec[10].rstrip() + "\n" + MPI_NOTE

    md = [
        "## Executive summary",
        sec[1],
        OBJECTIVE,
        HARDWARE,
        "## 3. Starting point and baseline",
        sec[3],
        "## 4. Approaches attempted",
        "Each method below states the problem the profile showed, the change, the measured result and whether "
        "it was adopted. Methods that did not help are kept, as they explain the final design.",
        sec[4],
        "## 5. Performance analysis",
        "### 5.1 Methodology: how we measured",
        demote(sec[2], 1),
        "### 5.2 Improvement after each method (smoke subset)",
        demote(sec[5], 1),
        "### 5.3 Before and after, stage by stage (smoke subset)",
        demote(sec[6], 1),
        FULL_DATA,
        "### 5.5 Profiler output",
        demote(sec[7], 1),
        "## 6. Results and observations",
        "### 6.1 Results",
        "The headline results are on the title page and in the executive summary; the full tables are in "
        "section 5. The table below collects the gain of each adopted method where it was measured in "
        "isolation.\n\n"
        "| Method | Stage it targets | Measured gain | Where |\n"
        "|---|---|---|---|\n"
        "| M2–M5: C++ v1.1 kernels | descriptor compute | 1.65–1.86× at 1–8 threads | 4, M5 |\n"
        "| M6: `.npz` storage | feature-table I/O | 18× write, 9× read; 52× in the pipeline | 4, M6; 5.2 |\n"
        "| M7: prefetch + 6 OpenMP threads | image loading | 1.39× per image | 4, M7 |\n"
        "| M8: feature cache | re-runs | about 29× on extraction | 4, M8 |\n"
        "| M9: parallel RFE trees | feature selection | 3.0× (smoke and full) | 4, M9; 5.4 |\n"
        "| All adopted methods | end to end | 4.9× smoke, 7.5× cached, 2.5× full | 5.2, 5.4 |",
        "### 6.2 Correctness checks",
        demote(sec[8], 1),
        "### 6.3 What did not work, and lessons",
        demote(sec[9], 1),
        CONCLUSION + next_steps,
        "## Appendix A. Commits and commands",
        appendix,
    ]
    facts = markdown.markdown(machine + "\n\n" + headline, extensions=["tables"])
    title = TITLE_PAGE.format(facts=facts, today=date.today().strftime("%d %B %Y").lstrip("0"))
    out = title + "\n\n[TOC]\n\n" + "\n\n".join(md) + "\n"
    # images are relative to docs/hpc/; the report lives in docs/submission/
    return out.replace("](profile/", "](../hpc/profile/")


def to_html(md_text: str, base: Path) -> str:
    conv = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "md_in_html"],
        extension_configs={"toc": {"toc_depth": "2-3", "title": "Contents"}},
    )
    body = conv.convert(md_text)
    body = body.replace('<div class="toc">', '<div class="toc"><h2>Contents</h2>', 1)
    body = body.replace('<span class="toctitle">Contents</span>', "")
    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
        f"<base href=\"{base.as_uri()}/\">\n"
        "<title>HPC Capstone Report – Group 03</title>\n"
        f"<style>{CSS}</style></head>\n<body>\n{body}\n</body></html>\n"
    )


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    sys.exit("No Chrome or Edge found; open the .html file and print it to PDF instead.")


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    cmd = [
        find_browser(),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    if not pdf_path.exists():
        sys.exit("Browser ran but wrote no PDF.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--no-pdf", action="store_true", help="write Markdown and HTML only")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_text = build_markdown()
    md_path = args.out_dir / f"{STEM}.md"
    html_path = args.out_dir / f"{STEM}.html"
    pdf_path = args.out_dir / f"{STEM}.pdf"
    md_path.write_text(md_text, encoding="utf-8")
    html_path.write_text(to_html(md_text, args.out_dir.resolve()), encoding="utf-8")
    print(f"wrote {md_path.relative_to(ROOT)}")
    print(f"wrote {html_path.relative_to(ROOT)}")
    if not args.no_pdf:
        print_pdf(html_path, pdf_path)
        print(f"wrote {pdf_path.relative_to(ROOT)} ({pdf_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
