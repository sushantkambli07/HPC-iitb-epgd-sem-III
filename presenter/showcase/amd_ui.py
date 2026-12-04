"""Page furniture for the alternate journey (AMD): its own teal look, so it never reads as the team's numbers."""

from __future__ import annotations

import streamlit as st

from . import amd, registry, ui

CSS = """
<style>
.alt-strip {display: flex; gap: .6rem; align-items: center; background: #E6F6F4; border: 1px solid #B8E4DE;
  border-radius: 12px; padding: .45rem .9rem; margin: 0 0 1rem 0; font-size: .88rem; color: #0B4F47;}
.alt-strip b {color: #0B6E63; letter-spacing: .08em; text-transform: uppercase; font-size: .76rem;}
.alt-eyebrow {font-size: .78rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: #0B6E63;
  margin: 0 0 .2rem 0;}
.alt-kpis {display: grid; gap: .8rem; margin: .4rem 0 1.1rem 0;}
.alt-kpi {background: #FDFDFE; border: 1px solid #D5EEEA; border-radius: 14px; padding: .9rem 1.1rem;
  box-shadow: 0 2px 12px rgba(16,24,40,.04);}
.alt-kpi.hot {background: #0B6E63; border-color: #0B6E63;}
.alt-kpi .v {font-size: 1.85rem; font-weight: 700; line-height: 1.1; color: #0B6E63; letter-spacing: -.02em;}
.alt-kpi.hot .v {color: #F3FBFA;}
.alt-kpi .c {font-size: .9rem; color: #3E4A5E; margin-top: .25rem; line-height: 1.35;}
.alt-kpi.hot .c {color: #D5F2EE;}
.alt-card {background: #FDFDFE; border: 1px solid #D5EEEA; border-left: 5px solid #0E9384; border-radius: 14px;
  padding: 1rem 1.15rem; height: 100%;}
.alt-card h4 {margin: 0 0 .35rem 0; font-size: 1.05rem; color: #101828;}
.alt-card p, .alt-card li {font-size: .94rem; color: #3E4A5E; margin: 0;}
.alt-card.warn {border-left-color: #F79009;}
.alt-talk {background: #E6F6F4; border-left: 4px solid #0E9384; border-radius: 10px; padding: .7rem 1rem;
  margin: .2rem 0 1rem 0;}
.alt-talk b {color: #0B6E63; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase;}
.sc-flow .step.brand {background: #0B6E63; border-color: #0B6E63;} .sc-flow .n {color: #0B6E63;}
.alt-talk ul {margin: .3rem 0 0 1.1rem; padding: 0;} .alt-talk li {font-size: .95rem; color: #3E4A5E;}
</style>
"""


def header(title: str, lede: str | None = None) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="alt-strip"><b>Alternate journey</b> A second laptop (AMD Ryzen AI 5 340) and a second profiler '
        "(AMD uProf), from the same Semester-1 code. Kept apart from the team's Intel numbers on the other pages."
        "</div>", unsafe_allow_html=True)
    parts = ['<p class="alt-eyebrow">Alternate journey · AMD Zen 5</p>', f'<p class="sc-title">{ui.esc(title)}</p>']
    if lede:
        parts.append(f'<p class="sc-lede">{lede}</p>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def kpis(items: list[tuple[str, str] | tuple[str, str, bool]], columns: int | None = None) -> None:
    columns = columns or len(items)
    cells = []
    for item in items:
        hot = len(item) > 2 and item[2]
        cells.append(f'<div class="alt-kpi{" hot" if hot else ""}"><div class="v">{ui.esc(item[0])}</div>'
                     f'<div class="c">{item[1]}</div></div>')
    st.markdown(f'<div class="alt-kpis" style="grid-template-columns: repeat({columns}, 1fr)">{"".join(cells)}</div>',
                unsafe_allow_html=True)


def card(title: str, body_html: str, kind: str = "") -> None:
    st.markdown(f'<div class="alt-card {kind}"><h4>{ui.esc(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def talking_points(points: list[str]) -> None:
    items = "".join(f"<li>{p}</li>" for p in points)
    st.markdown(f'<div class="alt-talk"><b>Talking points</b><ul>{items}</ul></div>', unsafe_allow_html=True)


def table(df) -> None:
    """A table whose cells wrap (st.dataframe truncates long text)."""
    def cell(v) -> str:
        return str(v).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(cell(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    st.markdown("\n".join(lines))


def caveat(text: str) -> None:
    st.caption(f":material/info: {text}")


def missing_run(key: str) -> None:
    r = amd.AMD[key]
    ui.missing(f"The {r.short} run (workload `{r.workload}` in `results/timings/step_log.csv`)",
               "See docs/hpc/PRESENTER_ALTERNATE_JOURNEY_PLAN.md §11 for the command.")


def footer(file: str) -> None:
    prev_page, next_page = registry.alt_neighbours(file)
    st.divider()
    left, mid, right = st.columns([1, 1, 1])
    pages = registry.ALT_SECTION[1]
    with left:
        if prev_page:
            st.page_link(prev_page.file, label=f"Back: {prev_page.title}", icon=":material/arrow_back:")
    with mid:
        idx = next(i for i, p in enumerate(pages) if p.file == file) + 1
        st.caption(f"{registry.ALT_SECTION[0]} · page {idx} of {len(pages)}")
    with right:
        if next_page:
            st.page_link(next_page.file, label=f"Next: {next_page.title}", icon=":material/arrow_forward:")
