"""Shared UI building blocks: page header, KPI tiles, cards, talking points, markdown documents, footer."""

from __future__ import annotations

import html
import re
from pathlib import Path

import streamlit as st

from . import data, paths, registry

INK, BRAND, BRAND_DEEP, BRAND_SOFT, AMBER, MUTED = "#0E1526", "#444CE7", "#3538CD", "#ECEEFE", "#F79009", "#5F6B80"
TEAM = ("Abhishek Jaiswal", "Siddhesh Shirke", "Swapnil Katale", "Sushant Kambli")

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
.sc-eyebrow {font-size: .78rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: #444CE7;
  margin: 0 0 .2rem 0;}
.sc-title {font-size: 2.15rem; font-weight: 700; line-height: 1.15; color: #101828; margin: 0 0 .45rem 0;}
.sc-lede {font-size: 1.08rem; color: #3E4A5E; margin: 0 0 1.1rem 0; max-width: 72rem;}
.sc-hero {background: #0E1526; border-radius: 18px; padding: 2.0rem 2.2rem; color: #C3CADB; margin-bottom: 1.2rem;}
.sc-hero h1 {color: #EEF1F7; font-size: 2.9rem; line-height: 1.05; margin: .2rem 0 .7rem 0; font-weight: 700;}
.sc-hero h1 span {color: #A3AAFF;}
.sc-hero p {font-size: 1.12rem; margin: 0; max-width: 60rem;}
.sc-hero .sc-eyebrow {color: #A3AAFF;}
.sc-hero p.sc-team {font-size: .98rem; color: #EEF1F7; margin-top: 1rem; padding-top: .8rem;
  border-top: 1px solid rgba(255,255,255,.14);}
.sc-kpis {display: grid; gap: .8rem; margin: .4rem 0 1.1rem 0;}
.sc-kpi {background: #FDFDFE; border: 1px solid #E1E4EB; border-radius: 14px; padding: .9rem 1.1rem;
  box-shadow: 0 2px 12px rgba(16,24,40,.04);}
.sc-kpi.hot {background: #444CE7; border-color: #444CE7;}
.sc-kpi .v {font-size: 1.85rem; font-weight: 700; line-height: 1.1; color: #3538CD; letter-spacing: -.02em;}
.sc-kpi.hot .v {color: #F7F8FF;}
.sc-kpi .c {font-size: .9rem; color: #3E4A5E; margin-top: .25rem; line-height: 1.35;}
.sc-kpi.hot .c {color: #E4E6FF;}
.sc-card {background: #FDFDFE; border: 1px solid #E1E4EB; border-radius: 14px; padding: 1rem 1.15rem; height: 100%;
  box-shadow: 0 2px 12px rgba(16,24,40,.04);}
.sc-card h4 {margin: 0 0 .35rem 0; font-size: 1.05rem; color: #101828;}
.sc-card p, .sc-card li {font-size: .94rem; color: #3E4A5E; margin: 0;}
.sc-card.warn {border-left: 5px solid #F79009;}
.sc-card.dark {background: #0E1526; border-color: #0E1526;}
.sc-card.dark h4 {color: #EEF1F7;} .sc-card.dark p, .sc-card.dark li {color: #C3CADB;}
.sc-chip {display: inline-block; font-family: 'JetBrains Mono', Consolas, monospace; font-size: .8rem; padding: .12rem .5rem;
  border-radius: 8px; background: #ECEEFE; color: #3538CD; margin: 0 .3rem .3rem 0;}
.sc-flow {display: flex; align-items: stretch; gap: .5rem; margin: .4rem 0 1rem 0; flex-wrap: nowrap;}
.sc-flow .step {flex: 1; background: #FDFDFE; border: 1px solid #E1E4EB; border-radius: 14px; padding: .8rem .9rem;}
.sc-flow .step.brand {background: #444CE7; border-color: #444CE7;}
.sc-flow .n {font-weight: 700; color: #3538CD; font-size: .85rem;}
.sc-flow .t {font-weight: 700; color: #101828; font-size: 1.05rem; margin: .15rem 0;}
.sc-flow .x {font-size: .86rem; color: #3E4A5E; line-height: 1.35;}
.sc-flow .step.brand .n, .sc-flow .step.brand .t {color: #F7F8FF;} .sc-flow .step.brand .x {color: #E4E6FF;}
.sc-flow .arrow {align-self: center; color: #9AA3B8; font-size: 1.3rem;}
.sc-talk {background: #FEF3E2; border-left: 4px solid #F79009; border-radius: 10px; padding: .7rem 1rem; margin: .2rem 0 1rem 0;}
.sc-talk b {color: #B54708; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase;}
.sc-talk ul {margin: .3rem 0 0 1.1rem; padding: 0;} .sc-talk li {font-size: .95rem; color: #3E4A5E;}
.sc-source {font-size: .8rem; color: #5F6B80;}
.sc-ok {color: #067647; font-weight: 600;} .sc-bad {color: #B42318; font-weight: 600;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text: str) -> str:
    return html.escape(str(text))


def header(eyebrow: str, title: str, lede: str | None = None) -> None:
    parts = [f'<p class="sc-eyebrow">{esc(eyebrow)}</p>', f'<p class="sc-title">{esc(title)}</p>']
    if lede:
        parts.append(f'<p class="sc-lede">{lede}</p>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def kpis(items: list[tuple[str, str] | tuple[str, str, bool]], columns: int | None = None) -> None:
    columns = columns or len(items)
    cells = []
    for item in items:
        value, caption = item[0], item[1]
        hot = len(item) > 2 and item[2]
        cells.append(f'<div class="sc-kpi{" hot" if hot else ""}"><div class="v">{esc(value)}</div>'
                     f'<div class="c">{caption}</div></div>')
    st.markdown(f'<div class="sc-kpis" style="grid-template-columns: repeat({columns}, 1fr)">{"".join(cells)}</div>',
                unsafe_allow_html=True)


def card(title: str, body_html: str, kind: str = "") -> None:
    st.markdown(f'<div class="sc-card {kind}"><h4>{esc(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def chips(items: list[str]) -> str:
    return "".join(f'<span class="sc-chip">{esc(i)}</span>' for i in items)


def flow(steps: list[tuple[str, str, bool]]) -> None:
    """Horizontal step diagram: (title, text, highlighted)."""
    out = []
    for i, (title, text, hot) in enumerate(steps, start=1):
        if i > 1:
            out.append('<div class="arrow">→</div>')
        out.append(f'<div class="step{" brand" if hot else ""}"><div class="n">{i}</div>'
                   f'<div class="t">{esc(title)}</div><div class="x">{text}</div></div>')
    st.markdown(f'<div class="sc-flow">{"".join(out)}</div>', unsafe_allow_html=True)


def talking_points(points: list[str]) -> None:
    """Presenter cues at the top of a page."""
    items = "".join(f"<li>{p}</li>" for p in points)
    st.markdown(f'<div class="sc-talk"><b>Talking points</b><ul>{items}</ul></div>', unsafe_allow_html=True)


def source(*rels: str) -> None:
    st.markdown('<p class="sc-source">Source: ' + " · ".join(f"<code>{esc(r)}</code>" for r in rels) + "</p>",
                unsafe_allow_html=True)


def missing(what: str, how: str = "") -> None:
    st.info(f"**{what}** is not on this machine." + (f" {how}" if how else ""), icon=":material/folder_off:")


def image(rel: str | Path, caption: str | None = None, how: str = "", width: str | int = "stretch") -> bool:
    path = rel if isinstance(rel, Path) else paths.repo_path(rel)
    if path.is_file():
        st.image(str(path), caption=caption, width=width,
                 alt=caption or path.stem.replace("_", " ").replace("-", " "))
        return True
    missing(f"`{paths.rel(path)}`", how)
    return False


def show_chart(fig, key: str | None = None, alt: str | None = None) -> None:
    """A Plotly figure in the app's own styling. ``alt``: the chart's takeaway for screen readers (defaults to
    its axis titles)."""
    if alt is None:
        titles = [fig.layout.xaxis.title.text, fig.layout.yaxis.title.text]
        alt = " by ".join(t for t in titles if t) or None
    st.plotly_chart(fig, theme=None, key=key, alt=alt, config={"displaylogo": False, "responsive": True})


# --------------------------------------------------------------------------------------------------------------
# Markdown documents from the repository
# --------------------------------------------------------------------------------------------------------------

_FENCE = re.compile(r"(^```.*?^```[ \t]*$)", re.S | re.M)
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")


def _clean_prose(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)

    def link(m: re.Match) -> str:
        label, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://")):
            return m.group(0)
        return label  # repository-relative links do not resolve in the browser

    text = _LINK.sub(link, text)
    # Escape '$' outside inline code so Streamlit does not read it as LaTeX.
    pieces = re.split(r"(`[^`\n]*`)", text)
    return "".join(p if p.startswith("`") else p.replace("$", r"\$") for p in pieces)


def render_md(text: str, base: Path | None = None) -> None:
    """Render a repository markdown document: prose via st.markdown, images via st.image, mermaid as code."""
    base = base or paths.REPO
    for chunk in _FENCE.split(text):
        if not chunk.strip():
            continue
        if chunk.startswith("```"):
            lang = chunk.splitlines()[0][3:].strip()
            body = "\n".join(chunk.splitlines()[1:-1])
            if lang == "mermaid":
                st.caption("Flow diagram (mermaid source)")
            st.code(body, language=lang if lang and lang != "mermaid" else None)
            continue
        position = 0
        for m in _IMAGE.finditer(chunk):
            prose = chunk[position:m.start()]
            if prose.strip():
                st.markdown(_clean_prose(prose))
            target = (base / m.group(2)).resolve()
            if target.is_file():
                st.image(str(target), caption=m.group(1) or None)
            position = m.end()
        rest = chunk[position:]
        if rest.strip():
            st.markdown(_clean_prose(rest))


def doc(rel: str, heading: str | None = None, *, title: str | None = None, expanded: bool = False,
        after: str | None = None) -> None:
    """An expander holding a whole document or one of its sections."""
    text = data.md_section(rel, heading, after) if heading else data.read_text(rel)
    label = title or (f"Read more: {heading.lstrip('# ').strip()}" if heading else f"Read: {rel}")
    with st.expander(label, expanded=expanded, icon=":material/description:"):
        if text is None:
            missing(f"`{rel}`" + (f" (section '{heading}')" if heading else ""))
            return
        st.caption(f"From `{rel}`")
        render_md(text, (paths.REPO / rel).parent)


# --------------------------------------------------------------------------------------------------------------
# Footer: guided walkthrough
# --------------------------------------------------------------------------------------------------------------


def footer(file: str) -> None:
    prev_page, next_page = registry.neighbours(file)
    st.divider()
    left, mid, right = st.columns([1, 1, 1])
    with left:
        if prev_page:
            st.page_link(prev_page.file, label=f"Back: {prev_page.title}", icon=":material/arrow_back:")
    with mid:
        idx = next(i for i, p in enumerate(registry.ORDER) if p.file == file) + 1
        st.caption(f"{registry.section_of(file)} · page {idx} of {len(registry.ORDER)}")
    with right:
        if next_page:
            st.page_link(next_page.file, label=f"Next: {next_page.title}", icon=":material/arrow_forward:")
