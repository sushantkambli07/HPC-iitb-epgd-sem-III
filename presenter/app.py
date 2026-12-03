"""HPC Capstone: the presenter app for the cricket detector project.

Run from the repository root (see presenter/README.md):
    .\\presenter\\run.ps1            (Windows)       ./presenter/run.sh      (Linux / macOS / WSL)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from showcase import data, registry, ui  # noqa: E402

st.set_page_config(page_title="HPC Capstone", page_icon=str(APP_DIR / "assets" / "logo_icon.svg"),
                   layout="wide", initial_sidebar_state="expanded")
# The app's name, above the page list: a wordmark in the sidebar, the square mark when the sidebar is closed.
st.logo(str(APP_DIR / "assets" / "logo_sidebar.svg"), size="large",
        icon_image=str(APP_DIR / "assets" / "logo_icon.svg"))
ui.inject_css()

pages = {
    section: [st.Page(p.file, title=p.title, icon=p.icon, default=(p.file == "views/home.py")) for p in items]
    for section, items in registry.SECTIONS
}
current = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.toggle("Show talking points", value=True, key="show_talk",
              help="Presenter cues on every page. Turn off when the audience drives the screen.")
    runs = data.history()
    if runs:
        best = data.key_run("phaseB")
        base = data.key_run("base")
        st.caption(f"{len(runs)} recorded runs · baseline {base['total_wall_s']:,.0f} s → "
                   f"Phase B {best['total_wall_s']:,.0f} s ({base['total_wall_s'] / best['total_wall_s']:.2f}×)")
    st.caption("Group 03 · IIT Bombay EPGD · HPC for AI/ML")

current.run()
