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

with st.sidebar:
    # Off by default: the walkthrough is the team's story; switch on to add the AMD section after Evidence.
    show_alt = st.toggle("Show the alternate journey (AMD)", value=False, key="show_alt",
                         help="Adds a separate section: the same pipeline profiled on an AMD Zen 5 laptop with AMD "
                              "uProf. No other page changes.")

pages = {}
for section, items in registry.SECTIONS:
    pages[section] = [st.Page(p.file, title=p.title, icon=p.icon, default=(p.file == "views/home.py"))
                      for p in items]
    if show_alt and section == registry.ALT_AFTER:
        name, alt_pages = registry.ALT_SECTION
        pages[name] = [st.Page(p.file, title=p.title, icon=p.icon) for p in alt_pages]
current = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    runs = data.history()
    if runs:
        best = data.key_run("phaseB")
        base = data.key_run("base")
        st.caption(f"{len(runs)} recorded runs · baseline {base['total_wall_s']:,.0f} s → "
                   f"Phase B {best['total_wall_s']:,.0f} s ({base['total_wall_s'] / best['total_wall_s']:.2f}×)")
    st.caption("IIT Bombay EPGD · HPC for AI/ML  \n**Team**  \n" + "  \n".join(ui.TEAM))

current.run()
