import re
from pathlib import Path

import pandas as pd
import streamlit as st

from showcase import paths, ui

FILE = "views/docs.py"
SKIP = {".venv", ".git", "node_modules", "results", "artifacts", "data", "__pycache__", ".pytest_cache", "build",
        ".conda-env", "processed_images"}
GROUPS = [("Final reports", "final/"), ("Runbook", "runbook/"), ("HPC design docs", "docs/hpc/"),
          ("Project docs", "docs/"), ("C++ library", "cpp/"), ("Tools", "tools/"), ("MPI lab", "docker/"),
          ("Presenter", "presenter/"), ("Streamlit UI (Sem-1)", "streamlit_ui/"), ("Code", "src/")]


@st.cache_data(show_spinner=False)
def library() -> pd.DataFrame:
    rows = []
    for path in paths.REPO.rglob("*.md"):
        rel = path.relative_to(paths.REPO).as_posix()
        if any(part in SKIP for part in path.relative_to(paths.REPO).parts[:-1]):
            continue
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("# ")), path.stem)
        group = next((g for g, prefix in GROUPS if rel.startswith(prefix)), "Repository root")
        rows.append({"Group": group, "Document": rel, "Title": title, "Lines": text.count("\n") + 1,
                     "Modified": pd.Timestamp(path.stat().st_mtime, unit="s"), "text": text})
    order = {g: i for i, (g, _) in enumerate(GROUPS)} | {"Repository root": -1}
    df = pd.DataFrame(rows)
    return df.sort_values(["Group", "Document"], key=lambda s: s.map(order) if s.name == "Group" else s) \
        if not df.empty else df


ui.header("Reference", "Document library",
          "Every Markdown document in the repository: the reports, the runbook, the design notes, the tool guides. "
          "Search the text, open any document here, and answer \"where is that written?\" on the spot.")

lib = library()
if lib.empty:
    ui.missing("*.md files")
    st.stop()

c1, c2 = st.columns([1.6, 1])
with c1:
    query = st.text_input("Search the text of every document", placeholder="e.g. HVCI, calibration, 1,706, SMOTE",
                          key="doc_q", icon=":material/search:")
with c2:
    groups = st.multiselect("Groups", list(dict.fromkeys(lib["Group"])), key="doc_groups",
                            placeholder="All groups")
view = lib if not groups else lib[lib["Group"].isin(groups)]
if query:
    pattern = re.compile(re.escape(query), re.I)
    view = view.assign(Hits=view["text"].map(lambda t: len(pattern.findall(t))))
    view = view[view["Hits"] > 0].sort_values("Hits", ascending=False)
st.caption(f"{len(view)} of {len(lib)} documents" + (f" mention “{query}”" if query else ""))
cols = ["Group", "Document", "Title", "Lines", "Modified"] + (["Hits"] if query else [])
event = st.dataframe(view[cols], hide_index=True, width="stretch", height=320, on_select="rerun",
                     selection_mode="single-row", key="doc_table",
                     column_config={"Modified": st.column_config.DatetimeColumn(format="DD MMM YYYY")})
picked = event.selection.rows if event and event.selection else []
default = "final/PERFORMANCE_REPORT.md" if "final/PERFORMANCE_REPORT.md" in set(view["Document"]) else \
    (view["Document"].iloc[0] if len(view) else None)
doc_rel = view["Document"].iloc[picked[0]] if picked and picked[0] < len(view) else default
if doc_rel is None:
    st.stop()

row = lib[lib["Document"] == doc_rel].iloc[0]
st.subheader(row["Title"])
st.caption(f"{doc_rel} · {row['Lines']:,} lines · click a row above to open another document")
text = row["text"]
if query:
    pattern = re.compile(re.escape(query), re.I)
    hits = [ln.strip() for ln in text.splitlines() if pattern.search(ln)][:12]
    with st.expander(f"Lines mentioning “{query}” ({len(hits)} shown)", expanded=True, icon=":material/manage_search:"):
        for ln in hits:
            st.markdown(f"- {ui.esc(ln[:300])}", unsafe_allow_html=True)
mode = st.segmented_control("View", ["Rendered", "Source"], default="Rendered", key="doc_mode") or "Rendered"
with st.container(border=True, height=700):
    if mode == "Rendered":
        ui.render_md(text, (paths.REPO / doc_rel).parent)
    else:
        st.code(text, language="markdown")
st.download_button("Download this document", text.encode("utf-8"), file_name=Path(doc_rel).name,
                   mime="text/markdown", icon=":material/download:", key="doc_dl")
ui.footer(FILE)
