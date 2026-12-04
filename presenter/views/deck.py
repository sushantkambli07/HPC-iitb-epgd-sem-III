import streamlit as st

from showcase import deck, paths, ui

FILE = "views/deck.py"
LIVE_URL = "https://claude.ai/artifact/WDDjxnYMTb81BvEfCwoiVE"

ui.header("Start here", "Presentation deck",
          "The 26-slide deck built for the talk, shown from an offline copy in <code>presenter/deck/</code>. "
          "Present it here with speaker notes, as a keyboard-driven deck, or from the downloaded file in a "
          "browser tab at full screen.")

if not deck.available():
    ui.missing("The deck snapshot (presenter/deck/deck.json)", "See presenter/deck/SOURCE.md.")
    st.stop()

slides = deck.slides()
titles = [f"{s.index + 1:>2} · {s.title}" for s in slides]

top = st.columns([1.4, 1, 1, 1])
with top[0]:
    mode = st.segmented_control("View", ["Slide + speaker notes", "Keyboard deck", "All slides"],
                                default="Slide + speaker notes", key="deck_mode")
with top[1]:
    height = st.select_slider("Slide size", options=[420, 480, 540, 600, 660, 720, 800], value=600,
                              key="deck_height", help="Height of the slide frame in pixels")
with top[2]:
    st.download_button("Download offline deck (HTML)", deck.deck_html(), file_name="cricket_detector_hpc_deck.html",
                       mime="text/html", icon=":material/download:",
                       help="One self-contained page: open it in a browser, press F for full screen, N for notes.")
with top[3]:
    st.link_button("Open the live deck on claude.ai", LIVE_URL, icon=":material/open_in_new:",
                   help="The editable original (Slides artifact). Exports to PPTX / PDF from its viewer.")

if mode == "Keyboard deck":
    start = st.session_state.get("deck_idx", 0)
    st.caption("Click the slide first, then use ← → (or click the left / right half). F = full screen, "
               "N = notes. Hover the bottom edge for controls.")
    st.iframe(deck.deck_html(start=start), height=height, alt="Presentation deck, keyboard controlled")
elif mode == "All slides":
    st.iframe(deck.grid_html(columns=4, thumb_width=300), height=1150, alt="All slides of the deck as thumbnails")
else:
    if "deck_idx" not in st.session_state:
        st.session_state.deck_idx = 0
    # Buttons and the selectbox both move deck_idx; the selectbox shows it (set before the widget is drawn).
    st.session_state.deck_pick = titles[st.session_state.deck_idx]

    def go(delta: int) -> None:
        st.session_state.deck_idx = max(0, min(len(slides) - 1, st.session_state.deck_idx + delta))

    def pick() -> None:
        st.session_state.deck_idx = titles.index(st.session_state.deck_pick)

    nav = st.columns([0.6, 4, 0.6])
    with nav[0]:
        st.button("Previous", on_click=go, args=(-1,), icon=":material/chevron_left:", width="stretch",
                  disabled=st.session_state.deck_idx == 0)
    with nav[1]:
        st.selectbox("Slide", titles, key="deck_pick", on_change=pick, label_visibility="collapsed")
    with nav[2]:
        st.button("Next", on_click=go, args=(1,), icon=":material/chevron_right:", width="stretch",
                  disabled=st.session_state.deck_idx == len(slides) - 1)

    slide = slides[st.session_state.deck_idx]
    st.iframe(deck.single_slide_html(slide), height=height, alt=f"Slide {slide.index + 1}: {slide.title}")
    st.progress((slide.index + 1) / len(slides), text=f"Slide {slide.index + 1} of {len(slides)} · {slide.section}")
    with st.container(border=True):
        st.markdown("**Speaker notes**")
        st.write(slide.notes or "(no notes on this slide)")

exports = sorted(p for p in (paths.DECK_DIR / "exports").glob("*") if p.suffix.lower() in (".pptx", ".pdf"))
with st.expander("PowerPoint / PDF exports", icon=":material/description:", expanded=bool(exports)):
    if not exports:
        st.markdown("No export yet. Open the live deck, export it as **PPTX** or **PDF** from the Slides viewer, and "
                    "save the file in `presenter/deck/exports/`. It then appears here for download, and a PDF "
                    "is previewed inline.")
    for p in exports:
        mime = ("application/pdf" if p.suffix.lower() == ".pdf"
                else "application/vnd.openxmlformats-officedocument.presentationml.presentation")
        st.download_button(f"Download {p.name}", p.read_bytes(), file_name=p.name, mime=mime,
                           icon=":material/download:", key=f"dl_{p.name}")
        if p.suffix.lower() == ".pdf":
            try:
                st.pdf(str(p), height=640)
            except Exception as exc:  # st.pdf needs the optional streamlit-pdf component
                st.caption(f"Inline PDF preview unavailable ({exc}); use the download button.")

with st.expander("Deck outline: sections and slides", icon=":material/list:"):
    current = None
    for s in slides:
        if s.section != current:
            current = s.section
            st.markdown(f"**{current}**")
        st.markdown(f"- {s.index + 1}. {s.title}")
    st.caption("Snapshot of artifact version 1796288028-7e27 (3 Dec 2026). How to refresh it: "
               "presenter/deck/SOURCE.md.")

ui.footer(FILE)
