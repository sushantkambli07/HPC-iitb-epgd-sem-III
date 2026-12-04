"""Render the claude.ai Slides deck snapshot (presenter/deck/) as plain HTML.

Each slide file is one ``<section>`` on a fixed 1920 x 1080 canvas, styled by ``deck.css``. Only two elements
are specific to the Slides runtime, and both are replaced here: ``<x-icon name="...">`` by an inline SVG icon and
``<x-connector>`` (a flow arrow between cards) by a CSS arrow. ``<aside>`` holds the speaker notes.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from . import paths

# Line icons (24 x 24, stroke = currentColor) for the icon names the deck uses.
_ICONS = {
    "Chart": '<path d="M3 3v18h18"/><path d="M8 17v-5"/><path d="M13 17V8"/><path d="M18 17v-9"/>',
    "Clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "Code": '<path d="M8 7l-5 5 5 5"/><path d="M16 7l5 5-5 5"/><path d="M14 4l-4 16"/>',
    "Database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
                '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "Lightning": '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
    "Search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
    "Settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9L7 7M17 17l2.1 2.1'
                'M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "Verified": '<path d="M12 2l2.4 1.8 3-.2.9 2.9 2.4 1.8-.9 2.9.9 2.9-2.4 1.8-.9 2.9-3-.2L12 22l-2.4-1.8-3 .2'
                '-.9-2.9-2.4-1.8.9-2.9-.9-2.9 2.4-1.8.9-2.9 3 .2z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    "Check": '<path d="M5 12l5 5 9-10"/>',
    "Warning": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/>',
    "Lightbulb": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.5c.8.8 1 1.5 1 2.5h6c0-1 .2-1.7 1-2.5'
                 'A6 6 0 0 0 12 3z"/>',
}
_ICON_FALLBACK = '<circle cx="12" cy="12" r="8"/>'

_BASE_CSS = """
html, body { margin: 0; padding: 0; background: #0B0F1A; overflow: hidden; }
h1, h2, h3, p, ul, ol { margin: 0; }
table { border-collapse: collapse; }
.mtable tr + tr td { border-top: 1px solid #E1E4EB; }
section { position: relative; width: 1920px; height: 1080px; box-sizing: border-box; overflow: hidden; flex: none; }
aside { display: none !important; }
.x-icon { display: inline-block; flex-shrink: 0; }
.x-icon svg { width: 100%; height: 100%; display: block; }
.x-conn { display: block; position: relative; border-style: none; border-top-style: solid; border-color: currentColor; }
.x-conn.head-end::after { content: ""; position: absolute; right: -2px; top: -8px; border-left: 12px solid currentColor;
  border-top: 7px solid transparent; border-bottom: 7px solid transparent; }
"""

_FIT_SCRIPT = """
<script>
(function () {
  function fit() {
    var c = document.getElementById('canvas');
    var s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    c.style.transform = 'scale(' + s + ')';
  }
  window.addEventListener('resize', fit); fit();
})();
</script>
"""

_STAGE_CSS = """
#stage { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; }
#canvas { width: 1920px; height: 1080px; flex: none; transform-origin: center center; }
"""


@dataclass(frozen=True)
class Slide:
    index: int          # 0-based position in the deck
    name: str
    title: str
    section: str        # description of the outline section it belongs to
    notes: str
    body: str           # the <section> markup, Slides-only elements replaced


def _attr(attrs: str, name: str) -> str | None:
    m = re.search(rf'\b{name}="([^"]*)"', attrs)
    return m.group(1) if m else None


def _replace_runtime_elements(markup: str) -> str:
    def icon(m: re.Match) -> str:
        attrs = m.group(1)
        name, cls = _attr(attrs, "name") or "", _attr(attrs, "class") or ""
        svg = (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
               f'stroke-linecap="round" stroke-linejoin="round">{_ICONS.get(name, _ICON_FALLBACK)}</svg>')
        return f'<span class="{cls} x-icon" role="img" aria-label="{html.escape(name)}">{svg}</span>'

    def connector(m: re.Match) -> str:
        attrs = m.group(1)
        cls, head = _attr(attrs, "class") or "", _attr(attrs, "head") or "end"
        heads = " head-end" if head in ("end", "both") else ""
        return f'<div class="{cls} x-conn{heads}"></div>'

    markup = re.sub(r"<x-icon\b([^>]*)>\s*</x-icon>", icon, markup)
    markup = re.sub(r"<x-icon\b([^>]*)/>", icon, markup)
    markup = re.sub(r"<x-connector\b([^>]*)>\s*</x-connector>", connector, markup)
    return re.sub(r"<x-connector\b([^>]*)/>", connector, markup)


def _text(fragment: str) -> str:
    fragment = re.sub(r"<br\s*/?>", " ", fragment)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def available() -> bool:
    return (paths.DECK_DIR / "deck.json").is_file()


@lru_cache(maxsize=1)
def manifest() -> dict:
    return json.loads((paths.DECK_DIR / "deck.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def css() -> str:
    return (paths.DECK_DIR / "deck.css").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def slides() -> tuple[Slide, ...]:
    man = manifest()
    order = man["order"]
    starts = {v["start"]: v["description"] for v in man.get("sections", {}).values()}
    out, section = [], ""
    for i, name in enumerate(order):
        path = paths.DECK_DIR / "slides" / f"{name}.html"
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8")
        section = starts.get(name, section)
        notes_m = re.search(r"<aside>(.*?)</aside>", raw, re.S)
        title_m = (re.search(r'class="[^"]*\btitle\b[^"]*"[^>]*>(.*?)</h[123]>', raw, re.S)
                   or re.search(r'class="cover-title[^"]*"[^>]*>(.*?)</h1>', raw, re.S)
                   or re.search(r'class="close-statement[^"]*"[^>]*>(.*?)</', raw, re.S)
                   or re.search(r"<h[123][^>]*>(.*?)</h[123]>", raw, re.S))
        body = re.sub(r"<aside>.*?</aside>", "", raw, flags=re.S)
        body = _replace_runtime_elements(body)
        # Page number: the deck's CSS counts sections; set the counter so each slide shows its own place.
        body = re.sub(r"<section\b", f'<section style="counter-set: page {i}"', body, count=1)
        out.append(Slide(i, name, _text(title_m.group(1)) if title_m else name, section,
                         _text(notes_m.group(1)) if notes_m else "", body))
    return tuple(out)


def _head(extra_css: str = "", title: str | None = None) -> str:
    fonts = "".join(f'<link rel="stylesheet" href="{html.escape(face["href"])}">'
                    for face in manifest().get("faces", {}).values())
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title or manifest()['title'])}"
            f"</title>{fonts}<style>{_BASE_CSS}{css()}{_STAGE_CSS}{extra_css}</style></head>")


def single_slide_html(slide: Slide) -> str:
    """One slide, scaled to fit the frame, animations replay on every render."""
    return f"{_head()}<body><div id='stage'><div id='canvas'>{slide.body}</div></div>{_FIT_SCRIPT}</body></html>"


def grid_html(columns: int = 4, thumb_width: int = 320) -> str:
    """Every slide as a numbered thumbnail (static: no animations)."""
    scale = thumb_width / 1920
    thumb_height = round(1080 * scale)
    cells = []
    for s in slides():
        cells.append(
            f"<div class='cell'><div class='thumb' style='width:{thumb_width}px;height:{thumb_height}px'>"
            f"<div style='transform:scale({scale});transform-origin:top left;width:1920px;height:1080px'>{s.body}</div>"
            f"</div><div class='cap'><b>{s.index + 1}</b> {html.escape(s.title)}</div></div>")
    extra = (f"body{{overflow:auto;background:#F5F6F9}} .grid{{display:grid;grid-template-columns:repeat({columns},"
             f"{thumb_width}px);gap:18px;padding:12px;justify-content:center}} .thumb{{overflow:hidden;border-radius:8px;"
             f"box-shadow:0 2px 10px rgba(16,24,40,.15)}} .cap{{font:13px Inter,Arial,sans-serif;color:#3E4A5E;"
             f"margin-top:6px;width:{thumb_width}px}} .rise,.fade{{animation:none!important}}")
    return f"{_head(extra)}<body><div class='grid'>{''.join(cells)}</div></body></html>"


def deck_html(start: int = 0, standalone: bool = False) -> str:
    """The whole deck in one page, driven by the keyboard.

    Keys: → / Space / PageDown next, ← / PageUp back, Home / End, F full screen, N speaker notes (standalone).
    """
    sections = "".join(f"<div class='slide' data-i='{s.index}'>{s.body}</div>" for s in slides())
    notes = json.dumps([s.notes for s in slides()])
    titles = json.dumps([s.title for s in slides()])
    extra = """
.slide { display: none; } .slide.on { display: block; }
#hud { position: fixed; left: 0; right: 0; bottom: 0; display: flex; align-items: center; gap: 10px; padding: 6px 12px;
  font: 13px Inter, Arial, sans-serif; color: #C3CADB; background: rgba(14,21,38,.82); opacity: .0; transition: opacity .2s; }
body:hover #hud { opacity: 1; }
#hud button { background: #1F2A44; color: #EEF1F7; border: 0; border-radius: 6px; padding: 4px 10px; cursor: pointer; font: inherit; }
#bar { position: fixed; left: 0; top: 0; height: 3px; background: #A3AAFF; transition: width .2s; }
#notes { position: fixed; left: 0; right: 0; bottom: 34px; max-height: 38%; overflow: auto; display: none; padding: 14px 18px;
  font: 16px/1.5 Inter, Arial, sans-serif; color: #EEF1F7; background: rgba(14,21,38,.95); }
"""
    script = f"""
<script>
(function () {{
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var NOTES = {notes}, TITLES = {titles};
  var i = Math.max(0, Math.min({start}, slides.length - 1));
  function show(n) {{
    i = Math.max(0, Math.min(n, slides.length - 1));
    slides.forEach(function (s, k) {{ s.classList.toggle('on', k === i); }});
    document.getElementById('pos').textContent = (i + 1) + ' / ' + slides.length + ' · ' + TITLES[i];
    document.getElementById('bar').style.width = ((i + 1) / slides.length * 100) + '%';
    document.getElementById('notes').textContent = NOTES[i] || '(no notes)';
    if (window.location.hash !== '#' + (i + 1)) history.replaceState(null, '', '#' + (i + 1));
  }}
  function full() {{
    var el = document.documentElement;
    if (!document.fullscreenElement) {{ (el.requestFullscreen || el.webkitRequestFullscreen).call(el); }}
    else {{ document.exitFullscreen(); }}
  }}
  function notes() {{ var n = document.getElementById('notes'); n.style.display = n.style.display === 'block' ? 'none' : 'block'; }}
  document.addEventListener('keydown', function (e) {{
    if (['ArrowRight', 'PageDown', ' ', 'Enter'].indexOf(e.key) >= 0) {{ show(i + 1); e.preventDefault(); }}
    else if (['ArrowLeft', 'PageUp', 'Backspace'].indexOf(e.key) >= 0) {{ show(i - 1); e.preventDefault(); }}
    else if (e.key === 'Home') show(0); else if (e.key === 'End') show(slides.length - 1);
    else if (e.key === 'f' || e.key === 'F') full(); else if (e.key === 'n' || e.key === 'N') notes();
  }});
  document.getElementById('stage').addEventListener('click', function (e) {{
    if (e.clientX > window.innerWidth / 2) show(i + 1); else show(i - 1);
  }});
  document.getElementById('prev').onclick = function () {{ show(i - 1); }};
  document.getElementById('next').onclick = function () {{ show(i + 1); }};
  document.getElementById('fs').onclick = full;
  document.getElementById('nt').onclick = notes;
  var h = parseInt((window.location.hash || '').slice(1), 10);
  show(isNaN(h) ? i : h - 1);
  window.focus();
}})();
</script>"""
    hud = ("<div id='hud'><button id='prev'>◀</button><button id='next'>▶</button><span id='pos'></span>"
           "<span style='flex:1'></span><span>← → keys · click left/right · F full screen · N notes</span>"
           "<button id='nt'>Notes</button><button id='fs'>Full screen</button></div>")
    return (f"{_head(extra)}<body><div id='bar'></div><div id='stage'><div id='canvas'>{sections}</div></div>"
            f"<div id='notes'></div>{hud}{_FIT_SCRIPT}{script}</body></html>")
