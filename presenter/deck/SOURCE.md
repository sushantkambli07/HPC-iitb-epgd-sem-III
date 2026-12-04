# Deck snapshot: where these files come from

The presentation lives on claude.ai as a Slides artifact. This folder holds an offline copy of its slide files, so the
presenter app can show the deck without a network connection or a claude.ai login.

| | |
|---|---|
| Artifact | **Cricket Detector — HPC Capstone (draft 1)** |
| Live link (private to its owner until shared) | https://claude.ai/artifact/WDDjxnYMTb81BvEfCwoiVE |
| Artifact version copied | `1796288028-7e27` |
| Copied on | 3 Dec 2026 |
| Files | `deck.json` (slide order, sections, fonts), `deck.css` (shared styles), `slides/*.html` (one `<section>` per slide; the `<aside>` holds the speaker notes) |

On 3 Dec the SHA-256 of every file equalled the artifact's own listing at that version.

**Local edits, 4 Dec 2026** (not yet on claude.ai): the cover shows the team's names in place of the `[Team member names]` placeholder, the cover wordmark reads *Cricket object detector*, and "Group 03" was removed from every slide footer. Re-apply these edits after refreshing the snapshot, or make them on claude.ai first.

## How the app shows it

`presenter/showcase/deck.py` wraps each slide in a 1920 × 1080 page with `deck.css`, swaps the two Slides-only
elements (`<x-icon>`, `<x-connector>`) for plain SVG/CSS, and scales the page to fit. Fonts (Inter, Space Grotesk,
JetBrains Mono) load from Google Fonts when online and fall back to Arial / Courier New offline.

## Exported PowerPoint or PDF (optional)

Open the live link, use the Slides viewer's export (PPTX or PDF), and save the file in `presenter/deck/exports/`.
The app's *Presentation deck* page then offers it for download and previews the PDF inline. The `exports` folder is
otherwise empty on purpose.

## Refreshing the snapshot after the deck changes

1. Easiest: ask Claude Code in this repository to "re-sync the deck snapshot from the claude.ai artifact". It reads the
   artifact's `project/` files and overwrites `deck.json`, `deck.css` and `slides/`.
2. By hand: in the claude.ai Slides editor, download the project files and copy `project/deck.json`, `project/deck.css`
   and `project/slides/*.html` over the files here.

Then update the version and date in the table above. New slides appear in the app automatically (it follows
`deck.json` → `order`).
