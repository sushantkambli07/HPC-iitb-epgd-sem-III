"""8x8 grid tagging GUI (Sem-1 notebook ``group_03_01_image_annotation``).

Click a cell to tag it with the selected category (Ball / Bat / Stump), then
"Save & Next" appends one row to the annotation CSV and writes a preview image
with the grid and coloured borders.

Differences from Sem-1 (safety):
* images already present in the output CSV are skipped (resume, no duplicates)
* preview images go to a separate folder and never overwrite source images
* clicking a tagged cell with the same category removes the tag (undo)

``tkinter`` is imported lazily so the rest of the package works on headless
machines (servers, cluster nodes) where Tk is not installed.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable
from pathlib import Path

from PIL import Image, ImageDraw

from cricket_detector.constants import GRID_SIZE, TILES_PER_IMAGE

logger = logging.getLogger(__name__)

CATEGORIES: dict[int, dict[str, str]] = {
    1: {"name": "Ball", "color": "#00FF00"},
    2: {"name": "Bat", "color": "#FF0000"},
    3: {"name": "Stump", "color": "#0000FF"},
}
DISPLAY_SIZE = 640
PAD = 10


def annotation_header() -> list[str]:
    header = ["imagename"]
    for k in range(TILES_PER_IMAGE):
        header.extend([f"cell_{k}_row", f"cell_{k}_column", f"cell_{k}_object_tag"])
    return header


def annotation_row(image_name: str, tagged: dict[tuple[int, int], int]) -> list[str]:
    """Serialise one image's tags in the wide CSV format (sorted by row, column)."""
    row: list[str] = [image_name]
    for (r, c), category in sorted(tagged.items()):
        row.extend([str(r), str(c), CATEGORIES[category]["name"]])
    row.extend([""] * (3 * (TILES_PER_IMAGE - len(tagged))))
    return row


def already_annotated(output_csv: Path) -> set[str]:
    if not output_csv.is_file():
        return set()
    with output_csv.open(newline="", encoding="utf-8") as handle:
        return {row["imagename"] for row in csv.DictReader(handle) if row.get("imagename")}


def save_preview(image_path: Path, tagged: dict[tuple[int, int], int], out_path: Path) -> None:
    """Write the image with grid lines and coloured borders around tagged cells."""
    with Image.open(image_path) as source:
        img = source.convert("RGB")
    draw = ImageDraw.Draw(img)
    width, height = img.size
    cell_w, cell_h = width / GRID_SIZE, height / GRID_SIZE
    for i in range(GRID_SIZE + 1):
        draw.line([(i * cell_w, 0), (i * cell_w, height)], fill="#CCCCCC", width=2)
        draw.line([(0, i * cell_h), (width, i * cell_h)], fill="#CCCCCC", width=2)
    for (r, c), category in tagged.items():
        x1, y1 = c * cell_w, r * cell_h
        draw.rectangle([x1, y1, x1 + cell_w, y1 + cell_h],
                       outline=CATEGORIES[category]["color"], width=6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def launch_tagger(
    image_folder: Path, output_csv: Path, overlay_dir: Path, extensions: Iterable[str]
) -> None:
    """Open the tagging window (blocks until the window is closed)."""
    import tkinter as tk
    from tkinter import messagebox

    from PIL import ImageTk

    allowed = {e.lower() for e in extensions} | {".bmp"}
    done = already_annotated(output_csv)
    images = sorted(
        p for p in image_folder.iterdir() if p.is_file() and p.suffix.lower() in allowed
        and p.name not in done
    ) if image_folder.is_dir() else []
    if not images:
        logger.info("Nothing to tag in %s (%d already annotated)", image_folder, len(done))
        return
    if not output_csv.is_file():
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(annotation_header())

    root = tk.Tk()
    root.title(f"Image Grid Tagger - {GRID_SIZE}x{GRID_SIZE}")
    root.geometry("1000x720")
    state = {"index": 0, "tagged": {}, "photo": None, "size": (1, 1)}
    category = tk.IntVar(value=1)

    left = tk.Frame(root, bg="#e1e1e1")
    left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    canvas = tk.Canvas(left, bg="#e1e1e1", highlightthickness=0)
    canvas.pack(expand=True, padx=10, pady=10)
    right = tk.Frame(root, width=300, bg="white", padx=20, pady=20)
    right.pack(side=tk.RIGHT, fill=tk.Y)
    right.pack_propagate(False)

    tk.Label(right, text="Select Category", font=("Arial", 16, "bold"), bg="white").pack(pady=(0, 15))
    counters: dict[int, tk.Label] = {}
    for cat_id, info in CATEGORIES.items():
        row = tk.Frame(right, bg="white")
        row.pack(fill=tk.X, pady=4)
        tk.Radiobutton(row, text=f"{cat_id}. {info['name']}", variable=category, value=cat_id,
                       bg="white", font=("Arial", 12), selectcolor="white").pack(side=tk.LEFT)
        tk.Label(row, bg=info["color"], width=3, relief=tk.SOLID, borderwidth=1).pack(side=tk.RIGHT)
    tk.Label(right, text="Tagged Cells", font=("Arial", 14, "bold"), bg="white").pack(pady=(15, 5))
    for cat_id, info in CATEGORIES.items():
        row = tk.Frame(right, bg="white")
        row.pack(fill=tk.X)
        tk.Label(row, text=f"{info['name']}:", bg="white", width=8, anchor="w").pack(side=tk.LEFT)
        counters[cat_id] = tk.Label(row, text="0", bg="white", font=("Arial", 10, "bold"),
                                    fg=info["color"])
        counters[cat_id].pack(side=tk.LEFT)
    status = tk.Label(right, text="", bg="white", fg="#666666", font=("Arial", 9))
    status.pack(side=tk.BOTTOM, pady=10)

    def refresh_counters() -> None:
        for cat_id, label in counters.items():
            label.config(text=str(sum(1 for v in state["tagged"].values() if v == cat_id)))

    def draw() -> None:
        canvas.delete("all")
        w, h = state["size"]
        canvas.config(width=w + 2 * PAD, height=h + 2 * PAD)
        canvas.create_image(PAD, PAD, image=state["photo"], anchor=tk.NW)
        cw, ch = w / GRID_SIZE, h / GRID_SIZE
        for i in range(GRID_SIZE + 1):
            canvas.create_line(PAD + i * cw, PAD, PAD + i * cw, PAD + h, fill="#CCCCCC")
            canvas.create_line(PAD, PAD + i * ch, PAD + w, PAD + i * ch, fill="#CCCCCC")
        for (r, c), cat in state["tagged"].items():
            x1, y1 = PAD + c * cw, PAD + r * ch
            canvas.create_rectangle(x1, y1, x1 + cw, y1 + ch, outline=CATEGORIES[cat]["color"],
                                    width=4)

    def load() -> None:
        if state["index"] >= len(images):
            messagebox.showinfo("Done", "All images have been processed!")
            root.destroy()
            return
        path = images[state["index"]]
        state["tagged"] = {}
        refresh_counters()
        status.config(text=f"Image {state['index'] + 1} of {len(images)}\n{path.name}")
        try:
            with Image.open(path) as source:
                img = source.convert("RGB")
            img.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS)
        except Exception as exc:  # noqa: BLE001 - show and skip
            messagebox.showerror("Error", f"Could not load image: {exc}")
            state["index"] += 1
            load()
            return
        state["photo"] = ImageTk.PhotoImage(img)
        state["size"] = img.size
        draw()

    def on_click(event: tk.Event) -> None:
        w, h = state["size"]
        x, y = event.x - PAD, event.y - PAD
        if not (0 <= x < w and 0 <= y < h):
            return
        cell = (int(y / (h / GRID_SIZE)), int(x / (w / GRID_SIZE)))
        if state["tagged"].get(cell) == category.get():
            del state["tagged"][cell]  # second click with the same category = undo
        else:
            state["tagged"][cell] = category.get()
        draw()
        refresh_counters()

    def save_and_next() -> None:
        path = images[state["index"]]
        if not state["tagged"] and not messagebox.askyesno(
            "No Tags", "No cells tagged - save this image as all Background?"
        ):
            return
        try:
            with output_csv.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(annotation_row(path.name, state["tagged"]))
            save_preview(path, state["tagged"], overlay_dir / path.name)
        except OSError as exc:
            messagebox.showerror("Error", f"Could not save:\n{exc}")
            return
        logger.info("Saved %d tagged cell(s) for %s", len(state["tagged"]), path.name)
        state["index"] += 1
        load()

    def skip() -> None:
        state["index"] += 1
        load()

    def clear() -> None:
        state["tagged"] = {}
        draw()
        refresh_counters()

    buttons = tk.Frame(right, bg="white", pady=20)
    buttons.pack(side=tk.BOTTOM, fill=tk.X)
    for text, command in (("Clear Grid", clear), ("Save & Next", save_and_next),
                          ("Skip Image", skip)):
        tk.Button(buttons, text=text, command=command, bg="#E0E0E0", font=("Arial", 11),
                  relief=tk.RAISED, borderwidth=2, cursor="hand2").pack(fill=tk.X, pady=5)

    canvas.bind("<Button-1>", on_click)
    load()
    root.mainloop()
