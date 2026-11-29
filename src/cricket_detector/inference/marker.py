"""Draw prediction overlays on images (Sem-1 notebook 07).

Colours follow the annotation tool: Ball = green, Bat = red, Stump = blue,
with a yellow 8x8 grid and cell numbers 1-64.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from joblib import Parallel, delayed, effective_n_jobs
from PIL import Image, ImageDraw, ImageFont

from cricket_detector.constants import GRID_SIZE

logger = logging.getLogger(__name__)

CLASS_COLOURS: dict[int, tuple[int, int, int]] = {
    1: (0, 255, 0),  # Ball
    2: (255, 0, 0),  # Bat
    3: (0, 0, 255),  # Stump
}
GRID_COLOUR = (255, 255, 0, 255)
_FONT_CANDIDATES = ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf")


def _font(size: int) -> ImageFont.ImageFont:
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_prediction_overlay(
    image_path: Path,
    output_path: Path,
    cells: Sequence[int],
    *,
    alpha: int = 140,
    font_size: int = 40,
    draw_numbers: bool = True,
) -> Path:
    """Write ``image_path`` with coloured predicted cells to ``output_path``.

    ``cells`` holds 64 class ids in row-major order (the c01..c64 columns).
    """
    if len(cells) != GRID_SIZE * GRID_SIZE:
        raise ValueError(f"Expected {GRID_SIZE * GRID_SIZE} cell values, got {len(cells)}")
    with Image.open(image_path) as source:
        img = source.convert("RGBA")
    width, height = img.size
    tile_w, tile_h = width // GRID_SIZE, height // GRID_SIZE

    def cell_box(index: int) -> tuple[int, int, int, int]:
        row, col = divmod(index, GRID_SIZE)
        x1, y1 = col * tile_w, row * tile_h
        return (x1, y1, x1 + tile_w, y1 + tile_h)

    fill = Image.new("RGBA", img.size, (255, 255, 255, 0))
    fill_draw = ImageDraw.Draw(fill)
    # Same paint order as Sem-1: Bat, Stump, then Ball on top.
    for cls in (2, 3, 1):
        for index, value in enumerate(cells):
            if int(value) == cls:
                fill_draw.rectangle(cell_box(index), fill=(*CLASS_COLOURS[cls], alpha))

    grid = Image.new("RGBA", img.size, (255, 255, 255, 0))
    grid_draw = ImageDraw.Draw(grid)
    for r in range(1, GRID_SIZE):
        grid_draw.line([(0, r * tile_h), (width, r * tile_h)], fill=GRID_COLOUR, width=2)
    for c in range(1, GRID_SIZE):
        grid_draw.line([(c * tile_w, 0), (c * tile_w, height)], fill=GRID_COLOUR, width=2)

    result = Image.alpha_composite(Image.alpha_composite(img, fill), grid)
    if draw_numbers:
        numbers = Image.new("RGBA", img.size, (255, 255, 255, 0))
        num_draw = ImageDraw.Draw(numbers)
        font = _font(font_size)
        for index in range(GRID_SIZE * GRID_SIZE):
            x1, y1, _, _ = cell_box(index)
            num_draw.text((x1 + 5, y1 + 5), str(index + 1), fill=GRID_COLOUR, font=font)
        result = Image.alpha_composite(result, numbers)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output_path)
    return output_path


def draw_overlays(
    jobs: Sequence[tuple[Path, Path, Sequence[int]]],
    n_jobs: int | None = None,
    **style,
) -> list[Path]:
    """Draw every ``(image_path, output_path, cells)`` job; returns the written paths in order.

    ``n_jobs`` (``marker.n_jobs``, A4): worker processes, one image per task. Each overlay is
    independent and deterministic, so the files are the same as with one process.
    """
    if n_jobs is None or effective_n_jobs(n_jobs) <= 1 or len(jobs) < 2:
        return [draw_prediction_overlay(src, dst, cells, **style) for src, dst, cells in jobs]
    return Parallel(n_jobs=n_jobs)(
        delayed(draw_prediction_overlay)(src, dst, cells, **style) for src, dst, cells in jobs
    )
