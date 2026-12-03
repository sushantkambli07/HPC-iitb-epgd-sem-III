import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import os
from pathlib import Path

__all__ = ["draw_grid_on_output", "run_object_prediction"]

def draw_grid_on_output(image_path, output_file_path, prediction=[]):

    GRID_ROWS, GRID_COLS = 8, 8

    # Choose which cells to color (1–64)
    # Get indexes from prediction list where value is 1,2,3
    green_cells = [i+1 for i, val in enumerate(prediction) if val == 1]
    red_cells = [i+1 for i, val in enumerate(prediction) if val == 2]
    blue_cells = [i+1 for i, val in enumerate(prediction) if val == 3]

    ALPHA = 140   # transparency (0 = transparent, 255 = solid)

    # -----------------------------
    # LOAD IMAGE
    # -----------------------------
    img = Image.open(image_path).convert("RGBA")
    W, H = img.size

    tile_w = W // GRID_COLS
    tile_h = H // GRID_ROWS

    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)


    # -----------------------------
    # HELPER: CELL INDEX → PIXEL BOX
    # -----------------------------
    def cell_box(cell_idx):
        i = cell_idx - 1
        row = i // GRID_COLS
        col = i % GRID_COLS
        x1 = col * tile_w
        y1 = row * tile_h
        return (x1, y1, x1 + tile_w, y1 + tile_h)


    # -----------------------------
    # FILL COLORED CELLS
    # -----------------------------
    for c in red_cells:
        draw.rectangle(cell_box(c), fill=(255, 0, 0, ALPHA))

    for c in blue_cells:
        draw.rectangle(cell_box(c), fill=(0, 0, 255, ALPHA))

    for c in green_cells:
        draw.rectangle(cell_box(c), fill=(0, 255, 0, ALPHA))


    # -----------------------------
    # DRAW GRID LINES
    # -----------------------------
    grid_overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    gdraw = ImageDraw.Draw(grid_overlay)

    for r in range(1, GRID_ROWS):
        gdraw.line([(0, r*tile_h), (W, r*tile_h)], fill=(255, 255, 0, 255), width=2)

    for c in range(1, GRID_COLS):
        gdraw.line([(c*tile_w, 0), (c*tile_w, H)], fill=(255, 255, 0, 255), width=2)


    # -----------------------------
    # DRAW CELL NUMBERS
    # -----------------------------
    num_overlay = Image.new("RGBA", img.size, (255,255,255,0))
    ndraw = ImageDraw.Draw(num_overlay)

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 40)
    except:
        font = ImageFont.load_default()

    for idx in range(1, GRID_ROWS * GRID_COLS + 1):
        x1, y1, _, _ = cell_box(idx)
        ndraw.text((x1 + 5, y1 + 5), str(idx), fill=(255, 255, 0, 255), font=font)


    # -----------------------------
    # COMPOSITE ALL LAYERS
    # -----------------------------
    result = Image.alpha_composite(img, overlay)
    result = Image.alpha_composite(result, grid_overlay)
    result = Image.alpha_composite(result, num_overlay)

    result.convert("RGB").save(output_file_path)
    print("Saved:", output_file_path)


def run_object_prediction(
    csv_file_path: str | None = None,
    test_image_dir: str | None = None,
    train_image_dir: str | None = None,
    output_dir: str | None = None,
):
    """Run object prediction overlay generation for images listed in a CSV.

    Parameters
    - csv_file_path: Path to CSV containing columns `ImageFileName`, `TrainOrTest`, and `c01..c64`.
    - test_image_dir: Directory containing test images.
    - train_image_dir: Directory containing train images.
    - output_dir: Directory to save marked images.
    """
    base_dir = Path(__file__).resolve().parent

    # Defaults relative to this file, preserving existing structure
    if csv_file_path is None:
        csv_file_path = str((base_dir / "../input/csv/group_03_output.csv").resolve())
    if test_image_dir is None:
        test_image_dir = str((base_dir / "../input/test_images/").resolve())
    if train_image_dir is None:
        train_image_dir = str((base_dir / "../input/train_images/").resolve())
    if output_dir is None:
        output_dir = str((base_dir / "../input/test_results/").resolve())

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_file_path)

    for idx, row in df.iterrows():
        image_name = row['ImageFileName']
        train_or_test = row['TrainOrTest']

        # Get prediction values (columns c01 to c64)
        prediction = row[[f'c{i:02d}' for i in range(1, 65)]].tolist()

        # Determine input folder based on TrainOrTest
        if train_or_test.lower() == 'train':
            # Preserve prior behavior: skip train rows (original code had a continue)
            # input_folder = train_image_dir
            continue
        else:  # Test
            input_folder = test_image_dir

        # Full paths
        input_image_path = os.path.join(input_folder, image_name)
        output_image_path = os.path.join(output_dir, f"marked_{image_name}")

        # Check if input image exists
        if os.path.exists(input_image_path):
            print(f"Processing {image_name} ({train_or_test})...")
            draw_grid_on_output(input_image_path, output_image_path, prediction)
        else:
            print(f"Warning: Image not found - {input_image_path}")

    print(f"\nProcessing complete! Marked images saved to {output_dir}")


if __name__ == "__main__":
    run_object_prediction()
