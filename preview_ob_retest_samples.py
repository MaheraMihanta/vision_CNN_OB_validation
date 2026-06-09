"""Build a contact sheet for quick visual inspection of generated samples."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview generated OB retest samples.")
    parser.add_argument("--dataset-dir", default="vision_ob_retest/runtime/ob_retest_dataset")
    parser.add_argument("--output-file", default="preview_samples.png")
    parser.add_argument("--samples-per-label", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    labels_path = dataset_dir / "labels.csv"
    if not labels_path.exists():
        raise SystemExit(f"Missing labels file: {labels_path}")

    frame = pd.read_csv(labels_path)
    rows = []
    for label, group in frame.groupby("label", sort=True):
        sample_count = min(args.samples_per_label, len(group))
        rows.extend(group.sample(sample_count, random_state=args.seed).to_dict("records"))

    if not rows:
        raise SystemExit("No samples to preview.")

    thumbs = []
    for row in rows:
        image = Image.open(dataset_dir / row["image"]).convert("RGB").resize((160, 160))
        canvas = Image.new("RGB", (160, 196), (250, 250, 248))
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        text = f"{row['label']}\n{row['ob_direction']} {row['observation_index']}"
        draw.multiline_text((4, 164), text, fill=(20, 20, 20), font=ImageFont.load_default(), spacing=2)
        thumbs.append(canvas)

    columns = min(6, len(thumbs))
    rows_count = (len(thumbs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 160, rows_count * 196), (235, 235, 232))
    for index, thumb in enumerate(thumbs):
        x = (index % columns) * 160
        y = (index // columns) * 196
        sheet.paste(thumb, (x, y))

    output_path = dataset_dir / args.output_file
    sheet.save(output_path)
    print(f"Preview written to {output_path}")


if __name__ == "__main__":
    main()

