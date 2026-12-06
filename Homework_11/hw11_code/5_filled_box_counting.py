
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# 1. Filled Box Counting
# --------------------------------------------------

def box_count(mask, s):
    """Count boxes containing at least one foreground pixel."""
    h, w = mask.shape

    pad_h = (-h) % s
    pad_w = (-w) % s

    padded = np.pad(
        mask,
        ((0, pad_h), (0, pad_w)),
        mode="constant",
        constant_values=0
    )

    ph, pw = padded.shape

    boxes = padded.reshape(
        ph // s, s,
        pw // s, s
    )

    occupied = np.any(boxes, axis=(1, 3))

    return int(occupied.sum())


# --------------------------------------------------
# 2. Fractal Dimension
# --------------------------------------------------

def extract_features(mask):
    mask = mask > 0

    if not mask.any():
        return np.nan, [], []

    h, w = mask.shape

    max_power = int(np.floor(np.log2(min(h, w))))

    sizes = [
        2 ** k
        for k in range(max_power + 1)
    ][::-1]

    counts = [
        box_count(mask, s)
        for s in sizes
    ]

    if len(sizes) < 2:
        return np.nan, sizes, counts

    x = np.log(1.0 / np.asarray(sizes, dtype=float))
    y = np.log(np.asarray(counts, dtype=float))

    dimension, intercept = np.polyfit(x, y, 1)

    return float(dimension), sizes, counts


# --------------------------------------------------
# 3. Instance Extraction
# --------------------------------------------------

def iter_objects(labels):
    for j in np.unique(labels):
        if j == 0:
            continue

        ys, xs = np.where(labels == j)

        x = int(xs.min())
        y = int(ys.min())

        w = int(xs.max()) - x + 1
        h = int(ys.max()) - y + 1

        roi = labels[y:y+h, x:x+w] == j

        yield (
            int(j), x, y, w, h,
            int(roi.sum()), roi
        )


# --------------------------------------------------
# 4. Process One Label Mask
# --------------------------------------------------

def process_mask(path):
    labels = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if labels is None:
        raise ValueError(f"Cannot read: {path}")

    if labels.ndim != 2 or labels.dtype != np.uint16:
        raise ValueError(
            f"Expected uint16 label mask: {path}"
        )

    frame_id = int(path.stem)

    for j, x, y, w, h, area, roi in iter_objects(labels):

        dimension, sizes, counts = extract_features(roi)

        yield {
            "frame_id": frame_id,
            "mask_file": path.name,
            "component_id": j,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "area_pixels": area,
            "box_counting_dimension": dimension
        }


# --------------------------------------------------
# 5. Batch Processing
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mask_path",
        type=Path
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("box_counting_features.csv")
    )

    args = parser.parse_args()

    if args.mask_path.is_file():
        paths = [args.mask_path]
    elif args.mask_path.is_dir():
        paths = sorted(args.mask_path.glob("*.png"))
    else:
        raise FileNotFoundError(args.mask_path)

    if not paths:
        raise ValueError("No label masks found.")

    columns = [
        "frame_id",
        "mask_file",
        "component_id",
        "x",
        "y",
        "width",
        "height",
        "area_pixels",
        "box_counting_dimension"
    ]

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_objects = 0

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()

        for path in paths:
            rows = list(process_mask(path))

            writer.writerows(rows)
            total_objects += len(rows)

            print(
                f"{path.name}: "
                f"{len(rows)} instances"
            )

    print(f"Processed masks: {len(paths)}")
    print(f"Total instances: {total_objects}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
