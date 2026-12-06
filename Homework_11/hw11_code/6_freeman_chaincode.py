
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# 1. Freeman 8-direction Encoding
# --------------------------------------------------

DIRECTION_MAP = {
    (1, 0): 0,     # Right
    (1, -1): 1,    # Upper right
    (0, -1): 2,    # Up
    (-1, -1): 3,   # Upper left
    (-1, 0): 4,    # Left
    (-1, 1): 5,    # Lower left
    (0, 1): 6,     # Down
    (1, 1): 7      # Lower right
}


# --------------------------------------------------
# 2. Boundary Extraction
# --------------------------------------------------

def extract_contours(mask):

    binary = (mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    return contours


# --------------------------------------------------
# 3. Freeman Chain Code
# --------------------------------------------------

def freeman_chain_code(contour):

    points = contour.reshape(-1, 2)

    if len(points) < 2:
        return np.empty(0, dtype=np.uint8)

    # Use a consistent clockwise traversal.
    if cv2.contourArea(contour, oriented=True) < 0:
        points = points[::-1]

    # Include the movement from the last point
    # back to the first point.
    closed = np.vstack([points, points[0]])

    movements = np.diff(closed, axis=0)

    codes = []

    for dx, dy in movements:

        dx = int(dx)
        dy = int(dy)

        if dx == 0 and dy == 0:
            continue

        if (dx, dy) not in DIRECTION_MAP:
            raise ValueError(
                f"Invalid contour movement: {dx}, {dy}"
            )

        codes.append(DIRECTION_MAP[(dx, dy)])

    return np.asarray(codes, dtype=np.uint8)


# --------------------------------------------------
# 4. Normalized Direction Histogram
# --------------------------------------------------

def extract_features(mask):

    contours = extract_contours(mask)

    counts = np.zeros(8, dtype=np.int64)

    for contour in contours:

        codes = freeman_chain_code(contour)

        if codes.size:
            counts += np.bincount(
                codes,
                minlength=8
            )

    total = counts.sum()

    if total == 0:
        return np.full(8, np.nan)

    histogram = counts.astype(float) / total

    return histogram


# --------------------------------------------------
# 5. Instance Extraction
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
# 6. Process One Label Mask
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

        features = extract_features(roi)

        row = {
            "frame_id": frame_id,
            "mask_file": path.name,
            "component_id": j,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "area_pixels": area
        }

        for k in range(8):
            row[f"chain_direction_{k}"] = float(features[k])

        yield row


# --------------------------------------------------
# 7. Batch Processing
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
        default=Path("chain_code_features.csv")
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
        "area_pixels"
    ]

    columns += [
        f"chain_direction_{k}"
        for k in range(8)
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
