
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

GT_COLUMNS = [
    "frame_id",
    "object_id",
    "x",
    "y",
    "width",
    "height",
    "class",
    "species",
    "occlusion",
    "noise"
]


# --------------------------------------------------
# 2. Load Ground Truth Annotations
# --------------------------------------------------

def load_gt(path, frame_offset=0):

    gt = pd.read_csv(
        path,
        header=None,
        names=GT_COLUMNS
    )

    numeric_columns = [
        "frame_id",
        "object_id",
        "x",
        "y",
        "width",
        "height"
    ]

    gt[numeric_columns] = gt[numeric_columns].apply(
        pd.to_numeric,
        errors="raise"
    )

    gt["frame_id"] += frame_offset

    if gt[numeric_columns].isna().any().any():
        raise ValueError("Missing GT annotation values.")

    if ((gt["width"] <= 0) |
        (gt["height"] <= 0)).any():

        raise ValueError("Invalid GT bounding boxes.")

    return gt


# --------------------------------------------------
# 3. Calculate Intersection over Union
# --------------------------------------------------

def calculate_iou(pred_box, gt_box):

    px, py, pw, ph = pred_box
    gx, gy, gw, gh = gt_box

    # Intersection coordinates.
    x1 = max(px, gx)
    y1 = max(py, gy)

    x2 = min(px + pw, gx + gw)
    y2 = min(py + ph, gy + gh)

    # Intersection area.
    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    # Union area.
    pred_area = pw * ph
    gt_area = gw * gh

    union = pred_area + gt_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# --------------------------------------------------
# 4. Find Best GT Match
# --------------------------------------------------

def find_best_match(pred_box, gt_frame):

    best_iou = 0.0
    best_gt_id = -1

    for gt in gt_frame.itertuples(index=False):

        gt_box = (
            gt.x,
            gt.y,
            gt.width,
            gt.height
        )

        iou = calculate_iou(
            pred_box,
            gt_box
        )

        if iou > best_iou:

            best_iou = iou
            best_gt_id = int(gt.object_id)

    return best_iou, best_gt_id


# --------------------------------------------------
# 5. Classification Label Assignment
# --------------------------------------------------

def assign_label(iou, threshold=0.5):

    if iou >= threshold:
        return 1

    elif iou == 0:
        return 0

    else:
        return -1


# --------------------------------------------------
# 6. GT Matching
# --------------------------------------------------

def match_features(features, gt, threshold=0.5):

    features = features.copy()

    required = [
        "frame_id",
        "component_id",
        "x",
        "y",
        "width",
        "height"
    ]

    missing = [
        c for c in required
        if c not in features.columns
    ]

    if missing:
        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    if features.duplicated(
        ["frame_id", "component_id"]
    ).any():
        raise ValueError("Duplicate instance IDs.")

    if features[required].isna().any().any():
        raise ValueError("Missing instance metadata.")

    if ((features["width"] <= 0) |
        (features["height"] <= 0)).any():
        raise ValueError("Invalid predicted boxes.")

    # Group GT annotations by frame.
    gt_groups = {
        int(frame_id): group
        for frame_id, group in gt.groupby("frame_id")
    }

    feature_frames = set(features["frame_id"])
    gt_frames = set(gt["frame_id"])

    if len(features) and not feature_frames.intersection(gt_frames):
        raise ValueError(
            "No overlapping frame IDs. "
            "Check annotation frame offset."
        )

    empty_gt = gt.iloc[0:0]

    best_ious = []
    best_gt_ids = []
    labels = []

    # Match each predicted instance independently.
    for row in features.itertuples(index=False):

        frame_id = int(row.frame_id)

        pred_box = (
            row.x,
            row.y,
            row.width,
            row.height
        )

        gt_frame = gt_groups.get(
            frame_id,
            empty_gt
        )

        best_iou, best_gt_id = find_best_match(
            pred_box,
            gt_frame
        )

        label = assign_label(
            best_iou,
            threshold
        )

        best_ious.append(best_iou)
        best_gt_ids.append(best_gt_id)
        labels.append(label)

    features["best_iou"] = best_ious
    features["matched_gt_id"] = best_gt_ids
    features["label"] = labels

    return features


# --------------------------------------------------
# 7. Matching Summary
# --------------------------------------------------

def print_summary(df, threshold):

    total = len(df)

    animals = int((df["label"] == 1).sum())
    backgrounds = int((df["label"] == 0).sum())
    uncertain = int((df["label"] == -1).sum())

    print("\nGT Matching Summary")
    print("-" * 60)

    print(f"IoU threshold: {threshold}")
    print(f"Total frames: {df['frame_id'].nunique()}")
    print(f"Total instances: {total}")

    print(
        f"Animal (1):       {animals:7d} "
        f"({100 * animals / max(total, 1):.2f}%)"
    )

    print(
        f"Background (0):   {backgrounds:7d} "
        f"({100 * backgrounds / max(total, 1):.2f}%)"
    )

    print(
        f"Uncertain (-1):    {uncertain:7d} "
        f"({100 * uncertain / max(total, 1):.2f}%)"
    )

    print(
        f"Mean best IoU: {df['best_iou'].mean():.4f}"
    )

    positive = df.loc[
        df["label"] == 1,
        "best_iou"
    ]

    if not positive.empty:

        print(
            f"Mean matched IoU: {positive.mean():.4f}"
        )


# --------------------------------------------------
# 8. Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Assign classification labels using IoU."
    )

    parser.add_argument(
        "features_csv",
        type=Path
    )

    parser.add_argument(
        "annotations_csv",
        type=Path
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("labeled_features.csv")
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--gt-frame-offset",
        type=int,
        default=0
    )

    parser.add_argument(
        "--drop-uncertain",
        action="store_true"
    )

    args = parser.parse_args()

    if not 0 < args.iou_threshold <= 1:
        raise ValueError(
            "IoU threshold must be in (0, 1]."
        )

    # Load fused features and GT annotations.
    features = pd.read_csv(args.features_csv)

    gt = load_gt(
        args.annotations_csv,
        frame_offset=args.gt_frame_offset
    )

    # Assign classification labels.
    labeled = match_features(
        features,
        gt,
        threshold=args.iou_threshold
    )

    # Print statistics before filtering.
    print_summary(
        labeled,
        args.iou_threshold
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save uncertain instances separately.
    uncertain_path = args.output.with_name(
        args.output.stem + "_uncertain.csv"
    )

    labeled.loc[
        labeled["label"] == -1
    ].to_csv(
        uncertain_path,
        index=False
    )

    # Optionally remove uncertain instances.
    if args.drop_uncertain:

        labeled = labeled.loc[
            labeled["label"] != -1
        ].reset_index(drop=True)

    # Save labeled feature dataset.
    labeled.to_csv(
        args.output,
        index=False
    )

    print("\nOutput Files")
    print("-" * 60)

    print(f"Labeled features: {args.output}")
    print(f"Uncertain instances: {uncertain_path}")
    print(f"Final dataset shape: {labeled.shape}")


if __name__ == "__main__":
    main()
