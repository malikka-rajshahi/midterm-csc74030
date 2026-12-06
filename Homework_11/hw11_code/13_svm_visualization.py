"""Visualize SVM candidate classifications on the original images.

Examples:
  python 13_svm_visualization.py images_dir predictions.csv \
      --annotations annotations.csv --output svm_visualization

  python 13_svm_visualization.py images.zip predictions.csv \
      --annotations annotations.csv --frames 12 45 100 --output svm_visualization
"""

import argparse
import re
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
GT_COLUMNS = [
    "frame_id", "object_id", "x", "y", "width", "height",
    "class", "species", "occlusion", "noise",
]

# OpenCV colors use BGR order.
COLORS = {
    "TP": (50, 180, 50),          # green
    "TN": (220, 130, 30),         # blue/orange in BGR
    "FP": (0, 0, 235),            # red
    "FN": (0, 190, 255),          # yellow
    "Uncertain": (150, 150, 150), # gray
}
GT_COLOR = (220, 0, 220)           # magenta


def frame_id_from_name(name):
    match = re.search(r"(\d+)$", Path(name).stem)
    if not match:
        raise ValueError(f"Cannot read trailing frame number from: {name}")
    return int(match.group(1))


def load_predictions(path):
    df = pd.read_csv(path)
    required = [
        "frame_id", "component_id", "x", "y", "width", "height",
        "gt_label", "predicted_label", "decision_score",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Predictions CSV is missing columns: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df[["frame_id", "component_id"]].isna().any().any():
        raise ValueError("Predictions contain missing frame/component IDs.")
    if df.duplicated(["frame_id", "component_id"]).any():
        raise ValueError("Predictions contain duplicate frame/component IDs.")
    if not df["predicted_label"].isin([0, 1]).all():
        raise ValueError("predicted_label must contain only 0 or 1.")
    if not df["gt_label"].isin([-1, 0, 1]).all():
        raise ValueError("gt_label must contain only -1, 0, or 1.")

    df["result"] = np.select(
        [
            (df.gt_label == 1) & (df.predicted_label == 1),
            (df.gt_label == 0) & (df.predicted_label == 0),
            (df.gt_label == 0) & (df.predicted_label == 1),
            (df.gt_label == 1) & (df.predicted_label == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="Uncertain",
    )
    df["frame_id"] = df.frame_id.astype(int)
    df["component_id"] = df.component_id.astype(int)
    return df


def load_annotations(path, frame_offset=0):
    if path is None:
        return {}
    gt = pd.read_csv(path, header=None, names=GT_COLUMNS)
    cols = ["frame_id", "object_id", "x", "y", "width", "height"]
    gt[cols] = gt[cols].apply(pd.to_numeric, errors="raise")
    gt["frame_id"] = gt.frame_id.astype(int) + frame_offset
    return {int(fid): frame.copy() for fid, frame in gt.groupby("frame_id")}


def image_records(source, frame_offset=0):
    source = Path(source)
    records = {}
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                fid = frame_id_from_name(path.name) + frame_offset
                if fid in records:
                    raise ValueError(f"Duplicate image frame ID {fid} in {source}")
                records[fid] = ("file", path)
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                path = Path(name)
                if ("__MACOSX" in path.parts or path.name.startswith(".")
                        or path.suffix.lower() not in IMAGE_EXTENSIONS):
                    continue
                fid = frame_id_from_name(name) + frame_offset
                if fid in records:
                    raise ValueError(f"Duplicate image frame ID {fid} in {source}")
                records[fid] = ("zip", name)
    else:
        raise FileNotFoundError(f"Expected an image directory or ZIP file: {source}")
    if not records:
        raise ValueError(f"No supported images found in {source}")
    return records


def read_image(record, archive=None):
    kind, value = record
    if kind == "file":
        image = cv2.imread(str(value), cv2.IMREAD_COLOR)
    else:
        image = cv2.imdecode(np.frombuffer(archive.read(value), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {value}")
    return image


def draw_box(image, x, y, w, h, color, label, thickness=2):
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    x2, y2 = x + max(w, 1), y + max(h, 1)
    cv2.rectangle(image, (x, y), (x2, y2), color, thickness)
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.42
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        top = max(0, y - th - 5)
        cv2.rectangle(image, (x, top), (x + tw + 4, top + th + 5), color, -1)
        cv2.putText(image, label, (x + 2, top + th + 2), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)


def frame_counts(frame):
    counts = frame.result.value_counts()
    return {k: int(counts.get(k, 0)) for k in ["TP", "TN", "FP", "FN", "Uncertain"]}


def save_summary(predictions, output):
    order = ["TP", "TN", "FP", "FN", "Uncertain"]
    counts = predictions.result.value_counts().reindex(order, fill_value=0)
    counts.rename_axis("result").rename("count").to_csv(output / "classification_counts.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(order, counts.values, color=["#32b432", "#2878dc", "#e53935", "#ffb52e", "#999999"])
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Number of candidate objects")
    ax.set_title("SVM Classification Results")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "classification_counts.png", dpi=200)
    plt.close(fig)

    definite = predictions[predictions.gt_label.isin([0, 1])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.histogram_bin_edges(definite.decision_score, bins=40) if not definite.empty else 40
    for label, name, color in [(0, "Background", "#2878dc"), (1, "Animal", "#32b432")]:
        scores = definite.loc[definite.gt_label == label, "decision_score"]
        if not scores.empty:
            ax.hist(scores, bins=bins, alpha=0.55, label=name, color=color)
    ax.axvline(0, color="black", linestyle="--", label="SVM decision boundary")
    ax.set_xlabel("SVM decision score (not a probability)")
    ax.set_ylabel("Candidate count")
    ax.set_title("Decision Scores for Definite GT Labels")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "decision_score_distribution.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Original image directory or ZIP")
    parser.add_argument("predictions_csv", type=Path, help="predictions.csv from code 12")
    parser.add_argument("--annotations", type=Path, default=None, help="Optional headerless GT annotation CSV")
    parser.add_argument("--output", type=Path, default=Path("svm_visualization"))
    parser.add_argument("--frames", nargs="+", type=int, default=None, help="Render only these frame IDs")
    parser.add_argument("--max-frames", type=int, default=None, help="Render only the first N frames with predictions")
    parser.add_argument("--frame-offset", type=int, default=0, help="Offset added to frame IDs parsed from image names")
    parser.add_argument("--gt-frame-offset", type=int, default=0, help="Offset added to GT annotation frame IDs")
    parser.add_argument("--show-scores", action="store_true", help="Print SVM decision score on each candidate box")
    args = parser.parse_args()

    predictions = load_predictions(args.predictions_csv)
    gt_by_frame = load_annotations(args.annotations, args.gt_frame_offset)
    images = image_records(args.images, args.frame_offset)
    pred_by_frame = {int(fid): frame.copy() for fid, frame in predictions.groupby("frame_id")}

    if args.frames is not None:
        selected = args.frames
        missing = [fid for fid in selected if fid not in images]
        if missing:
            raise ValueError(f"Requested frame IDs not found in images: {missing}")
    else:
        selected = [fid for fid in sorted(images) if fid in pred_by_frame]
        if args.max_frames is not None:
            if args.max_frames <= 0:
                parser.error("--max-frames must be positive")
            selected = selected[:args.max_frames]

    if not selected:
        raise ValueError("No image frames with predictions were selected.")

    args.output.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_rows = []

    archive = zipfile.ZipFile(args.images) if args.images.is_file() and args.images.suffix.lower() == ".zip" else None
    try:
        for fid in selected:
            image = read_image(images[fid], archive)
            frame_pred = pred_by_frame.get(fid, predictions.iloc[0:0])
            counts = frame_counts(frame_pred) if not frame_pred.empty else {k: 0 for k in COLORS}

            if args.annotations is not None:
                for row in gt_by_frame.get(fid, pd.DataFrame()).itertuples(index=False):
                    draw_box(image, row.x, row.y, row.width, row.height, GT_COLOR,
                             f"GT:{int(row.object_id)}", thickness=1)

            for row in frame_pred.itertuples(index=False):
                color = COLORS[row.result]
                label = f"{int(row.component_id)} {row.result}"
                if args.show_scores:
                    label += f" s={row.decision_score:.2f}"
                draw_box(image, row.x, row.y, row.width, row.height, color, label)

            header = (f"Frame {fid} | TP {counts['TP']} TN {counts['TN']} "
                      f"FP {counts['FP']} FN {counts['FN']} Uncertain {counts['Uncertain']}")
            cv2.rectangle(image, (0, 0), (image.shape[1], 28), (25, 25, 25), -1)
            cv2.putText(image, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (255, 255, 255), 1, cv2.LINE_AA)
            out_path = frames_dir / f"frame_{fid:08d}.jpg"
            if not cv2.imwrite(str(out_path), image):
                raise IOError(f"Could not save visualization: {out_path}")
            frame_rows.append({"frame_id": fid, **counts, "visualization": str(out_path)})
    finally:
        if archive is not None:
            archive.close()

    pd.DataFrame(frame_rows).to_csv(args.output / "frame_summary.csv", index=False)
    save_summary(predictions, args.output)
    print(f"Rendered {len(selected)} frame(s) to: {frames_dir}")
    print(f"Summary charts and CSV saved to: {args.output}")


if __name__ == "__main__":
    main()
