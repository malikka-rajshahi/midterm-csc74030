
import argparse
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch


# ============================================================
# 1. VISUALIZATION CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

COLORS = {
    "TP": "#4ade80",
    "TN": "#60a5fa",
    "FP": "#f87171",
    "FN": "#fbbf24",
    "Excluded": "#9ca3af"
}

CLASS_NAMES = {
    0: "Background",
    1: "Animal"
}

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


# ============================================================
# 2. FRAME ID AND IMAGE LOADING
# ============================================================

def get_frame_id(filename):

    stem = Path(filename).stem

    match = re.search(r"(\d+)$", stem)

    if match is None:
        raise ValueError(
            f"Cannot extract frame ID: {filename}"
        )

    return int(match.group(1))


def build_image_index(
    zip_file,
    frame_offset=0
):

    image_index = {}

    for name in zip_file.namelist():

        path = Path(name)

        if name.endswith("/"):
            continue

        if "__MACOSX" in path.parts:
            continue

        if path.name.startswith("."):
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        frame_id = (
            get_frame_id(name)
            + frame_offset
        )

        if frame_id in image_index:
            raise ValueError(
                f"Duplicate image frame ID: {frame_id}"
            )

        image_index[frame_id] = name

    if not image_index:
        raise ValueError(
            "No valid images found in ZIP."
        )

    return image_index


def load_original_image(
    zip_file,
    image_index,
    frame_id
):

    if frame_id not in image_index:
        raise ValueError(
            f"Original image not found: {frame_id}"
        )

    image_bytes = zip_file.read(
        image_index[frame_id]
    )

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    bgr = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if bgr is None:
        raise ValueError(
            f"Cannot decode frame: {frame_id}"
        )

    rgb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGB
    )

    return rgb


# ============================================================
# 3. LOAD INSTANCE LABEL MASKS
# ============================================================

def build_mask_index(mask_dir):

    mask_index = {}

    for path in sorted(mask_dir.glob("*.png")):

        frame_id = get_frame_id(path.name)

        if frame_id in mask_index:
            raise ValueError(
                f"Duplicate mask frame ID: {frame_id}"
            )

        mask_index[frame_id] = path

    if not mask_index:
        raise ValueError(
            f"No label masks found in {mask_dir}"
        )

    return mask_index


def load_label_mask(mask_path):

    labels = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    if labels is None:
        raise ValueError(
            f"Cannot read mask: {mask_path}"
        )

    if labels.ndim != 2:
        raise ValueError(
            f"Expected single-channel mask: {mask_path}"
        )

    if labels.dtype != np.uint16:
        raise ValueError(
            f"Expected uint16 instance label mask: "
            f"{mask_path}"
        )

    return labels


def get_instance_boxes(labels):

    boxes = {}

    for component_id in np.unique(labels):

        if component_id == 0:
            continue

        ys, xs = np.where(
            labels == component_id
        )

        x = int(xs.min())
        y = int(ys.min())

        width = int(xs.max()) - x + 1
        height = int(ys.max()) - y + 1

        boxes[int(component_id)] = (
            x, y, width, height
        )

    return boxes


# ============================================================
# 4. LOAD GROUND TRUTH ANNOTATIONS
# ============================================================

def load_ground_truth(
    annotation_path,
    frame_offset=0
):

    gt = pd.read_csv(
        annotation_path,
        header=None
    )

    if gt.shape[1] != len(GT_COLUMNS):
        raise ValueError(
            "Expected 10 columns in GT annotation CSV."
        )

    gt.columns = GT_COLUMNS

    numeric_columns = [
        "frame_id",
        "object_id",
        "x",
        "y",
        "width",
        "height"
    ]

    for col in numeric_columns:

        gt[col] = pd.to_numeric(
            gt[col],
            errors="raise"
        )

    if not np.isfinite(
        gt[numeric_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite GT annotation values."
        )

    if (
        (gt["width"] <= 0)
        | (gt["height"] <= 0)
    ).any():
        raise ValueError(
            "Invalid GT bounding box dimensions."
        )

    gt["frame_id"] = (
        gt["frame_id"].astype(int)
        + frame_offset
    )

    return gt


# ============================================================
# 5. LOAD REGRESSION PREDICTIONS
# ============================================================

def load_predictions(prediction_path):

    predictions = pd.read_csv(
        prediction_path
    )

    required_columns = [
        "frame_id",
        "component_id",
        "x",
        "y",
        "width",
        "height",
        "gt_label",
        "predicted_label",
        "animal_probability"
    ]

    missing = [
        col
        for col in required_columns
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    for col in required_columns:

        predictions[col] = pd.to_numeric(
            predictions[col],
            errors="raise"
        )

    if not np.isfinite(
        predictions[required_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite prediction values."
        )

    integer_columns = [
        "frame_id",
        "component_id",
        "x",
        "y",
        "width",
        "height",
        "gt_label",
        "predicted_label"
    ]

    for col in integer_columns:

        values = predictions[col].to_numpy()

        if not np.equal(
            values, np.floor(values)
        ).all():
            raise ValueError(
                f"Expected integer values: {col}"
            )

        predictions[col] = (
            predictions[col].astype(int)
        )

    if predictions.duplicated(
        subset=["frame_id", "component_id"]
    ).any():
        raise ValueError(
            "Duplicate prediction instance IDs."
        )

    if not predictions["gt_label"].isin([0, 1]).all():
        raise ValueError("Invalid GT labels.")

    if not predictions["predicted_label"].isin([0, 1]).all():
        raise ValueError("Invalid predicted labels.")

    if not predictions["animal_probability"].between(
        0, 1
    ).all():
        raise ValueError("Invalid probabilities.")

    if (
        (predictions["width"] <= 0)
        | (predictions["height"] <= 0)
        | (predictions["component_id"] <= 0)
    ).any():
        raise ValueError(
            "Invalid prediction box or component ID."
        )

    # Recalculate TP / TN / FP / FN.
    predictions["result"] = np.select(

        [
            (predictions["gt_label"] == 1)
            & (predictions["predicted_label"] == 1),

            (predictions["gt_label"] == 0)
            & (predictions["predicted_label"] == 0),

            (predictions["gt_label"] == 0)
            & (predictions["predicted_label"] == 1),

            (predictions["gt_label"] == 1)
            & (predictions["predicted_label"] == 0)
        ],

        ["TP", "TN", "FP", "FN"],

        default="Unknown"
    )

    return predictions


# ============================================================
# 6. VALIDATE PREDICTION AND MASK ALIGNMENT
# ============================================================

def validate_instances(
    frame_predictions,
    instance_boxes,
    frame_id
):

    for row in frame_predictions.itertuples():

        component_id = int(row.component_id)

        if component_id not in instance_boxes:
            raise ValueError(
                f"Frame {frame_id}: "
                f"Component {component_id} not found in mask."
            )

        predicted_box = (
            int(row.x),
            int(row.y),
            int(row.width),
            int(row.height)
        )

        mask_box = instance_boxes[component_id]

        if predicted_box != mask_box:
            raise ValueError(
                f"Frame {frame_id}, "
                f"Component {component_id}: "
                f"Bounding box mismatch. "
                f"CSV={predicted_box}, Mask={mask_box}"
            )


# ============================================================
# 7. DRAW BOUNDING BOX
# ============================================================

def draw_box(
    ax,
    x,
    y,
    width,
    height,
    color,
    text=None,
    linewidth=1.5,
    linestyle="-"
):

    rectangle = Rectangle(

        (x - 0.5, y - 0.5),

        width,

        height,

        linewidth=linewidth,

        edgecolor=color,

        facecolor="none",

        linestyle=linestyle
    )

    ax.add_patch(rectangle)

    if text is not None:

        ax.text(

            x,

            max(0, y - 2),

            text,

            color=color,

            fontsize=7,

            verticalalignment=(
                "bottom" if y > 10 else "top"
            ),

            bbox={
                "facecolor": "black",
                "alpha": 0.75,
                "edgecolor": "none",
                "pad": 1.5
            },

            clip_on=True
        )


# ============================================================
# 8. DRAW ORIGINAL IMAGE
# ============================================================

def draw_original(ax, rgb):

    ax.imshow(rgb)

    ax.set_title(
        "1. Original Image"
    )

    ax.axis("off")


# ============================================================
# 9. DRAW SEGMENTATION MASK
# ============================================================

def draw_segmentation(
    ax,
    labels,
    instance_boxes
):

    binary_mask = (
        labels > 0
    ).astype(np.uint8) * 255

    ax.imshow(
        binary_mask,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    for component_id, box in instance_boxes.items():

        x, y, width, height = box

        draw_box(

            ax,

            x, y, width, height,

            color="#22d3ee",

            text=f"ID {component_id}",

            linewidth=0.8
        )

    ax.set_title(
        f"2. Segmentation Mask "
        f"({len(instance_boxes)} Instances)"
    )

    ax.axis("off")


# ============================================================
# 10. DRAW GROUND TRUTH
# ============================================================

def draw_ground_truth(
    ax,
    rgb,
    frame_gt
):

    ax.imshow(rgb)

    for row in frame_gt.itertuples():

        draw_box(

            ax,

            row.x,

            row.y,

            row.width,

            row.height,

            color="#4ade80",

            text=f"Animal | GT {row.object_id}"
        )

    ax.set_title(
        f"3. Ground Truth "
        f"({len(frame_gt)} Animals)"
    )

    ax.axis("off")


# ============================================================
# 11. DRAW CLASSIFICATION RESULTS
# ============================================================

def draw_classification(
    ax,
    rgb,
    frame_predictions,
    instance_boxes,
    show_excluded=True,
    show_background=True
):

    ax.imshow(rgb)

    evaluated_ids = set(
        frame_predictions["component_id"]
    )

    # Show segmented instances that were excluded
    # from the regression evaluation.
    if show_excluded:

        for component_id, box in instance_boxes.items():

            if component_id in evaluated_ids:
                continue

            draw_box(

                ax,

                *box,

                color=COLORS["Excluded"],

                text=f"ID {component_id} | Excluded",

                linewidth=0.8,

                linestyle="--"
            )

    # Draw evaluated instances.
    for row in frame_predictions.itertuples():

        result = row.result

        if not show_background and result == "TN":
            continue

        color = COLORS[result]

        predicted_class = CLASS_NAMES[
            int(row.predicted_label)
        ]

        text = (
            f"ID {row.component_id} | "
            f"{result} | "
            f"{predicted_class} | "
            f"P(A)={row.animal_probability:.2f}"
        )

        draw_box(

            ax,

            row.x,

            row.y,

            row.width,

            row.height,

            color=color,

            text=text
        )

    counts = (
        frame_predictions["result"]
        .value_counts()
    )

    title = (
        "4. Classification Result\n"
        f"TP={counts.get('TP', 0)} | "
        f"TN={counts.get('TN', 0)} | "
        f"FP={counts.get('FP', 0)} | "
        f"FN={counts.get('FN', 0)}"
    )

    ax.set_title(title)

    ax.axis("off")


# ============================================================
# 12. SAVE FOUR-PANEL FRAME VISUALIZATION
# ============================================================

def visualize_frame(
    rgb,
    labels,
    frame_gt,
    frame_predictions,
    frame_id,
    output_path,
    experiment_name,
    show_excluded=True,
    show_background=True
):

    if rgb.shape[:2] != labels.shape:
        raise ValueError(
            f"Frame {frame_id}: "
            "Image and mask dimensions differ."
        )

    instance_boxes = get_instance_boxes(
        labels
    )

    validate_instances(

        frame_predictions,

        instance_boxes,

        frame_id
    )

    fig, axes = plt.subplots(

        2, 2,

        figsize=(16, 12)
    )

    draw_original(
        axes[0, 0],
        rgb
    )

    draw_segmentation(
        axes[0, 1],
        labels,
        instance_boxes
    )

    draw_ground_truth(
        axes[1, 0],
        rgb,
        frame_gt
    )

    draw_classification(

        axes[1, 1],

        rgb,

        frame_predictions,

        instance_boxes,

        show_excluded=show_excluded,

        show_background=show_background
    )

    excluded_count = (
        len(instance_boxes)
        - len(frame_predictions)
    )

    fig.suptitle(

        f"Animal vs Background Classification\n"
        f"{experiment_name} | Frame {frame_id:08d}\n"
        f"Evaluated Instances: {len(frame_predictions)} | "
        f"Excluded Instances: {excluded_count}",

        fontsize=15,

        fontweight="bold"
    )

    legend_handles = [

        Patch(
            facecolor=COLORS["TP"],
            label="TP: Correct Animal"
        ),

        Patch(
            facecolor=COLORS["TN"],
            label="TN: Correct Background"
        ),

        Patch(
            facecolor=COLORS["FP"],
            label="FP: False Animal"
        ),

        Patch(
            facecolor=COLORS["FN"],
            label="FN: False Background"
        ),

        Patch(
            facecolor=COLORS["Excluded"],
            label="Excluded / Not Evaluated"
        )
    ]

    fig.legend(

        handles=legend_handles,

        loc="lower center",

        ncol=3,

        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.91]
    )

    fig.savefig(

        output_path,

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)

    return excluded_count


# ============================================================
# 13. SAVE INDIVIDUAL CLASSIFICATION CASES
# ============================================================

def visualize_instance(
    rgb,
    labels,
    row,
    output_path
):

    x = int(row.x)
    y = int(row.y)

    width = int(row.width)
    height = int(row.height)

    component_id = int(
        row.component_id
    )

    frame_id = int(
        row.frame_id
    )

    roi_rgb = rgb[
        y:y + height,
        x:x + width
    ]

    roi_labels = labels[
        y:y + height,
        x:x + width
    ]

    roi_mask = (
        roi_labels == component_id
    ).astype(np.uint8) * 255

    if roi_rgb.size == 0 or not roi_mask.any():
        raise ValueError(
            f"Invalid ROI: Frame {frame_id}, "
            f"Component {component_id}"
        )

    masked_roi = roi_rgb.copy()

    masked_roi[roi_mask == 0] = 0

    result = row.result

    color = COLORS[result]

    fig, axes = plt.subplots(

        1, 4,

        figsize=(16, 4.5)
    )

    # Original image with selected object.
    axes[0].imshow(rgb)

    draw_box(

        axes[0],

        x, y, width, height,

        color=color,

        text=f"ID {component_id}"
    )

    axes[0].set_title(
        "Original Image"
    )

    # Original grayscale ROI.
    roi_gray = cv2.cvtColor(
        roi_rgb,
        cv2.COLOR_RGB2GRAY
    )

    axes[1].imshow(
        roi_gray,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1].set_title(
        "Original Grayscale ROI"
    )

    # Binary mask ROI.
    axes[2].imshow(
        roi_mask,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[2].set_title(
        "Binary Object Mask"
    )

    # Foreground-only ROI.
    axes[3].imshow(
        masked_roi
    )

    axes[3].set_title(
        "Segmented Object"
    )

    for ax in axes:
        ax.axis("off")

    gt_class = CLASS_NAMES[
        int(row.gt_label)
    ]

    predicted_class = CLASS_NAMES[
        int(row.predicted_label)
    ]

    title = (

        f"{result} | Frame {frame_id:08d} | "
        f"Component {component_id}\n"

        f"GT: {gt_class} | "
        f"Prediction: {predicted_class} | "

        f"P(Animal): {row.animal_probability:.4f}"
    )

    if hasattr(row, "best_iou"):

        if pd.notna(row.best_iou):

            title += (
                f" | IoU: {float(row.best_iou):.4f}"
            )

    fig.suptitle(

        title,

        fontsize=13,

        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.82]
    )

    fig.savefig(

        output_path,

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 14. SELECT REPRESENTATIVE CASES
# ============================================================

def select_cases(
    predictions,
    cases_per_type=10
):

    selected = []

    for result_type in ["TP", "TN", "FP", "FN"]:

        subset = predictions.loc[
            predictions["result"] == result_type
        ].copy()

        if subset.empty:
            continue

        # Confidence in the predicted class.
        subset["prediction_confidence"] = np.where(

            subset["predicted_label"] == 1,

            subset["animal_probability"],

            1.0 - subset["animal_probability"]
        )

        subset = subset.sort_values(

            "prediction_confidence",

            ascending=False
        )

        # Prefer different frames for case diversity.
        subset = subset.drop_duplicates(
            subset=["frame_id"]
        )

        subset = subset.head(
            cases_per_type
        )

        selected.append(subset)

    if not selected:
        return predictions.iloc[0:0].copy()

    return pd.concat(
        selected,
        ignore_index=True
    )


# ============================================================
# 15. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Visualize Logistic Regression "
            "Classification Results"
        )
    )

    parser.add_argument(
        "images_zip",
        type=Path
    )

    parser.add_argument(
        "label_masks",
        type=Path
    )

    parser.add_argument(
        "annotations_csv",
        type=Path
    )

    parser.add_argument(
        "predictions_csv",
        type=Path
    )

    parser.add_argument(

        "--output",

        type=Path,

        default=Path(
            "prediction_visualization"
        )
    )

    parser.add_argument(

        "--experiment",

        type=str,

        default=None
    )

    parser.add_argument(

        "--frame-offset",

        type=int,

        default=0
    )

    parser.add_argument(

        "--gt-frame-offset",

        type=int,

        default=0
    )

    parser.add_argument(

        "--frames",

        nargs="+",

        type=int,

        default=None
    )

    parser.add_argument(

        "--max-frames",

        type=int,

        default=None
    )

    parser.add_argument(

        "--cases-per-type",

        type=int,

        default=10
    )

    parser.add_argument(

        "--hide-excluded",

        action="store_true"
    )

    parser.add_argument(

        "--hide-background",

        action="store_true"
    )

    args = parser.parse_args()

    if (
        args.max_frames is not None
        and args.max_frames <= 0
    ):
        parser.error(
            "--max-frames must be positive."
        )

    if args.cases_per_type < 0:
        parser.error(
            "--cases-per-type cannot be negative."
        )

    experiment_name = (

        args.experiment

        if args.experiment is not None

        else args.predictions_csv.parent.name
    )

    # --------------------------------------------------------
    # Load predictions and GT.
    # --------------------------------------------------------

    predictions = load_predictions(
        args.predictions_csv
    )

    gt = load_ground_truth(

        args.annotations_csv,

        frame_offset=args.gt_frame_offset
    )

    mask_index = build_mask_index(
        args.label_masks
    )

    # --------------------------------------------------------
    # Create output directories.
    # --------------------------------------------------------

    frames_dir = (
        args.output / "frames"
    )

    cases_dir = (
        args.output / "cases"
    )

    frames_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for result_type in ["TP", "TN", "FP", "FN"]:

        (
            cases_dir / result_type
        ).mkdir(

            parents=True,

            exist_ok=True
        )

    # --------------------------------------------------------
    # Group annotations and predictions by frame.
    # --------------------------------------------------------

    gt_groups = {

        int(frame_id): group

        for frame_id, group

        in gt.groupby("frame_id")
    }

    prediction_groups = {

        int(frame_id): group

        for frame_id, group

        in predictions.groupby("frame_id")
    }

    empty_gt = gt.iloc[0:0]

    empty_predictions = predictions.iloc[0:0]

    frame_summaries = []

    # --------------------------------------------------------
    # Open original image ZIP.
    # --------------------------------------------------------

    with zipfile.ZipFile(
        args.images_zip, "r"
    ) as zip_file:

        image_index = build_image_index(

            zip_file,

            frame_offset=args.frame_offset
        )

        available_frames = set(
            mask_index.keys()
        )

        missing_images = (
            available_frames
            - set(image_index.keys())
        )

        if missing_images:
            raise ValueError(
                f"{len(missing_images)} mask frames "
                "have no matching original image."
            )

        missing_masks = (
            set(prediction_groups.keys())
            - available_frames
        )

        if missing_masks:
            raise ValueError(
                f"{len(missing_masks)} prediction frames "
                "have no matching mask."
            )

        if not (
            available_frames
            & set(gt_groups.keys())
        ):
            raise ValueError(
                "No common frame IDs between masks and GT. "
                "Check frame offsets."
            )

        # Default: visualize all mask frames,
        # including frames with no evaluated instances.
        frame_ids = sorted(
            available_frames
        )

        if args.frames is not None:

            requested = set(args.frames)

            unavailable = (
                requested - available_frames
            )

            if unavailable:
                raise ValueError(
                    f"Requested frames not found: "
                    f"{sorted(unavailable)}"
                )

            frame_ids = sorted(requested)

        if args.max_frames is not None:

            frame_ids = frame_ids[
                :args.max_frames
            ]

        # ----------------------------------------------------
        # Generate four-panel visualizations.
        # ----------------------------------------------------

        for index, frame_id in enumerate(
            frame_ids, start=1
        ):

            rgb = load_original_image(

                zip_file,

                image_index,

                frame_id
            )

            labels = load_label_mask(
                mask_index[frame_id]
            )

            frame_gt = gt_groups.get(

                frame_id,

                empty_gt
            )

            frame_predictions = (
                prediction_groups.get(

                    frame_id,

                    empty_predictions
                )
            )

            output_path = (

                frames_dir

                / f"{frame_id:08d}.png"
            )

            excluded_count = visualize_frame(

                rgb=rgb,

                labels=labels,

                frame_gt=frame_gt,

                frame_predictions=frame_predictions,

                frame_id=frame_id,

                output_path=output_path,

                experiment_name=experiment_name,

                show_excluded=not args.hide_excluded,

                show_background=not args.hide_background
            )

            counts = (
                frame_predictions["result"]
                .value_counts()
            )

            frame_summaries.append({

                "frame_id": frame_id,

                "gt_animals": len(frame_gt),

                "evaluated_instances": len(
                    frame_predictions
                ),

                "excluded_instances": excluded_count,

                "TP": int(counts.get("TP", 0)),

                "TN": int(counts.get("TN", 0)),

                "FP": int(counts.get("FP", 0)),

                "FN": int(counts.get("FN", 0))
            })

            print(

                f"[{index}/{len(frame_ids)}] "

                f"Saved frame {frame_id:08d}"
            )

        # ----------------------------------------------------
        # Generate individual classification examples.
        # ----------------------------------------------------

        case_candidates = predictions.loc[
            predictions["frame_id"].isin(frame_ids)
        ]

        selected_cases = select_cases(

            case_candidates,

            cases_per_type=args.cases_per_type
        )

        case_paths = []

        for row in selected_cases.itertuples():

            frame_id = int(
                row.frame_id
            )

            rgb = load_original_image(

                zip_file,

                image_index,

                frame_id
            )

            labels = load_label_mask(
                mask_index[frame_id]
            )

            output_path = (

                cases_dir

                / row.result

                / (
                    f"frame_{frame_id:08d}_"
                    f"id_{row.component_id:04d}.png"
                )
            )

            visualize_instance(

                rgb,

                labels,

                row,

                output_path
            )

            case_paths.append(
                str(output_path.relative_to(args.output))
            )

            print(
                f"Saved {row.result} case: "
                f"{output_path.name}"
            )

        selected_cases["visualization_file"] = (
            case_paths
        )

    # --------------------------------------------------------
    # Save visualization summaries.
    # --------------------------------------------------------

    summary_df = pd.DataFrame(
        frame_summaries
    )

    summary_df.to_csv(

        args.output / "frame_summary.csv",

        index=False
    )

    selected_cases.to_csv(

        args.output / "selected_cases.csv",

        index=False
    )

    print("\n" + "=" * 60)

    print("VISUALIZATION SUMMARY")

    print("=" * 60)

    print(f"Experiment: {experiment_name}")

    print(f"Visualized frames: {len(summary_df)}")

    print(f"Selected cases: {len(selected_cases)}")

    for col in [

        "evaluated_instances",

        "excluded_instances",

        "TP", "TN", "FP", "FN"
    ]:

        print(
            f"{col}: {summary_df[col].sum()}"
        )

    print(
        f"\nResults saved to: {args.output}"
    )


if __name__ == "__main__":

    main()
