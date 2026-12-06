"""Run grouped 10-fold cross-validation for the Homework 11 SVM.

Run from any working directory:
    python hw11_code/14_svm_10fold_cv.py

Defaults use the already-generated 0367 training feature table and its GT CSV.
No image segmentation or feature extraction is run by this script.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

# Resolve paths relative to this script, not the terminal's current directory.
SCRIPT_DIR = Path(__file__).resolve().parent
HW11_DIR = SCRIPT_DIR.parent
TRAIN_CSV = HW11_DIR / "hw11_results" / "Train_0367" / "labeled_features.csv"
TRAIN_ANNOTATIONS = HW11_DIR / "hw11_data" / "0000000367_0000000000.csv"
OUTPUT_DIR = HW11_DIR / "svm_10fold_results"

# Keep these settings aligned with 12_svm_classification.py.
KERNEL = "poly"
C = 5
GAMMA = 0.01
DEGREE = 2
COEF0 = 0.0
CLASS_WEIGHT = None
N_SPLITS = 10
RANDOM_STATE = 42

GROUPS = {
    "binary": ["thinness_ratio"]
    + [f"horizontal_{i:02d}" for i in range(16)]
    + [f"vertical_{i:02d}" for i in range(16)],
    "haralick": [f"haralick_g{g}_{s}" for g in (0, 3)
                 for s in ("contrast", "entropy", "homogeneity")],
    "lbp": [f"lbp_{i:03d}" for i in range(256)],
    "box_counting": ["box_counting_dimension"],
    "chain_code": [f"chain_direction_{i}" for i in range(8)],
}
FEATURES = [feature for group in GROUPS.values() for feature in group]


def load_cv_data():
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(
            f"Training features not found: {TRAIN_CSV}\n"
            "Generate the 0367 training labeled_features.csv with codes 1–8 first."
        )
    if not TRAIN_ANNOTATIONS.is_file():
        raise FileNotFoundError(f"Training annotations not found: {TRAIN_ANNOTATIONS}")

    data = pd.read_csv(TRAIN_CSV)
    required = ["frame_id", "label", *FEATURES]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Training CSV is missing columns: {missing}")

    original_rows = len(data)
    data["label"] = pd.to_numeric(data["label"], errors="raise")
    data["frame_id_num"] = pd.to_numeric(data["frame_id"], errors="raise").astype(int)

    # Do not treat image frames with no annotation rows as background examples.
    gt_frame_ids = set(
        pd.read_csv(TRAIN_ANNOTATIONS, header=None, usecols=[0])[0]
        .astype(int)
        .tolist()
    )
    annotated = data[data.frame_id_num.isin(gt_frame_ids)].copy()
    unannotated_frame_rows = original_rows - len(annotated)

    # Exclude uncertain GT matches and remove incomplete/non-finite feature rows.
    definite = annotated[annotated.label.isin([0, 1])].copy()
    uncertain_removed = len(annotated) - len(definite)
    definite[FEATURES] = definite[FEATURES].apply(pd.to_numeric, errors="coerce")
    definite[FEATURES] = definite[FEATURES].replace([np.inf, -np.inf], np.nan)
    before_dropna = len(definite)
    definite = definite.dropna(subset=FEATURES).reset_index(drop=True)
    invalid_removed = before_dropna - len(definite)

    if definite.empty or set(definite.label.astype(int)) != {0, 1}:
        raise ValueError("CV data must contain both definite classes (0 and 1).")

    print(f"Training CSV rows: {original_rows}")
    print(f"Rows from frames with no GT annotation excluded: {unannotated_frame_rows}")
    print(f"Uncertain GT matches excluded: {uncertain_removed}")
    print(f"Rows with invalid features excluded: {invalid_removed}")
    print(f"Rows used for CV: {len(definite)}")
    print(f"Unique frames used as groups: {definite.frame_id_num.nunique()}")
    return definite


def make_model():
    # The scaler is fitted inside each fold, preventing preprocessing leakage.
    return Pipeline([
        ("scaler", MinMaxScaler()),
        ("classifier", SVC(
            kernel=KERNEL,
            C=C,
            gamma=GAMMA,
            degree=DEGREE,
            coef0=COEF0,
            class_weight=CLASS_WEIGHT,
        )),
    ])


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def main():
    data = load_cv_data()
    X = data[FEATURES]
    y = data.label.astype(int).reset_index(drop=True)
    groups = data.frame_id_num.astype(str).reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        train_groups = set(groups.iloc[train_idx])
        valid_groups = set(groups.iloc[valid_idx])
        if train_groups.intersection(valid_groups):
            raise RuntimeError(f"Frame leakage detected in fold {fold}.")

        y_valid = y.iloc[valid_idx]
        if set(y_valid.unique()) != {0, 1}:
            print(f"Warning: fold {fold} validation data does not contain both classes.")

        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = model.predict(X.iloc[valid_idx])
        row = {
            "fold": fold,
            "train_instances": len(train_idx),
            "validation_instances": len(valid_idx),
            "train_frames": len(train_groups),
            "validation_frames": len(valid_groups),
            **calculate_metrics(y_valid, predictions),
        }
        fold_rows.append(row)
        print(
            f"Fold {fold:02d}/{N_SPLITS}: "
            f"accuracy={row['accuracy']:.4f}, "
            f"precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, "
            f"F1={row['f1_score']:.4f}, "
            f"balanced_accuracy={row['balanced_accuracy']:.4f}"
        )

    results = pd.DataFrame(fold_rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)

    metric_columns = [
        "accuracy", "precision", "recall", "f1_score", "balanced_accuracy"
    ]
    summary = results[metric_columns].agg(["mean", "std"]).T.reset_index()
    summary = summary.rename(columns={"index": "metric", "mean": "mean", "std": "std"})
    summary.to_csv(OUTPUT_DIR / "mean_std_metrics.csv", index=False)

    print("\n10-fold CV summary (mean ± standard deviation):")
    for row in summary.itertuples(index=False):
        print(f"{row.metric}: {row.mean:.4f} ± {row.std:.4f}")
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
