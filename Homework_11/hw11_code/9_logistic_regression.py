
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    log_loss
)


# ============================================================
# 1. FEATURE GROUPS
# ============================================================

FEATURE_GROUPS = {

    # 33D
    "binary": (
        ["thinness_ratio"]
        + [f"horizontal_{i:02d}" for i in range(16)]
        + [f"vertical_{i:02d}" for i in range(16)]
    ),

    # 6D
    "haralick": [
        f"haralick_g{g}_{s}"
        for g in (0, 3)
        for s in ("contrast", "entropy", "homogeneity")
    ],

    # 256D
    "lbp": [
        f"lbp_{i:03d}"
        for i in range(256)
    ],

    # 1D
    "box_counting": [
        "box_counting_dimension"
    ],

    # 8D
    "chain_code": [
        f"chain_direction_{i}"
        for i in range(8)
    ]
}


ALL_FEATURES = [
    col
    for columns in FEATURE_GROUPS.values()
    for col in columns
]

assert len(ALL_FEATURES) == 304

LABEL_COLUMN = "label"

CLASS_NAMES = [
    "Background",
    "Animal"
]

METADATA_COLUMNS = [
    "frame_id",
    "mask_file",
    "component_id",
    "x",
    "y",
    "width",
    "height",
    "area_pixels",
    "best_iou",
    "matched_gt_id"
]


# ============================================================
# 2. LOAD AND CLEAN DATA
# ============================================================

def load_dataset(csv_path, dataset_name, is_train=False):

    df = pd.read_csv(csv_path)

    original_count = len(df)

    required_columns = (
        ALL_FEATURES
        + [LABEL_COLUMN, "frame_id", "component_id"]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Missing columns:\n"
            f"{missing_columns}"
        )

    if df[["frame_id", "component_id"]].isna().any().any():
        raise ValueError(
            f"{dataset_name}: Missing instance IDs."
        )

    if df.duplicated(
        subset=["frame_id", "component_id"]
    ).any():
        raise ValueError(
            f"{dataset_name}: Duplicate instance IDs."
        )

    # Convert labels and features to numeric values.
    df[LABEL_COLUMN] = pd.to_numeric(
        df[LABEL_COLUMN],
        errors="raise"
    )

    df[ALL_FEATURES] = df[ALL_FEATURES].apply(
        pd.to_numeric,
        errors="raise"
    )

    # Validate label values.
    if not df[LABEL_COLUMN].isin([-1, 0, 1]).all():
        raise ValueError(
            f"{dataset_name}: Invalid classification labels."
        )

    # Handle uncertain labels.
    uncertain_mask = df[LABEL_COLUMN] == -1
    uncertain_count = int(uncertain_mask.sum())

    if is_train:
        df = df.loc[~uncertain_mask].copy()

    uncertain_removed = uncertain_count if is_train else 0

    # Replace infinite feature values with NaN.
    df[ALL_FEATURES] = df[ALL_FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Use the complete 304D vector for data cleaning.
    # This ensures that all experiments use the same instances.
    invalid_mask = df[ALL_FEATURES].isna().any(axis=1)

    invalid_count = int(invalid_mask.sum())

    df = df.loc[~invalid_mask].copy()

    df = df.reset_index(drop=True)

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

    if df.empty:
        raise ValueError(
            f"{dataset_name}: No valid instances remain."
        )

    if is_train and set(df[LABEL_COLUMN].unique()) != {0, 1}:
        raise ValueError(
            f"{dataset_name}: Both classes are required."
        )

    animal_count = int(
        (df[LABEL_COLUMN] == 1).sum()
    )

    background_count = int(
        (df[LABEL_COLUMN] == 0).sum()
    )

    print("\n" + "=" * 60)
    print(dataset_name)
    print("=" * 60)

    print(f"Original instances:  {original_count}")
    print(f"Uncertain removed:   {uncertain_count}")
    print(f"Invalid removed:     {invalid_count}")
    print(f"Valid instances:     {len(df)}")
    print(f"Animal instances:    {animal_count}")
    print(f"Background instances:{background_count}")

    print(
        f"Animal ratio:        "
        f"{animal_count / len(df):.2%}"
    )

    summary = {
        "dataset": dataset_name,
        "original_instances": original_count,
        "uncertain_removed": uncertain_count,
        "invalid_removed": invalid_count,
        "valid_instances": len(df),
        "animal_instances": animal_count,
        "background_instances": background_count
    }

    return df, summary


# ============================================================
# 3. FEATURE SELECTION
# ============================================================

def select_features(selected_groups):

    if "all" in selected_groups:

        if len(selected_groups) != 1:
            raise ValueError(
                "'all' cannot be combined with other groups."
            )

        return ALL_FEATURES.copy()

    if len(selected_groups) != len(set(selected_groups)):
        raise ValueError(
            "Duplicate feature groups."
        )

    # Preserve consistent feature order.
    selected_columns = [
        col
        for group, columns in FEATURE_GROUPS.items()
        if group in selected_groups
        for col in columns
    ]

    if not selected_columns:
        raise ValueError(
            "No features selected."
        )

    return selected_columns


# ============================================================
# 4. MODEL CONSTRUCTION
# ============================================================

def build_model(
    C=1.0,
    max_iter=2000,
    class_weight=None
):

    model = Pipeline([

        # Min-Max normalization.
        (
            "scaler",
            MinMaxScaler(feature_range=(0, 1))
        ),

        # Binary Logistic Regression.
        (
            "classifier",
            LogisticRegression(
                C=C,
                solver="lbfgs",
                max_iter=max_iter,
                class_weight=class_weight,
                random_state=42
            )
        )
    ])

    return model


# ============================================================
# 5. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    probabilities
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        ),

        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    }

    return metrics, cm


# ============================================================
# 6. CONFUSION MATRIX VISUALIZATION
# ============================================================

def save_confusion_matrix(
    cm,
    experiment_name,
    output_dir
):

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(
        f"Confusion Matrix\n{experiment_name}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 7. SAVE LEARNED WEIGHTS
# ============================================================

def save_weights(
    model,
    feature_columns,
    output_dir
):

    classifier = model.named_steps["classifier"]

    weights = classifier.coef_[0]

    bias = float(
        classifier.intercept_[0]
    )

    weights_df = pd.DataFrame({

        "feature": feature_columns,

        "weight": weights,

        "absolute_weight": np.abs(weights)

    })

    weights_df = weights_df.sort_values(
        "absolute_weight",
        ascending=False
    )

    weights_df.to_csv(
        output_dir / "feature_weights.csv",
        index=False
    )

    with open(
        output_dir / "model_parameters.txt",
        "w"
    ) as f:

        f.write(
            "Model: Binary Logistic Regression\n"
        )

        f.write(
            f"Feature dimensions: "
            f"{len(feature_columns)}\n"
        )

        f.write(
            f"Intercept: {bias:.10f}\n"
        )

        f.write(
            f"Solver: {classifier.solver}\n"
        )

        f.write(
            f"C: {classifier.C}\n"
        )

        f.write(
            f"Class weight: "
            f"{classifier.class_weight}\n"
        )

        f.write(
            f"Maximum iterations: "
            f"{classifier.max_iter}\n"
        )

        f.write(
            f"Actual iterations: "
            f"{classifier.n_iter_[0]}\n"
        )

    return weights_df, bias


# ============================================================
# 8. SAVE TEST PREDICTIONS
# ============================================================

def save_predictions(
    test_df,
    predictions,
    probabilities,
    output_dir
):

    available_metadata = [
        col
        for col in METADATA_COLUMNS
        if col in test_df.columns
    ]

    result = test_df[
        available_metadata
    ].copy()

    result["gt_label"] = (
        test_df[LABEL_COLUMN].to_numpy()
    )

    result["predicted_label"] = predictions

    result["animal_probability"] = probabilities

    result["background_probability"] = (
        1.0 - probabilities
    )

    result["correct"] = (
        result["gt_label"]
        == result["predicted_label"]
    ).astype("boolean")

    result.loc[
        result["gt_label"] == -1,
        "correct"
    ] = pd.NA

    result["classification_result"] = np.select(

        [
            (result["gt_label"] == 1)
            & (result["predicted_label"] == 1),

            (result["gt_label"] == 0)
            & (result["predicted_label"] == 0),

            (result["gt_label"] == 0)
            & (result["predicted_label"] == 1),

            (result["gt_label"] == 1)
            & (result["predicted_label"] == 0)
        ],

        ["TP", "TN", "FP", "FN"],

        default="Uncertain"
    )

    result.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    result.loc[
        result["correct"].fillna(False)
    ].to_csv(
        output_dir / "correct_predictions.csv",
        index=False
    )

    result.loc[
        result["correct"].eq(False).fillna(False)
    ].to_csv(
        output_dir / "incorrect_predictions.csv",
        index=False
    )

    result.loc[
        result["gt_label"] == -1
    ].to_csv(
        output_dir / "uncertain_predictions.csv",
        index=False
    )


# ============================================================
# 9. RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    train_df,
    test_df,
    selected_groups,
    experiment_name,
    output_root,
    threshold=0.5,
    C=1.0,
    max_iter=2000,
    class_weight=None
):

    output_dir = (
        output_root / experiment_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Step 1: Select features
    # --------------------------------------------------------

    feature_columns = select_features(
        selected_groups
    )

    X_train = train_df[feature_columns]

    X_test = test_df[feature_columns]

    y_train = train_df[
        LABEL_COLUMN
    ].to_numpy()

    y_test = test_df[
        LABEL_COLUMN
    ].to_numpy()

    print("\n" + "=" * 60)
    print(f"Experiment: {experiment_name}")
    print("=" * 60)

    print(f"Feature groups: {selected_groups}")
    print(f"Feature dimensions: {len(feature_columns)}")
    print(f"Training shape: {X_train.shape}")
    print(f"Testing shape:  {X_test.shape}")

    # --------------------------------------------------------
    # Step 2: Normalize and train
    # --------------------------------------------------------

    model = build_model(
        C=C,
        max_iter=max_iter,
        class_weight=class_weight
    )

    # The scaler is fitted ONLY on training data.
    # Logistic Regression is trained on normalized features.
    model.fit(
        X_train,
        y_train
    )

    classifier = model.named_steps["classifier"]

    if classifier.n_iter_[0] >= max_iter:
        print(
            "WARNING: Model reached the iteration limit."
        )

    # --------------------------------------------------------
    # Step 3: Predict training data
    # --------------------------------------------------------

    train_probabilities = model.predict_proba(
        X_train
    )[:, 1]

    train_predictions = (
        train_probabilities >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # Step 4: Predict unseen testing data
    # --------------------------------------------------------

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # Step 5: Evaluate model
    # --------------------------------------------------------

    train_metrics, _ = calculate_metrics(
        y_train,
        train_predictions,
        train_probabilities
    )

    # Evaluate samples with definite GT labels.
    valid_eval = np.isin(y_test, [0, 1])

    test_metrics, cm = calculate_metrics(
        y_test[valid_eval],
        test_predictions[valid_eval],
        test_probabilities[valid_eval]
    )

    # Analyze uncertain samples separately.
    uncertain_eval = y_test == -1

    test_metrics["evaluated_instances"] = int(
        valid_eval.sum()
    )

    test_metrics["uncertain_instances"] = int(
        uncertain_eval.sum()
    )

    test_metrics["uncertain_pred_animal"] = int(
        (test_predictions[uncertain_eval] == 1).sum()
    )

    test_metrics["uncertain_pred_background"] = int(
        (test_predictions[uncertain_eval] == 0).sum()
    )
    
    print("\nTraining Performance")
    print("-" * 40)

    for name, value in train_metrics.items():

        if name not in ["TP", "TN", "FP", "FN"]:
            print(f"{name:20s}: {value:.4f}")

    print("\nTesting Performance")
    print("-" * 40)

    for name, value in test_metrics.items():

        if name in ["TP", "TN", "FP", "FN"]:
            print(f"{name:20s}: {value}")
        else:
            print(f"{name:20s}: {value:.4f}")

    # --------------------------------------------------------
    # Step 6: Save metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame([

        {
            "dataset": "train",
            **train_metrics
        },

        {
            "dataset": "test",
            **test_metrics
        }

    ])

    metrics_df.to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # Step 7: Save confusion matrix
    # --------------------------------------------------------

    save_confusion_matrix(
        cm,
        experiment_name,
        output_dir
    )

    pd.DataFrame(
        cm,
        index=["Actual_BG", "Actual_Animal"],
        columns=["Predicted_BG", "Predicted_Animal"]
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    # --------------------------------------------------------
    # Step 8: Save model weights
    # --------------------------------------------------------

    weights_df, bias = save_weights(
        model,
        feature_columns,
        output_dir
    )

    print("\nTop 10 Features by Absolute Weight")
    print("-" * 40)

    print(
        weights_df.head(10).to_string(
            index=False
        )
    )

    print(f"\nIntercept: {bias:.6f}")

    # --------------------------------------------------------
    # Step 9: Save predictions
    # --------------------------------------------------------

    save_predictions(
        test_df,
        test_predictions,
        test_probabilities,
        output_dir
    )

    # --------------------------------------------------------
    # Step 10: Save trained model and scaler
    # --------------------------------------------------------

    joblib.dump(

        {
            "model": model,
            "feature_columns": feature_columns,
            "feature_groups": selected_groups,
            "threshold": threshold,
            "class_names": CLASS_NAMES
        },

        output_dir / "logistic_model.joblib"
    )

    # --------------------------------------------------------
    # Step 11: Return experiment summary
    # --------------------------------------------------------

    summary = {

        "experiment": experiment_name,

        "feature_groups": "+".join(
            selected_groups
        ),

        "dimensions": len(feature_columns),

        "train_instances": len(train_df),

        "test_instances": len(test_df),

        "train_accuracy": train_metrics["accuracy"],

        "train_f1": train_metrics["f1_score"],

        "train_log_loss": train_metrics["log_loss"],

        "threshold": threshold,

        "C": C,

        "class_weight": str(class_weight),

        "iterations": int(classifier.n_iter_[0]),

        **test_metrics
    }

    return summary


# ============================================================
# 10. EXPERIMENT COMPARISON PLOT
# ============================================================

def save_comparison_plot(
    summary_df,
    output_dir
):

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy"
    ]

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Balanced Accuracy"
    ]

    plot_df = (
        summary_df
        .set_index("experiment")[metrics]
        * 100
    )

    plot_df.columns = metric_names

    ax = plot_df.plot(

        kind="bar",

        figsize=(max(10, len(plot_df) * 2), 6),

        width=0.8

    )

    ax.set_title(
        "Logistic Regression Performance Comparison"
    )

    ax.set_xlabel(
        "Feature Groups"
    )

    ax.set_ylabel(
        "Performance (%)"
    )

    ax.set_ylim(0, 110)

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=7,
            padding=2
        )

    plt.tight_layout()

    plt.savefig(
        output_dir / "performance_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 11. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Animal vs Background Classification "
            "Using Logistic Regression"
        )
    )

    parser.add_argument(
        "train_csv",
        type=Path
    )

    parser.add_argument(
        "test_csv",
        type=Path
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(

        "--features",

        nargs="+",

        choices=[
            "all",
            *FEATURE_GROUPS.keys()
        ],

        default=["all"]
    )

    mode.add_argument(
        "--compare",
        action="store_true",
        help="Run five individual groups and full fusion."
    )

    mode.add_argument(
        "--compare-extended",
        action="store_true",
        help="Include texture and shape combinations."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("regression_results")
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--C",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--max-iter",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Use balanced class weights."
    )

    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        parser.error(
            "--threshold must be between 0 and 1."
        )

    if not np.isfinite(args.C) or args.C <= 0:
        parser.error(
            "--C must be positive and finite."
        )

    if args.max_iter <= 0:
        parser.error(
            "--max-iter must be positive."
        )

    if args.train_csv.resolve() == args.test_csv.resolve():
        parser.error(
            "Training and testing files must be different."
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load and clean datasets ONCE.
    # --------------------------------------------------------

    train_df, train_summary = load_dataset(
        args.train_csv,
        "Training Dataset",
        is_train=True
    )

    test_df, test_summary = load_dataset(
        args.test_csv,
        "Testing Dataset",
        is_train=False
    )

    pd.DataFrame([
        train_summary,
        test_summary
    ]).to_csv(
        args.output / "dataset_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Define experiments.
    # --------------------------------------------------------

    if args.compare or args.compare_extended:

        experiments = {

            "Binary": ["binary"],

            "Haralick": ["haralick"],

            "LBP": ["lbp"],

            "Box_Counting": ["box_counting"],

            "Chain_Code": ["chain_code"]
        }

        if args.compare_extended:

            experiments.update({

                "Texture_Fusion": [
                    "haralick",
                    "lbp"
                ],

                "Shape_Fusion": [
                    "binary",
                    "box_counting",
                    "chain_code"
                ]
            })

        experiments["Full_Fusion"] = ["all"]

    else:

        selected = args.features

        experiment_name = (

            "Full_Fusion"

            if selected == ["all"]

            else "_".join(selected)
        )

        experiments = {
            experiment_name: selected
        }

    class_weight = (
        "balanced"
        if args.balanced
        else None
    )

    # --------------------------------------------------------
    # Run experiments.
    # --------------------------------------------------------

    summaries = []

    for name, groups in experiments.items():

        result = run_experiment(

            train_df=train_df,

            test_df=test_df,

            selected_groups=groups,

            experiment_name=name,

            output_root=args.output,

            threshold=args.threshold,

            C=args.C,

            max_iter=args.max_iter,

            class_weight=class_weight
        )

        summaries.append(result)

    # --------------------------------------------------------
    # Save final comparison.
    # --------------------------------------------------------

    summary_df = pd.DataFrame(
        summaries
    )

    summary_df.to_csv(
        args.output / "experiment_summary.csv",
        index=False
    )

    save_comparison_plot(
        summary_df,
        args.output
    )

    display_columns = [

        "experiment",

        "dimensions",

        "train_accuracy",

        "accuracy",

        "precision",

        "recall",

        "f1_score",

        "balanced_accuracy"
    ]

    print("\n" + "=" * 80)
    print("FINAL EXPERIMENT COMPARISON")
    print("=" * 80)

    print(

        summary_df[display_columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\nResults saved to: {args.output}"
    )


if __name__ == "__main__":

    main()