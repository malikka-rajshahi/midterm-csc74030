
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

KEYS = [
    "frame_id",
    "component_id"
]

FEATURE_GROUPS = {

    "Binary": (
        ["thinness_ratio"]
        + [f"horizontal_{i:02d}" for i in range(16)]
        + [f"vertical_{i:02d}" for i in range(16)]
    ),

    "Haralick": [
        f"haralick_g{g}_{s}"
        for g in (0, 3)
        for s in (
            "contrast",
            "entropy",
            "homogeneity"
        )
    ],

    "LBP": [
        f"lbp_{i:03d}"
        for i in range(256)
    ],

    "Box_Counting": [
        "box_counting_dimension"
    ],

    "Chain_Code": [
        f"chain_direction_{i}"
        for i in range(8)
    ]
}

ALL_FEATURES = [
    feature
    for columns in FEATURE_GROUPS.values()
    for feature in columns
]

RESULT_TYPES = [
    "TP", "TN", "FP", "FN"
]

COLORS = {
    "TP": "#22c55e",
    "TN": "#3b82f6",
    "FP": "#ef4444",
    "FN": "#f59e0b",
    "Animal": "#ef4444",
    "Background": "#3b82f6"
}

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "balanced_accuracy"
]


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def save_figure(fig, output_path):

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


def get_feature_group(feature):

    for group, columns in FEATURE_GROUPS.items():

        if feature in columns:
            return group

    return "Unknown"


def validate_keys(df, name):

    if not set(KEYS).issubset(df.columns):

        raise ValueError(
            f"{name}: Missing instance keys."
        )

    for key in KEYS:

        values = pd.to_numeric(
            df[key],
            errors="raise"
        )

        if (
            not np.isfinite(values).all()
            or not np.equal(
                values, np.floor(values)
            ).all()
        ):

            raise ValueError(
                f"{name}: Invalid {key}."
            )

        df[key] = values.astype(int)

    if df.duplicated(KEYS).any():

        raise ValueError(
            f"{name}: Duplicate instance keys."
        )


# ============================================================
# 3. LOAD PREDICTIONS AND FEATURES
# ============================================================

def load_predictions(path):

    df = pd.read_csv(path)

    required = KEYS + [
        "gt_label",
        "predicted_label",
        "animal_probability"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    validate_keys(df, str(path))

    for col in required:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[required].to_numpy()
    ).all():

        raise ValueError(
            "Non-finite prediction values."
        )

    if not df["gt_label"].isin([0, 1]).all():
        raise ValueError("Invalid GT labels.")

    if not df["predicted_label"].isin([0, 1]).all():
        raise ValueError("Invalid predictions.")

    if not df["animal_probability"].between(0, 1).all():
        raise ValueError("Invalid probabilities.")

    if df.empty:
        raise ValueError("Empty prediction file.")

    df["result"] = np.select(

        [
            (df["gt_label"] == 1)
            & (df["predicted_label"] == 1),

            (df["gt_label"] == 0)
            & (df["predicted_label"] == 0),

            (df["gt_label"] == 0)
            & (df["predicted_label"] == 1),

            (df["gt_label"] == 1)
            & (df["predicted_label"] == 0)
        ],

        RESULT_TYPES,

        default="Unknown"
    )

    df["correct"] = (
        df["gt_label"]
        == df["predicted_label"]
    )

    df["prediction_confidence"] = np.where(

        df["predicted_label"] == 1,

        df["animal_probability"],

        1.0 - df["animal_probability"]
    )

    return df


def load_features(path):

    df = pd.read_csv(path)

    required = (
        KEYS
        + ALL_FEATURES
        + ["label", "area_pixels"]
    )

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    validate_keys(df, str(path))

    df[ALL_FEATURES] = df[ALL_FEATURES].apply(
        pd.to_numeric,
        errors="raise"
    )

    df[ALL_FEATURES] = df[ALL_FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise"
    )

    df["area_pixels"] = pd.to_numeric(
        df["area_pixels"],
        errors="raise"
    )

    return df


def merge_predictions_features(
    predictions,
    features
):

    feature_data = features[
        KEYS
        + ALL_FEATURES
        + ["label", "area_pixels"]
    ].rename(columns={
        "label": "feature_gt_label",
        "area_pixels": "feature_area_pixels"
    })

    merged = predictions.merge(

        feature_data,

        on=KEYS,

        how="left",

        validate="one_to_one",

        indicator=True
    )

    if (merged["_merge"] != "both").any():

        raise ValueError(
            "Some predictions have no matching feature row."
        )

    if not (
        merged["gt_label"]
        == merged["feature_gt_label"]
    ).all():

        raise ValueError(
            "GT label mismatch between files."
        )

    if merged[ALL_FEATURES].isna().any().any():

        raise ValueError(
            "Evaluated instances contain invalid features."
        )

    if "area_pixels" in merged.columns:

        if not np.allclose(

            merged["area_pixels"],

            merged["feature_area_pixels"],

            equal_nan=False
        ):

            raise ValueError(
                "Object area mismatch between files."
            )

    merged["area_pixels"] = (
        merged["feature_area_pixels"]
    )

    if (
        not np.isfinite(merged["area_pixels"]).all()
        or (merged["area_pixels"] <= 0).any()
    ):

        raise ValueError(
            "Invalid object area."
        )

    return merged.drop(columns=[
        "_merge",
        "feature_gt_label",
        "feature_area_pixels"
    ])


# ============================================================
# 4. FEATURE PERFORMANCE COMPARISON
# ============================================================

def analyze_feature_comparison(
    regression_dir,
    output_dir
):

    summary_path = (
        regression_dir / "experiment_summary.csv"
    )

    if not summary_path.exists():

        print("Experiment summary not found.")

        return

    summary = pd.read_csv(summary_path)

    required = [
        "experiment",
        "dimensions",
        *METRICS
    ]

    if not set(required).issubset(summary.columns):

        raise ValueError(
            "Invalid experiment summary."
        )

    ranked = summary.sort_values(

        "f1_score",

        ascending=False
    )

    ranked["f1_rank"] = (
        ranked["f1_score"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    ranked.to_csv(

        output_dir / "feature_comparison.csv",

        index=False
    )

    # Compare accuracy and F1-score.
    fig, ax = plt.subplots(

        figsize=(12, 6)
    )

    x = np.arange(len(summary))

    width = 0.35

    ax.bar(

        x - width / 2,

        summary["accuracy"] * 100,

        width,

        label="Accuracy"
    )

    ax.bar(

        x + width / 2,

        summary["f1_score"] * 100,

        width,

        label="F1-score"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(

        summary["experiment"],

        rotation=25,

        ha="right"
    )

    ax.set_ylabel("Performance (%)")

    ax.set_ylim(0, 110)

    ax.set_title(
        "Individual Features vs Feature Fusion"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.1f",

            fontsize=8
        )

    save_figure(

        fig,

        output_dir / "feature_comparison.png"
    )

    # Compare Full Fusion with best individual feature.
    individual = summary.loc[
        summary["experiment"].isin(
            FEATURE_GROUPS.keys()
        )
    ]

    fusion = summary.loc[
        summary["experiment"] == "Full_Fusion"
    ]

    if not individual.empty and not fusion.empty:

        best = individual.loc[
            individual["f1_score"].idxmax()
        ]

        full = fusion.iloc[0]

        comparison = {

            "best_individual_feature": best["experiment"],

            "best_individual_f1": best["f1_score"],

            "full_fusion_f1": full["f1_score"],

            "f1_improvement_pp": (
                full["f1_score"]
                - best["f1_score"]
            ) * 100,

            "accuracy_difference_pp": (
                full["accuracy"]
                - best["accuracy"]
            ) * 100
        }

        pd.DataFrame([comparison]).to_csv(

            output_dir / "fusion_improvement.csv",

            index=False
        )

        print(
            "Best individual feature:",
            best["experiment"]
        )

        print(
            "Fusion F1 difference:",
            f"{comparison['f1_improvement_pp']:.2f} pp"
        )


# ============================================================
# 5. ERROR DISTRIBUTION
# ============================================================

def analyze_error_distribution(
    df,
    output_dir
):

    counts = (

        df["result"]
        .value_counts()
        .reindex(
            RESULT_TYPES,
            fill_value=0
        )
    )

    tp = int(counts["TP"])
    tn = int(counts["TN"])
    fp = int(counts["FP"])
    fn = int(counts["FN"])

    total = len(df)

    summary = {

        "total_instances": total,

        "TP": tp,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "correct_instances": tp + tn,

        "incorrect_instances": fp + fn,

        "error_rate": safe_divide(
            fp + fn, total
        ),

        "false_positive_rate": safe_divide(
            fp, fp + tn
        ),

        "false_negative_rate": safe_divide(
            fn, fn + tp
        )
    }

    pd.DataFrame([summary]).to_csv(

        output_dir / "error_summary.csv",

        index=False
    )

    fig, ax = plt.subplots(

        figsize=(8, 5)
    )

    bars = ax.bar(

        counts.index,

        counts.values,

        color=[
            COLORS[r]
            for r in counts.index
        ]
    )

    labels = [

        f"{count}\n({count / total:.1%})"

        for count in counts.values
    ]

    ax.bar_label(

        bars,

        labels=labels,

        padding=4
    )

    ax.set_ylim(
        0,
        max(counts.values) * 1.25
    )

    ax.set_ylabel("Number of Instances")

    ax.set_title(
        "Classification Outcome Distribution"
    )

    ax.grid(axis="y", alpha=0.25)

    save_figure(

        fig,

        output_dir / "error_distribution.png"
    )

    return summary


# ============================================================
# 6. OBJECT SIZE ANALYSIS
# ============================================================

def analyze_object_size(
    df,
    output_dir,
    size_thresholds
):

    small_limit, medium_limit = size_thresholds

    size_df = df.copy()

    size_df["size_group"] = pd.cut(

        size_df["area_pixels"],

        bins=[
            0,
            small_limit,
            medium_limit,
            np.inf
        ],

        labels=[
            "Small",
            "Medium",
            "Large"
        ],

        include_lowest=True
    )

    rows = []

    for group in ["Small", "Medium", "Large"]:

        subset = size_df.loc[
            size_df["size_group"] == group
        ]

        counts = subset["result"].value_counts()

        tp = int(counts.get("TP", 0))
        tn = int(counts.get("TN", 0))
        fp = int(counts.get("FP", 0))
        fn = int(counts.get("FN", 0))

        rows.append({

            "size_group": group,

            "total_instances": len(subset),

            "animal_instances": tp + fn,

            "background_instances": tn + fp,

            "TP": tp,

            "TN": tn,

            "FP": fp,

            "FN": fn,

            "accuracy": safe_divide(
                tp + tn, len(subset)
            ),

            "animal_recall": safe_divide(
                tp, tp + fn
            ),

            "false_negative_rate": safe_divide(
                fn, tp + fn
            ),

            "false_positive_rate": safe_divide(
                fp, fp + tn
            ),

            "error_rate": safe_divide(
                fp + fn, len(subset)
            )
        })

    summary = pd.DataFrame(rows)

    summary["small_upper_limit"] = small_limit

    summary["medium_upper_limit"] = medium_limit

    summary.to_csv(

        output_dir / "object_size_analysis.csv",

        index=False
    )

    # Error rate and Animal Recall by object size.
    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    x = np.arange(len(summary))

    width = 0.35

    ax.bar(

        x - width / 2,

        summary["error_rate"] * 100,

        width,

        label="Overall Error Rate",

        color="#ef4444"
    )

    ax.bar(

        x + width / 2,

        summary["animal_recall"] * 100,

        width,

        label="Animal Recall",

        color="#22c55e"
    )

    ax.set_xticks(x)

    ax.set_xticklabels([

        f"{row.size_group}\nN={row.total_instances}"

        for row in summary.itertuples()
    ])

    ax.set_ylabel("Percentage (%)")

    ax.set_ylim(0, 110)

    ax.set_title(
        "Classification Performance by Object Size"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    save_figure(

        fig,

        output_dir / "object_size_performance.png"
    )

    # Compare object area across TP/TN/FP/FN.
    groups = [

        df.loc[
            df["result"] == result,
            "area_pixels"
        ].to_numpy()

        for result in RESULT_TYPES
    ]

    valid = [

        (result, values)

        for result, values
        in zip(RESULT_TYPES, groups)

        if len(values) > 0
    ]

    if valid:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.boxplot(
            [values for _, values in valid],
            showfliers=False
        )

        ax.set_xticks(
            range(1, len(valid) + 1)
        )

        ax.set_xticklabels(
            [result for result, _ in valid]
        )

        ax.set_yscale("log")

        ax.set_ylabel(
            "Object Area (pixels, log scale)"
        )

        ax.set_title(
            "Object Size Distribution by Outcome"
        )

        ax.grid(axis="y", alpha=0.25)

        save_figure(

            fig,

            output_dir / "object_size_distribution.png"
        )

    return summary


# ============================================================
# 7. PROBABILITY DISTRIBUTION
# ============================================================

def analyze_probability_distribution(
    df,
    output_dir,
    threshold
):

    # Animal probability for actual Animal and Background.
    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    bins = np.linspace(0, 1, 21)

    for label, name in [
        (0, "Background"),
        (1, "Animal")
    ]:

        values = df.loc[

            df["gt_label"] == label,

            "animal_probability"
        ]

        if values.empty:
            continue

        ax.hist(

            values,

            bins=bins,

            weights=np.ones(len(values)) / len(values),

            alpha=0.55,

            label=f"{name} (N={len(values)})",

            color=COLORS[name]
        )

    ax.axvline(

        threshold,

        color="black",

        linestyle="--",

        label=f"Threshold = {threshold}"
    )

    ax.set_xlabel("Predicted Animal Probability")

    ax.set_ylabel("Fraction Within Class")

    ax.set_title(
        "Probability Distribution by Ground Truth"
    )

    ax.legend()

    save_figure(

        fig,

        output_dir / "probability_by_class.png"
    )

    # Probability distributions for TP/TN/FP/FN.
    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    for result in RESULT_TYPES:

        values = df.loc[

            df["result"] == result,

            "animal_probability"
        ]

        if values.empty:
            continue

        ax.hist(

            values,

            bins=bins,

            weights=np.ones(len(values)) / len(values),

            histtype="step",

            linewidth=2,

            label=f"{result} (N={len(values)})",

            color=COLORS[result]
        )

    ax.axvline(

        threshold,

        color="black",

        linestyle="--"
    )

    ax.set_xlabel("Predicted Animal Probability")

    ax.set_ylabel("Fraction Within Outcome")

    ax.set_title(
        "Probability Distribution by Classification Outcome"
    )

    ax.legend()

    save_figure(

        fig,

        output_dir / "probability_by_outcome.png"
    )

    # Probability statistics.
    summary = (

        df.groupby("result")[

            [
                "animal_probability",
                "prediction_confidence"
            ]

        ].agg(

            ["count", "mean", "median", "std", "min", "max"]
        )
    )

    summary.columns = [

        "_".join(col)

        for col in summary.columns
    ]

    summary.to_csv(

        output_dir / "probability_statistics.csv"
    )


# ============================================================
# 8. ROC CURVE AND PRECISION-RECALL CURVE
# ============================================================

def analyze_roc_pr(
    df,
    output_dir
):

    y_true = df["gt_label"].to_numpy()

    probabilities = df[
        "animal_probability"
    ].to_numpy()

    if len(np.unique(y_true)) != 2:

        print(
            "ROC/PR analysis skipped: "
            "Both classes are required."
        )

        return None

    # ROC Curve.
    fpr, tpr, roc_thresholds = roc_curve(

        y_true,

        probabilities
    )

    auc = roc_auc_score(

        y_true,

        probabilities
    )

    fig, ax = plt.subplots(

        figsize=(6, 6)
    )

    ax.plot(

        fpr,

        tpr,

        linewidth=2,

        label=f"ROC-AUC = {auc:.4f}"
    )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color="gray",

        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Receiver Operating Characteristic"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.legend(loc="lower right")

    ax.grid(alpha=0.25)

    save_figure(

        fig,

        output_dir / "roc_curve.png"
    )

    pd.DataFrame({

        "false_positive_rate": fpr,

        "true_positive_rate": tpr,

        "threshold": roc_thresholds

    }).to_csv(

        output_dir / "roc_curve_data.csv",

        index=False
    )

    # Precision-Recall Curve.
    precision, recall, pr_thresholds = (
        precision_recall_curve(

            y_true,

            probabilities
        )
    )

    ap = average_precision_score(

        y_true,

        probabilities
    )

    prevalence = float(y_true.mean())

    fig, ax = plt.subplots(

        figsize=(6, 6)
    )

    ax.step(

        recall,

        precision,

        where="post",

        linewidth=2,

        label=f"Average Precision = {ap:.4f}"
    )

    ax.axhline(

        prevalence,

        color="gray",

        linestyle="--",

        label=f"Random Baseline = {prevalence:.4f}"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Precision-Recall Curve"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.legend()

    ax.grid(alpha=0.25)

    save_figure(

        fig,

        output_dir / "precision_recall_curve.png"
    )

    pd.DataFrame({

        "precision": precision,

        "recall": recall,

        "threshold": np.r_[
            pr_thresholds,
            np.nan
        ]

    }).to_csv(

        output_dir / "precision_recall_data.csv",

        index=False
    )

    summary = {

        "roc_auc": auc,

        "average_precision": ap,

        "animal_prevalence": prevalence
    }

    pd.DataFrame([summary]).to_csv(

        output_dir / "auc_summary.csv",

        index=False
    )

    return summary


# ============================================================
# 9. FEATURE SEPARABILITY
# ============================================================

def calculate_feature_statistics(df):

    animal = df.loc[
        df["gt_label"] == 1
    ]

    background = df.loc[
        df["gt_label"] == 0
    ]

    rows = []

    for feature in ALL_FEATURES:

        a = animal[feature].to_numpy()

        b = background[feature].to_numpy()

        if len(a) < 2 or len(b) < 2:

            effect_size = np.nan

        else:

            # Pooled standard deviation.
            pooled_variance = (

                (len(a) - 1) * np.var(a, ddof=1)

                + (len(b) - 1) * np.var(b, ddof=1)

            ) / (len(a) + len(b) - 2)

            pooled_std = np.sqrt(
                pooled_variance
            )

            effect_size = safe_divide(

                np.mean(a) - np.mean(b),

                pooled_std
            )

        rows.append({

            "feature": feature,

            "feature_group": get_feature_group(feature),

            "animal_mean": np.mean(a),

            "background_mean": np.mean(b),

            "animal_median": np.median(a),

            "background_median": np.median(b),

            "animal_std": np.std(a),

            "background_std": np.std(b),

            "mean_difference": (
                np.mean(a) - np.mean(b)
            ),

            "cohens_d": effect_size,

            "absolute_effect_size": abs(effect_size)
        })

    return pd.DataFrame(rows)


def analyze_feature_distribution(
    df,
    output_dir,
    top_k=3
):

    statistics = calculate_feature_statistics(
        df
    )

    statistics = statistics.sort_values(

        "absolute_effect_size",

        ascending=False
    )

    statistics.to_csv(

        output_dir / "feature_statistics.csv",

        index=False
    )

    # Statistics for all features across TP/TN/FP/FN.
    outcome_stats = (

        df.groupby("result")[ALL_FEATURES]

        .agg(["mean", "median", "std"])
    )

    outcome_stats.columns = [

        "_".join(col)

        for col in outcome_stats.columns
    ]

    outcome_stats.to_csv(

        output_dir / "features_by_outcome.csv"
    )

    # Select top K features within each feature group.
    valid_stats = statistics.dropna(

        subset=["absolute_effect_size"]
    )

    selected = (

        valid_stats

        .groupby(
            "feature_group",
            sort=False
        )

        .head(top_k)
    )

    selected.to_csv(

        output_dir / "selected_features.csv",

        index=False
    )

    distribution_dir = (

        output_dir / "feature_distributions"
    )

    distribution_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    for row in selected.itertuples():

        feature = row.feature

        # Animal vs Background distribution.
        fig, ax = plt.subplots(

            figsize=(7, 5)
        )

        animal = df.loc[

            df["gt_label"] == 1,

            feature
        ].to_numpy()

        background = df.loc[

            df["gt_label"] == 0,

            feature
        ].to_numpy()

        ax.boxplot(

            [background, animal],

            showfliers=False
        )

        ax.set_xticks([1, 2])

        ax.set_xticklabels([
            "Background",
            "Animal"
        ])

        ax.set_ylabel("Original Feature Value")

        ax.set_title(

            f"{feature}\n"

            f"Cohen's d = {row.cohens_d:.3f}"
        )

        ax.grid(axis="y", alpha=0.25)

        save_figure(

            fig,

            distribution_dir / f"{feature}_class.png"
        )

        # TP / TN / FP / FN distribution.
        groups = [

            (
                result,

                df.loc[

                    df["result"] == result,

                    feature
                ].to_numpy()
            )

            for result in RESULT_TYPES
        ]

        groups = [

            (name, values)

            for name, values in groups

            if len(values) > 0
        ]

        fig, ax = plt.subplots(

            figsize=(7, 5)
        )

        ax.boxplot(

            [values for _, values in groups],

            showfliers=False
        )

        ax.set_xticks(
            range(1, len(groups) + 1)
        )

        ax.set_xticklabels(
            [name for name, _ in groups]
        )

        ax.set_ylabel("Original Feature Value")

        ax.set_title(
            f"{feature}: Distribution by Outcome"
        )

        ax.grid(axis="y", alpha=0.25)

        save_figure(

            fig,

            distribution_dir / f"{feature}_outcome.png"
        )

    return statistics


# ============================================================
# 10. FEATURE WEIGHT ANALYSIS
# ============================================================

def analyze_feature_weights(
    experiment_dir,
    output_dir,
    top_k=20
):

    weights_path = (

        experiment_dir / "feature_weights.csv"
    )

    if not weights_path.exists():

        print("Feature weights not found.")

        return

    weights = pd.read_csv(
        weights_path
    )

    if not {"feature", "weight"}.issubset(weights.columns):

        raise ValueError(
            "Invalid feature weight file."
        )

    weights["weight"] = pd.to_numeric(

        weights["weight"],

        errors="raise"
    )

    weights["absolute_weight"] = (

        weights["weight"].abs()
    )

    weights["feature_group"] = (

        weights["feature"].map(
            get_feature_group
        )
    )

    weights = weights.sort_values(

        "absolute_weight",

        ascending=False
    )

    weights.to_csv(

        output_dir / "ranked_feature_weights.csv",

        index=False
    )

    # Top individual coefficients.
    top = (

        weights.head(top_k)

        .sort_values("absolute_weight")
    )

    fig, ax = plt.subplots(

        figsize=(10, max(5, len(top) * 0.35))
    )

    colors = np.where(

        top["weight"] >= 0,

        "#ef4444",

        "#3b82f6"
    )

    ax.barh(

        top["feature"],

        top["weight"],

        color=colors
    )

    ax.axvline(

        0,

        color="black",

        linewidth=0.8
    )

    ax.set_xlabel("Logistic Regression Coefficient")

    ax.set_title(

        f"Top {len(top)} Features by Absolute Weight"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(

        fig,

        output_dir / "top_feature_weights.png"
    )

    # Group-level coefficient statistics.
    group_stats = (

        weights.groupby("feature_group")

        .agg(

            dimensions=("weight", "size"),

            mean_absolute_weight=(
                "absolute_weight", "mean"
            ),

            sum_absolute_weight=(
                "absolute_weight", "sum"
            ),

            max_absolute_weight=(
                "absolute_weight", "max"
            ),

            l2_norm=(

                "weight",

                lambda x: np.sqrt(
                    np.sum(x ** 2)
                )
            )
        )

        .reset_index()
    )

    group_stats.to_csv(

        output_dir / "feature_group_weights.csv",

        index=False
    )

    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    ax.bar(

        group_stats["feature_group"],

        group_stats["mean_absolute_weight"]
    )

    ax.set_ylabel("Mean Absolute Coefficient")

    ax.set_title(
        "Average Coefficient Magnitude by Feature Group"
    )

    ax.tick_params(
        axis="x",
        rotation=20
    )

    ax.grid(axis="y", alpha=0.25)

    save_figure(

        fig,

        output_dir / "feature_group_weights.png"
    )


# ============================================================
# 11. FRAME-LEVEL ERROR ANALYSIS
# ============================================================

def analyze_frame_errors(
    df,
    output_dir
):

    frame_stats = pd.crosstab(

        df["frame_id"],

        df["result"]
    ).reindex(

        columns=RESULT_TYPES,

        fill_value=0
    )

    frame_stats["total_instances"] = (

        frame_stats[RESULT_TYPES].sum(axis=1)
    )

    frame_stats["incorrect_instances"] = (

        frame_stats["FP"] + frame_stats["FN"]
    )

    frame_stats["error_rate"] = (

        frame_stats["incorrect_instances"]

        / frame_stats["total_instances"]
    )

    frame_stats = frame_stats.reset_index()

    frame_stats.to_csv(

        output_dir / "frame_error_statistics.csv",

        index=False
    )

    worst_frames = frame_stats.sort_values(

        [
            "incorrect_instances",
            "error_rate"
        ],

        ascending=False
    )

    worst_frames.head(20).to_csv(

        output_dir / "worst_frames.csv",

        index=False
    )

    # Error rate over consecutive frames.
    fig, ax = plt.subplots(

        figsize=(12, 5)
    )

    ordered = frame_stats.sort_values(
        "frame_id"
    )

    ax.plot(

        ordered["frame_id"],

        ordered["error_rate"] * 100,

        linewidth=1.3,

        marker=".",

        markersize=3
    )

    ax.set_xlabel("Frame ID")

    ax.set_ylabel("Error Rate (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Classification Error Rate Across Frames"
    )

    ax.grid(alpha=0.25)

    save_figure(

        fig,

        output_dir / "frame_error_rate.png"
    )

    return frame_stats


# ============================================================
# 12. SELECT ERROR CASES
# ============================================================

def analyze_error_cases(
    df,
    output_dir,
    threshold,
    cases_per_type=10
):

    metadata = [

        "frame_id",

        "component_id",

        "x",

        "y",

        "width",

        "height",

        "area_pixels",

        "best_iou",

        "matched_gt_id",

        "gt_label",

        "predicted_label",

        "animal_probability",

        "prediction_confidence",

        "result"
    ]

    available = [

        col for col in metadata

        if col in df.columns
    ]

    cases = df[available].copy()

    cases["distance_to_threshold"] = (

        cases["animal_probability"]

        - threshold

    ).abs()

    # All classification errors.
    errors = cases.loc[

        cases["result"].isin(["FP", "FN"])
    ].copy()

    errors = errors.sort_values(

        "prediction_confidence",

        ascending=False
    )

    errors.to_csv(

        output_dir / "all_error_cases.csv",

        index=False
    )

    # High-confidence correct and incorrect cases.
    selected = []

    for result in RESULT_TYPES:

        subset = cases.loc[

            cases["result"] == result
        ]

        subset = subset.sort_values(

            "prediction_confidence",

            ascending=False
        )

        subset = subset.drop_duplicates(

            subset=["frame_id"]
        )

        selected.append(

            subset.head(cases_per_type)
        )

    selected = pd.concat(

        selected,

        ignore_index=True
    )

    selected.to_csv(

        output_dir / "high_confidence_cases.csv",

        index=False
    )

    # Errors near the decision boundary.
    boundary_errors = errors.sort_values(

        "distance_to_threshold"
    )

    boundary_errors.head(

        cases_per_type * 2

    ).to_csv(

        output_dir / "boundary_error_cases.csv",

        index=False
    )

    # Small-object errors.
    small_errors = errors.sort_values(

        "area_pixels"
    )

    small_errors.head(

        cases_per_type * 2

    ).to_csv(

        output_dir / "small_object_error_cases.csv",

        index=False
    )

    return errors


# ============================================================
# 13. GT MATCHING AND EXCLUSION ANALYSIS
# ============================================================

def analyze_excluded_instances(
    features,
    predictions,
    output_dir
):

    data = features.merge(

        predictions[KEYS].assign(
            evaluated=True
        ),

        on=KEYS,

        how="left",

        validate="one_to_one"
    )

    evaluated = data["evaluated"].eq(True)

    invalid = data[ALL_FEATURES].isna().any(axis=1)

    uncertain = data["label"] == -1

    data["status"] = np.select(

        [
            evaluated,
            uncertain,
            invalid
        ],

        [
            "Evaluated",
            "Uncertain_GT",
            "Invalid_Features"
        ],

        default="Other_Excluded"
    )

    summary = (

        data["status"]

        .value_counts()

        .rename_axis("status")

        .reset_index(name="instances")
    )

    summary["fraction"] = (

        summary["instances"] / len(data)
    )

    summary.to_csv(

        output_dir / "instance_coverage.csv",

        index=False
    )

    # Class distribution before and after exclusions.
    coverage = (

        data.groupby(
            ["label", "status"]
        )

        .size()

        .reset_index(name="instances")
    )

    coverage.to_csv(

        output_dir / "class_coverage.csv",

        index=False
    )

    return summary


# ============================================================
# 14. WRITE TEXT SUMMARY
# ============================================================

def write_report(
    experiment_name,
    error_summary,
    auc_summary,
    size_summary,
    coverage_summary,
    output_dir
):

    lines = [

        "ANIMAL VS BACKGROUND CLASSIFICATION",

        "ERROR ANALYSIS REPORT",

        "=" * 60,

        f"Experiment: {experiment_name}",

        "",

        "1. Classification Outcomes",

        "-" * 40
    ]

    for key, value in error_summary.items():

        if isinstance(value, float):

            lines.append(
                f"{key}: {value:.4f}"
            )

        else:

            lines.append(
                f"{key}: {value}"
            )

    if auc_summary is not None:

        lines.extend([

            "",

            "2. Ranking Performance",

            "-" * 40
        ])

        for key, value in auc_summary.items():

            lines.append(
                f"{key}: {value:.4f}"
            )

    lines.extend([

        "",

        "3. Object Size Analysis",

        "-" * 40,

        size_summary.to_string(index=False),

        "",

        "4. Instance Coverage",

        "-" * 40,

        coverage_summary.to_string(index=False),

        "",

        "5. Interpretation Notes",

        "-" * 40,

        "Classification metrics are conditional on",

        "evaluated segmented instances.",

        "Animals missed during segmentation are not",

        "counted as classification false negatives.",

        "Coefficient magnitude does not establish",

        "causal feature importance.",

        "Feature distributions and error patterns",

        "are descriptive, not causal explanations.",

        "Do not tune model parameters on test results."
    ])

    report = "\n".join(lines)

    (output_dir / "analysis_report.txt").write_text(

        report,

        encoding="utf-8"
    )

    print("\n" + report)


# ============================================================
# 15. ANALYZE ONE EXPERIMENT
# ============================================================

def analyze_experiment(
    experiment_dir,
    features,
    output_dir,
    threshold,
    size_thresholds,
    top_features,
    cases_per_type
):

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    predictions = load_predictions(

        experiment_dir / "predictions.csv"
    )

    if not np.array_equal(

        (
            predictions["animal_probability"]
            >= threshold
        ).astype(int),

        predictions["predicted_label"]
    ):

        raise ValueError(

            "Classification threshold does not match "

            "the saved predictions. Check --threshold."
        )

    df = merge_predictions_features(

        predictions,

        features
    )

    error_summary = analyze_error_distribution(

        df,

        output_dir
    )

    size_summary = analyze_object_size(

        df,

        output_dir,

        size_thresholds
    )

    analyze_probability_distribution(

        df,

        output_dir,

        threshold
    )

    auc_summary = analyze_roc_pr(

        df,

        output_dir
    )

    analyze_feature_distribution(

        df,

        output_dir,

        top_k=top_features
    )

    analyze_feature_weights(

        experiment_dir,

        output_dir
    )

    analyze_frame_errors(

        df,

        output_dir
    )

    analyze_error_cases(

        df,

        output_dir,

        threshold,

        cases_per_type
    )

    coverage_summary = analyze_excluded_instances(

        features,

        predictions,

        output_dir
    )

    write_report(

        experiment_dir.name,

        error_summary,

        auc_summary,

        size_summary,

        coverage_summary,

        output_dir
    )

    return {

        "experiment": experiment_dir.name,

        **error_summary,

        **(auc_summary or {})
    }


# ============================================================
# 16. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Error Analysis for Logistic Regression"
        )
    )

    parser.add_argument(

        "regression_dir",

        type=Path
    )

    parser.add_argument(

        "test_features_csv",

        type=Path
    )

    parser.add_argument(

        "--experiment",

        nargs="+",

        default=["Full_Fusion"]
    )

    parser.add_argument(

        "--output",

        type=Path,

        default=Path("error_analysis")
    )

    parser.add_argument(

        "--threshold",

        type=float,

        default=None
    )

    parser.add_argument(

        "--size-thresholds",

        nargs=2,

        type=float,

        default=[200, 1000],

        metavar=("SMALL_LIMIT", "MEDIUM_LIMIT")
    )

    parser.add_argument(

        "--top-features",

        type=int,

        default=3
    )

    parser.add_argument(

        "--cases-per-type",

        type=int,

        default=10
    )

    args = parser.parse_args()

    small, medium = args.size_thresholds

    if not 0 < small < medium:

        parser.error(
            "Size thresholds must satisfy 0 < small < medium."
        )

    if args.top_features <= 0:

        parser.error(
            "--top-features must be positive."
        )

    if args.cases_per_type <= 0:

        parser.error(
            "--cases-per-type must be positive."
        )

    if args.threshold is not None:

        if not 0 < args.threshold < 1:

            parser.error(
                "--threshold must be between 0 and 1."
            )

    args.output.mkdir(

        parents=True,

        exist_ok=True
    )

    features = load_features(

        args.test_features_csv
    )

    # Overall feature comparison.
    analyze_feature_comparison(

        args.regression_dir,

        args.output
    )

    summary_path = (

        args.regression_dir / "experiment_summary.csv"
    )

    regression_summary = (

        pd.read_csv(summary_path)

        if summary_path.exists()

        else pd.DataFrame()
    )

    # Select experiments.
    if args.experiment == ["all"]:

        experiments = sorted([

            path

            for path in args.regression_dir.iterdir()

            if path.is_dir()

            and (path / "predictions.csv").exists()
        ])

    else:

        experiments = [

            args.regression_dir / name

            for name in args.experiment
        ]

    if not experiments:

        raise ValueError(
            "No regression experiments found."
        )

    results = []

    reference_predictions = None

    for experiment_dir in experiments:

        prediction_path = (

            experiment_dir / "predictions.csv"
        )

        if not prediction_path.exists():

            raise FileNotFoundError(
                prediction_path
            )

        # Confirm that experiments use identical instances.
        current = load_predictions(

            prediction_path

        )[KEYS + ["gt_label"]].sort_values(

            KEYS

        ).reset_index(drop=True)

        if reference_predictions is None:

            reference_predictions = current

        elif not current.equals(reference_predictions):

            raise ValueError(

                "Experiments use different test instances "

                "or GT labels."
            )

        # Recover the original classification threshold.
        threshold = args.threshold

        if threshold is None:

            threshold = 0.5

            if {

                "experiment",
                "threshold"

            }.issubset(regression_summary.columns):

                matching = regression_summary.loc[

                    regression_summary["experiment"]

                    == experiment_dir.name
                ]

                if not matching.empty:

                    threshold = float(

                        matching.iloc[0]["threshold"]
                    )

        if not 0 < threshold < 1:

            raise ValueError(
                "Invalid saved classification threshold."
            )

        print("\n" + "=" * 60)

        print(
            f"Analyzing: {experiment_dir.name}"
        )

        print("=" * 60)

        result = analyze_experiment(

            experiment_dir=experiment_dir,

            features=features,

            output_dir=(
                args.output / experiment_dir.name
            ),

            threshold=threshold,

            size_thresholds=args.size_thresholds,

            top_features=args.top_features,

            cases_per_type=args.cases_per_type
        )

        results.append(result)

    pd.DataFrame(results).to_csv(

        args.output / "analysis_summary.csv",

        index=False
    )

    print(

        f"\nAnalysis completed: {args.output}"
    )


if __name__ == "__main__":

    main()
