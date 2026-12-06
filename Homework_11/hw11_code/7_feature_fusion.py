
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

KEYS = [
    "frame_id",
    "component_id"
]

METADATA = [
    "mask_file",
    "x",
    "y",
    "width",
    "height",
    "area_pixels"
]

FEATURE_CONFIG = {
    "binary": {
        "filename": "binary_features.csv",
        "dimensions": 33
    },
    "haralick": {
        "filename": "haralick_features.csv",
        "dimensions": 6
    },
    "lbp": {
        "filename": "lbp_features.csv",
        "dimensions": 256
    },
    "box_counting": {
        "filename": "box_counting_features.csv",
        "dimensions": 1
    },
    "chain_code": {
        "filename": "chain_code_features.csv",
        "dimensions": 8
    }
}

EXPECTED_DIMENSIONS = 304


# --------------------------------------------------
# 2. Load and Validate Feature CSV
# --------------------------------------------------

def load_features(path, name, expected_dimensions):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    # Check required columns.
    required = KEYS + METADATA

    missing_columns = [
        c for c in required
        if c not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name}: Missing columns: {missing_columns}"
        )

    # Check instance keys.
    if df[KEYS].isna().any().any():
        raise ValueError(
            f"{name}: Missing instance IDs."
        )

    # Check duplicate instances.
    duplicates = df.duplicated(
        subset=KEYS,
        keep=False
    )

    if duplicates.any():
        raise ValueError(
            f"{name}: Duplicate instances:\n"
            f"{df.loc[duplicates, KEYS].head(10)}"
        )

    # Identify feature columns.
    feature_columns = [
        c for c in df.columns
        if c not in required
    ]

    if len(feature_columns) != expected_dimensions:
        raise ValueError(
            f"{name}: Expected "
            f"{expected_dimensions} features, "
            f"but found {len(feature_columns)}."
        )

    # Ensure all feature values are numeric.
    df[feature_columns] = df[feature_columns].apply(
        pd.to_numeric,
        errors="raise"
    )

    # Convert infinite values to NaN.
    df[feature_columns] = df[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    missing_values = int(
        df[feature_columns].isna().sum().sum()
    )

    print(
        f"{name:15s} | "
        f"Instances: {len(df):7d} | "
        f"Features: {len(feature_columns):3d} | "
        f"Missing values: {missing_values}"
    )

    return df, feature_columns


# --------------------------------------------------
# 3. Validate Instance Alignment
# --------------------------------------------------

def validate_alignment(base, other, name):

    base_index = base.set_index(KEYS).index
    other_index = other.set_index(KEYS).index

    missing = base_index.difference(other_index)
    extra = other_index.difference(base_index)

    if len(missing) or len(extra):

        raise ValueError(
            f"{name}: Instance mismatch.\n"
            f"Missing instances: {len(missing)}\n"
            f"Extra instances: {len(extra)}\n"
            f"Missing examples: {list(missing[:5])}\n"
            f"Extra examples: {list(extra[:5])}"
        )

    # Align rows using instance keys.
    base_aligned = base.set_index(KEYS)

    other_aligned = (
        other.set_index(KEYS)
        .reindex(base_aligned.index)
    )

    # Verify bounding boxes and metadata.
    for col in METADATA:

        a = base_aligned[col]
        b = other_aligned[col]

        mismatch = ~(
            a.eq(b) |
            (a.isna() & b.isna())
        )

        if mismatch.any():

            raise ValueError(
                f"{name}: Metadata mismatch "
                f"in column '{col}'.\n"
                f"Examples: "
                f"{list(a.index[mismatch][:5])}"
            )


# --------------------------------------------------
# 4. Feature Fusion
# --------------------------------------------------

def fuse_features(input_dir):

    fused = None
    all_feature_columns = []

    print("\nLoading feature files")
    print("-" * 75)

    for name, config in FEATURE_CONFIG.items():

        path = input_dir / config["filename"]

        df, feature_columns = load_features(
            path,
            name,
            config["dimensions"]
        )

        # Use Binary Object Features as the reference.
        if fused is None:

            fused = df[
                KEYS + METADATA + feature_columns
            ].copy()

        else:

            validate_alignment(
                fused,
                df,
                name
            )

            # Prevent duplicate feature column names.
            overlap = (
                set(all_feature_columns)
                & set(feature_columns)
            )

            if overlap:
                raise ValueError(
                    f"Duplicate feature names: {overlap}"
                )

            # Merge by frame_id and component_id.
            fused = fused.merge(
                df[KEYS + feature_columns],
                on=KEYS,
                how="left",
                validate="one_to_one"
            )

        all_feature_columns.extend(feature_columns)

    # Check final feature dimensions.
    if len(all_feature_columns) != EXPECTED_DIMENSIONS:

        raise ValueError(
            f"Expected {EXPECTED_DIMENSIONS} features, "
            f"found {len(all_feature_columns)}."
        )

    # Sort by frame and instance.
    fused = fused.sort_values(
        KEYS
    ).reset_index(drop=True)

    return fused, all_feature_columns


# --------------------------------------------------
# 5. Data Quality Report
# --------------------------------------------------

def quality_report(df, feature_columns):

    features = df[feature_columns]

    missing_per_column = features.isna().sum()

    missing_per_instance = features.isna().sum(
        axis=1
    )

    invalid_instances = missing_per_instance > 0

    valid_instances = ~invalid_instances

    constant_features = features.columns[
        features.nunique(dropna=True) == 1
    ].tolist()

    all_missing_features = features.columns[
        features.isna().all()
    ].tolist()

    print("\nFeature Fusion Summary")
    print("-" * 75)

    print(
        f"Total frames: "
        f"{df['frame_id'].nunique()}"
    )

    print(f"Total instances: {len(df)}")

    print(
        f"Feature dimensions: "
        f"{len(feature_columns)}"
    )

    print(
        f"Complete instances: "
        f"{int(valid_instances.sum())}"
    )

    print(
        f"Instances with missing features: "
        f"{int(invalid_instances.sum())}"
    )

    print(
        f"Total missing feature values: "
        f"{int(missing_per_column.sum())}"
    )

    print(
        f"Constant features: "
        f"{len(constant_features)}"
    )

    print(
        f"Entirely missing features: "
        f"{len(all_missing_features)}"
    )

    # Report features containing missing values.
    missing_columns = missing_per_column[
        missing_per_column > 0
    ]

    if not missing_columns.empty:

        print("\nFeatures with missing values:")

        print(
            missing_columns.sort_values(
                ascending=False
            ).to_string()
        )

    # Create feature quality report.
    report = pd.DataFrame({
        "feature": feature_columns,
        "missing_count": missing_per_column.values,
        "missing_ratio": (
            missing_per_column.values / max(len(df), 1)
        ),
        "min": features.min().values,
        "max": features.max().values,
        "mean": features.mean().values,
        "std": features.std().values,
        "is_constant": [
            c in constant_features
            for c in feature_columns
        ]
    })

    return report, invalid_instances


# --------------------------------------------------
# 6. Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Fuse five feature groups into 304D."
    )

    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing five feature CSV files."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("fused_features.csv")
    )

    parser.add_argument(
        "--drop-invalid",
        action="store_true",
        help="Remove instances containing missing features."
    )

    args = parser.parse_args()

    # Feature fusion.
    fused, feature_columns = fuse_features(
        args.input_dir
    )

    # Data quality report.
    report, invalid_instances = quality_report(
        fused,
        feature_columns
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save feature quality report.
    report_path = args.output.with_name(
        args.output.stem + "_quality_report.csv"
    )

    report.to_csv(
        report_path,
        index=False
    )

    # Save instances containing missing features.
    invalid_path = args.output.with_name(
        args.output.stem + "_invalid_instances.csv"
    )

    fused.loc[invalid_instances].to_csv(
        invalid_path,
        index=False
    )

    # Optionally remove invalid instances.
    if args.drop_invalid:

        removed = int(invalid_instances.sum())

        fused = fused.loc[
            ~invalid_instances
        ].reset_index(drop=True)

        print(
            f"\nRemoved invalid instances: {removed}"
        )

    # Save final fused feature dataset.
    fused.to_csv(
        args.output,
        index=False
    )

    print("\nOutput Files")
    print("-" * 75)

    print(f"Fused features: {args.output}")
    print(f"Quality report: {report_path}")
    print(f"Invalid instances: {invalid_path}")

    print(f"\nFinal dataset shape: {fused.shape}")

    print(
        f"Final feature matrix shape: "
        f"({len(fused)}, {len(feature_columns)})"
    )


if __name__ == "__main__":
    main()
