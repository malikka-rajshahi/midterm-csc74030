#!/bin/bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$ROOT/hw11_code"
DATA="$ROOT/hw11_data"
OUT="$ROOT/hw11_results"

run_sequence () {
  NAME="$1"
  IMAGES="$2"
  ANNOTATIONS="$3"
  DIR="$OUT/$NAME"

  mkdir -p "$DIR/features"

  echo "Processing $NAME..."

  python3 "$CODE/1_gamma_segmentation.py" "$IMAGES" "$ANNOTATIONS" \
    --output "$DIR/segmentation"

  python3 "$CODE/2_binary_object_features.py" "$DIR/segmentation/label_masks" \
    --output "$DIR/features/binary_features.csv"
  python3 "$CODE/3_haralick_features.py" "$IMAGES" "$DIR/segmentation/label_masks" \
    --output "$DIR/features/haralick_features.csv"
  python3 "$CODE/4_lbp_features.py" "$IMAGES" "$DIR/segmentation/label_masks" \
    --output "$DIR/features/lbp_features.csv"
  python3 "$CODE/5_filled_box_counting.py" "$DIR/segmentation/label_masks" \
    --output "$DIR/features/box_counting_features.csv"
  python3 "$CODE/6_freeman_chaincode.py" "$DIR/segmentation/label_masks" \
    --output "$DIR/features/chain_code_features.csv"

  python3 "$CODE/7_feature_fusion.py" "$DIR/features" \
    --output "$DIR/fused_features.csv"

  python3 "$CODE/8_gt_matching.py" "$DIR/fused_features.csv" "$ANNOTATIONS" \
    --output "$DIR/labeled_features.csv"

  echo "Finished $NAME"
}

run_sequence "Train_0367" \
  "$DATA/train_images.zip" \
  "$DATA/0000000367_0000000000.csv"

run_sequence "Test_0353" \
  "$DATA/test.zip" \
  "$DATA/0000000353_0000000000.csv"

echo "Steps 1–8 finished."