from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, balanced_accuracy_score,
                             confusion_matrix, ConfusionMatrixDisplay)

# 1. MANUAL CONFIGURATION
KERNEL = 'poly'  # linear / poly / rbf
C = 5
GAMMA = 0.01     # number / 'scale' / 'auto'
DEGREE = 2      # polynomial only
COEF0 = 0.0     # polynomial only
CLASS_WEIGHT = None  # None / 'balanced'

USE_BINARY = True
USE_HARALICK = True
USE_LBP = True
USE_BOX_COUNTING = True
USE_CHAIN_CODE = True

SCRIPT_DIR = Path(__file__).resolve().parent
HW11_DIR = SCRIPT_DIR.parent

TRAIN_CSV = HW11_DIR / "hw11_results" / "Train_0367" / "labeled_features.csv"
TEST_CSV = HW11_DIR / "hw11_results" / "Test_0353" / "labeled_features.csv"
OUTPUT = HW11_DIR / "svm_results"

# 2. FEATURE GROUPS
GROUPS = {
    'binary': ['thinness_ratio'] + [f'horizontal_{i:02d}' for i in range(16)] + [f'vertical_{i:02d}' for i in range(16)],
    'haralick': [f'haralick_g{g}_{s}' for g in (0, 3) for s in ('contrast', 'entropy', 'homogeneity')],
    'lbp': [f'lbp_{i:03d}' for i in range(256)],
    'box_counting': ['box_counting_dimension'],
    'chain_code': [f'chain_direction_{i}' for i in range(8)],
}
FLAGS = dict(zip(GROUPS, [USE_BINARY, USE_HARALICK, USE_LBP, USE_BOX_COUNTING, USE_CHAIN_CODE]))
ALL_FEATURES = [c for cols in GROUPS.values() for c in cols]
SELECTED = [g for g in GROUPS if FLAGS[g]]
FEATURES = [c for g in SELECTED for c in GROUPS[g]]
CLASS_NAMES = ['Background', 'Animal']


def output_folder():
    if not FEATURES:
        raise ValueError('Select at least one feature group.')
    if len(SELECTED) == len(GROUPS):
        name = 'all_features'
    elif set(SELECTED) == {'binary', 'box_counting', 'chain_code'}:
        name = 'shape_only'
    elif set(SELECTED) == {'haralick', 'lbp'}:
        name = 'texture_only'
    elif len(SELECTED) == 1:
        name = SELECTED[0] + '_only'
    elif len(SELECTED) == len(GROUPS) - 1:
        name = 'without_' + next(g for g in GROUPS if g not in SELECTED)
    else:
        name = '_'.join(SELECTED)
    name += f'_{len(FEATURES)}D_{KERNEL}_C{C}'
    if KERNEL != 'linear':
        name += f'_gamma{GAMMA}'
    if KERNEL == 'poly':
        name += f'_degree{DEGREE}'
    if KERNEL in ('poly', 'sigmoid'):
        name += f'_coef0{COEF0}'
    if CLASS_WEIGHT == 'balanced':
        name += '_balanced'
    out = OUTPUT / name
    # Preserve previous runs of the same configuration.
    if out.exists():
        out = OUTPUT / (name + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    return out


# 3. LOAD AND CLEAN DATA

def load_data(path, training):
    df = pd.read_csv(path)
    original = len(df)
    df['label'] = pd.to_numeric(df['label'], errors='raise')
    if not df['label'].isin([-1, 0, 1]).all():
        raise ValueError(f'Invalid labels: {path}')
    if df[['frame_id', 'component_id']].isna().any().any() or df.duplicated(['frame_id', 'component_id']).any():
        raise ValueError(f'Invalid or duplicate instance IDs: {path}')
    uncertain_removed = int((df.label == -1).sum()) if training else 0
    if training:
        df = df[df.label != -1].copy()
    # Always clean using all 304 features for fair ablation comparisons.
    df[ALL_FEATURES] = df[ALL_FEATURES].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=ALL_FEATURES).reset_index(drop=True)
    df['label'] = df.label.astype(int)
    if not {0, 1}.issubset(set(df.label)):
        raise ValueError(f'Both definite classes required: {path}')
    summary = dict(dataset='train' if training else 'test', original_instances=original,
                   uncertain_removed=uncertain_removed, invalid_removed=before-len(df),
                   valid_instances=len(df), animal_instances=int((df.label == 1).sum()),
                   background_instances=int((df.label == 0).sum()),
                   uncertain_instances=int((df.label == -1).sum()))
    return df, summary


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y, pred)
    return dict(accuracy=acc, precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1_score=f1_score(y, pred, zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y, pred), error_rate=1-acc,
                TP=tp, TN=tn, FP=fp, FN=fn)


def main():
    if TRAIN_CSV.resolve() == TEST_CSV.resolve():
        raise ValueError('Train and test must differ.')
    out = output_folder()
    train, ts = load_data(TRAIN_CSV, True)
    test, vs = load_data(TEST_CSV, False)
    pd.DataFrame([ts, vs]).to_csv(out / 'dataset_summary.csv', index=False)
    X, y = train[FEATURES], train.label.to_numpy()
    Xt, yt = test[FEATURES], test.label.to_numpy()
    print('Features:', SELECTED, '| Dimensions:', len(FEATURES))
    print('Kernel:', KERNEL, '| C:', C, '| Gamma:', GAMMA)

    # 4. NORMALIZATION AND SVM TRAINING
    model = Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', SVC(kernel=KERNEL, C=C, gamma=GAMMA, degree=DEGREE,
                           coef0=COEF0, class_weight=CLASS_WEIGHT)),
    ])
    model.fit(X, y)

    # 5. PREDICTION AND EVALUATION
    pred = model.predict(Xt)
    scores = model.decision_function(Xt)
    valid = np.isin(yt, [0, 1])
    test_metrics = metrics(yt[valid], pred[valid])
    test_metrics.update(evaluated_instances=int(valid.sum()), uncertain_instances=int((~valid).sum()))
    pd.DataFrame([dict(dataset='train', **metrics(y, model.predict(X))),
                  dict(dataset='test', **test_metrics)]).to_csv(out / 'metrics.csv', index=False)
    metadata = ['frame_id', 'mask_file', 'component_id', 'x', 'y', 'width', 'height', 'area_pixels', 'best_iou', 'matched_gt_id']
    result = test[[c for c in metadata if c in test]].copy()
    result['gt_label'] = yt
    result['predicted_label'] = pred
    result['decision_score'] = scores
    result['correct'] = pd.Series(yt == pred, dtype='boolean')
    result.loc[~valid, 'correct'] = pd.NA
    result['classification_result'] = np.select(
        [(yt == 1) & (pred == 1), (yt == 0) & (pred == 0),
         (yt == 0) & (pred == 1), (yt == 1) & (pred == 0)],
        ['TP', 'TN', 'FP', 'FN'], default='Uncertain')
    result.to_csv(out / 'predictions.csv', index=False)

    # 6. VISUALIZATION
    cm = confusion_matrix(yt[valid], pred[valid], labels=[0, 1])
    pd.DataFrame(cm, index=['Actual_BG', 'Actual_Animal'], columns=['Predicted_BG', 'Predicted_Animal']).to_csv(out / 'confusion_matrix.csv')
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'SVM ({KERNEL}) - {len(FEATURES)}D')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.histogram_bin_edges(scores[valid], bins=40)
    for label, name in enumerate(CLASS_NAMES):
        ax.hist(scores[yt == label], bins=bins, alpha=.55, label=name)
    ax.axvline(0, color='black', linestyle='--', label='Decision boundary')
    ax.set(xlabel='SVM decision score', ylabel='Count', title='Test decision scores')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'decision_score_distribution.png', dpi=200)
    plt.close(fig)

    # 7. SAVE MODEL AND CONFIGURATION
    clf = model.named_steps['classifier']
    params = dict(kernel=KERNEL, C=C, gamma=GAMMA, degree=DEGREE, coef0=COEF0,
                  class_weight=CLASS_WEIGHT, dimensions=len(FEATURES), feature_groups=SELECTED,
                  support_vectors_per_class=clf.n_support_.tolist(), intercept=float(clf.intercept_[0]),
                  train_csv=str(TRAIN_CSV), test_csv=str(TEST_CSV))
    (out / 'model_parameters.txt').write_text(json.dumps(params, indent=2))
    joblib.dump(dict(model=model, feature_columns=FEATURES, feature_groups=SELECTED,
                     threshold=0.0, class_names=CLASS_NAMES), out / 'svm_model.joblib')
    print(pd.Series(test_metrics).to_string())
    print('Results:', out)


if __name__ == '__main__':
    main()
