"""Filter / enhance the degraded images of a ZIP made by degrading.py (as in Lecture 10 step 2).

Each degraded image is treated with the lecture methods for its degradation type (read from the
manifest written by degrading.py); clean images are copied unchanged.
    noise -> median 3 x 3, median 5 x 5, Gaussian sigma = 1 (5 x 5)
    blur  -> unsharp masking / high-boost, k = 0.5, 1, 2, 3
    dark  -> gamma 0.5, linear contrast stretch, histogram equalization

Lecture formulas (gray 0..255, every channel treated the same):
    gaussian   (G * f)(x, y), sigma = 1: lecture 5 x 5 mask (1/273)          Lecture 4 p. 90
    median     median of the k x k window                                     Lecture 5 pp. 20-21
    unsharp    g_mask = f - f_blur,  g = f + k g_mask  (k > 1: high-boost)    Lecture 5 p. 82
    gamma      s = c (z + a)^gamma on z = f / 255                             Lecture 6 p. 40
    stretch    DN_st = 255 (DN - DN_min) / (DN_max - DN_min)                  Lecture 6 p. 55
    he         s_k = round((L - 1) cdf(r_k))                                  Lecture 6 p. 58
    mse        1/(MN) sum (I_restored - I_reference)^2                        Lecture 4 p. 51

Choosing the method per type:
    --clean clean.zip  (TRAINING split) every method is scored by MSE to the clean original of the
                       same frame; the lowest mean MSE per type is chosen and saved to
                       <output>_chosen_methods.json (with all scores).
    --chosen file.json (TEST split) reuse the training choice, so the test set is never used to pick.
    neither            the defaults in DEFAULT_CHOICE are used.
If --clean is given together with --chosen, the test MSE is reported but the choice is not changed.

Usage:
    python preprocessing.py train_degraded.zip --clean train_images.zip --output enhanced/train_enhanced.zip
    python preprocessing.py test_degraded.zip --chosen enhanced/train_enhanced_chosen_methods.json \
        --output enhanced/test_enhanced.zip
    python preprocessing.py train_images.zip --treat-all-as noise blur dark --chosen chosen_methods.json \
        --output enhanced/train_preproc_all.zip      # preprocessing only: chain the methods on every image
The manifest defaults to <input>_manifest.csv next to the input ZIP (override with --manifest).
Dependencies: pip install numpy scipy opencv-python
"""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

L = 256

# Lecture 4 p. 90: 5 x 5 mask approximating a Gaussian with sigma = 1
LECTURE_G5 = np.array([[1, 4, 7, 4, 1],
                       [4, 16, 26, 16, 4],
                       [7, 26, 41, 26, 7],
                       [4, 16, 26, 16, 4],
                       [1, 4, 7, 4, 1]], float) / 273


def gaussian_kernel(sigma, size=None):
    if sigma == 1.0 and size in (None, 5):
        return LECTURE_G5
    size = size or 2 * int(np.ceil(2 * sigma)) + 1
    r = np.arange(size) - size // 2
    x, y = np.meshgrid(r, r)
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return g / g.sum()


# ---- 2-D filters on one gray channel (float 0..255) ----
def gaussian(f, sigma=1.0):
    return ndi.convolve(np.asarray(f, float), gaussian_kernel(sigma), mode="reflect")


def median(f, k=3):
    return ndi.median_filter(np.asarray(f, float), size=k, mode="reflect")


def unsharp(f, k=1.0, sigma=1.0):
    f = np.asarray(f, float)
    mask = f - gaussian(f, sigma)
    return np.clip(f + k * mask, 0, 255)


def gamma(f, g, c=1.0, a=0.0):
    z = np.asarray(f, float) / 255
    return np.clip(255 * c * np.clip(z + a, 0, None) ** g, 0, 255)


def stretch(f):
    f = np.asarray(f, float)
    lo, hi = f.min(), f.max()
    return np.clip(255 * (f - lo) / max(hi - lo, 1e-9), 0, 255)


def he(f):
    q = np.clip(np.rint(f), 0, 255).astype(int)
    cdf = np.cumsum(np.bincount(q.ravel(), minlength=L)) / q.size
    return np.round((L - 1) * cdf)[q]


def mse(f, g):
    return float(np.mean((np.asarray(f, float) - np.asarray(g, float)) ** 2))


def to8(f):
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


METHODS = {
    "noise": {"Median 3 x 3": lambda f: median(f, 3),
              "Median 5 x 5": lambda f: median(f, 5),
              "Gaussian sigma = 1": lambda f: gaussian(f, 1.0)},
    "blur": {f"Unsharp k = {k:g}": (lambda f, k=k: unsharp(f, k)) for k in (0.5, 1, 2, 3)},
    "dark": {"Gamma 0.5": lambda f: gamma(f, 0.5),
             "Contrast stretch": stretch,
             "Histogram eq.": he},
}
DEFAULT_CHOICE = {"noise": "Median 3 x 3", "blur": "Unsharp k = 1", "dark": "Gamma 0.5"}


def apply(img, fn):
    """Run a gray-level method on a uint8 gray or BGR image; identical channels are done once."""
    if img.ndim == 2:
        return to8(fn(img))
    if img.shape[2] >= 3 and np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 0], img[..., 2]):
        g = to8(fn(img[..., 0]))                     # thermal frame stored as 3 equal channels
        out = img.copy()
        out[..., :3] = g[..., None]
        return out
    return np.dstack([to8(fn(img[..., c])) for c in range(img.shape[2])])


def decode(raw, name):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'Cannot decode {name}')
    return img


def encode(name, img):
    ext = Path(name).suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 100] if ext in ('.jpg', '.jpeg') else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f'Cannot encode {name}')
    return buf.tobytes()


def read_manifest(path):
    with open(path, newline='', encoding='utf-8') as f:
        return {r['file']: r['degradation'] for r in csv.DictReader(f)}


def score_methods(zin, zclean, manifest):
    """Mean MSE to the clean frame, before and after every method, per degradation type."""
    scores = {}
    for kind, methods in METHODS.items():
        names = [n for n, k in manifest.items() if k == kind]
        if not names:
            continue
        acc = {"before": [], **{m: [] for m in methods}}
        for name in names:
            g, f = decode(zin.read(name), name), decode(zclean.read(name), name)
            acc["before"].append(mse(g, f))
            for m, fn in methods.items():
                acc[m].append(mse(apply(g, fn), f))
        scores[kind] = {"n": len(names), **{m: float(np.mean(v)) for m, v in acc.items()}}
        print(kind, json.dumps(scores[kind], indent=1))
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('degraded_zip', type=Path)
    p.add_argument('--output', type=Path, required=True, help='Output ZIP path')
    p.add_argument('--manifest', type=Path, help='Default: <degraded_zip>_manifest.csv')
    p.add_argument('--clean', type=Path, help='Clean original ZIP (training: choose methods by MSE)')
    p.add_argument('--chosen', type=Path, help='chosen_methods.json from the training run')
    p.add_argument('--treat-all-as', nargs='+', choices=list(METHODS),
                   help='Ignore the manifest and apply the chosen method for each listed type, '
                        'in the order given, to every image (e.g. noise blur dark)')
    args = p.parse_args()

    # The manifest (degradation type per image) is needed to apply per-type methods and to score
    # methods against --clean. With --treat-all-as and no --clean it is not needed.
    manifest_path = args.manifest or args.degraded_zip.with_name(args.degraded_zip.stem + '_manifest.csv')
    manifest = read_manifest(manifest_path) if (not args.treat_all_as or args.clean) else None
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.degraded_zip) as zin:
        scores = None
        if args.clean:
            with zipfile.ZipFile(args.clean) as zclean:
                scores = score_methods(zin, zclean, manifest)
        if args.chosen:
            choice = json.loads(args.chosen.read_text())["chosen"]
        elif scores:
            choice = {**DEFAULT_CHOICE,
                      **{k: min(METHODS[k], key=lambda m: s[m]) for k, s in scores.items()}}
        else:
            choice = dict(DEFAULT_CHOICE)
        print('Chosen methods:', choice)

        if scores is not None or not args.chosen:
            report = args.output.with_name(args.output.stem + '_chosen_methods.json')
            report.write_text(json.dumps({"chosen": choice, "mse": scores,
                                          "chosen_from": str(args.chosen) if args.chosen else
                                          ("clean MSE" if scores else "defaults")}, indent=1))
            print(f'Saved {report}')

        counts = {}
        with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED) as zout:
            for name in zin.namelist():
                is_image = (not name.startswith('__MACOSX/') and not Path(name).name.startswith('.')
                            and Path(name).suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
                if args.treat_all_as:
                    kinds = args.treat_all_as if is_image else []
                else:
                    k = manifest.get(name, "clean")
                    kinds = [k] if k in METHODS else []
                kind = "+".join(kinds) or "clean"
                raw = zin.read(name)
                if not kinds:
                    zout.writestr(name, raw)
                else:
                    out = decode(raw, name)
                    for k in kinds:                      # chained, every step re-rounded to uint8
                        out = apply(out, METHODS[k][choice[k]])
                    zout.writestr(name, encode(name, out))
                counts[kind] = counts.get(kind, 0) + 1
    print(f'Wrote {args.output}: {counts}')


if __name__ == '__main__':
    main()
