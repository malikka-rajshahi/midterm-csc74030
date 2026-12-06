"""Degrade a share of the images in an image ZIP (same method as Lecture 10 homework).

Degradations (lecture formulas, applied to the whole frame):
    noise  g = f + n,  n Gaussian with mu = 0, sigma = 15          (Lecture 4 pp. 14, 29)
    blur   g = f * G_sigma,  Gaussian mask, sigma = 1.5 px         (Lecture 4 pp. 19, 90)
    dark   s = c (z + a)^gamma,  c = 1/255, a = 0, gamma = 2        (Lecture 6 p. 40)

--share (default 0.15) of the images are chosen at random and replaced by a degraded version;
the degradation types are cycled so they stay as even as possible. The rest are copied unchanged.
File names are kept, so frame IDs still match the GT annotation CSV and code 1 can read the
output ZIP directly.

Writes:
    <output>.zip               the degraded image set (clean + degraded frames)
    <output>_manifest.csv      file, frame_id, degradation  ("clean" / "noise" / "blur" / "dark")

Usage: python degrading.py images.zip --output degraded/train_degraded.zip [--share 0.15] [--seed 0]
Dependencies: pip install numpy opencv-python
"""
import argparse
import csv
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

DEGRADATIONS = ["noise", "blur", "dark"]
DEGRADED_SHARE = 0.15
NOISE_SIGMA = 15
BLUR_SIGMA = 1.5
DARK_C, DARK_A, DARK_GAMMA = 1 / 255, 0, 2
SEED = 0
IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def degrade(img, kind, rng):
    """img: uint8 gray or BGR; every channel gets the same treatment."""
    if kind == "clean":
        return img
    f = img.astype(np.float64)
    if kind == "noise":
        n = rng.normal(0, NOISE_SIGMA, img.shape[:2])
        f = f + (n[..., None] if img.ndim == 3 else n)     # same noise on every channel
    elif kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), BLUR_SIGMA)
    elif kind == "dark":
        f = DARK_C * (f + DARK_A) ** DARK_GAMMA
    else:
        raise ValueError(f"Unknown degradation: {kind}")
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def image_entries(z):
    return sorted(n for n in z.namelist()
                  if not n.startswith('__MACOSX/') and not Path(n).name.startswith('.')
                  and Path(n).suffix.lower() in IMAGE_EXT)


def frame_id(name):
    m = re.search(r'(\d+)$', Path(name).stem)
    return int(m.group(1)) if m else -1


def encode(name, img):
    ext = Path(name).suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 100] if ext in ('.jpg', '.jpeg') else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f'Cannot encode {name}')
    return buf.tobytes()


def choose_degraded(n, share, rng, types=DEGRADATIONS):
    """share of the n images at random; types cycled so they stay even."""
    kinds = np.array(["clean"] * n, dtype=object)
    k = int(np.round(share * n))
    pick = np.sort(rng.choice(n, k, replace=False)) if k else []
    for j, i in enumerate(pick):
        kinds[i] = types[j % len(types)]
    return kinds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('images_zip', type=Path)
    p.add_argument('--output', type=Path, required=True, help='Output ZIP path')
    p.add_argument('--share', type=float, default=DEGRADED_SHARE, help='Fraction of images to degrade (default 0.15)')
    p.add_argument('--only', choices=DEGRADATIONS, help='Use a single degradation type instead of cycling all three')
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()
    if not 0 <= args.share <= 1:
        p.error('--share must be in [0, 1]')
    types = [args.only] if args.only else DEGRADATIONS

    rng_pick = np.random.default_rng(args.seed + 1)   # separate: which images get degraded
    rng_noise = np.random.default_rng(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_name(args.output.stem + '_manifest.csv')

    with zipfile.ZipFile(args.images_zip) as zin, \
            zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED) as zout, \
            manifest.open('w', newline='', encoding='utf-8') as fm:
        names = image_entries(zin)
        if not names:
            raise ValueError('No supported images in ZIP')
        kinds = choose_degraded(len(names), args.share, rng_pick, types)
        w = csv.writer(fm)
        w.writerow(['file', 'frame_id', 'degradation'])
        for name, kind in zip(names, kinds):
            raw = zin.read(name)
            if kind == "clean":
                zout.writestr(name, raw)                   # copy bytes, no re-encoding
            else:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if img is None:
                    raise ValueError(f'Cannot decode {name}')
                zout.writestr(name, encode(name, degrade(img, kind, rng_noise)))
            w.writerow([name, frame_id(name), kind])

    counts = {k: int(np.sum(kinds == k)) for k in ["clean"] + types}
    print(f'{len(names)} images -> {args.output}: {counts}')
    print(f'Manifest: {manifest}')


if __name__ == '__main__':
    main()
