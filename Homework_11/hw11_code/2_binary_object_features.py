"""Extract 33 binary shape features per instance label.
Usage: python binary_object_features.py results/label_masks --output binary_features.csv
Dependencies: pip install numpy opencv-python
"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np


def resample(profile, n=16):
    return np.interp(np.linspace(0, len(profile)-1, n),
                     np.arange(len(profile)), profile)


def extract_features(mask, n=16):
    """Input: tight binary object ROI; output: 1 + 2*n features."""
    b = (mask > 0).astype(np.uint8)
    if b.ndim != 2 or not b.any():
        raise ValueError('Expected a nonempty 2D foreground mask')
    h, w = b.shape
    area = int(b.sum())
    # Pixel-cell perimeter: count exposed unit edges, including holes.
    padded = np.pad(b.astype(np.int16), 1)
    perimeter = float(np.abs(np.diff(padded, axis=0)).sum() +
                      np.abs(np.diff(padded, axis=1)).sum())
    thinness = 4 * np.pi * area / perimeter**2
    horizontal = resample(b.sum(axis=1) / w, n)
    vertical = resample(b.sum(axis=0) / h, n)
    return np.r_[thinness, horizontal, vertical]


def iter_objects(labels):
    """Preserve original instance IDs, even when objects touch."""
    for j in np.unique(labels):
        if j == 0:
            continue
        ys, xs = np.where(labels == j)
        x, y = int(xs.min()), int(ys.min())
        w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
        roi = labels[y:y+h, x:x+w] == j
        yield int(j), x, y, w, h, int(roi.sum()), roi


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('masks', type=Path, help='16-bit instance label PNG or directory of label PNGs')
    p.add_argument('--output', type=Path, default=Path('binary_features.csv'))
    p.add_argument('--projection-size', type=int, default=16)
    args = p.parse_args()
    n = args.projection_size
    if n < 1: p.error('--projection-size must be positive')
    paths = sorted(args.masks.glob('*.png')) if args.masks.is_dir() else [args.masks]
    if not paths: p.error('No mask PNG files found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ['frame_id','mask_file','component_id','x','y','width','height','area_pixels', 'thinness_ratio']
    columns += [f'horizontal_{i:02d}' for i in range(n)] + [f'vertical_{i:02d}' for i in range(n)]
    total = 0
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for path in paths:
            mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if mask is None: raise ValueError(f'Cannot read {path}')
            if mask.ndim != 2 or mask.dtype != np.uint16:
                raise ValueError(f'Expected a single-channel uint16 label mask: {path}')
            count = 0
            for j,x,y,w,h,area,roi in iter_objects(mask):
                features = extract_features(roi,n)
                writer.writerow([path.stem,path.name,j,x,y,w,h,area,*features.tolist()])
                count += 1
            total += count
            print(f'{path.name}: {count} objects')
    print(f'{total} objects; {1+2*n} features per object; saved to {args.output}')


if __name__ == '__main__':
    main()
