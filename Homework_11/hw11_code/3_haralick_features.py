"""Extract 6 pyramid Haralick features per instance from original grayscale ROIs.
Usage: python haralick_features.py images.zip results/label_masks --output haralick_features.csv
Dependencies: pip install numpy opencv-python
"""
import argparse
import csv
import re
import zipfile
from pathlib import Path
import cv2
import numpy as np

DIRECTIONS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))
LEVELS = 32
COLUMNS = [f'haralick_g{g}_{s}' for g in (0, 3) for s in ('contrast', 'entropy', 'homogeneity')]


def iter_objects(labels):
    for j in np.unique(labels):
        if j == 0:
            continue
        ys, xs = np.where(labels == j)
        x, y = int(xs.min()), int(ys.min())
        w, h = int(xs.max())-x+1, int(ys.max())-y+1
        yield int(j), x, y, w, h, len(xs)


def glcm(q, dr, dc):
    h, w = q.shape
    if h <= abs(dr) or w <= abs(dc):
        return None
    a = q[max(0,-dr):min(h,h-dr), max(0,-dc):min(w,w-dc)]
    b = q[max(0,dr):min(h,h+dr), max(0,dc):min(w,w+dc)]
    counts = np.bincount(a.astype(np.int32).ravel()*LEVELS+b.ravel(), minlength=LEVELS**2).reshape(LEVELS,LEVELS)
    return counts / counts.sum()


def haralick(gray):
    q = gray // 8
    delta2 = (np.arange(LEVELS)[:,None]-np.arange(LEVELS)[None,:])**2
    values = []
    for dr, dc in DIRECTIONS:
        p = glcm(q, dr, dc)
        if p is None:
            return np.full(3, np.nan)
        positive = p[p>0]
        values.append([(p*delta2).sum(), -(positive*np.log(positive)).sum(), (p/(1+delta2)).sum()])
    return np.mean(values, axis=0)


def extract_features(gray):
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError('Expected nonempty uint8 grayscale ROI')
    g3 = gray
    for _ in range(3):
        g3 = cv2.pyrDown(g3)
    return np.r_[haralick(gray), haralick(g3)]


def frame_id(name):
    m = re.search(r'(\d+)$', Path(name).stem)
    if not m:
        raise ValueError(f'No trailing frame number: {name}')
    return int(m.group(1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images_zip', type=Path)
    p.add_argument('masks', type=Path, help='uint16 label PNG or directory')
    p.add_argument('--output', type=Path, default=Path('haralick_features.csv'))
    p.add_argument('--frame-offset', type=int, default=0)
    args = p.parse_args()
    paths = sorted(args.masks.glob('*.png')) if args.masks.is_dir() else [args.masks]
    if not paths: p.error('No label masks found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = invalid = 0
    with zipfile.ZipFile(args.images_zip) as z:
        index = {}
        for name in z.namelist():
            if name.startswith('__MACOSX/') or Path(name).name.startswith('.') or Path(name).suffix.lower() not in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
                continue
            fid = frame_id(name)+args.frame_offset
            if fid in index: raise ValueError(f'Duplicate image frame ID {fid}')
            index[fid] = name
        with args.output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['frame_id','mask_file','component_id','x','y','width','height','area_pixels',*COLUMNS])
            for path in paths:
                labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if labels is None or labels.ndim != 2 or labels.dtype != np.uint16:
                    raise ValueError(f'Expected uint16 label mask: {path}')
                fid = frame_id(path.name)
                if fid not in index: raise ValueError(f'No original image for {path.name}; check --frame-offset')
                bgr = cv2.imdecode(np.frombuffer(z.read(index[fid]),np.uint8),cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != labels.shape:
                    raise ValueError(f'Image/mask size mismatch or decode failure: {path.name}')
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                count = 0
                for j,x,y,w,h,area in iter_objects(labels):
                    features = extract_features(gray[y:y+h,x:x+w])
                    invalid += int(not np.isfinite(features).all())
                    writer.writerow([path.stem,path.name,j,x,y,w,h,area,*features.tolist()])
                    count += 1
                total += count
                print(f'{path.name}: {count} objects')
    print(f'{total} objects; 6 features per object; {invalid} rows with undefined features (NaN); saved to {args.output}')


if __name__ == '__main__':
    main()
