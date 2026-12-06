"""Extract 256 basic LBP features per instance from original grayscale ROIs.
Usage: python lbp_features.py images.zip results/label_masks --output lbp_features.csv
Dependencies: pip install numpy opencv-python
"""
import argparse
import csv
import re
import zipfile
from pathlib import Path
import cv2
import numpy as np

# Clockwise from upper left, matching the slide's weights.
OFFSETS = ((-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1))
COLUMNS = [f'lbp_{k:03d}' for k in range(256)]


def iter_objects(labels):
    for j in np.unique(labels):
        if j == 0:
            continue
        ys, xs = np.where(labels == j)
        x, y = int(xs.min()), int(ys.min())
        w, h = int(xs.max())-x+1, int(ys.max())-y+1
        yield int(j), x, y, w, h, len(xs)


def lbp_image(gray):
    """Return LBP codes for valid centers only (exclude the one-pixel border)."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError('Expected nonempty uint8 grayscale ROI')
    h, w = gray.shape
    if h < 3 or w < 3:
        return np.empty((0, 0), dtype=np.uint8)
    center = gray[1:-1, 1:-1]
    codes = np.zeros(center.shape, dtype=np.uint8)
    for i, (dr, dc) in enumerate(OFFSETS):
        neighbor = gray[1+dr:h-1+dr, 1+dc:w-1+dc]
        codes |= (neighbor >= center).astype(np.uint8) << i
    return codes


def extract_features(gray):
    codes = lbp_image(gray)
    if not codes.size:
        return np.full(256, np.nan)
    counts = np.bincount(codes.ravel(), minlength=256)
    return counts.astype(float) / codes.size


def frame_id(name):
    m = re.search(r'(\d+)$', Path(name).stem)
    if not m:
        raise ValueError(f'No trailing frame number: {name}')
    return int(m.group(1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images_zip', type=Path)
    p.add_argument('masks', type=Path, help='uint16 label PNG or directory')
    p.add_argument('--output', type=Path, default=Path('lbp_features.csv'))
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
    print(f'{total} objects; 256 features per object; {invalid} rows with undefined features (NaN); saved to {args.output}')


if __name__ == '__main__':
    main()
