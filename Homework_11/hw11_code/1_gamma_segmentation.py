"""Batch thermal segmentation. pip install numpy scipy opencv-python
Usage: python gamma_segmentation_method1.py images.zip annotations.csv --output results
"""
import argparse
import csv
import re
import zipfile
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from scipy.signal import find_peaks

GAMMA = 2.5
SIGMA = 5
DISTANCE = 10
RELATIVE_PROMINENCE = 0.01
FALLBACK_THRESHOLD = 110
KERNEL_SIZE = 3
ITERATIONS = 2
BORDER_WIDTH = 15
AREA_RATIO = 0.2
MIN_AREA = 115

def segment(bgr):
    corrected = np.rint(255 * (bgr.astype(np.float64)/255)**GAMMA).astype(np.uint8)
    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
    h = np.bincount(gray.ravel(), minlength=256).astype(float)
    hs = gaussian_filter1d(h, SIGMA)
    peaks = find_peaks(np.pad(hs, 1), distance=DISTANCE, prominence=RELATIVE_PROMINENCE*hs.max())[0]-1
    valleys = [int(a+np.argmin(hs[a:b+1])) for a,b in zip(peaks[:-1],peaks[1:])]
    if len(peaks)==2:
        threshold = float(valleys[0])
    elif len(peaks)>2:
        kept = [v for v in valleys if v>=FALLBACK_THRESHOLD]
        threshold = max(FALLBACK_THRESHOLD, float(np.mean(kept))) if kept else FALLBACK_THRESHOLD
    else:
        threshold = FALLBACK_THRESHOLD
    return (gray>threshold).astype(np.uint8)*255, threshold, peaks, valleys

def refine_mask(mask, min_area=MIN_AREA):
    """Opening, border protection, relative-area validation and shape recovery.

    Preserve instance IDs even when recovered foreground pixels touch.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (KERNEL_SIZE, KERNEL_SIZE))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=ITERATIONS)
    b = BORDER_WIDTH
    if b > 0:
        opened[:b, :] = mask[:b, :]
        opened[-b:, :] = mask[-b:, :]
        opened[:, :b] = mask[:, :b]
        opened[:, -b:] = mask[:, -b:]
    _, labels = cv2.connectedComponents(opened, connectivity=8)
    n, original, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final = np.zeros_like(labels)
    next_id = 1
    for j in range(1, n):
        x, y, w, h, _ = stats[j]
        sl = np.s_[y:y+h, x:x+w]
        region = original[sl] == j
        local = labels[sl].copy()
        local[~region] = 0
        ids, counts = np.unique(local[region], return_counts=True)
        valid = ids > 0
        ids, counts = ids[valid], counts[valid]
        if not len(ids):
            continue
        keep = ids[counts / counts.max() >= AREA_RATIO]
        seeds = np.isin(local, keep) & region
        nearest = distance_transform_edt(~seeds, return_distances=False, return_indices=True)
        nearest_ids = local[tuple(nearest)]
        for small in ids[counts / counts.max() < AREA_RATIO]:
            small_region = local == small
            candidates, votes = np.unique(nearest_ids[small_region], return_counts=True)
            local[small_region] = candidates[np.argmax(votes)]
        # Restore removed pixels using validated component IDs.
        seeds = region & (local > 0)
        nearest = distance_transform_edt(~seeds, return_distances=False, return_indices=True)
        recovered = local[tuple(nearest)]
        out = final[sl]
        for component_id in keep:
            pixels = region & (recovered == component_id)
            if np.count_nonzero(pixels) >= min_area:
                out[pixels] = next_id
                next_id += 1
    return (final > 0).astype(np.uint8) * 255, final

def load_annotations(path):
    result = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for line,row in enumerate(csv.reader(f),1):
            if not row: continue
            if len(row)!=10: raise ValueError(f'Annotation line {line}: expected 10 columns')
            frame, obj, x,y,w,h,*rest = map(int,row)
            result.setdefault(frame,[]).append((obj,x,y,w,h))
    return result

def frame_id(name):
    stem=Path(name).stem
    m=re.search(r'(\d+)$',stem)
    if not m: raise ValueError(f'No trailing frame number: {name}')
    return int(m.group(1))

def draw_box(image,x,y,w,h,color,label):
    H,W=image.shape[:2]
    x1,y1=max(0,x),max(0,y)
    x2,y2=min(W,x+w),min(H,y+h)
    if x2<=x1 or y2<=y1: return
    cv2.rectangle(image,(x1,y1),(x2-1,y2-1),color,2)
    cv2.putText(image,label,(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)

def save(path,image):
    if not cv2.imwrite(str(path),image): raise IOError(f'Cannot write {path}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('images_zip',type=Path)
    p.add_argument('annotation_csv',type=Path)
    p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--min-area',type=int,default=MIN_AREA,help='Minimum recovered component area in pixels (default: 115)')
    p.add_argument('--frame-offset',type=int,default=0,help='CSV frame ID = trailing image number + offset')
    args=p.parse_args()
    if args.min_area<1: p.error('--min-area must be >= 1')
    gt=load_annotations(args.annotation_csv)
    folders=[args.output/k for k in ('masks','predicted_boxes','gt_annotations','label_masks')]
    for d in folders: d.mkdir(parents=True,exist_ok=True)
    seen=set(); matched=0; count=0
    with zipfile.ZipFile(args.images_zip) as z:
        entries=[n for n in z.namelist() if not n.startswith('__MACOSX/') and not Path(n).name.startswith('.') and Path(n).suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}]
        if not entries: raise ValueError('No supported images in ZIP')
        indexed=sorted((frame_id(n)+args.frame_offset,n) for n in entries)
        if len({i for i,n in indexed})!=len(indexed): raise ValueError('Duplicate frame IDs; use one sequence per ZIP')
        if not any(i in gt for i,n in indexed): raise ValueError('No matching annotation frame IDs; check filenames and --frame-offset')
        for fid,name in indexed:
            original=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
            if original is None: raise ValueError(f'Cannot decode {name}')
            mask,t,peaks,valleys=segment(original)
            mask, labels = refine_mask(mask, args.min_area)
            pred=original.copy(); annotated=original.copy(); boxes=0
            for j in np.unique(labels):
                if j == 0: continue
                ys, xs = np.where(labels == j)
                x, y = int(xs.min()), int(ys.min())
                w, h = int(xs.max()-x+1), int(ys.max()-y+1)
                boxes+=1; draw_box(pred,x,y,w,h,(0,255,0),str(j))
            if fid in gt:
                matched+=1
                for obj,x,y,w,h in gt[fid]: draw_box(annotated,x,y,w,h,(0,0,255),str(obj))
            else:
                cv2.putText(annotated,'No annotation record',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
            # Preserve instance IDs losslessly; background is 0.
            if labels.min() < 0 or labels.max() > np.iinfo(np.uint16).max:
                raise ValueError(f'Frame {fid}: instance IDs exceed uint16 PNG range')
            label_mask = labels.astype(np.uint16)
            for folder,im in zip(folders,(mask,pred,annotated,label_mask)): save(folder/f'{fid:08d}.png',im)
            seen.add(fid); count+=1
            print(f'{fid}: peaks={peaks.tolist()}, valleys={valleys}, T={t:.2f}, boxes={boxes}, GT={len(gt.get(fid,[]))}')
    print(f'Processed {count} images; {matched} with annotation records; {len(set(gt)-seen)} annotation frame IDs absent from ZIP.')

if __name__=='__main__': main()
