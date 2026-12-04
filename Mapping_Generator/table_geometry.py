"""Table geometry adapted from the earlier project; template priors are not ground truth."""
from __future__ import annotations
import math
from typing import Optional
import cv2
import numpy as np
from PIL import Image, ImageOps

def _requirement_rotate_bound_gray(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a requirement sheet without clipping it; white is used as the new border."""
    h, w = gray.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    m = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), 1.0)
    c, sn = abs(m[0, 0]), abs(m[0, 1])
    nw = int(round(h * sn + w * c))
    nh = int(round(h * c + w * sn))
    m[0, 2] += nw / 2.0 - cx
    m[1, 2] += nh / 2.0 - cy
    return cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _estimate_requirement_skew(gray: np.ndarray) -> float:
    """Estimate the dominant long horizontal-table-line angle."""
    h, w = gray.shape[:2]
    scale = min(1.0, 1200.0 / max(1, w))
    work = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    inv = cv2.adaptiveThreshold(work, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    lines = cv2.HoughLinesP(inv, 1, np.pi / 180.0, threshold=90,
                            minLineLength=max(90, int(work.shape[1] * 0.22)),
                            maxLineGap=35)
    angles: list[float] = []
    if lines is not None:
        # OpenCV versions can return either (N, 1, 4) or (N, 4).
        # Normalize to one complete coordinate tuple per line.
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            a = math.degrees(math.atan2(float(y2 - y1), float(x2 - x1)))
            while a <= -90:
                a += 180
            while a > 90:
                a -= 180
            if abs(a) <= 12:
                angles.append(a)
    return float(np.median(angles)) if angles else 0.0


def _requirement_vertical_boundary(gray: np.ndarray) -> tuple[int, np.ndarray]:
    """Locate the long boundary immediately to the right of the handwritten-code area.

    In the supplied safety-ticket form this is the boundary between the description column
    and the printed operation-object-number column.  It is substantially more stable than
    trying to locate handwritten strokes directly on the full page.
    """
    h, w = gray.shape[:2]
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, int(h * 0.014))))
    vertical = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)
    vertical = cv2.dilate(vertical, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)), iterations=1)
    proj = (vertical > 0).sum(axis=0).astype(np.float32)
    smooth = np.convolve(proj, np.ones(13, dtype=np.float32) / 13.0, mode="same")
    candidates: list[tuple[int, float]] = []
    for x in range(8, max(9, w - 8)):
        if 0.50 * w <= x <= 0.70 * w and smooth[x] >= np.max(smooth[x-6:x+7]) and smooth[x] > h * 0.055:
            candidates.append((x, float(smooth[x])))
    if not candidates:
        return int(round(w * 0.61)), vertical
    max_strength = max(v for _, v in candidates)
    # Real pages in the supplied dataset put this line around x/W ~= 0.58-0.68.  Strength
    # dominates, while the mild 0.61 prior rejects text-stroke peaks.
    best = max(candidates, key=lambda p: (p[1] / max(1.0, max_strength)) - 0.75 * abs(p[0] / w - 0.61))
    return int(best[0]), vertical


def _requirement_horizontal_lines(band: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Detect horizontal rules inside the narrow handwritten-code band."""
    h, w = band.shape[:2]
    inv = cv2.adaptiveThreshold(band, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(16, int(w * 0.44)), 1))
    horizontal = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk)
    proj = (horizontal > 0).sum(axis=1).astype(np.float32)
    ys = np.where(proj > max(8.0, w * 0.24))[0]
    clusters: list[list[int]] = []
    for yy in ys.tolist():
        yy = int(yy)
        if not clusters or yy - clusters[-1][-1] > 8:
            clusters.append([yy])
        else:
            clusters[-1].append(yy)
    return [int(np.median(c)) for c in clusters], proj, horizontal


def _fit_requirement_grid(band: np.ndarray, lines: list[int], line_proj: np.ndarray,
                          side: str) -> tuple[float, int, int, int]:
    """Fit the regular table-row grid even when glare/perspective hides some rules.

    The current form has 17 handwritten-code rows on the front and 20 on the back.  This
    is treated as a *template prior*, not a hard parser requirement: if the fit is weak the
    caller falls back to the generic ruled-row path.
    """
    h, w = band.shape[:2]
    expected = 17 if side == "front" else 20
    norm = cv2.normalize(band, None, 0, 255, cv2.NORM_MINMAX)
    ink = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(w * 0.43)), 1))
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk)
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(cv2.dilate(rules, np.ones((2, 2), np.uint8), iterations=1)))
    # Row-wise ink integral makes thousands of grid hypotheses inexpensive.
    row_ink = (ink > 0).sum(axis=1).astype(np.float32)
    integ = np.concatenate(([0.0], np.cumsum(row_ink, dtype=np.float64)))

    def cell_ratio(a: float, b: float) -> float:
        ia = max(0, min(h, int(round(a))))
        ib = max(0, min(h, int(round(b))))
        if ib <= ia:
            return 0.0
        return float((integ[ib] - integ[ia]) / max(1.0, (ib - ia) * w))

    gaps: list[float] = []
    for a, b in zip(lines, lines[1:]):
        d = float(b - a)
        # Missing rules create 2x/3x gaps; recover the underlying row pitch.
        for q in range(1, 5):
            v = d / q
            if 24 <= v <= 68:
                gaps.append(v)
    prior_step = h * 0.0192
    base = float(np.median(gaps)) if gaps else prior_step
    step_values = sorted({int(round(v)) for v in np.linspace(max(24, base * 0.86), min(70, base * 1.14), 13)})
    if not step_values:
        step_values = [max(24, int(round(prior_step)))]

    lp = np.asarray(line_proj, dtype=np.float32)
    lp = np.convolve(lp, np.ones(7, dtype=np.float32) / 7.0, mode="same")
    if float(lp.max()) > 0:
        lp /= float(lp.max())
    det = np.asarray(lines, dtype=np.float32)

    # Empirical template priors measured from the uploaded 30-page requirement set.
    # They are deliberately broad and only bias the grid search.
    if side == "front":
        lo_frac, hi_frac, center_prior = 0.43, 0.69, 0.555
    else:
        lo_frac, hi_frac, center_prior = 0.08, 0.45, 0.215

    best: Optional[tuple[float, int, int]] = None
    for step in step_values:
        max_start = h - expected * step - 2
        if max_start <= 0:
            continue
        starts: set[int] = set()
        # Hypotheses anchored on detected rules.
        for yy in lines:
            for k in range(expected + 1):
                y0 = int(round(yy - k * step))
                if 0 <= y0 <= max_start:
                    starts.add(y0)
        # A few coarse hypotheses guarantee recovery even if many rules are washed out.
        lo = max(0, int(h * lo_frac))
        hi = min(max_start, int(h * hi_frac))
        for y0 in range(lo, hi + 1, max(4, step // 3)):
            starts.add(y0)

        # Vectorized scoring preserves the same hypothesis search while removing
        # thousands of Python loops that previously contended with the Tk thread.
        starts_arr=np.asarray(sorted(v for v in starts if lo_frac<=v/max(1.,h)<=hi_frac),dtype=np.float64)
        if not len(starts_arr):continue
        js=np.arange(expected,dtype=np.float64)[None,:]
        left=np.clip(np.rint(starts_arr[:,None]+js*step+.11*step).astype(int),0,h)
        right=np.clip(np.rint(starts_arr[:,None]+(js+1)*step-.11*step).astype(int),0,h)
        ratios=(integ[right]-integ[left])/np.maximum(1,(right-left)*w)
        cs=np.minimum(1.,ratios/.055)*np.maximum(0.,1.-np.maximum(0.,ratios-.25)/.30)
        pred=starts_arr[:,None]+np.arange(expected+1)[None,:]*step
        if det.size:
            dists=np.min(np.abs(pred[:,:,None]-det[None,None,:]),axis=2)
            line=np.mean(np.exp(-np.square(dists/max(4.,step*.17))),axis=1)
        else:line=np.zeros(len(starts_arr))
        prior=np.maximum(0.,1.-np.abs(starts_arr/max(1.,h)-center_prior)/.24)
        scores=.39*np.mean(cs,axis=1)+.27*np.mean(cs>.35,axis=1)+.24*line+.06*(cs[:,0]+cs[:,-1])*.5+.04*prior
        j=int(np.argmax(scores));candidate=(float(scores[j]),int(starts_arr[j]),int(step))
        if best is None or candidate[0]>best[0]:best=candidate

    if best is None:
        return 0.0, 0, max(24, int(round(prior_step))), expected
    return best[0], best[1], best[2], expected



def prepare_page(image):
    """Deskew at a bounded working resolution, keeping sufficient pen detail."""
    gray = np.asarray(ImageOps.exif_transpose(image).convert('L'))
    h,w = gray.shape
    scale = min(1.,1600/w)
    if scale < 1:
        gray=cv2.resize(gray,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    angle=_estimate_requirement_skew(gray)
    return Image.fromarray(_requirement_rotate_bound_gray(gray,angle)).convert('RGB')


def propose_grid(page, side):
    """Return a proposed region, row count and heuristic quality (not calibrated)."""
    gray=np.asarray(page.convert('L'))
    h,w=gray.shape
    x,_=_requirement_vertical_boundary(gray)
    x1=max(0,round(x-.18*w)); x2=min(w,round(x-.004*w))
    if x2-x1<20: return None,0,0.
    band=gray[:,x1:x2]
    lines,proj,_=_requirement_horizontal_lines(band)
    fits=[_fit_requirement_grid(band,lines,proj,s) for s in ([side] if side in ('front','back') else ['front','back'])]
    quality,y,step,n=max(fits,key=lambda x:x[0])
    if quality<.45 or y+n*step>h: return None,0,quality
    return (x1,y,x2,y+n*step),n,quality


def split_grid(page, box, count):
    """Retain every proposed cell, even if blank; users can fix the grid or individual row."""
    x1,y1,x2,y2=map(int,box)
    if not (0<=x1<x2<=page.width and 0<=y1<y2<=page.height and 1<=count<=200 and (y2-y1)/count>=5):
        raise ValueError('Invalid grid or row count')
    pitch=(y2-y1)/count
    return [page.crop((x1,round(y1+i*pitch),x2,round(y1+(i+1)*pitch))) for i in range(count)]


def variants(cell):
    """Conservative primary variant and right-side rescue; do not delete pen strokes."""
    gray=np.asarray(cell.convert('L'))
    def prepare(a):
        a=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,4)).apply(a)
        h,w=a.shape
        scale=min(3.,96/max(1,h),1100/max(1,w))
        a=cv2.resize(a,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_CUBIC)
        a=cv2.copyMakeBorder(a,12,12,16,16,cv2.BORDER_CONSTANT,value=255)
        return Image.fromarray(a).convert('RGB')
    h,w=gray.shape
    return [prepare(gray),prepare(gray[:,round(w*.30):])]


def refine_grid(page, box, count, extended=False):
    """Snap template grid to actual local horizontal rules and recover shifted row starts.

    A page may be curved, so constant-pitch cuts can drift. Search neighboring real
    rules for a contiguous block and score pen occupancy in the right side of the
    description column. Keep the original proposal when evidence is insufficient.
    """
    x1,y1,x2,y2=map(int,box);pitch=(y2-y1)/count
    a=np.asarray(page.convert('L'))[:,x1:x2];h,w=a.shape
    if w<30:return None
    band=a[:,round(w*.42):]
    lines,_,rules=_requirement_horizontal_lines(band)
    if len(lines)<count+1:return None
    # Retain the ink away from long table rules for *scoring*, not OCR itself.
    ink=cv2.adaptiveThreshold(band,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,13)
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(12,round(band.shape[1]*.4)),1)))
    mask=cv2.bitwise_and(ink,cv2.bitwise_not(cv2.dilate(horizontal,np.ones((3,3),np.uint8))))
    best=None
    for k in range(len(lines)-count):
        ys=lines[k:k+count+1]
        if abs(ys[0]-y1)>(3.2 if extended else 1.35)*pitch or abs(ys[-1]-y2)>4*pitch:continue
        gaps=np.diff(ys)
        if np.any(gaps<.65*pitch) or np.any(gaps>1.40*pitch):continue
        ink_scores=[]; handwriting=[]
        for top,bottom in zip(ys,ys[1:]):
            # Exclude rules and use the central part of the handwriting band.
            mid=mask[top+max(1,round(.13*(bottom-top))):bottom-max(1,round(.13*(bottom-top))),:]
            mid=mid[:,round(mid.shape[1]*.23):]
            frac=float(np.mean(mid>0)) if mid.size else 0.
            ink_scores.append(min(1.,frac/.13)*max(.2,1.-max(0.,frac-.22)*3.))
            if extended and mid.size:
                _,_,components,_=cv2.connectedComponentsWithStats(mid)
                # Printed header glyphs are small; reject tall narrow edge rules.
                tall=sum(1 for x,y,wc,hc,area in components[1:] if hc>=.52*mid.shape[0] and wc>=3 and area>=10 and (x+wc)<mid.shape[1]-2)
                handwriting.append(min(1.,tall/2.))
        score=float(np.mean(ink_scores))+.30*min(ink_scores[0],ink_scores[-1])-.045*abs(ys[0]-y1)/pitch
        if extended and handwriting:
            score+=.20*min(handwriting[0],handwriting[-1])+.10*float(np.mean(handwriting))
        if best is None or score>best[0]:best=(score,ys)
    if best:return list(map(int,best[1]))
    # Fallback: allow a shifted anchor if no regular measured block exists in the
    # normal range (e.g. the curved 009 reverse sheet). Do not force a weak fit.
    if not extended:return refine_grid(page,box,count,extended=True)
    return None


def split_measured_grid(page, box, count, boundaries=None):
    """Crop rows using measured rule locations where available; rectify local slope."""
    x1,y1,x2,y2=map(int,box);gray=np.asarray(page.convert('L'));w=x2-x1
    if not boundaries or len(boundaries)!=count+1:
        # Rectify even the fallback equal-spacing grid.
        boundaries=[round(y1+(y2-y1)*i/count) for i in range(count+1)]
    result=[]
    for top,bottom in zip(boundaries,boundaries[1:]):
        pitch=bottom-top
        # Estimate slope from rules near this individual row. The measured y values
        # are centered on the right half of the band, so transform relative to that x.
        a=max(0,top-round(pitch*.55));b=min(page.height,bottom+round(pitch*.55))
        area=gray[a:b,x1:x2];slope=0.
        if area.shape[0]>10 and w>30:
            inv=cv2.adaptiveThreshold(area,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,13)
            segs=cv2.HoughLinesP(inv,1,np.pi/180,threshold=max(20,w//5),minLineLength=max(25,w//2),maxLineGap=max(8,w//15))
            slopes=[]
            if segs is not None:
                # Use the same shape normalization for local deskew.
                for xa,ya,xb,yb in np.asarray(segs).reshape(-1, 4):
                    if abs(xb-xa)>w*.45 and abs((yb-ya)/(xb-xa))<.15:slopes.append((yb-ya)/(xb-xa))
            if slopes:slope=float(np.median(slopes))
        ref=.71*w
        # Modest padding keeps a stroke touching the separator intact; originals are
        # still available for manual re-cropping if the neighboring row intrudes.
        pad=max(1,round(pitch*.11));height=pitch+2*pad
        M=np.array([[1,0,-x1],[-slope,1,-top+pad+slope*(x1+ref)]],dtype=np.float32)
        out=cv2.warpAffine(gray,M,(w,height),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
        result.append(Image.fromarray(out).convert('RGB'))
    return result


def identifier_views(cell):
    """Find a compact right-hand ink cluster without destructively erasing pen strokes.

    Use rule removal ONLY for localization. The recognition crop uses the original
    grayscale pixels; the broad second view preserves uncertain or clipped glyphs.
    The cluster is a proposal, not a proof that the handwriting is complete.
    """
    a=np.asarray(cell.convert('L'))
    h,w=a.shape
    if h<12 or w<12:return cell.convert('RGB'),cell.convert('RGB'),False
    # Flatten uneven paper illumination using a local background estimate.
    bg=cv2.GaussianBlur(a,(0,0),max(3.,h*.32))
    norm=cv2.divide(a,np.maximum(bg,1),scale=245)
    block=max(3,min(31,(min(h,w)-1)//2*2+1))
    ink=cv2.adaptiveThreshold(norm,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,10)
    rules=cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(12,round(w*.37)),1)))
    ink=cv2.bitwise_and(ink,cv2.bitwise_not(rules))
    # Ignore edge-touching table fragments when estimating the ink bounding box.
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    boxes=[]
    for x,y,bw,bh,area in stats[1:]:
        if bh<max(3,.15*h) or area<max(4,.005*h*h):continue
        if bw>max(5,.40*w) or (bw>4*bh and bh<.24*h):continue
        if y==0 and bh<.25*h or y+bh==h and bh<.25*h:continue
        boxes.append((int(x),int(y),int(x+bw),int(y+bh)))
    boxes.sort()
    runs=[]
    for b in boxes:
        if not runs or b[0]-max(c[2] for c in runs[-1])>max(5,.42*h):runs.append([b])
        else:runs[-1].append(b)
    chosen=None
    for run in reversed(runs):
        x0=min(b[0] for b in run); x1=max(b[2] for b in run)
        y0=min(b[1] for b in run); y1=max(b[3] for b in run)
        if x1<.34*w or x1-x0<.55*h or y1-y0<.30*h:continue
        # A reliable gap separates handwritten numbers from printed Chinese text.
        if len(run)>=2 or x1-x0>1.3*h:
            chosen=(x0,y0,x1,y1);break
    def view(src):
        sh,sw=src.shape
        scale=min(4.,72/max(1,sh),1200/max(1,sw))
        src=cv2.resize(src,(max(1,round(sw*scale)),max(1,round(sh*scale))),interpolation=cv2.INTER_CUBIC)
        src=cv2.copyMakeBorder(src,8,8,12,12,cv2.BORDER_CONSTANT,value=255)
        return Image.fromarray(src).convert('RGB')
    if chosen:
        x0,y0,x1,y1=chosen
        px=max(3,round(.16*h));py=max(2,round(.09*h))
        # Do not crop horizontally beyond a possible pen stroke at the edge.
        x0=max(0,x0-px);x1=min(w,x1+px)
        y0=max(0,y0-py);y1=min(h,y1+py)
        tight=view(norm[y0:y1,x0:x1])
        # Broader rescue still excludes much of the left printed text when possible.
        broad=view(a[:,max(0,x0-round(.4*h)):min(w,x1+round(.4*h))])
        return tight,broad,True
    return view(norm),view(a),False


def recovery_crop(page, box, count, row, boundaries=None):
    """Recover clipped ink from the original page, rather than enlarge a clipped cell.

    The current row owns components centered near its measured midline. Search a
    limited overlap into adjacent rows, then mask distant neighbor ink. Preserve
    original grayscale within the recovered component extent; never invent strokes.
    """
    x0,y0,x1,y1=map(int,box)
    if not 1<=row<=count:raise ValueError('Row outside grid')
    ys=list(boundaries) if boundaries and len(boundaries)==count+1 else [round(y0+(y1-y0)*j/count) for j in range(count+1)]
    top,bottom=ys[row-1:row+1];pitch=bottom-top
    if pitch<5:raise ValueError('Invalid row pitch')
    gray=np.asarray(page.convert('L'));h,w=gray.shape
    # Keep additional horizontal context: some digits extend beyond the old band.
    left=max(0,x0-round((x1-x0)*.12));right=min(w,x1+round((x1-x0)*.035))
    pad=max(3,round(pitch*.42)); width=right-left
    a=max(0,top-pad);b=min(h,bottom+pad)
    local=gray[a:b,left:right];slope=0.
    if local.shape[0]>10 and width>25:
        ink=cv2.adaptiveThreshold(local,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,13)
        segs=cv2.HoughLinesP(ink,1,np.pi/180,threshold=max(16,width//6),minLineLength=max(20,width//2),maxLineGap=max(8,width//12))
        slopes=[]
        if segs is not None:
            for xa,ya,xb,yb in np.asarray(segs).reshape(-1,4):
                if abs(xb-xa)>width*.45 and abs((yb-ya)/(xb-xa))<.25:slopes.append((yb-ya)/(xb-xa))
        if slopes:slope=float(np.median(slopes))
    ref=left+.71*width
    M=np.array([[1,0,-left],[-slope,1,-top+pad+slope*ref]],dtype=np.float32)
    out=cv2.warpAffine(gray,M,(width,pitch+2*pad),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
    # Remove rules only from the localization mask. A character touching the
    # separator can survive in the original crop even if the mask is incomplete.
    bg=cv2.GaussianBlur(out,(0,0),max(3.,pitch*.45));norm=cv2.divide(out,np.maximum(bg,1),scale=245)
    mask=cv2.adaptiveThreshold(norm,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,12)
    rules=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(16,round(width*.35)),1)))
    mask=cv2.bitwise_and(mask,cv2.bitwise_not(rules))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    mid=pad+pitch/2
    boxes=[]
    for x,y,bw,bh,area in stats[1:]:
        # Reject neighbor centers; fragments touching the current row are allowed.
        if bh<max(3,.11*pitch) or area<max(4,.003*pitch*pitch) or bw>width*.50:continue
        if abs(y+bh/2-mid)>pitch*.56:continue
        if y+bh<pad-.10*pitch or y>pad+pitch*1.10:continue
        boxes.append((int(x),int(y),int(x+bw),int(y+bh)))
    # Use the rightmost coherent run, retaining nearby narrow glyph fragments.
    boxes.sort();runs=[]
    for box1 in boxes:
        if not runs or box1[0]-max(c[2] for c in runs[-1])>max(5,.55*pitch):runs.append([box1])
        else:runs[-1].append(box1)
    run=next((r for r in reversed(runs) if max(c[2] for c in r)>.35*width and max(c[2] for c in r)-min(c[0] for c in r)>.5*pitch and (len(r)>=2 or max(c[2] for c in r)-min(c[0] for c in r)>pitch)),None)
    if run:
        l=max(0,min(c[0] for c in run)-round(.18*pitch));r=min(width,max(c[2] for c in run)+round(.18*pitch))
        t=max(0,min(c[1] for c in run)-round(.12*pitch));b=min(out.shape[0],max(c[3] for c in run)+round(.12*pitch))
        # Preserve the whole row vertically when the fitted line is uncertain.
        t=min(t,pad);b=max(b,pad+pitch)
        return Image.fromarray(out[t:b,l:r]).convert('RGB')
    return Image.fromarray(out).convert('RGB')


def _row_ink_evidence(gray, x1, x2, top, bottom, left_fraction):
    """Estimate handwriting evidence in a row without running an OCR model.

    Background normalization suppresses paper shadows. Long horizontal rules are
    removed only from the scoring mask, never from the source crop. The score is
    a layout heuristic, not a probability of a correct identifier.
    """
    pitch=bottom-top; width=x2-x1
    a=gray[max(0,top+round(.10*pitch)):min(gray.shape[0],bottom-round(.10*pitch)),
           x1+round(left_fraction*width):x2-round(.035*width)]
    if a.size==0 or min(a.shape)<3 or pitch<=0:return 0.
    bg=cv2.GaussianBlur(a,(0,0),max(3.,pitch*.42))
    norm=cv2.divide(a,np.maximum(bg,1),scale=245)
    ink=cv2.threshold(norm,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    ink[norm>220]=0
    rules=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(12,round(a.shape[1]*.38))),np.uint8))
    ink=cv2.bitwise_and(ink,cv2.bitwise_not(rules))
    _,_,stats,_=cv2.connectedComponentsWithStats(ink)
    boxes=[(x,y,bw,bh,area) for x,y,bw,bh,area in stats[1:]
           if bh>=max(5,.26*pitch) and bw>=max(2,.055*pitch)
           and area>=max(5,.014*pitch*pitch) and bw<.8*a.shape[1]
           and bh<1.05*pitch and (bw>3 or bh<.7*pitch)]
    tall=sum(b[3]>=.46*pitch and b[2]>=.095*pitch for b in boxes)
    if not tall and len(boxes)<2:return 0.
    height=max((b[3]/pitch for b in boxes),default=0.)
    area=sum(b[4] for b in boxes)/max(1,pitch*pitch)
    return float(.32*min(1,tall/2)+.20*min(1,len(boxes)/3)+.18*min(1,height/.65)+.30*min(1,area/.25))


def content_grid(page, box, count, side, boundaries=None):
    """Correct the first/last measured row using real handwriting and nearby rules.

    The front/back row count is a strong but not absolute template prior. The
    back header contains printed Chinese text in the left part of the band;
    evaluate the right part to avoid mistaking that header for a handwritten code.
    Front identifiers are often farther left, so use a broader handwriting band.
    Never delete an interior row because it is faint or empty. Ambiguous edges
    remain available for page review; adjustments are limited to nearby rules.
    """
    if not boundaries or len(boundaries)!=count+1:
        return boundaries, {'status':'unmeasured','prior_count':count,'row_count':count}
    x1,y1,x2,y2=map(int,box);gray=np.asarray(page.convert('L'));pitch=(y2-y1)/count
    lines,_,_=_requirement_horizontal_lines(gray[:,x1+round((x2-x1)*.42):x2])
    extended=list(map(int,boundaries))
    for _ in range(3):
        near=[v for v in lines if .63*pitch<=extended[0]-v<=1.42*pitch]
        if not near:break
        extended.insert(0,max(near))
    for _ in range(3):
        near=[v for v in lines if .63*pitch<=v-extended[-1]<=1.42*pitch]
        if not near:break
        extended.append(min(near))
    broad=[_row_ink_evidence(gray,x1,x2,t,b,.26) for t,b in zip(extended,extended[1:])]
    scores=([_row_ink_evidence(gray,x1,x2,t,b,.48) for t,b in zip(extended,extended[1:])]
            if side=='back' else broad)
    start=extended.index(boundaries[0]);end=start+count
    best=(sum(scores[start:end])-.50*count,start,end)
    # Search for neighboring contiguous blocks, not an arbitrary per-cell deletion.
    for s in range(max(0,start-3),min(len(scores),start+4)):
        for e in range(max(s+1,end-3),min(len(scores),end+3)+1):
            n=e-s
            if abs(n-count)>3:continue
            add=list(range(s,start))+list(range(end,e))
            drop=list(range(start,s))+list(range(e,end))
            if any(scores[j]<.68 for j in add):continue
            if any(scores[j]>(.74 if side=='back' else .53) for j in drop):continue
            # A different count requires additional evidence; do not discard
            # faint but plausible handwriting just because a narrow band missed it.
            if n<count and any(broad[j]>.35 for j in drop):continue
            if n>count and any(broad[j]<.80 or scores[j]<.90 for j in add):continue
            value=sum(scores[s:e])-.50*n-.27*abs(n-count)-.035*(abs(s-start)+abs(e-end))
            if value>best[0]+.06:best=(value,s,e)
    s,e=best[1:];selected=extended[s:e+1]
    audit={'status':'adjusted' if selected!=list(boundaries) else 'unchanged',
           'prior_count':count,'row_count':e-s,'old_boundaries':list(boundaries),
           'new_boundaries':selected,'evidence':[round(float(v),3) for v in scores],
           'examined_boundaries':extended,
           'weak_rows':[j+1 for j,v in enumerate(scores[s:e]) if v<.50]}
    return selected,audit
