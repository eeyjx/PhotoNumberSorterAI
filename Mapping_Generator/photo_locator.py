"""Reuse v3.1 red-tag localization, independently of its mapping-based classifier."""
from __future__ import annotations
import math
from typing import Optional
import cv2
import numpy as np
from PIL import Image, ImageOps

def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Return four points in TL, TR, BR, BL order."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    out = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    out[0] = pts[np.argmin(sums)]
    out[2] = pts[np.argmax(sums)]
    out[1] = pts[np.argmin(diffs)]
    out[3] = pts[np.argmax(diffs)]
    return out


def _rectify_red_components(mask: np.ndarray, labels: np.ndarray, ids: list[int]) -> tuple[Optional[Image.Image], Optional[np.ndarray]]:
    """Rectify an arbitrarily rotated four-glyph red component group.

    Only the selected glyph pixels are retained.  The resulting black-on-white line is
    deliberately independent of the card's perspective/background, which makes tiny and
    tilted hanging tags much easier for the recognition-only model to read.
    """
    selected = np.zeros_like(mask)
    for cid in ids:
        selected[labels == cid] = 255
    ys, xs = np.where(selected > 0)
    if len(xs) < 20:
        return None, None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), angle = rect
    if rw < 2 or rh < 2:
        return None, None
    # Add generous vertical padding so ascenders/anti-aliased stroke edges survive.
    if rw >= rh:
        new_size = (rw * 1.18, rh * 1.62)
    else:
        new_size = (rw * 1.62, rh * 1.18)
    expanded = ((cx, cy), new_size, angle)
    box = cv2.boxPoints(expanded).astype(np.float32)
    src = _order_quad_points(box)
    width = int(max(np.linalg.norm(src[1]-src[0]), np.linalg.norm(src[2]-src[3])))
    height = int(max(np.linalg.norm(src[3]-src[0]), np.linalg.norm(src[2]-src[1])))
    width, height = max(width, 8), max(height, 8)
    dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(selected, M, (width, height), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if warped.shape[0] > warped.shape[1]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    # Restore thin JPEG-eroded edges but avoid joining neighbouring characters.
    warped = cv2.dilate(warped, np.ones((2,2), np.uint8), iterations=1)
    line = np.full((warped.shape[0], warped.shape[1], 3), 255, np.uint8)
    line[warped > 0] = 0
    target_h = 144
    scale = target_h / max(1, line.shape[0])
    target_w = int(max(220, min(1000, round(line.shape[1] * scale))))
    line = cv2.resize(line, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    line = cv2.copyMakeBorder(line, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(255,255,255))
    return Image.fromarray(line), box


def find_rotated_red_code_candidates(
    image: Image.Image,
    max_candidates: int = 6,
    max_side: int = 1900,
) -> list[tuple[Image.Image, dict]]:
    """Locate tiny / tilted red D999 or 9999 labels without assuming a horizontal baseline.

    Key difference from the older locator: character centres are fitted to an arbitrary
    line using PCA, so labels rotated by tens of degrees are accepted.  The component-size
    floor is intentionally low because some uploaded production photos contain a tag that
    occupies well below 1% of the frame.
    """
    rgb0 = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    oh, ow = rgb0.shape[:2]
    if oh < 32 or ow < 32:
        return []
    scale = min(1.0, float(max_side) / float(max(oh, ow)))
    if scale < 1.0:
        rgb = cv2.resize(rgb0, (max(1, int(round(ow*scale))), max(1, int(round(oh*scale)))), interpolation=cv2.INTER_AREA)
    else:
        rgb = rgb0
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hh, ss, vv = cv2.split(hsv)
    # Strict HSV red + a red-dominance fallback for dim/faded JPEG strokes.
    r = rgb[:,:,0].astype(np.int16)
    g = rgb[:,:,1].astype(np.int16)
    b = rgb[:,:,2].astype(np.int16)
    hsv_red = (((hh <= 12) | (hh >= 168)) & (ss >= 48) & (vv >= 45))
    dom_red = ((r >= 65) & (r >= g + 24) & (r >= b + 20) & (r * 100 >= g * 118))
    mask = ((hsv_red | dom_red).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2,2), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    min_h = max(5, int(h * 0.0022))
    max_h = max(min_h + 1, int(h * 0.30))
    min_area = max(7, int(w * h * 4e-7))
    for i in range(1, n):
        x, y, cw, ch, area = [int(v) for v in stats[i]]
        if ch < min_h or ch > max_h or area < min_area:
            continue
        aspect = cw / max(1.0, float(ch))
        fill = area / max(1.0, float(cw * ch))
        # A printed 1 is very narrow; D/0/8 can be close to square.
        if not (0.055 <= aspect <= 1.20 and 0.045 <= fill <= 0.96):
            continue
        cx, cy = [float(v) for v in centroids[i]]
        comps.append((i, x, y, cw, ch, area, cx, cy, fill))

    # Keep runtime bounded on scenes containing warning labels / red paint.
    if len(comps) > 64:
        comps = sorted(comps, key=lambda c: c[5], reverse=True)[:64]
    if len(comps) < 4:
        return []

    centers = np.asarray([[c[6], c[7]] for c in comps], dtype=float)
    heights = np.asarray([c[4] for c in comps], dtype=float)
    results = []
    seen_groups: set[tuple[int, ...]] = set()
    C = len(comps)

    # Use component pairs to propose an arbitrary text-line direction.  This is O(N^2)
    # rather than testing all N-choose-4 combinations.
    for a in range(C):
        for bidx in range(a + 1, C):
            mh = (heights[a] + heights[bidx]) * 0.5
            if max(heights[a], heights[bidx]) / max(1.0, min(heights[a], heights[bidx])) > 1.75:
                continue
            vec = centers[bidx] - centers[a]
            dist = float(np.linalg.norm(vec))
            if dist < mh * 0.42 or dist > mh * 6.8:
                continue
            axis = vec / max(dist, 1e-6)
            perp_axis = np.array([-axis[1], axis[0]], dtype=float)
            z = centers - centers[a]
            proj = z @ axis
            perp = np.abs(z @ perp_axis)
            good = np.where(
                (perp <= mh * 0.50) &
                (proj >= -mh * 0.25) & (proj <= dist + mh * 0.25) &
                (heights >= mh * 0.54) & (heights <= mh * 1.78)
            )[0]
            if len(good) < 4 or len(good) > 12:
                continue
            ordered = good[np.argsort(proj[good])]
            # Most useful hypotheses are local groups of four.  Also allow skipping one
            # nuisance component (e.g. a red border fragment) inside a five-item window.
            groups = []
            # Four glyphs cover D999 / 9999; five glyphs cover the confirmed D1000 shape.
            for glen in (4, 5):
                if len(ordered) < glen:
                    continue
                for st in range(0, len(ordered) - glen + 1):
                    groups.append(tuple(int(x) for x in ordered[st:st+glen]))
                # For a 4-glyph hypothesis, allow one nuisance border fragment inside a
                # five-component local window.
                if glen == 4:
                    for st in range(0, len(ordered) - 4):
                        five = ordered[st:st+5]
                        for skip in range(1, 4):
                            groups.append(tuple(int(five[j]) for j in range(5) if j != skip))
            for inds in groups:
                key = tuple(sorted(inds))
                if key in seen_groups:
                    continue
                seen_groups.add(key)
                hh4 = heights[list(inds)]
                med_h = float(np.median(hh4))
                h_cv = float(np.std(hh4) / max(1e-6, med_h))
                pts = centers[list(inds)]
                ctr = pts.mean(axis=0)
                zz = pts - ctr
                cov = (zz.T @ zz) / float(len(inds))
                vals, vecs = np.linalg.eigh(cov)
                major = vecs[:, int(np.argmax(vals))]
                p = zz @ major
                q = zz @ np.array([-major[1], major[0]])
                order = np.argsort(p)
                ps = p[order]
                gaps = np.diff(ps)
                if np.any(gaps < med_h * 0.14):
                    continue
                span = float((ps[-1] - ps[0]) / max(1e-6, med_h))
                perp_rms = float(np.sqrt(np.mean(q*q)) / max(1e-6, med_h))
                gap_cv = float(np.std(gaps) / max(1e-6, float(np.mean(gaps))))
                if not (1.25 <= span <= (7.5 if len(inds) == 5 else 6.2)):
                    continue
                if h_cv > 0.40 or perp_rms > 0.46 or gap_cv > 0.80:
                    continue
                fill = float(np.mean([comps[i][8] for i in inds]))
                score = (
                    3.25 - 2.0*h_cv - 2.8*perp_rms - 1.15*gap_cv
                    - 0.34*abs(span - (4.0 if len(inds) == 5 else 3.0)) + 0.30*fill
                )
                results.append((score, inds))

    results.sort(reverse=True, key=lambda x: x[0])
    out: list[tuple[Image.Image, dict]] = []
    accepted_sets: list[set[int]] = []
    for score, inds in results:
        ids = {comps[i][0] for i in inds}
        if any(len(ids & old) >= 3 for old in accepted_sets):
            continue
        line, box = _rectify_red_components(mask, labels, list(ids))
        if line is None or box is None:
            continue
        accepted_sets.append(ids)
        poly = (box / max(scale, 1e-9)).tolist()
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        out.append((line, {
            "score": float(score),
            "polygon": [[float(x), float(y)] for x, y in poly],
            "bbox": [int(max(0, min(xs))), int(max(0, min(ys))), int(min(ow, max(xs))), int(min(oh, max(ys)))],
            "component_count": len(comps),
            "mode": "rotated_red_glyphs",
        }))
        if len(out) >= max_candidates:
            break
    return out


def iter_overlapping_search_tiles(image: Image.Image) -> list[tuple[Image.Image, tuple[int, int]]]:
    """Return four overlapping quadrants for small-tag fallback detection."""
    w, h = image.size
    if w < 900 and h < 900:
        return []
    overlap = 0.18
    tw = int(round(w * (0.5 + overlap/2)))
    th = int(round(h * (0.5 + overlap/2)))
    xs = [0, max(0, w - tw)]
    ys = [0, max(0, h - th)]
    out = []
    for y in ys:
        for x in xs:
            out.append((image.crop((x, y, min(w, x+tw), min(h, y+th))), (x, y)))
    return out


def find_white_card_candidates(image: Image.Image, max_cards: int = 4) -> list[tuple[Image.Image, tuple[int,int,int,int], float]]:
    """Fast OpenCV proposal stage for the white hanging number cards.

    It intentionally avoids a deep text detector.  Candidate bright/low-saturation
    rectangles are scored by area, aspect ratio and rectangularity; the existing red-glyph
    extractor then verifies whether the crop actually contains a four-character red code.
    """
    rgb0 = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    oh, ow = rgb0.shape[:2]
    if oh < 40 or ow < 40:
        return []
    scale = min(1.0, 1400.0 / max(oh, ow))
    if scale < 1.0:
        rgb = cv2.resize(rgb0, (int(round(ow*scale)), int(round(oh*scale))), interpolation=cv2.INTER_AREA)
    else:
        rgb = rgb0
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hh, ss, vv = cv2.split(hsv)
    mask = (((ss < 95) & (vv > 145)).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(5,5)), iterations=1)
    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cand=[]
    img_area=float(w*h)
    for c in contours:
        x,y,cw,ch = cv2.boundingRect(c)
        area=cw*ch
        if area < img_area*0.004 or area > img_area*0.65:
            continue
        aspect=cw/max(1.0,ch)
        if not (1.05 <= aspect <= 2.8):
            continue
        cnt_area=max(1.0,cv2.contourArea(c))
        rectangularity=cnt_area/max(1.0,area)
        if rectangularity < 0.48:
            continue
        # Prefer medium/large horizontal cards; do not hard-code scene position.
        score = min(2.0, area/img_area*18.0) + max(0.0, 1.0-abs(aspect-1.55)/1.5) + rectangularity
        cand.append((score,(x,y,x+cw,y+ch)))
    cand.sort(reverse=True, key=lambda z:z[0])
    out=[]
    inv=1.0/scale
    for score,(x1,y1,x2,y2) in cand[:max_cards*3]:
        X1=max(0,int(round(x1*inv))); Y1=max(0,int(round(y1*inv)))
        X2=min(ow,int(round(x2*inv))); Y2=min(oh,int(round(y2*inv)))
        if X2-X1<40 or Y2-Y1<30:
            continue
        crop=Image.fromarray(rgb0[Y1:Y2,X1:X2])
        out.append((crop,(X1,Y1,X2,Y2),float(score)))
        if len(out)>=max_cards:
            break
    return out







