"""Line segmentation and hard-anchor detection (Ayah medallions, Rub' stars, Sajdah signs)."""
import math
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from PIL import Image

from .config import EditionConfig


def load_ink_masks(
    img_path: str,
    cfg: EditionConfig,
    is_ornamental: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Return (black_mask, warm_marker_mask, W, H) boolean arrays from a page PNG."""
    im = np.array(Image.open(img_path).convert('RGBA'))
    H, W = im.shape[:2]
    alpha = im[:, :, 3] >= cfg.alpha_min
    r = im[:, :, 0].astype(np.int16)
    g = im[:, :, 1].astype(np.int16)
    b = im[:, :, 2].astype(np.int16)

    if is_ornamental:
        if cfg.medallion_mode == 'colored_petals':
            light = (~alpha) | ((r > 200) & (g > 200) & (b > 200))
            _, lbl, stats, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), connectivity=4)
            center_lbl = lbl[H // 2, W // 2]
            if center_lbl == 0 and len(stats) > 1:
                cx_ref, cy_ref = W / 2.0, H / 2.0
                center_lbl = max(
                    range(1, len(stats)),
                    key=lambda idx: stats[idx, cv2.CC_STAT_AREA]
                    if abs(stats[idx, cv2.CC_STAT_LEFT] + stats[idx, cv2.CC_STAT_WIDTH] / 2.0 - cx_ref) < W * 0.2
                    and abs(stats[idx, cv2.CC_STAT_TOP] + stats[idx, cv2.CC_STAT_HEIGHT] / 2.0 - cy_ref) < H * 0.2
                    else 0,
                )
            oval_bg = (lbl == center_lbl).astype(np.uint8) if center_lbl > 0 else np.zeros((H, W), dtype=np.uint8)
            contours, _ = cv2.findContours(oval_bg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            oval_filled = np.zeros((H, W), dtype=np.uint8)
            if contours:
                cv2.drawContours(oval_filled, contours, -1, 1, thickness=cv2.FILLED)
            oval_inner = cv2.erode(
                oval_filled,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            ) > 0
            # Guard against outer background leaking into oval_bg
            if oval_inner.mean() > 0.45 or oval_inner.mean() < 0.08:
                oval_inner = np.zeros((H, W), dtype=bool)
                oval_inner[int(H * 0.30):int(H * 0.70), int(W * 0.24):int(W * 0.76)] = True
            sat_o = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
            black = oval_inner & alpha & (r < 120) & (g < 120) & (b < 120) & (sat_o <= 22)
            ring_ink = oval_inner & alpha & (sat_o > 18)
            return black, ring_ink, W, H
        def _extract_orn_inner(mask: np.ndarray) -> np.ndarray:
            _, l_cc, st_cc, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
            c_lbl = int(l_cc[H // 2, W // 2])
            if c_lbl == 0 and len(st_cc) > 1:
                cx_r, cy_r = W / 2.0, H / 2.0
                c_lbl = max(
                    range(1, len(st_cc)),
                    key=lambda idx: st_cc[idx, cv2.CC_STAT_AREA]
                    if abs(st_cc[idx, cv2.CC_STAT_LEFT] + st_cc[idx, cv2.CC_STAT_WIDTH] / 2.0 - cx_r) < W * 0.2
                    and abs(st_cc[idx, cv2.CC_STAT_TOP] + st_cc[idx, cv2.CC_STAT_HEIGHT] / 2.0 - cy_r) < H * 0.2
                    else 0,
                )
            ov_bg = (l_cc == c_lbl).astype(np.uint8) if c_lbl > 0 else np.zeros((H, W), dtype=np.uint8)
            cnts, _ = cv2.findContours(ov_bg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ov_fld = np.zeros((H, W), dtype=np.uint8)
            if cnts:
                cv2.drawContours(ov_fld, cnts, -1, 1, thickness=cv2.FILLED)
            return cv2.erode(
                ov_fld,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
            ) > 0

        center_transp = (~alpha[max(0, H // 2 - 40):min(H, H // 2 + 40), max(0, W // 2 - 40):min(W, W // 2 + 40)]).mean() > 0.25
        opaque_mask = (r > 200) & (g > 210) & (b > 220) & alpha
        transp_mask = (~alpha) | ((r > 200) & (g > 210) & (b > 220))

        oval_inner = np.zeros((H, W), dtype=bool)
        masks_order = (transp_mask, opaque_mask) if center_transp else (opaque_mask, transp_mask)
        for m_cand in masks_order:
            cand = _extract_orn_inner(m_cand)
            blk_cand = cand & alpha & (r < 115) & (g < 115) & (b < 120)
            if 0.08 <= cand.mean() <= 0.45 and blk_cand.sum() >= 500:
                oval_inner = cand
                break
        black = oval_inner & alpha & (r < 115) & (g < 115) & (b < 120)
        ring_ink = oval_inner & alpha & (r < 195) & (g < 195) & (b < 200)
        # Only use oval-cropped result if it actually captured an ornamental oval with text;
        # otherwise fall through to standard ink extraction (handles transparent/white opening pages).
        if 0.08 <= oval_inner.mean() <= 0.45 and black.sum() >= 500:
            return black, ring_ink, W, H

    t = cfg.black_max_rgb
    black = alpha & (r < t) & (g < t) & (b < t)
    if cfg.include_colored_text:
        min_rgb = np.minimum(np.minimum(r, g), b)
        max_rgb = np.maximum(np.maximum(r, g), b)
        # Capture vivid colored Tajweed/Qeraat text words while avoiding pale paper/gold banner fills
        colored_ink = alpha & (min_rgb < 165) & ((max_rgb - min_rgb) > 40) & (min_rgb < 120)
        black = black | colored_ink

    if cfg.crop_box is not None:
        cx0, cy0, cx1, cy1 = cfg.crop_box
        ix0, ix1 = max(0, int(round(cx0 * W))), min(W, int(round(cx1 * W)))
        iy0, iy1 = max(0, int(round(cy0 * H))), min(H, int(round(cy1 * H)))
        crop_mask = np.zeros((H, W), dtype=bool)
        crop_mask[iy0:iy1, ix0:ix1] = True
        black = black & crop_mask
        alpha = alpha & crop_mask

    banner_rows = None
    if cfg.banner_mask_mode == 'teal':
        teal = alpha & (b > 85) & (g > 85) & ((b - r) > 30) & ((g - r) > 30)
        b_rows = teal.mean(axis=1) > 0.08
        if b_rows.any():
            pad = max(15, int(round(18 * (H / float(cfg.ref_height)))))
            k = np.ones(pad * 2 + 1, dtype=np.uint8)
            banner_rows = np.convolve(b_rows.astype(np.uint8), k, mode='same') > 0
            black[banner_rows, :] = False

    col_frac = black.mean(axis=0)
    row_frac = black.mean(axis=1)
    if (col_frac > 0.55).any():
        black[:, col_frac > 0.55] = False
    if (row_frac > 0.65).any():
        black[row_frac > 0.65, :] = False

    if cfg.medallion_mode == 'red_petals':
        red = alpha & (r > 125) & ((r - g) > 55) & ((r - b) > 55)
    elif cfg.medallion_mode == 'colored_petals':
        max_rgb_all = np.maximum(np.maximum(r, g), b)
        min_rgb_all = np.minimum(np.minimum(r, g), b)
        red = alpha & ((max_rgb_all - min_rgb_all) > 18)
    elif cfg.medallion_mode == 'any_ring':
        # Broad medallion mask: captures black, olive-gold (hafs), grey (shmrlyDoc),
        # olive-brown (libya), and pale cyan-grey (warshkf) ayah rings
        min_rgb_all = np.minimum(np.minimum(r, g), b)
        red = alpha & (min_rgb_all < 195)
        # Remove dense border stripes from medallion mask too
        if (col_frac > 0.55).any():
            red[:, col_frac > 0.55] = False
        if (row_frac > 0.65).any():
            red[row_frac > 0.65, :] = False
    else:
        red = alpha & (r > 125) & ((r - b) > 55) & (g < 130)
    if banner_rows is not None:
        red[banner_rows, :] = False

    return black, red, W, H


def detect_lines(
    black: np.ndarray,
    cfg: EditionConfig,
    is_ornamental: bool = False,
) -> List[Dict]:
    """Detect text lines via smoothed horizontal projection and valley splitting."""
    H, W = black.shape
    scale_y = H / float(cfg.ref_height)
    min_dist = max(40, int(round((cfg.min_line_dist_px if not is_ornamental else 88) * scale_y)))

    row_sum = black.sum(axis=1).astype(np.float32)
    k = max(5, int(round(7 * scale_y)) | 1)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    smooth = np.convolve(row_sum, kernel, mode='same')

    thresh = 14.0 if is_ornamental else max(25.0, 45.0 * (W / float(cfg.ref_width)))
    peaks: List[int] = []
    margin = int(round(18 * scale_y))
    for y in range(margin, H - margin):
        if smooth[y] > thresh and smooth[y] >= smooth[y - 1] and smooth[y] >= smooth[y + 1]:
            if peaks and y - peaks[-1] < min_dist:
                if smooth[y] > smooth[peaks[-1]]:
                    peaks[-1] = y
            else:
                peaks.append(y)

    lines: List[Dict] = []
    win = int(round(20 * scale_y))
    for p in peaks:
        y0 = max(0, p - win)
        y1 = min(H, p + win)
        y_base = y0 + int(np.argmax(row_sum[y0:y1]))
        lines.append({'y_base': y_base})

    lo_step = (80 if is_ornamental else 90) * scale_y
    hi_step = (260 if is_ornamental else 240) * scale_y
    steps = [
        lines[i]['y_base'] - lines[i - 1]['y_base']
        for i in range(1, len(lines))
        if lo_step <= (lines[i]['y_base'] - lines[i - 1]['y_base']) <= hi_step
    ]
    med_step = float(np.median(steps)) if steps else 145.0 * scale_y
    max_ascent = int(round(med_step * 0.68))
    max_descent = int(round(med_step * 0.36))

    for i, ln in enumerate(lines):
        if i == 0:
            lo = max(0, ln['y_base'] - max_ascent)
            ys = np.where(row_sum[lo:ln['y_base']] > 10)[0]
            ln['y_top'] = max(0, lo + int(ys[0]) - 2) if len(ys) else lo
        else:
            prev_b = lines[i - 1]['y_base']
            if ln['y_base'] - prev_b > med_step * 1.45:
                hi_prev = min(H, prev_b + max_descent)
                ys_p = np.where(row_sum[prev_b:hi_prev] > 10)[0]
                lines[i - 1]['y_bot'] = min(H, prev_b + int(ys_p[-1]) + 2) if len(ys_p) else hi_prev
                lo_cur = max(0, ln['y_base'] - max_ascent)
                ys_c = np.where(row_sum[lo_cur:ln['y_base']] > 10)[0]
                ln['y_top'] = max(0, lo_cur + int(ys_c[0]) - 2) if len(ys_c) else lo_cur
            else:
                v_start = prev_b + int(round(18 * scale_y))
                v_end = max(v_start + 1, ln['y_base'] - int(round(22 * scale_y)))
                valley = v_start + int(np.argmin(smooth[v_start:v_end]))
                ln['y_top'] = valley
                lines[i - 1]['y_bot'] = valley
        if i == len(lines) - 1:
            hi = min(H, ln['y_base'] + max_descent)
            ys = np.where(row_sum[ln['y_base']:hi] > 10)[0]
            ln['y_bot'] = min(H, ln['y_base'] + int(ys[-1]) + 2) if len(ys) else hi

    if cfg.line_y_centers and not is_ornamental:
        for ln in lines:
            cy_norm = 0.5 * (ln['y_top'] + ln['y_bot']) / float(H)
            best_g = min(range(len(cfg.line_y_centers)), key=lambda idx: abs(cfg.line_y_centers[idx] - cy_norm))
            ln['grid_line'] = best_g + 1
    else:
        for idx, ln in enumerate(lines):
            ln['grid_line'] = idx + 1

    return lines


def detect_medallions(
    black: np.ndarray,
    red: np.ndarray,
    lines: List[Dict],
    cfg: EditionConfig,
    is_ornamental: bool = False,
    orn_med_tmpl: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Detect Ayah-end ornamental rings (wordsno=999)."""
    if is_ornamental:
        if cfg.medallion_mode == 'colored_petals':
            return _detect_medallions_colored_petals(black, red, lines, cfg, is_ornamental=True)
        return _detect_medallions_ornamental(red, lines, orn_med_tmpl)
    if cfg.medallion_mode == 'colored_petals':
        return _detect_medallions_colored_petals(black, red, lines, cfg, is_ornamental=False)
    if cfg.medallion_mode == 'red_petals':
        return _detect_medallions_red_petals(black, red, lines, cfg)
    if cfg.medallion_mode == 'any_ring':
        meds = _detect_medallions_black_ring(red, lines, cfg)
        if not meds:
            closed = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            meds = _detect_medallions_black_ring(closed, lines, cfg)
        return meds
    return _detect_medallions_black_ring(black, lines, cfg)


def _detect_medallions_colored_petals(
    black: np.ndarray,
    colored: np.ndarray,
    lines: List[Dict],
    cfg: EditionConfig,
    is_ornamental: bool = False,
) -> List[Dict]:
    """Detect colored diamond/rosette Ayah markers (e.g., warshkf pink/blue petals) directly."""
    H, W = black.shape
    scale = H / 1688.0
    if is_ornamental:
        kw = max(15, int(round(29 * (H / 1479.0))) | 1)
        kh = max(21, int(round(39 * (H / 1479.0))) | 1)
        s = H / 1479.0
        min_w, max_w = int(round(22 * s)), int(round(75 * s))
        min_h, max_h = int(round(34 * s)), int(round(92 * s))
        min_area = int(round(420 * s * s))
    else:
        kw = max(17, int(round(33 * scale)) | 1)
        kh = max(25, int(round(45 * scale)) | 1)
        min_w, max_w = int(round(25 * scale)), int(round(95 * scale))
        min_h, max_h = int(round(45 * scale)), int(round(115 * scale))
        min_area = int(round(680 * scale * scale))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    closed = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    num, _, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=8)

    medallions: List[Dict] = []
    if not lines:
        return medallions
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if not (min_w <= w <= max_w and min_h <= h <= max_h and area >= min_area):
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        best_li = min(range(len(lines)), key=lambda li: abs(lines[li]['y_base'] - cy))
        if abs(lines[best_li]['y_base'] - cy) > 80.0 * scale:
            continue
        medallions.append({
            'x0': int(x), 'y0': int(y), 'x1': int(x + w), 'y1': int(y + h),
            'cx': cx, 'cy': cy, 'line_idx': best_li,
            'area': int(w * h), 'hole_area': int(area),
        })
    return medallions


def _detect_medallions_red_petals(
    black: np.ndarray,
    red: np.ndarray,
    lines: List[Dict],
    cfg: EditionConfig,
) -> List[Dict]:
    """Detect Shmrlyut Ayah medallions per line strip via red top/bottom petals."""
    H, W = black.shape
    scale = H / float(cfg.ref_height)
    kw = max(15, int(round(35 * scale)) | 1)
    kh = max(35, int(round(75 * scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))

    n_blk, _, blk_stats, blk_cents = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
    ring_ccs = []
    min_rw, max_rw = int(round(52 * scale)), int(round(86 * scale))
    min_rh, max_rh = int(round(64 * scale)), int(round(100 * scale))
    for i in range(1, n_blk):
        bx, by, bw, bh, barea = blk_stats[i]
        if min_rw <= bw <= max_rw and min_rh <= bh <= max_rh and barea >= int(800 * scale * scale):
            ring_ccs.append((bx, by, bx + bw, by + bh, float(blk_cents[i][0]), float(blk_cents[i][1])))

    half_w = int(round(34 * scale))
    half_h = int(round(41 * scale))
    min_red_px = max(20, int(round(40 * scale * scale)))

    medallions: List[Dict] = []
    for li, ln in enumerate(lines):
        y0 = ln['y_top']
        y1 = ln['y_bot']
        if li == 0:
            y0 = max(0, y0 - int(round(12 * scale)))
        if li == len(lines) - 1:
            y1 = min(H, y1 + int(round(12 * scale)))
        if y1 <= y0:
            continue

        red_strip = red[y0:y1, :]
        if int(red_strip.sum()) < min_red_px:
            continue

        closed = cv2.morphologyEx(red_strip.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        num, _, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=8)

        for i in range(1, num):
            x, y, w, h, _ = stats[i]
            rpx = int(red_strip[y:y + h, x:x + w].sum())
            if rpx < min_red_px:
                continue
            cx = float(cents[i][0])
            cy = float(cents[i][1] + y0)

            snapped = None
            best_d = 18.0 * scale
            for rx0, ry0, rx1, ry1, rcx, rcy in ring_ccs:
                d = math.hypot(rcx - cx, rcy - cy)
                if d < best_d:
                    best_d = d
                    snapped = (rx0, ry0, rx1, ry1, rcx, rcy)

            if snapped is not None:
                mx0, my0, mx1, my1, mcx, mcy = snapped
            else:
                mx0 = max(0, int(round(cx)) - half_w)
                my0 = max(0, int(round(cy)) - half_h)
                mx1 = min(W, int(round(cx)) + half_w)
                my1 = min(H, int(round(cy)) + half_h)
                mcx, mcy = cx, cy

            medallions.append({
                'x0': int(mx0), 'y0': int(my0), 'x1': int(mx1), 'y1': int(my1),
                'cx': float(mcx), 'cy': float(mcy),
                'line_idx': li, 'area': int((mx1 - mx0) * (my1 - my0)), 'hole_area': rpx,
            })

    return medallions


def _detect_medallions_ornamental(
    ring_ink: np.ndarray,
    lines: List[Dict],
    orn_med_tmpl: Optional[np.ndarray],
) -> List[Dict]:
    """Detect medallions inside ornamental oval pages (Shmrlyut p2 & p3) via template matching + NMS."""
    H, W = ring_ink.shape
    medallions: List[Dict] = []

    if orn_med_tmpl is not None:
        th, tw = orn_med_tmpl.shape[:2]
        src = ring_ink.astype(np.uint8) * 255
        res = cv2.matchTemplate(src, orn_med_tmpl, cv2.TM_CCOEFF_NORMED)
        res_copy = res.copy()
        while True:
            _, max_val, _, max_loc = cv2.minMaxLoc(res_copy)
            if max_val < 0.44:
                break
            x0, y0 = int(max_loc[0]), int(max_loc[1])
            x1, y1 = x0 + tw, y0 + th
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if lines:
                best_li = min(range(len(lines)), key=lambda li: abs(lines[li]['y_base'] - cy))
                if abs(lines[best_li]['y_base'] - cy) <= 45:
                    medallions.append({
                        'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
                        'cx': cx, 'cy': cy, 'line_idx': best_li,
                        'area': tw * th, 'hole_area': int(max_val * 1000),
                    })
            sx0 = max(0, x0 - tw)
            sx1 = min(res_copy.shape[1], x0 + tw)
            sy0 = max(0, y0 - th)
            sy1 = min(res_copy.shape[0], y0 + th)
            res_copy[sy0:sy1, sx0:sx1] = -1.0
        return medallions

    closed = cv2.morphologyEx(ring_ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if not (24 <= w <= 50 and 24 <= h <= 52 and 0.72 <= w / float(h) <= 1.32):
            continue
        crop = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
        pad[1:-1, 1:-1] = crop
        ni, il, ist, _ = cv2.connectedComponentsWithStats(1 - pad, connectivity=4)
        bg = il[0, 0]
        hole = sum(int(ist[j, cv2.CC_STAT_AREA]) for j in range(1, ni) if j != bg)
        if hole < 120:
            continue
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        best_li = min(range(len(lines)), key=lambda li: abs(lines[li]['y_base'] - cy))
        medallions.append({
            'x0': int(x), 'y0': int(y), 'x1': int(x + w), 'y1': int(y + h),
            'cx': cx, 'cy': cy, 'line_idx': best_li, 'area': int(area), 'hole_area': hole,
        })
    return medallions


def _detect_medallions_black_ring(
    black: np.ndarray,
    lines: List[Dict],
    cfg: EditionConfig,
) -> List[Dict]:
    """Detect Ayah-end ornamental rings (wordsno=999) via CC geometry + enclosed hole."""
    H, W = black.shape
    eff_H = H * (cfg.crop_box[3] - cfg.crop_box[1]) if cfg.crop_box is not None else float(H)
    scale = eff_H / float(cfg.ref_height)
    is_broad = (cfg.medallion_mode == 'any_ring')
    min_sz = int(round((40 if is_broad else cfg.medallion_min_px) * scale))
    max_sz = int(round(130 * scale))
    min_area = int((600 if is_broad else 900) * scale * scale)
    min_hole = int(round((240 if is_broad else cfg.medallion_min_hole_px) * scale * scale))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
    medallions = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if not (min_sz <= w <= max_sz and min_sz <= h <= max_sz):
            continue
        ar = w / float(h)
        if not (0.72 <= ar <= 1.32):
            continue
        if not (min_area <= area <= int(9000 * scale * scale)):
            continue
        crop = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = crop
        inv = 1 - padded
        n_inv, inv_lbl, inv_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        bg_lbl = inv_lbl[0, 0]
        inner_hole_area = 0
        for j in range(1, n_inv):
            if j != bg_lbl:
                inner_hole_area += int(inv_stats[j, cv2.CC_STAT_AREA])
        if inner_hole_area < min_hole:
            continue
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        if not lines:
            continue
        best_li = min(range(len(lines)), key=lambda li: abs(lines[li]['y_base'] - cy))
        if abs(lines[best_li]['y_base'] - cy) > 120 * scale:
            continue
        medallions.append({
            'x0': int(x), 'y0': int(y), 'x1': int(x + w), 'y1': int(y + h),
            'cx': cx, 'cy': cy, 'line_idx': best_li, 'area': int(area),
            'hole_area': inner_hole_area,
        })
    return medallions


def find_medallion_by_template(
    black: np.ndarray,
    line: Dict,
    expected_x: Optional[float],
    med_tmpl: Optional[np.ndarray],
    existing_meds: List[Dict],
) -> Optional[Dict]:
    """Fallback template search when a medallion touches an adjacent letter or diacritic."""
    if med_tmpl is None:
        return None
    H, W = black.shape
    th, tw = med_tmpl.shape[:2]
    y0 = max(0, line['y_top'] - 25)
    y1 = min(H, line['y_bot'] + 15)
    if expected_x is None:
        x0, x1 = 0, W
    else:
        win_x = max(190, int(round(0.22 * W)))
        x0 = max(0, int(expected_x) - win_x)
        x1 = min(W, int(expected_x) + win_x)
    if (y1 - y0) < th or (x1 - x0) < tw:
        return None
    roi = black[y0:y1, x0:x1].astype(np.uint8) * 255
    res = cv2.matchTemplate(roi, med_tmpl, cv2.TM_CCOEFF_NORMED)
    for em in existing_meds:
        mx0 = max(0, em['x0'] - x0 - tw // 2)
        mx1 = min(res.shape[1], em['x1'] - x0 + tw // 2)
        if mx1 > mx0:
            res[:, mx0:mx1] = -1.0
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val >= 0.36:
        rx0 = x0 + max_loc[0]
        ry0 = y0 + max_loc[1]
        rx1 = rx0 + tw
        ry1 = ry0 + th
        return {
            'x0': int(rx0), 'y0': int(ry0), 'x1': int(rx1), 'y1': int(ry1),
            'cx': 0.5 * (rx0 + rx1), 'cy': 0.5 * (ry0 + ry1),
            'score': float(max_val),
        }
    return None


def build_marker_templates(cfg: EditionConfig, conn) -> Dict[str, Optional[np.ndarray]]:
    """Extract canonical binary templates for Medallion (999), Rub' star (1001), and Sajdah (1000)."""
    templates: Dict[str, Optional[np.ndarray]] = {
        'medallion': None,
        'orn_medallion': None,
        'rub': None,
        'sajdah': None,
    }
    c = conn.cursor()

    # Collect medallion crops from sample pages (4, 10, 20, 50) for a robust template
    med_crops = []
    med_ws, med_hs = [], []
    for sp in (4, 10, 20, 50):
        sp_path = os.path.join(cfg.pages_dir, f'{sp}.png')
        if not os.path.exists(sp_path):
            continue
        b_sp, r_sp, _, _ = load_ink_masks(sp_path, cfg)
        lines_sp = detect_lines(b_sp, cfg)
        meds_sp = detect_medallions(b_sp, r_sp, lines_sp, cfg)
        med_src = r_sp if cfg.medallion_mode == 'any_ring' else b_sp
        for m in meds_sp:
            crop = med_src[m['y0']:m['y1'], m['x0']:m['x1']].astype(np.float32)
            if crop.size > 0:
                med_crops.append(crop)
                med_ws.append(m['x1'] - m['x0'])
                med_hs.append(m['y1'] - m['y0'])
        if len(med_crops) >= 12:
            break
    if med_crops:
        tw = int(round(np.median(med_ws)))
        th = int(round(np.median(med_hs)))
        acc = np.zeros((th, tw), dtype=np.float32)
        for crop in med_crops:
            acc += cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        acc /= float(len(med_crops))
        templates['medallion'] = (acc * 255.0).astype(np.uint8)

    if cfg.ornamental_pages:
        p2_path = os.path.join(cfg.pages_dir, f'{cfg.ornamental_pages[0]}.png')
        if os.path.exists(p2_path):
            b2, ring2, _, _ = load_ink_masks(p2_path, cfg, is_ornamental=True)
            lines2 = detect_lines(b2, cfg, is_ornamental=True)
            meds2 = _detect_medallions_ornamental(ring2, lines2, None)
            if meds2:
                tw = int(round(np.median([m['x1'] - m['x0'] for m in meds2])))
                th = int(round(np.median([m['y1'] - m['y0'] for m in meds2])))
                acc = np.zeros((th, tw), dtype=np.float32)
                for m in meds2:
                    crop = ring2[m['y0']:m['y1'], m['x0']:m['x1']].astype(np.float32)
                    acc += cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
                acc /= float(len(meds2))
                templates['orn_medallion'] = (acc * 255.0).astype(np.uint8)

    if cfg.rub_template_page is not None:
        p = cfg.rub_template_page
        img_path = os.path.join(cfg.pages_dir, f'{p}.png')
        if os.path.exists(img_path):
            black, red, W, H = load_ink_masks(img_path, cfg)
            if cfg.rub_mode == 'black_star_ut':
                lines6 = detect_lines(black, cfg)
                meds6 = detect_medallions(black, red, lines6, cfg)
                m_l4 = [m for m in meds6 if lines6[m['line_idx']].get('grid_line') == 4]
                if m_l4:
                    ref_m = m_l4[0]
                    num, lbl, stats, cents = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
                    best = None
                    best_d = 1e9
                    for i in range(1, num):
                        x, y, w, h, area = stats[i]
                        if 20 <= w <= 36 and 20 <= h <= 36 and 260 <= area <= 650:
                            cx, cy = float(cents[i][0]), float(cents[i][1])
                            if cx < ref_m['x0'] and abs(cy - ref_m['cy']) < 35:
                                d = ref_m['x0'] - cx
                                if d < best_d:
                                    best_d = d
                                    best = (lbl[y:y + h, x:x + w] == i).astype(np.uint8) * 255
                    templates['rub'] = best
            else:
                row = c.execute(
                    f"SELECT {cfg.x_col}, {cfg.y_col}, {cfg.w_col} FROM wordsall WHERE {cfg.page_col}=? AND wordsno=1001 LIMIT 1",
                    (p,),
                ).fetchone() if cfg.x_col else None
                if row:
                    ex, ey = (row[0] + row[2] * 0.5) * W, (row[1] - 0.025) * H
                    num, lbl, stats, cents = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
                    best = None
                    best_d = 1e9
                    for i in range(1, num):
                        x, y, w, h, area = stats[i]
                        if 20 <= w <= 42 and 20 <= h <= 42 and 280 <= area <= 900:
                            d = math.hypot(cents[i][0] - ex, cents[i][1] - ey)
                            if d < best_d:
                                best_d = d
                                best = (lbl[y:y + h, x:x + w] == i).astype(np.uint8) * 255
                    templates['rub'] = best

    if cfg.sajdah_template_page is not None:
        p = cfg.sajdah_template_page
        img_path = os.path.join(cfg.pages_dir, f'{p}.png')
        if os.path.exists(img_path):
            black, red, W, H = load_ink_masks(img_path, cfg)
            if cfg.sajdah_mode == 'black_arch':
                lines206 = detect_lines(black, cfg)
                meds206 = detect_medallions(black, red, lines206, cfg)
                m_l14 = [m for m in meds206 if lines206[m['line_idx']].get('grid_line') == 14]
                if m_l14:
                    ref_m = m_l14[0]
                    num, lbl, stats, cents = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
                    best = None
                    best_d = 1e9
                    for i in range(1, num):
                        x, y, w, h, area = stats[i]
                        if 24 <= w <= 44 and 36 <= h <= 56 and 650 <= area <= 1300:
                            fill = area / float(w * h)
                            if fill < 0.50:
                                continue
                            cx, cy = float(cents[i][0]), float(cents[i][1])
                            if cx > ref_m['x1'] and abs(cy - ref_m['cy']) < 35:
                                d = cx - ref_m['x1']
                                if d < best_d:
                                    best_d = d
                                    best = (lbl[y:y + h, x:x + w] == i).astype(np.uint8) * 255
                    templates['sajdah'] = best
                if templates['sajdah'] is None:
                    # Fallback for editions whose Sajdah emblem is vivid red (e.g. shmrly_new)
                    im_s = np.array(Image.open(img_path).convert('RGBA'))
                    cr_m = (im_s[:, :, 3] >= 128) & (im_s[:, :, 0].astype(np.int16) > 125) & ((im_s[:, :, 0].astype(np.int16) - im_s[:, :, 2].astype(np.int16)) > 55) & (im_s[:, :, 1].astype(np.int16) < 130)
                    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(cr_m.astype(np.uint8), connectivity=8)
                    for i in range(1, n_c):
                        cx_i, cy_i, cw_i, ch_i, ca_i = st_c[i]
                        if 25 <= cw_i <= 75 and 45 <= ch_i <= 105 and ca_i >= 500:
                            templates['sajdah'] = (lbl_c[cy_i:cy_i + ch_i, cx_i:cx_i + cw_i] == i).astype(np.uint8) * 255
                            break
            else:
                num, lbl, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
                for i in range(1, num):
                    x, y, w, h, area = stats[i]
                    if 30 <= w <= 65 and 50 <= h <= 95 and area >= 600:
                        templates['sajdah'] = (lbl[y:y + h, x:x + w] == i).astype(np.uint8) * 255
                        break

    return templates


def detect_rub_stars(
    black: np.ndarray,
    lines: List[Dict],
    expected_rubs: List[Dict],
    rub_tmpl: Optional[np.ndarray],
    cfg: EditionConfig,
) -> Dict[int, Dict]:
    """Detect Rub' stars (wordsno=1001) using normalized cross-correlation template matching."""
    found: Dict[int, Dict] = {}
    if not expected_rubs or rub_tmpl is None or not lines:
        return found
    H, W = black.shape
    th, tw = rub_tmpl.shape[:2]
    b_u8 = black.astype(np.uint8) * 255

    for er in expected_rubs:
        if cfg.rub_mode == 'black_star_ut' and cfg.line_y_centers and er.get('lineno') is not None:
            ln = int(er['lineno'])
            y_lo = max(0, int((cfg.line_y_centers[max(0, ln - 2)] - 0.045) * H))
            y_hi = min(H, int((cfg.line_y_centers[min(len(cfg.line_y_centers) - 1, ln)] + 0.045) * H))
            x0, x1 = 0, W
            min_score = 0.62
        elif er['old_x'] is not None and er['old_y'] is not None:
            ex = int((er['old_x'] + (er['old_w'] or 0.03) * 0.5) * W)
            ey = int((er['old_y'] - 0.025) * H)
            y_lo, y_hi = max(0, ey - 120), min(H, ey + 120)
            x0, x1 = max(0, ex - 220), min(W, ex + 220)
            min_score = 0.42
        else:
            x0, y_lo, x1, y_hi = 0, 0, W, H
            min_score = 0.55

        if (y_hi - y_lo) < th or (x1 - x0) < tw:
            continue
        res = cv2.matchTemplate(b_u8[y_lo:y_hi, x0:x1], rub_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= min_score:
            rx0 = x0 + max_loc[0]
            ry0 = y_lo + max_loc[1]
            rx1 = rx0 + tw
            ry1 = ry0 + th
            cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
            li = min(range(len(lines)), key=lambda idx: abs(lines[idx]['y_base'] - cy))
            found[er['row_idx']] = {
                'x0': int(rx0), 'y0': int(ry0), 'x1': int(rx1), 'y1': int(ry1),
                'cx': float(cx), 'cy': float(cy), 'line_idx': li,
                'grid_line': lines[li].get('grid_line', li + 1),
                'score': float(max_val),
            }
    return found


def find_extra_rub_stars_on_line(
    black: np.ndarray,
    line: Dict,
    rub_tmpl: Optional[np.ndarray],
    exclude_boxes: List[Dict],
) -> List[Dict]:
    """Detect any unrecorded Rub' star on a line (e.g., p218 15:49) so it is excluded from PAWs."""
    if rub_tmpl is None:
        return []
    H, W = black.shape
    th, tw = rub_tmpl.shape[:2]
    y0 = max(0, line['y_top'])
    y1 = min(H, line['y_bot'])
    if (y1 - y0) < th or W < tw:
        return []
    roi = black[y0:y1, :].astype(np.uint8) * 255
    res = cv2.matchTemplate(roi, rub_tmpl, cv2.TM_CCOEFF_NORMED)
    for eb in exclude_boxes:
        ex0 = max(0, eb['x0'] - tw)
        ex1 = min(res.shape[1], eb['x1'] + tw)
        if ex1 > ex0:
            res[:, ex0:ex1] = -1.0
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val >= 0.78:
        rx0 = int(max_loc[0])
        ry0 = int(y0 + max_loc[1])
        return [{
            'x0': rx0, 'y0': ry0, 'x1': rx0 + tw, 'y1': ry0 + th,
            'cx': rx0 + 0.5 * tw, 'cy': ry0 + 0.5 * th, 'score': float(max_val),
        }]
    return []


def detect_sajdahs(
    red: np.ndarray,
    black: np.ndarray,
    lines: List[Dict],
    expected_sajdahs: List[Dict],
    sajdah_tmpl: Optional[np.ndarray],
    cfg: EditionConfig,
) -> Dict[int, Dict]:
    """Detect Sajdah markers (wordsno=1000)."""
    found: Dict[int, Dict] = {}
    if not expected_sajdahs or not lines:
        return found
    H, W = black.shape

    if cfg.sajdah_mode == 'black_arch':
        if sajdah_tmpl is None:
            return found
        th, tw = sajdah_tmpl.shape[:2]
        b_u8 = black.astype(np.uint8) * 255
        for es in expected_sajdahs:
            ln = int(es['lineno']) if es.get('lineno') is not None else None
            if ln is not None and cfg.line_y_centers:
                y0 = max(0, int((cfg.line_y_centers[max(0, ln - 2)] - 0.045) * H))
                y1 = min(H, int((cfg.line_y_centers[min(len(cfg.line_y_centers) - 1, ln - 1)] + 0.045) * H))
            else:
                y0, y1 = 0, H
            if (y1 - y0) < th or W < tw:
                continue
            res = cv2.matchTemplate(b_u8[y0:y1, :], sajdah_tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.65:
                r_u8 = red.astype(np.uint8) * 255
                res_r = cv2.matchTemplate(r_u8[y0:y1, :], sajdah_tmpl, cv2.TM_CCOEFF_NORMED)
                _, mv_r, _, ml_r = cv2.minMaxLoc(res_r)
                if mv_r >= 0.65 and mv_r > max_val:
                    max_val, max_loc = mv_r, ml_r
            if max_val >= 0.65:
                rx0, ry0 = int(max_loc[0]), int(y0 + max_loc[1])
                rx1, ry1 = rx0 + tw, ry0 + th
                cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                li = min(range(len(lines)), key=lambda idx: abs(lines[idx]['y_base'] - cy))
                found[es['row_idx']] = {
                    'x0': rx0, 'y0': ry0, 'x1': rx1, 'y1': ry1,
                    'cx': float(cx), 'cy': float(cy), 'line_idx': li,
                    'grid_line': lines[li].get('grid_line', li + 1),
                    'score': float(max_val),
                }
        return found

    num_r, lbl_r, stats_r, cents_r = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    for es in expected_sajdahs:
        ex = (es['old_x'] + (es['old_w'] or 0.03) * 0.5) * W if es['old_x'] is not None else W * 0.5
        ey = (es['old_y'] - 0.025) * H if es['old_y'] is not None else H * 0.5

        best = None
        best_d = 1e9
        for i in range(1, num_r):
            x, y, w, h, area = stats_r[i]
            if not (25 <= w <= 75 and 40 <= h <= 105 and area >= 400):
                continue
            cx, cy = float(cents_r[i][0]), float(cents_r[i][1])
            d = math.hypot(cx - ex, (cy - ey) * 1.5)
            if d < 260 and d < best_d:
                best_d = d
                li = min(range(len(lines)), key=lambda idx: abs(lines[idx]['y_base'] - cy))
                best = {
                    'x0': int(x), 'y0': int(y), 'x1': int(x + w), 'y1': int(y + h),
                    'cx': cx, 'cy': cy, 'line_idx': li, 'score': 1.0,
                }

        if best is None and sajdah_tmpl is not None:
            th, tw = sajdah_tmpl.shape[:2]
            b_u8 = black.astype(np.uint8) * 255
            y0, y1 = max(0, int(ey) - 130), min(H, int(ey) + 130)
            x0, x1 = max(0, int(ex) - 220), min(W, int(ex) + 220)
            if (y1 - y0) >= th and (x1 - x0) >= tw:
                res = cv2.matchTemplate(b_u8[y0:y1, x0:x1], sajdah_tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= 0.28:
                    rx0, ry0 = x0 + max_loc[0], y0 + max_loc[1]
                    rx1, ry1 = rx0 + tw, ry0 + th
                    cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                    li = min(range(len(lines)), key=lambda idx: abs(lines[idx]['y_base'] - cy))
                    best = {
                        'x0': int(rx0), 'y0': int(ry0), 'x1': int(rx1), 'y1': int(ry1),
                        'cx': cx, 'cy': cy, 'line_idx': li, 'score': float(max_val),
                    }

        if best is not None:
            found[es['row_idx']] = best
    return found
