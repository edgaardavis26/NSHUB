"""Pure-vision solver for Ninja Saga Senior Ninja Tutor Stage 1-1 ('Weight' Scale minigame).

How the minigame works:
- Bottom cream scroll shows 5 teal-bordered weapon squares with their weight in ``kg``
  printed right underneath (e.g., ``19 kg``, ``9 kg``, ``11 kg``, ``16 kg``, ``17 kg``).
- A golden balance scale sits in the center with weapon squares stacked on the Left pan
  and Right pan (1..6+ boxes, sometimes stacked tightly in a 2-3 row pyramid).
- Two green pill buttons (``Left`` and ``Right``) sit directly underneath the pans.
- Goal: compute total weight on Left pan vs Right pan and click the heavier side
  (repeat across Stages 1/10 .. 10/10).

Safety invariant:
- NEVER click ``buy T 30`` / ``Buy T 30`` (Extra Time / Extra Life token buttons).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - optional fallback if PIL unavailable
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

from bot.mission_ocr import _GLOBAL_OCR_WORKER


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WeightLegendItem:
    """One weapon entry in the bottom legend scroll."""

    index: int
    box: tuple[int, int, int, int]
    weight_kg: int | None
    confidence: float


@dataclass(frozen=True)
class WeightPanItem:
    """One detected weapon square on either the Left or Right scale pan."""

    side: str  # "left" or "right"
    box: tuple[int, int, int, int]
    legend_index: int
    weight_kg: int | None
    match_score: float


@dataclass(frozen=True)
class WeightScaleBoard:
    """Full parsed state of an active Weight Scale gameplay frame."""

    legend: tuple[WeightLegendItem, ...]
    left_items: tuple[WeightPanItem, ...]
    right_items: tuple[WeightPanItem, ...]
    left_button_box: tuple[int, int, int, int]
    right_button_box: tuple[int, int, int, int]
    left_button_center: tuple[int, int]
    right_button_center: tuple[int, int]
    left_total: int | None
    right_total: int | None
    pan_fingerprint: np.ndarray

    @property
    def min_match_score(self) -> float:
        scores = [it.match_score for it in self.left_items] + [it.match_score for it in self.right_items]
        return min(scores) if scores else 0.0

    @property
    def all_weights_known(self) -> bool:
        return (
            len(self.legend) >= 4
            and all(item.weight_kg is not None for item in self.legend)
            and self.left_total is not None
            and self.right_total is not None
        )


@dataclass(frozen=True)
class WeightScaleAction:
    """Decision returned by :class:`WeightScaleSolver`."""

    kind: str  # "click_play" | "click_left" | "click_right" | "wait_next_round" | "wait_stable"
    point: tuple[int, int] | None = None
    box: tuple[int, int, int, int] | None = None
    description: str = ""
    wait_seconds: float = 0.06
    left_total: int | None = None
    right_total: int | None = None


# ---------------------------------------------------------------------------
# Fast PIL/OpenCV digit reader (0..9 + k/g) with touching-glyph splitter
# ---------------------------------------------------------------------------

_DIGIT_TEMPLATES: dict[str, list[tuple[np.ndarray, float]]] | None = None


def _get_digit_templates() -> dict[str, list[tuple[np.ndarray, float]]]:
    """Lazily build normalized grayscale glyph templates for digits 0-9 and 'k'/'g'."""
    global _DIGIT_TEMPLATES
    if _DIGIT_TEMPLATES is not None:
        return _DIGIT_TEMPLATES

    chars = "0123456789kg"
    tmpls: dict[str, list[tuple[np.ndarray, float]]] = {ch: [] for ch in chars}

    if Image is not None and ImageDraw is not None and ImageFont is not None:
        font_paths = (
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\verdana.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
        for fp in font_paths:
            try:
                font = ImageFont.truetype(fp, 36)
            except Exception:
                continue
            for ch in chars:
                canvas = Image.new("L", (64, 64), 0)
                ImageDraw.Draw(canvas).text((10, 8), ch, fill=255, font=font)
                arr = np.asarray(canvas, dtype=np.uint8)
                ys, xs = np.where(arr > 40)
                if ys.size == 0:
                    continue
                crop = arr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                norm = cv2.resize(crop, (20, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                norm -= float(norm.mean())
                denom = float(np.linalg.norm(norm)) + 1e-6
                ar = float(crop.shape[1]) / max(float(crop.shape[0]), 1.0)
                tmpls[ch].append((norm / denom, ar))

    # OpenCV Hershey fallback if no system TrueType fonts loaded (e.g., minimal Linux CI)
    if not any(tmpls.values()):
        for cv_font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for thick in (2, 3):
                for ch in chars:
                    canvas = np.zeros((64, 64), dtype=np.uint8)
                    cv2.putText(canvas, ch, (10, 48), cv_font, 1.3, 255, thick, cv2.LINE_AA)
                    ys, xs = np.where(canvas > 40)
                    if ys.size == 0:
                        continue
                    crop = canvas[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                    norm = cv2.resize(crop, (20, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    norm -= float(norm.mean())
                    denom = float(np.linalg.norm(norm)) + 1e-6
                    ar = float(crop.shape[1]) / max(float(crop.shape[0]), 1.0)
                    tmpls[ch].append((norm / denom, ar))

    _DIGIT_TEMPLATES = tmpls
    return tmpls


def _split_wide_glyph_component(
    gray_patch: np.ndarray,
    cx: int,
    cy: int,
    cw: int,
    ch: int,
    bg_level: float,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Split horizontally merged glyphs (e.g. '10k' at low resolution) at ink valleys."""
    if depth >= 3 or cw < 8 or (float(cw) / max(float(ch), 1.0)) <= 0.90:
        return [(cx, cy, cw, ch)]
    ink_w = np.clip(bg_level - gray_patch.astype(np.float32), 0.0, 255.0)
    col_sum = ink_w.sum(axis=0)
    lo = max(2, int(cw * 0.25))
    hi = min(cw - 2, int(cw * 0.75))
    if lo >= hi:
        return [(cx, cy, cw, ch)]
    split_x = lo + int(np.argmin(col_sum[lo:hi]))
    left = _split_wide_glyph_component(
        gray_patch[:, :split_x], cx, cy, split_x, ch, bg_level, depth + 1
    )
    right = _split_wide_glyph_component(
        gray_patch[:, split_x:], cx + split_x, cy, cw - split_x, ch, bg_level, depth + 1
    )
    return left + right


def read_weight_label_kg(
    strip_bgr: np.ndarray,
    *,
    ocr_fallback: Callable[[np.ndarray], str] | None = None,
) -> tuple[int | None, float]:
    """Read an integer weight in ``kg`` (e.g. ``19 kg`` -> ``19``) from a legend label strip.

    Uses a fast (<2ms) pure-OpenCV/PIL glyph segmenter + template matcher first, falling
    back to WinRT OCR only if template decoding fails or has very low confidence.
    """
    if strip_bgr is None or strip_bgr.size == 0:
        return None, 0.0
    h, w = strip_bgr.shape[:2]
    if h < 8 or w < 12:
        return None, 0.0

    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 85))
    thr = max(85.0, min(195.0, bg - 50.0))
    ink = (gray < thr).astype(np.uint8) * 255
    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    raw_comps: list[tuple[int, int, int, int]] = []
    min_ch = max(6, int(round(h * 0.22)))
    max_ch = int(round(h * 0.92))
    max_cw = max(8, int(round(w * 0.55)))
    for i in range(1, int(n_labels)):
        cx, cy, cw, ch, _area = (int(v) for v in stats[i])
        if ch < min_ch or ch > max_ch or cw < 2 or cw > max_cw:
            continue
        if (cy <= 1 or cy + ch >= h - 1) and cw > int(w * 0.25):
            continue
        raw_comps.extend(
            _split_wide_glyph_component(gray[cy:cy + ch, cx:cx + cw], cx, cy, cw, ch, bg)
        )
    raw_comps.sort(key=lambda c: c[0])

    tmpls = _get_digit_templates()
    decoded: list[tuple[int, str, float]] = []
    for cx, cy, cw, ch in raw_comps:
        patch = np.clip(bg - gray[cy:cy + ch, cx:cx + cw].astype(np.float32), 0.0, 255.0)
        ys, xs = np.where(patch > 28.0)
        if ys.size < 4:
            continue
        patch = patch[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        ph, pw = patch.shape[:2]
        if ph < min_ch:
            continue
        mx = float(patch.max())
        if mx > 1.0:
            patch = patch / mx
        norm = cv2.resize(patch, (20, 28), interpolation=cv2.INTER_AREA)
        norm -= float(norm.mean())
        norm /= float(np.linalg.norm(norm)) + 1e-6
        ar = float(pw) / max(float(ph), 1.0)
        best_ch = ""
        best_sc = -9.0
        for ch_k, tlist in tmpls.items():
            for timg, tar in tlist:
                sc = float(np.sum(norm * timg)) - abs(ar - tar) * 0.35
                if sc > best_sc:
                    best_sc = sc
                    best_ch = ch_k
        decoded.append((cx, best_ch, best_sc))

    digits: list[str] = []
    scores: list[float] = []
    for _cx, ch_k, sc in decoded:
        if ch_k in ("k", "g"):
            if digits:
                break
            continue
        if ch_k.isdigit() and sc >= 0.35:
            digits.append(ch_k)
            scores.append(sc)

    val: int | None = None
    conf = 0.0
    if digits and len(digits) <= 3:
        cand = int("".join(digits))
        if 1 <= cand <= 250:
            val = cand
            conf = float(min(scores))

    # Optional OCR fallback only when glyph reader failed or has weak confidence
    if val is None or conf < 0.45:
        try:
            up = cv2.resize(strip_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            up_pad = cv2.copyMakeBorder(up, 20, 20, 24, 24, cv2.BORDER_REPLICATE)
            if ocr_fallback is not None:
                txt = str(ocr_fallback(up_pad) or "").strip()
            else:
                res_list = _GLOBAL_OCR_WORKER.recognize_batch(
                    [up_pad],
                    timeout=1.5,
                    preprocessor=lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                )
                txt = str(res_list[0] if res_list else "").strip()
            m = re.search(r"(\d{1,3})\s*(?:k|g|kg)?", txt, re.IGNORECASE)
            if m:
                ocr_val = int(m.group(1))
                if 1 <= ocr_val <= 250:
                    return ocr_val, max(conf, 0.65)
        except Exception:
            pass

    return val, conf


# ---------------------------------------------------------------------------
# Box, button, intro modal, and weapon matching vision primitives
# ---------------------------------------------------------------------------

def _find_teal_weapon_boxes(
    frame: np.ndarray,
    *,
    y_min_frac: float,
    y_max_frac: float,
    min_w_frac: float = 0.055,
    max_w_frac: float = 0.165,
) -> list[tuple[int, int, int, int]]:
    """Detect teal-bordered square weapon boxes inside a vertical band of ``frame``."""
    h, w = frame.shape[:2]
    y0 = max(0, int(round(h * y_min_frac)))
    y1 = min(h, int(round(h * y_max_frac)))
    if y1 - y0 < 24:
        return []

    roi = frame[y0:y1, :]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    teal = ((b >= 92) & ((b - r) >= 20) & ((g - r) >= 8) & (r <= 170)).astype(np.uint8) * 255
    teal = cv2.morphologyEx(teal, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    cnts, _ = cv2.findContours(teal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    min_bw = max(24, int(round(w * min_w_frac)))
    max_bw = max(min_bw + 8, int(round(w * max_w_frac)))

    candidates: list[tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (min_bw <= bw <= max_bw and min_bw <= bh <= max_bw):
            continue
        ar = float(bw) / max(float(bh), 1.0)
        if not (0.78 <= ar <= 1.28):
            continue
        ix0, iy0 = x + int(bw * 0.16), y + int(bh * 0.16)
        ix1, iy1 = x + int(bw * 0.84), y + int(bh * 0.84)
        ins = hsv[iy0:iy1, ix0:ix1]
        if ins.size == 0:
            continue
        white_frac = float(np.mean((ins[:, :, 2] >= 170) & (ins[:, :, 1] <= 60)))
        if white_frac < 0.30:
            continue
        candidates.append((x, y0 + y, bw, bh))

    if len(candidates) < 4:
        return sorted(candidates, key=lambda box: box[0])

    # Keep the dominant horizontal row of similarly sized boxes (reject stray artifacts)
    med_h = float(np.median([box[3] for box in candidates]))
    best_row: list[tuple[int, int, int, int]] = []
    for anchor in candidates:
        row = [
            box for box in candidates
            if abs(box[1] - anchor[1]) <= max(14.0, med_h * 0.28)
            and abs(box[3] - anchor[3]) <= max(12.0, anchor[3] * 0.25)
        ]
        if len(row) > len(best_row):
            best_row = row
    best_row.sort(key=lambda box: box[0])
    return best_row


def detect_weight_intro_play(
    frame: np.ndarray,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, tuple[int, int, int, int]] | None:
    """Detect the 'Weight' intro/tutorial modal and return its bottom-center red 'Play' button.

    Strictly verifies that the 5 Example weapon boxes are in the upper half of the frame
    AND a bright red 'Play' button sits bottom-center (never returning 'buy T 30').
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if h < 240 or w < 320:
        return None

    # 1. Confirm 5 upper-scroll Example weapon squares (0.12..0.38 of height)
    example_boxes = _find_teal_weapon_boxes(
        frame,
        y_min_frac=0.10,
        y_max_frac=0.40,
        min_w_frac=0.050,
        max_w_frac=0.125,
    )
    if len(example_boxes) != 5:
        return None

    # Make sure this is NOT an active gameplay screen (which has legend boxes at bottom >= 0.66*h)
    bottom_boxes = _find_teal_weapon_boxes(frame, y_min_frac=0.66, y_max_frac=0.98)
    if len(bottom_boxes) >= 4:
        return None

    # 2. Locate the bright red 'Play' button centered at the bottom of the modal
    ry0 = int(round(h * 0.78))
    ry1 = int(round(h * 0.96))
    rx0 = int(round(w * 0.34))
    rx1 = int(round(w * 0.66))
    roi = frame[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red_mask = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 155)
        & (hsv[:, :, 2] >= 110)
    ).astype(np.uint8) * 255
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    cnts, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, int, int, int, int] | None = None
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < int(w * 0.10) or bw > int(w * 0.28):
            continue
        if bh < int(h * 0.035) or bh > int(h * 0.12):
            continue
        ar = float(bw) / max(float(bh), 1.0)
        if not (2.0 <= ar <= 4.5):
            continue
        # Confirm white 'Play' lettering exists inside the center of the button
        inner = hsv[by + int(bh * 0.18):by + int(bh * 0.85), bx + int(bw * 0.20):bx + int(bw * 0.80)]
        if inner.size == 0:
            continue
        white_txt = float(np.mean((inner[:, :, 2] >= 200) & (inner[:, :, 1] <= 50)))
        if white_txt < 0.04:
            continue
        # Score by closeness to horizontal center
        cx_full = rx0 + bx + bw // 2
        center_pen = abs(cx_full - (w // 2)) / max(float(w), 1.0)
        sc = float(bw * bh) * (1.0 - center_pen * 2.0)
        if best is None or sc > best[0]:
            best = (sc, rx0 + bx, ry0 + by, bw, bh)

    if best is None:
        return None
    _, px, py, pw, ph = best
    return (px + pw // 2 + offset_x, py + ph // 2 + offset_y, (px, py, pw, ph))


def _detect_left_right_green_buttons(
    frame: np.ndarray,
    *,
    legend_top_y: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    """Detect the aligned pair of green ``Left`` and ``Right`` pill buttons above the legend."""
    h, w = frame.shape[:2]
    y0 = max(0, int(round(h * 0.48)))
    y1 = min(h, max(y0 + 16, legend_top_y - max(6, int(round(h * 0.015)))))
    if y1 - y0 < 20:
        return None

    roi = frame[y0:y1, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gmask = (
        (hsv[:, :, 0] >= 40)
        & (hsv[:, :, 0] <= 84)
        & (hsv[:, :, 1] >= 105)
        & (hsv[:, :, 2] >= 70)
    ).astype(np.uint8) * 255
    gmask = cv2.morphologyEx(gmask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    cnts, _ = cv2.findContours(gmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    left_cands: list[tuple[int, int, int, int]] = []
    right_cands: list[tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < int(w * 0.10) or bw > int(w * 0.28):
            continue
        if bh < int(h * 0.03) or bh > int(h * 0.11):
            continue
        ar = float(bw) / max(float(bh), 1.0)
        if not (1.8 <= ar <= 4.6):
            continue
        cx = x + bw / 2.0
        box = (x, y0 + y, bw, bh)
        if cx < w * 0.46:
            left_cands.append(box)
        elif cx > w * 0.54:
            right_cands.append(box)

    if not left_cands or not right_cands:
        return None

    best_pair: tuple[float, tuple[int, int, int, int], tuple[int, int, int, int]] | None = None
    for lb in left_cands:
        for rb in right_cands:
            dy = abs(lb[1] - rb[1])
            max_dy = max(18.0, min(lb[3], rb[3]) * 0.60)
            if dy > max_dy:
                continue
            size_diff = abs(lb[2] - rb[2]) / max(float(lb[2]), float(rb[2]), 1.0)
            if size_diff > 0.25:
                continue
            score = float(lb[2] * lb[3] + rb[2] * rb[3]) - dy * 40.0
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, lb, rb)

    if best_pair is None:
        return None
    return best_pair[1], best_pair[2]


def _detect_pan_boxes_median_ring(
    frame: np.ndarray,
    roi_box: tuple[int, int, int, int],
    pan_size: int,
    legend_boxes: list[tuple[int, int, int, int]],
    *,
    score_threshold: float = 0.56,
) -> list[tuple[int, int, int, int, float]]:
    """Detect all weapon squares (including tightly-touching pyramids) on one scale pan.

    Builds a pixel-wise median frame from the 5 legend boxes resized to ``pan_size``,
    then matches ONLY the outer 16% teal+black border ring (ignoring the inner weapon!)
    gated by white-interior density and non-maximum suppression.
    """
    rx, ry, rw, rh = roi_box
    s = max(24, int(round(pan_size)))
    if rw < s + 2 or rh < s + 2:
        return []

    crop = frame[ry:ry + rh, rx:rx + rw]
    stack = [
        cv2.resize(frame[ly:ly + lbh, lx:lx + lbw], (s, s), interpolation=cv2.INTER_AREA)
        for lx, ly, lbw, lbh in legend_boxes
        if lbw > 8 and lbh > 8
    ]
    if not stack:
        return []
    med_frame = np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)

    t = max(4, int(round(s * 0.16)))
    ring_mask = np.full((s, s), 255, dtype=np.uint8)
    ring_mask[t:s - t, t:s - t] = 0

    res = cv2.matchTemplate(crop, med_frame, cv2.TM_CCOEFF_NORMED, mask=ring_mask)
    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 2] >= 168) & (hsv[:, :, 1] <= 62)).astype(np.float32)
    inner_sz = max(8, s - 2 * t)
    kernel = np.ones((inner_sz, inner_sz), dtype=np.float32) / float(inner_sz * inner_sz)
    wmap_full = cv2.matchTemplate(white, kernel, cv2.TM_CCORR)
    wmap = wmap_full[t:t + res.shape[0], t:t + res.shape[1]]
    combined = res * (wmap >= 0.28).astype(np.float32)

    work = combined.copy()
    min_dist = max(12, int(round(s * 0.72)))
    found: list[tuple[int, int, int, int, float]] = []
    while len(found) < 16:
        _mn, mx, _mnloc, mloc = cv2.minMaxLoc(work)
        if mx < score_threshold:
            break
        px, py = int(mloc[0]), int(mloc[1])
        found.append((rx + px, ry + py, s, s, float(mx)))
        y0 = max(0, py - min_dist)
        y1 = min(work.shape[0], py + min_dist + 1)
        x0 = max(0, px - min_dist)
        x1 = min(work.shape[1], px + min_dist + 1)
        work[y0:y1, x0:x1] = 0.0

    found.sort(key=lambda b: (b[1], b[0]))
    return found


def _extract_weapon_features(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    size: int = 64,
    margin_frac: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract border-stripped BGR + Sobel-gradient patches for weapon icon matching."""
    x, y, bw, bh = box
    mx = max(2, int(round(bw * margin_frac)))
    my = max(2, int(round(bh * margin_frac)))
    crop = frame[y + my:max(y + my + 4, y + bh - my), x + mx:max(x + mx + 4, x + bw - mx)]
    bgr = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)
    return bgr, edge


def _match_pan_box_to_legend(
    frame: np.ndarray,
    pan_box: tuple[int, int, int, int],
    legend_feats: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[int, float]:
    """Match a pan weapon box against all legend icons with ±3px shift invariance."""
    # Render pan inner patch slightly smaller (58x58) inside 64x64 legend for ±3px tolerance
    pan_bgr, pan_edge = _extract_weapon_features(frame, pan_box, size=58, margin_frac=0.16)
    best_idx = 0
    best_score = -1.0
    for idx, (leg_bgr, leg_edge) in enumerate(legend_feats):
        s_bgr = float(cv2.matchTemplate(leg_bgr, pan_bgr, cv2.TM_CCOEFF_NORMED).max())
        s_edge = float(cv2.matchTemplate(leg_edge, pan_edge, cv2.TM_CCOEFF_NORMED).max())
        sc = 0.65 * s_bgr + 0.35 * s_edge
        if sc > best_score:
            best_score = sc
            best_idx = idx
    return best_idx, best_score


def is_weight_scale_screen(frame: np.ndarray) -> bool:
    """Fast check returning True if frame shows either the Weight intro modal or active scale."""
    if frame is None or frame.size == 0:
        return False
    if detect_weight_intro_play(frame) is not None:
        return True
    legend_boxes = _find_teal_weapon_boxes(frame, y_min_frac=0.66, y_max_frac=0.98)
    if len(legend_boxes) < 4:
        return False
    legend_top_y = min(b[1] for b in legend_boxes)
    return _detect_left_right_green_buttons(frame, legend_top_y=legend_top_y) is not None


def detect_weight_scale_board(
    frame: np.ndarray,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    cached_legend_weights: dict[bytes, tuple[tuple[int | None, float], ...]] | None = None,
    ocr_fallback: Callable[[np.ndarray], str] | None = None,
) -> WeightScaleBoard | None:
    """Parse an active Weight Scale gameplay frame into legend weights, pan items, and totals."""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if h < 240 or w < 320:
        return None

    # 1. Bottom 5 legend boxes
    legend_boxes = _find_teal_weapon_boxes(frame, y_min_frac=0.66, y_max_frac=0.98)
    if len(legend_boxes) < 4:
        return None
    legend_top_y = min(b[1] for b in legend_boxes)

    # 2. Aligned green Left & Right buttons directly above the legend scroll
    btns = _detect_left_right_green_buttons(frame, legend_top_y=legend_top_y)
    if btns is None:
        return None
    left_btn, right_btn = btns
    l_cx = left_btn[0] + left_btn[2] // 2
    l_cy = left_btn[1] + left_btn[3] // 2
    r_cx = right_btn[0] + right_btn[2] // 2
    r_cy = right_btn[1] + right_btn[3] // 2

    # 3. Read the 5 legend weights (with optional per-round cache)
    leg_sz = int(round(float(np.median([0.5 * (b[2] + b[3]) for b in legend_boxes]))))
    label_y0 = min(h - 2, max(0, max(b[1] + b[3] for b in legend_boxes) + max(2, int(round(leg_sz * 0.04)))))
    label_y1 = min(h, label_y0 + max(18, int(round(leg_sz * 0.36))))
    cache_key: bytes | None = None
    cached_vals: tuple[tuple[int | None, float], ...] | None = None
    if cached_legend_weights is not None and label_y1 > label_y0:
        strip_all = frame[label_y0:label_y1, legend_boxes[0][0]:legend_boxes[-1][0] + legend_boxes[-1][2]]
        if strip_all.size > 0:
            thumb = cv2.resize(cv2.cvtColor(strip_all, cv2.COLOR_BGR2GRAY), (48, 12), interpolation=cv2.INTER_AREA)
            cache_key = (thumb // 16).astype(np.uint8).tobytes()
            cached_vals = cached_legend_weights.get(cache_key)

    legend_items: list[WeightLegendItem] = []
    if cached_vals is not None and len(cached_vals) == len(legend_boxes):
        for idx, (box, (wk, wconf)) in enumerate(zip(legend_boxes, cached_vals)):
            legend_items.append(WeightLegendItem(index=idx, box=box, weight_kg=wk, confidence=wconf))
    else:
        parsed_vals: list[tuple[int | None, float]] = []
        for idx, box in enumerate(legend_boxes):
            lx, ly, lbw, lbh = box
            sy0 = min(h - 2, ly + lbh + max(2, int(round(lbh * 0.04))))
            sy1 = min(h, sy0 + max(18, int(round(lbh * 0.36))))
            sx0 = max(0, lx - max(6, int(round(lbw * 0.12))))
            sx1 = min(w, lx + lbw + max(6, int(round(lbw * 0.12))))
            wk, wconf = read_weight_label_kg(frame[sy0:sy1, sx0:sx1], ocr_fallback=ocr_fallback)
            parsed_vals.append((wk, wconf))
            legend_items.append(WeightLegendItem(index=idx, box=box, weight_kg=wk, confidence=wconf))
        if (
            cached_legend_weights is not None
            and cache_key is not None
            and all(wk is not None for wk, _ in parsed_vals)
        ):
            if len(cached_legend_weights) >= 24:
                cached_legend_weights.clear()
            cached_legend_weights[cache_key] = tuple(parsed_vals)

    # 4. Detect all Left Pan & Right Pan weapon boxes (supports 1..10 stacked pyramid boxes)
    mid_x = (l_cx + r_cx) // 2
    pan_sz = max(24, int(round(leg_sz * 0.60)))
    pan_y0 = max(int(round(h * 0.18)), left_btn[1] - int(round(pan_sz * 4.5)))
    pan_y1 = min(h, max(left_btn[1], right_btn[1]) + max(4, int(round(pan_sz * 0.12))))

    left_x0 = max(0, l_cx - int(round(pan_sz * 2.8)))
    left_x1 = min(mid_x - max(4, int(round(pan_sz * 0.15))), l_cx + int(round(pan_sz * 2.8)))
    right_x0 = max(mid_x + max(4, int(round(pan_sz * 0.15))), r_cx - int(round(pan_sz * 2.8)))
    right_x1 = min(w, r_cx + int(round(pan_sz * 2.8)))

    left_roi = (left_x0, pan_y0, max(0, left_x1 - left_x0), max(0, pan_y1 - pan_y0))
    right_roi = (right_x0, pan_y0, max(0, right_x1 - right_x0), max(0, pan_y1 - pan_y0))

    left_raw = _detect_pan_boxes_median_ring(frame, left_roi, pan_sz, legend_boxes)
    right_raw = _detect_pan_boxes_median_ring(frame, right_roi, pan_sz, legend_boxes)

    # Adaptive scale fallback if a harder stage shrinks/enlarges pan boxes slightly
    if not left_raw or not right_raw:
        best_l, best_r = left_raw, right_raw
        best_count = len(left_raw) + len(right_raw)
        for ratio in (0.52, 0.66):
            alt_sz = max(22, int(round(leg_sz * ratio)))
            alt_l = _detect_pan_boxes_median_ring(frame, left_roi, alt_sz, legend_boxes)
            alt_r = _detect_pan_boxes_median_ring(frame, right_roi, alt_sz, legend_boxes)
            if len(alt_l) + len(alt_r) > best_count:
                best_l, best_r = alt_l, alt_r
                best_count = len(alt_l) + len(alt_r)
        left_raw, right_raw = best_l, best_r

    # 5. Match every pan weapon box to its legend icon
    legend_feats = [_extract_weapon_features(frame, item.box, size=64, margin_frac=0.14) for item in legend_items]

    left_items: list[WeightPanItem] = []
    for px, py, pbw, pbh, _ring_sc in left_raw:
        l_idx, m_sc = _match_pan_box_to_legend(frame, (px, py, pbw, pbh), legend_feats)
        left_items.append(
            WeightPanItem(
                side="left",
                box=(px, py, pbw, pbh),
                legend_index=l_idx,
                weight_kg=legend_items[l_idx].weight_kg,
                match_score=m_sc,
            )
        )

    right_items: list[WeightPanItem] = []
    for px, py, pbw, pbh, _ring_sc in right_raw:
        l_idx, m_sc = _match_pan_box_to_legend(frame, (px, py, pbw, pbh), legend_feats)
        right_items.append(
            WeightPanItem(
                side="right",
                box=(px, py, pbw, pbh),
                legend_index=l_idx,
                weight_kg=legend_items[l_idx].weight_kg,
                match_score=m_sc,
            )
        )

    left_total: int | None = None
    if left_items and all(it.weight_kg is not None for it in left_items):
        left_total = sum(int(it.weight_kg or 0) for it in left_items)

    right_total: int | None = None
    if right_items and all(it.weight_kg is not None for it in right_items):
        right_total = sum(int(it.weight_kg or 0) for it in right_items)

    # Compact pan fingerprint to detect round transitions cleanly
    l_crop = frame[left_roi[1]:left_roi[1] + left_roi[3], left_roi[0]:left_roi[0] + left_roi[2]]
    r_crop = frame[right_roi[1]:right_roi[1] + right_roi[3], right_roi[0]:right_roi[0] + right_roi[2]]
    if l_crop.size > 0 and r_crop.size > 0:
        l_th = cv2.resize(cv2.cvtColor(l_crop, cv2.COLOR_BGR2GRAY), (32, 24), interpolation=cv2.INTER_AREA)
        r_th = cv2.resize(cv2.cvtColor(r_crop, cv2.COLOR_BGR2GRAY), (32, 24), interpolation=cv2.INTER_AREA)
        pan_fp = np.hstack([l_th, r_th])
    else:
        pan_fp = np.zeros((24, 64), dtype=np.uint8)

    return WeightScaleBoard(
        legend=tuple(legend_items),
        left_items=tuple(left_items),
        right_items=tuple(right_items),
        left_button_box=left_btn,
        right_button_box=right_btn,
        left_button_center=(l_cx + offset_x, l_cy + offset_y),
        right_button_center=(r_cx + offset_x, r_cy + offset_y),
        left_total=left_total,
        right_total=right_total,
        pan_fingerprint=pan_fp,
    )


# ---------------------------------------------------------------------------
# Stateful multi-round solver
# ---------------------------------------------------------------------------

@dataclass
class WeightScaleSolver:
    """Stateful solver for all 10 stages of the Senior Ninja Tutor Weight Scale minigame."""

    last_active_at: float = 0.0
    last_play_click_at: float = 0.0
    last_answer_click_at: float = 0.0
    last_solved_fingerprint: np.ndarray | None = None
    last_solved_signature: tuple[int, int, int, int] | None = None
    tie_seen_since: float | None = None
    rounds_solved: int = 0
    _legend_cache: dict[bytes, tuple[tuple[int | None, float], ...]] = field(default_factory=dict)

    def reset(self) -> None:
        self.last_active_at = 0.0
        self.last_play_click_at = 0.0
        self.last_answer_click_at = 0.0
        self.last_solved_fingerprint = None
        self.last_solved_signature = None
        self.tie_seen_since = None
        self.rounds_solved = 0
        self._legend_cache.clear()

    def is_recently_active(self, now: float, window_seconds: float = 6.0) -> bool:
        return self.last_active_at > 0.0 and (now - self.last_active_at) <= window_seconds

    def step(
        self,
        frame: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        ocr_fallback: Callable[[np.ndarray], str] | None = None,
    ) -> WeightScaleAction | None:
        """Inspect ``frame`` and return the next Weight Scale action, or ``None`` if not on screen."""
        board = detect_weight_scale_board(
            frame,
            offset_x=offset_x,
            offset_y=offset_y,
            cached_legend_weights=self._legend_cache,
            ocr_fallback=ocr_fallback,
        )
        if board is None:
            play_hit = detect_weight_intro_play(frame, offset_x=offset_x, offset_y=offset_y)
            if play_hit is None:
                return None
            self.last_active_at = now
            px, py, pbox = play_hit
            if (now - self.last_play_click_at) < 0.85:
                return WeightScaleAction(
                    kind="wait_next_round",
                    description="Weight Scale intro: tunggu masuk arena...",
                    wait_seconds=0.08,
                )
            self.last_play_click_at = now
            self.last_solved_fingerprint = None
            self.last_solved_signature = None
            self.tie_seen_since = None
            return WeightScaleAction(
                kind="click_play",
                point=(px, py),
                box=pbox,
                description="Weight Scale intro: klik tombol merah 'Play'",
                wait_seconds=0.25,
            )

        self.last_active_at = now

        # Anti-double-click guard: after answering a round, wait until the pans visually change
        # (or 1.6s safety timeout in case a Flash click didn't register).
        cur_sig = (
            len(board.left_items),
            len(board.right_items),
            int(board.left_total or -1),
            int(board.right_total or -1),
        )
        if self.last_solved_fingerprint is not None and (now - self.last_answer_click_at) < 1.60:
            elapsed = now - self.last_answer_click_at
            fp_diff = float(
                np.mean(
                    np.abs(
                        board.pan_fingerprint.astype(np.float32)
                        - self.last_solved_fingerprint.astype(np.float32)
                    )
                )
            )
            if elapsed < 0.28 or (fp_diff < 5.5 and cur_sig == self.last_solved_signature):
                return WeightScaleAction(
                    kind="wait_next_round",
                    description="Weight Scale: tunggu soal stage berikutnya...",
                    wait_seconds=0.05,
                    left_total=board.left_total,
                    right_total=board.right_total,
                )

        # Wait briefly if animation is still fading in or weights couldn't be read yet
        if not board.all_weights_known or not board.left_items or not board.right_items:
            return WeightScaleAction(
                kind="wait_stable",
                description="Weight Scale: membaca berat & senjata di timbangan...",
                wait_seconds=0.05,
                left_total=board.left_total,
                right_total=board.right_total,
            )

        assert board.left_total is not None and board.right_total is not None

        # If totals look equal (transient animation frame) or match score is weak, settle briefly
        if board.left_total == board.right_total or board.min_match_score < 0.50:
            if self.tie_seen_since is None:
                self.tie_seen_since = now
            if (now - self.tie_seen_since) < 0.45:
                return WeightScaleAction(
                    kind="wait_stable",
                    description=(
                        f"Weight Scale: verifikasi ulang (Kiri={board.left_total}kg vs "
                        f"Kanan={board.right_total}kg, conf={board.min_match_score:.2f})"
                    ),
                    wait_seconds=0.05,
                    left_total=board.left_total,
                    right_total=board.right_total,
                )
        else:
            self.tie_seen_since = None

        left_expr = "+".join(str(it.weight_kg) for it in board.left_items)
        right_expr = "+".join(str(it.weight_kg) for it in board.right_items)

        pick_left = board.left_total >= board.right_total
        self.last_solved_fingerprint = board.pan_fingerprint.copy()
        self.last_solved_signature = cur_sig
        self.last_answer_click_at = now
        self.tie_seen_since = None
        self.rounds_solved += 1

        if pick_left:
            return WeightScaleAction(
                kind="click_left",
                point=board.left_button_center,
                box=board.left_button_box,
                description=(
                    f"Weight Scale #{self.rounds_solved}: Kiri [{left_expr}={board.left_total}kg] "
                    f"> Kanan [{right_expr}={board.right_total}kg] -> klik Left "
                    f"(min_conf={board.min_match_score:.2f})"
                ),
                wait_seconds=0.14,
                left_total=board.left_total,
                right_total=board.right_total,
            )
        return WeightScaleAction(
            kind="click_right",
            point=board.right_button_center,
            box=board.right_button_box,
            description=(
                f"Weight Scale #{self.rounds_solved}: Kiri [{left_expr}={board.left_total}kg] "
                f"< Kanan [{right_expr}={board.right_total}kg] -> klik Right "
                f"(min_conf={board.min_match_score:.2f})"
            ),
            wait_seconds=0.14,
            left_total=board.left_total,
            right_total=board.right_total,
        )
