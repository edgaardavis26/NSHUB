"""Pure-vision auto-solver for Ninja Saga Kekkai Seal / NinjaMind minigames (msn171, msn134)."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

# Exact 960x550 stage geometry extracted from 179_mission_171.swf (Mission_171_NM / NinjaMindBase)
STAGE_W_REF = 960.0
STAGE_H_REF = 550.0

# Left cream parchment scroll (DefineShape cid 27)
LEFT_SCROLL_X0_REL = 49.9
LEFT_SCROLL_Y0_REL = 40.5
LEFT_SCROLL_W_REF = 412.7
LEFT_SCROLL_H_REF = 326.9

# Right wooden history panel (DefineShape cid 28): (534.9, 1.5, 939.8, 549.5)
WOOD_PANEL_BOX_REL = (555.0, 35.0, 915.0, 520.0)

# Bottom rune buttons (runeBtn_1 .. runeBtn_6) & clearBtn
RUNE_BTN_CENTERS_REL: tuple[tuple[float, float], ...] = (
    (60.7, 480.6),
    (139.1, 480.6),
    (217.3, 479.6),
    (295.6, 479.6),
    (373.7, 479.6),
    (451.7, 479.6),
)
RUNE_TRAY_BOX_REL = (25.0, 446.0, 487.0, 514.0)
CLEAR_BTN_CENTER_REL = (452.9, 359.9)

# Intersection center of sealMc.sealBtnMc.btnMc across all 4 seal groups (levels 2, 3, 4, 5)
SEAL_SUBMIT_CENTER_REL = (248.0, 180.5)

# Seal rune socket centers on left parchment per level (extracted from seal_1..4_group)
SEAL_SOCKET_CENTERS_BY_LEVEL: dict[int, tuple[tuple[float, float], ...]] = {
    2: ((154.9, 166.6), (350.0, 166.6)),
    3: ((250.7, 91.0), (160.8, 245.8), (340.9, 245.8)),
    4: ((247.3, 86.5), (162.3, 168.6), (332.4, 168.6), (247.3, 255.6)),
    5: ((249.7, 91.0), (168.2, 149.1), (331.1, 149.1), (196.7, 245.6), (303.6, 245.1)),
}

# History row badges (history_1 .. history_10, vertical pitch 44.4 px)
HISTORY_GREEN_BOX0_REL = (599.2, 66.3, 623.6, 91.0)
HISTORY_YELLOW_BOX0_REL = (641.4, 66.3, 665.7, 91.0)
HISTORY_ROW_DY_REL = 44.4
HISTORY_MAX_ROWS = 10

_CANON_W = 24
_CANON_H = 32
_DIGIT_TEMPLATE_CACHE: dict[int, list[np.ndarray]] | None = None


@dataclass(frozen=True)
class SealHistoryRowBoxes:
    """Frame-relative pixel boxes (x0, y0, x1, y1) for one history row's green & yellow badges."""

    green_box: tuple[int, int, int, int]
    yellow_box: tuple[int, int, int, int]


@dataclass(frozen=True)
class KekkaiSealBoard:
    """Detected Mission_171_NM / NinjaMindBase board geometry in screen coordinates."""

    stage_x0: float
    stage_y0: float
    scale_x: float
    scale_y: float
    scroll_box: tuple[int, int, int, int]
    detected_level: int
    rune_centers: tuple[tuple[int, int], ...]
    seal_submit_center: tuple[int, int]
    clear_center: tuple[int, int]
    history_rows: tuple[SealHistoryRowBoxes, ...]


@dataclass(frozen=True)
class SealSolverAction:
    """One pure-vision action emitted by KekkaiSealSolver."""

    kind: str  # "click_rune" | "click_submit" | "click_clear" | "wait_feedback" | "wait_unlock"
    click_point: tuple[int, int] | None
    description: str
    wait_seconds: float = 0.08


def generate_seal_universe(level: int, choose: int = 6) -> list[tuple[int, ...]]:
    """Generate all valid secret codes (permutations without repetition of `level` distinct runes)."""
    n_lvl = max(1, min(int(level), int(choose)))
    n_ch = max(n_lvl, int(choose))
    return list(itertools.permutations(range(1, n_ch + 1), n_lvl))


def score_seal_guess(guess: Sequence[int], secret: Sequence[int]) -> tuple[int, int]:
    """Return (green_exact, yellow_wrong_pos) matching NinjaMindBase.checkResult."""
    green = sum(1 for g, s in zip(guess, secret) if g == s)
    secret_set = set(secret)
    yellow = sum(1 for g, s in zip(guess, secret) if g != s and g in secret_set)
    return green, yellow


def filter_seal_candidates(
    candidates: Sequence[tuple[int, ...]],
    guess: Sequence[int],
    green: int,
    yellow: int,
) -> list[tuple[int, ...]]:
    """Filter candidate codes consistent with observed (green, yellow) feedback."""
    g_target = int(green)
    y_target = int(yellow)
    guess_tuple = tuple(guess)
    return [c for c in candidates if score_seal_guess(guess_tuple, c) == (g_target, y_target)]


def choose_optimal_seal_guess(
    candidates: Sequence[tuple[int, ...]],
    universe: Sequence[tuple[int, ...]],
    is_first_guess: bool = False,
) -> tuple[int, ...]:
    """Choose next Mastermind guess minimizing worst-case & expected remaining candidates."""
    if not candidates:
        return tuple(universe[0]) if universe else (1, 2, 3)
    if is_first_guess:
        lvl = len(candidates[0])
        return tuple(range(1, lvl + 1))
    if len(candidates) <= 2:
        return tuple(candidates[0])

    cand_set = set(candidates)
    probes: list[tuple[int, ...]] = list(candidates)
    if len(candidates) <= 45 and len(universe) <= 120:
        probes = list(universe)

    best_guess = tuple(candidates[0])
    best_key: tuple[int, int, int] | None = None
    for probe in probes:
        buckets: dict[tuple[int, int], int] = {}
        for sec in candidates:
            sc = score_seal_guess(probe, sec)
            buckets[sc] = buckets.get(sc, 0) + 1
        max_b = max(buckets.values())
        sum_sq = sum(cnt * cnt for cnt in buckets.values())
        in_cand_penalty = 0 if probe in cand_set else 1
        key = (max_b, sum_sq, in_cand_penalty)
        if best_key is None or key < best_key:
            best_key = key
            best_guess = tuple(probe)
            if max_b == 1 and in_cand_penalty == 0:
                break
    return best_guess


def _find_contiguous_runs(indices: np.ndarray, max_gap: int = 8) -> list[tuple[int, int]]:
    if len(indices) == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = start
    for raw in indices[1:]:
        val = int(raw)
        if val - prev <= max_gap:
            prev = val
        else:
            runs.append((start, prev))
            start = prev = val
    runs.append((start, prev))
    return runs


def _is_seal_cream_mask(frame_bgr: np.ndarray) -> np.ndarray:
    b = frame_bgr[:, :, 0]
    g = frame_bgr[:, :, 1]
    r = frame_bgr[:, :, 2]
    return (r >= 215) & (g >= 190) & (b >= 158) & (b <= 232) & ((r.astype(np.int16) - b.astype(np.int16)) >= 14)


def _stage_to_frame_xy(
    sx_rel: float,
    sy_rel: float,
    stage_x0: float,
    stage_y0: float,
    scale_x: float,
    scale_y: float,
) -> tuple[int, int]:
    return (
        int(round(stage_x0 + sx_rel * scale_x)),
        int(round(stage_y0 + sy_rel * scale_y)),
    )


def _stage_to_frame_box(
    box_rel: tuple[float, float, float, float],
    stage_x0: float,
    stage_y0: float,
    scale_x: float,
    scale_y: float,
    fw: int,
    fh: int,
) -> tuple[int, int, int, int]:
    x0 = max(0, min(fw - 1, int(round(stage_x0 + box_rel[0] * scale_x))))
    y0 = max(0, min(fh - 1, int(round(stage_y0 + box_rel[1] * scale_y))))
    x1 = max(x0 + 1, min(fw, int(round(stage_x0 + box_rel[2] * scale_x))))
    y1 = max(y0 + 1, min(fh, int(round(stage_y0 + box_rel[3] * scale_y))))
    return (x0, y0, x1, y1)


def _detect_seal_level_on_parchment(
    frame_bgr: np.ndarray,
    cream_mask: np.ndarray,
    stage_x0: float,
    stage_y0: float,
    scale_x: float,
    scale_y: float,
) -> int:
    """Detect whether the displayed Kekkai seal has 2, 3, 4, or 5 rune sockets."""
    fh, fw = frame_bgr.shape[:2]
    rad_x = max(5, int(round(12.0 * scale_x)))
    rad_y = max(5, int(round(12.0 * scale_y)))

    def _non_cream_score(rx: float, ry: float) -> float:
        fx, fy = _stage_to_frame_xy(rx, ry, stage_x0, stage_y0, scale_x, scale_y)
        x0 = max(0, fx - rad_x)
        x1 = min(fw, fx + rad_x + 1)
        y0 = max(0, fy - rad_y)
        y1 = min(fh, fy + rad_y + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        patch = cream_mask[y0:y1, x0:x1]
        return float(1.0 - float(patch.mean()))

    scores_by_lvl: dict[int, float] = {}
    for lvl, coords in SEAL_SOCKET_CENTERS_BY_LEVEL.items():
        pos_scores = [_non_cream_score(rx, ry) for rx, ry in coords]
        # Penalize false hits if sockets unique to OTHER levels are clearly active while this level's unique ones are empty
        avg_here = sum(pos_scores) / float(len(pos_scores))
        min_here = min(pos_scores)
        other_vals = [
            _non_cream_score(rx, ry)
            for olvl, ocoords in SEAL_SOCKET_CENTERS_BY_LEVEL.items()
            if olvl != lvl
            for rx, ry in ocoords
            if all(abs(rx - mx) > 16.0 or abs(ry - my) > 16.0 for mx, my in coords)
        ]
        avg_other = (sum(other_vals) / float(len(other_vals))) if other_vals else 0.0
        scores_by_lvl[lvl] = 0.65 * avg_here + 0.35 * min_here - 0.50 * avg_other

    # In msn171, Map_1 uses level=3 and Map_2 uses level=5; check all 2..5 but favor crisp separation
    best_lvl = 3
    best_val = -999.0
    for lvl in (3, 5, 4, 2):
        val = scores_by_lvl[lvl]
        if val > best_val + 0.04:
            best_val = val
            best_lvl = lvl
    return best_lvl if best_val > 0.12 else 3


def detect_kekkai_seal_board(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> KekkaiSealBoard | None:
    """Detect Mission_171_NM / NinjaMindBase Seal puzzle layout using pure vision."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 180 or fw < 320:
        return None

    cream = _is_seal_cream_mask(frame_bgr)
    left_limit = max(60, int(round(fw * 0.60)))
    left_cream = cream[:, :left_limit]

    row_counts = left_cream.sum(axis=1)
    row_thresh = max(28, int(round(fw * 0.05)))
    active_rows = np.where(row_counts >= row_thresh)[0]
    row_runs = _find_contiguous_runs(active_rows, max_gap=max(18, int(round(fh * 0.06))))
    if not row_runs:
        return None

    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0
    for y0, y1 in row_runs:
        rh = y1 - y0 + 1
        if rh < int(fh * 0.32):
            continue
        col_counts = left_cream[y0 : y1 + 1, :].sum(axis=0)
        col_thresh = max(18, int(round(rh * 0.12)))
        active_cols = np.where(col_counts >= col_thresh)[0]
        col_runs = _find_contiguous_runs(active_cols, max_gap=max(20, int(round(fw * 0.05))))
        if not col_runs:
            continue
        cx0, cx1 = max(col_runs, key=lambda r: r[1] - r[0])
        rw = cx1 - cx0 + 1
        if rw < int(fw * 0.25):
            continue
        aspect = rw / float(max(1, rh))
        center_frac_x = (cx0 + rw * 0.5) / float(fw)
        if not (1.02 <= aspect <= 1.56):
            continue
        if center_frac_x >= 0.45:
            continue
        cream_density = float(left_cream[y0 : y1 + 1, cx0 : cx1 + 1].mean())
        if cream_density < 0.22:
            continue
        score = float(rw * rh) * cream_density
        if score > best_score:
            best_score = score
            best_box = (cx0, y0, rw, rh)

    if best_box is None:
        return None

    sx, sy, sw, sh = best_box
    scale_x = sw / LEFT_SCROLL_W_REF
    scale_y = sh / LEFT_SCROLL_H_REF
    if scale_x <= 0.0 or scale_y <= 0.0:
        return None
    if not (0.82 <= (scale_x / scale_y) <= 1.22):
        return None

    stage_x0 = sx - LEFT_SCROLL_X0_REL * scale_x
    stage_y0 = sy - LEFT_SCROLL_Y0_REL * scale_y

    # Verify right wooden history board (warm dark brown wood tones, very low cream fraction)
    wx0, wy0, wx1, wy1 = _stage_to_frame_box(
        WOOD_PANEL_BOX_REL,
        stage_x0,
        stage_y0,
        scale_x,
        scale_y,
        fw,
        fh,
    )
    if (wx1 - wx0) < 40 or (wy1 - wy0) < 80:
        return None
    wood_roi = frame_bgr[wy0:wy1, wx0:wx1]
    wood_cream_frac = float(cream[wy0:wy1, wx0:wx1].mean())
    if wood_cream_frac > 0.20:
        return None
    b_mean = float(wood_roi[:, :, 0].mean())
    g_mean = float(wood_roi[:, :, 1].mean())
    r_mean = float(wood_roi[:, :, 2].mean())
    lum_mean = (b_mean + g_mean + r_mean) / 3.0
    if not (22.0 <= lum_mean <= 185.0 and r_mean > g_mean + 3.0 and r_mean > b_mean + 8.0):
        return None

    # Verify bottom rune buttons tray exists & is non-uniform
    rx0, ry0, rx1, ry1 = _stage_to_frame_box(
        RUNE_TRAY_BOX_REL,
        stage_x0,
        stage_y0,
        scale_x,
        scale_y,
        fw,
        fh,
    )
    if (rx1 - rx0) >= 40 and (ry1 - ry0) >= 16:
        tray_roi = frame_bgr[ry0:ry1, rx0:rx1]
        if float(tray_roi.std()) < 10.0:
            return None

    detected_level = _detect_seal_level_on_parchment(
        frame_bgr,
        cream,
        stage_x0,
        stage_y0,
        scale_x,
        scale_y,
    )

    rune_centers = tuple(
        (
            offset_x + _stage_to_frame_xy(rx, ry, stage_x0, stage_y0, scale_x, scale_y)[0],
            offset_y + _stage_to_frame_xy(rx, ry, stage_x0, stage_y0, scale_x, scale_y)[1],
        )
        for rx, ry in RUNE_BTN_CENTERS_REL
    )
    sub_fx, sub_fy = _stage_to_frame_xy(
        SEAL_SUBMIT_CENTER_REL[0],
        SEAL_SUBMIT_CENTER_REL[1],
        stage_x0,
        stage_y0,
        scale_x,
        scale_y,
    )
    clr_fx, clr_fy = _stage_to_frame_xy(
        CLEAR_BTN_CENTER_REL[0],
        CLEAR_BTN_CENTER_REL[1],
        stage_x0,
        stage_y0,
        scale_x,
        scale_y,
    )

    history_rows: list[SealHistoryRowBoxes] = []
    for row_idx in range(HISTORY_MAX_ROWS):
        dy = row_idx * HISTORY_ROW_DY_REL
        g_box = _stage_to_frame_box(
            (
                HISTORY_GREEN_BOX0_REL[0],
                HISTORY_GREEN_BOX0_REL[1] + dy,
                HISTORY_GREEN_BOX0_REL[2],
                HISTORY_GREEN_BOX0_REL[3] + dy,
            ),
            stage_x0,
            stage_y0,
            scale_x,
            scale_y,
            fw,
            fh,
        )
        y_box = _stage_to_frame_box(
            (
                HISTORY_YELLOW_BOX0_REL[0],
                HISTORY_YELLOW_BOX0_REL[1] + dy,
                HISTORY_YELLOW_BOX0_REL[2],
                HISTORY_YELLOW_BOX0_REL[3] + dy,
            ),
            stage_x0,
            stage_y0,
            scale_x,
            scale_y,
            fw,
            fh,
        )
        history_rows.append(SealHistoryRowBoxes(green_box=g_box, yellow_box=y_box))

    return KekkaiSealBoard(
        stage_x0=stage_x0,
        stage_y0=stage_y0,
        scale_x=scale_x,
        scale_y=scale_y,
        scroll_box=(offset_x + sx, offset_y + sy, sw, sh),
        detected_level=detected_level,
        rune_centers=rune_centers,
        seal_submit_center=(offset_x + sub_fx, offset_y + sub_fy),
        clear_center=(offset_x + clr_fx, offset_y + clr_fy),
        history_rows=tuple(history_rows),
    )


def _crop_box(frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    x0 = max(0, min(fw - 1, box[0]))
    y0 = max(0, min(fh - 1, box[1]))
    x1 = max(x0 + 1, min(fw, box[2]))
    y1 = max(y0 + 1, min(fh, box[3]))
    return frame_bgr[y0:y1, x0:x1]


def is_seal_history_row_active(frame_bgr: np.ndarray, row_boxes: SealHistoryRowBoxes) -> bool:
    """Return True if history_k displays visible greenNotice & yellowNotice badges."""
    g_crop = _crop_box(frame_bgr, row_boxes.green_box)
    y_crop = _crop_box(frame_bgr, row_boxes.yellow_box)
    if g_crop.size == 0 or y_crop.size == 0:
        return False

    gb = g_crop[:, :, 0].astype(np.int16)
    gg = g_crop[:, :, 1].astype(np.int16)
    gr = g_crop[:, :, 2].astype(np.int16)
    green_frac = float(((gg >= 95) & ((gg - gr) >= 18) & ((gg - gb) >= 12)).mean())

    yb = y_crop[:, :, 0].astype(np.int16)
    yg = y_crop[:, :, 1].astype(np.int16)
    yr = y_crop[:, :, 2].astype(np.int16)
    yellow_frac = float(((yr >= 145) & (yg >= 110) & ((yr - yb) >= 35)).mean())

    return green_frac >= 0.16 and yellow_frac >= 0.16


def _normalize_glyph_mask(binary_mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(binary_mask > 0)
    if len(xs) < 4:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    tight = binary_mask[y0 : y1 + 1, x0 : x1 + 1]
    th, tw = tight.shape[:2]
    if th <= 0 or tw <= 0:
        return None

    scale = min((_CANON_W - 2) / float(tw), (_CANON_H - 2) / float(th))
    nw = max(1, min(_CANON_W - 2, int(round(tw * scale))))
    nh = max(1, min(_CANON_H - 2, int(round(th * scale))))
    resized = cv2.resize(
        tight,
        (nw, nh),
        interpolation=cv2.INTER_AREA if (nw < tw or nh < th) else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((_CANON_H, _CANON_W), dtype=np.uint8)
    ox = (_CANON_W - nw) // 2
    oy = (_CANON_H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (resized >= 120).astype(np.uint8) * 255
    return canvas


def _build_digit_templates() -> dict[int, list[np.ndarray]]:
    """Build cached 24x32 canonical glyph templates for digits 0..5."""
    global _DIGIT_TEMPLATE_CACHE
    if _DIGIT_TEMPLATE_CACHE is not None:
        return _DIGIT_TEMPLATE_CACHE

    templates: dict[int, list[np.ndarray]] = {d: [] for d in range(6)}

    # 1. OpenCV font glyphs (crisp fallback & OpenCV test compatibility)
    for font_face in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
        for thickness in (1, 2):
            for digit in range(6):
                img = np.zeros((48, 48), dtype=np.uint8)
                cv2.putText(img, str(digit), (10, 36), font_face, 0.85, 255, thickness, cv2.LINE_AA)
                norm = _normalize_glyph_mask((img >= 100).astype(np.uint8) * 255)
                if norm is not None:
                    templates[digit].append(norm)

    # 2. Windows TTF Verdana / Arial glyphs matching Flash Verdana 20px text
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_candidates = [
            Path(r"C:\Windows\Fonts\verdana.ttf"),
            Path(r"C:\Windows\Fonts\verdanab.ttf"),
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
        ]
        for fpath in font_candidates:
            if not fpath.is_file():
                continue
            for sz in (18, 22):
                font = ImageFont.truetype(str(fpath), sz)
                for digit in range(6):
                    pil_img = Image.new("L", (48, 48), 0)
                    draw = ImageDraw.Draw(pil_img)
                    draw.text((12, 8), str(digit), fill=255, font=font)
                    arr = np.array(pil_img, dtype=np.uint8)
                    norm = _normalize_glyph_mask((arr >= 110).astype(np.uint8) * 255)
                    if norm is not None:
                        templates[digit].append(norm)
    except Exception:
        pass

    _DIGIT_TEMPLATE_CACHE = templates
    return templates


def _extract_badge_digit_mask(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Segment the dark centered integer glyph inside a greenNotice or yellowNotice badge."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 8:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    # Keep inner disk (radius <= 0.74 * R) to cleanly strip the circular black outer stroke
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    rad = min(h, w) * 0.5 * 0.74
    yy, xx = np.ogrid[:h, :w]
    inner_disk = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad * rad)
    if not inner_disk.any():
        return None

    inner_vals = gray[inner_disk]
    bg_high = float(np.percentile(inner_vals, 85))
    thresh = bg_high - max(28.0, bg_high * 0.24)
    fg = ((gray.astype(np.float32) < thresh) & inner_disk).astype(np.uint8) * 255

    # Remove tiny noise components and keep central glyph components
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    clean = np.zeros_like(fg)
    min_area = max(3, int(round((h * w) * 0.008)))
    for lid in range(1, num_lbl):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        touches_border = bx <= 0 or by <= 0 or (bx + bw) >= w or (by + bh) >= h
        if touches_border and bh > int(h * 0.85):
            continue
        clean[labels == lid] = 255

    return _normalize_glyph_mask(clean)


def read_seal_notice_digit_ranked(
    crop_bgr: np.ndarray,
    max_digit: int = 5,
) -> list[tuple[int, float]]:
    """Return sorted [(digit, similarity_score), ...] from best to worst for a notice circle."""
    norm = _extract_badge_digit_mask(crop_bgr)
    limit = max(0, min(5, int(max_digit)))
    if norm is None:
        return [(0, 0.0)]

    templates = _build_digit_templates()
    norm_bool = norm > 0
    norm_f = norm.astype(np.float32) / 255.0

    scored: list[tuple[int, float]] = []
    for digit in range(limit + 1):
        best_d = -1.0
        for tmpl in templates.get(digit, ()):
            tmpl_bool = tmpl > 0
            inter = int((norm_bool & tmpl_bool).sum())
            union = int((norm_bool | tmpl_bool).sum())
            iou = inter / float(max(1, union))

            tmpl_f = tmpl.astype(np.float32) / 255.0
            ncc_res = cv2.matchTemplate(norm_f, tmpl_f, cv2.TM_CCOEFF_NORMED)
            ncc = float(ncc_res[0, 0]) if ncc_res.size else 0.0
            ncc_01 = max(0.0, min(1.0, (ncc + 1.0) * 0.5))
            l1 = 1.0 - float(np.abs(norm_f - tmpl_f).mean())
            combined = 0.55 * ncc_01 + 0.30 * iou + 0.15 * l1
            if combined > best_d:
                best_d = combined
        scored.append((digit, best_d))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def read_seal_notice_digit(crop_bgr: np.ndarray, max_digit: int = 5) -> tuple[int, float]:
    """Read the integer digit (0..max_digit) inside greenNotice or yellowNotice."""
    ranked = read_seal_notice_digit_ranked(crop_bgr, max_digit=max_digit)
    return ranked[0]


@dataclass
class KekkaiSealSolver:
    """Stateful pure-vision Mastermind solver for NinjaMind / Kekkai Seal puzzles."""

    choose: int = 6
    level: int = 3
    universe: list[tuple[int, ...]] = field(default_factory=list)
    candidates: list[tuple[int, ...]] = field(default_factory=list)
    history_guesses: list[tuple[int, ...]] = field(default_factory=list)
    recorded_feedback: list[tuple[tuple[int, ...], int, int]] = field(default_factory=list)
    pending_clicks: list[tuple[str, tuple[int, int], str, float]] = field(default_factory=list)
    waiting_for_row: int | None = None
    wait_started_at: float = 0.0
    last_board_seen_at: float = 0.0
    last_click_at: float = 0.0
    solved: bool = False
    retry_submit_count: int = 0

    def reset(self) -> None:
        self.level = 3
        self.universe.clear()
        self.candidates.clear()
        self.history_guesses.clear()
        self.recorded_feedback.clear()
        self.pending_clicks.clear()
        self.waiting_for_row = None
        self.wait_started_at = 0.0
        self.last_board_seen_at = 0.0
        self.last_click_at = 0.0
        self.solved = False
        self.retry_submit_count = 0

    def _enqueue_guess(self, guess: tuple[int, ...], board: KekkaiSealBoard, *, clear_first: bool = False) -> None:
        self.pending_clicks.clear()
        if clear_first:
            self.pending_clicks.append(
                ("click_clear", board.clear_center, "bersihkan rune segel (Clear)", 0.14)
            )
        attempt_no = len(self.history_guesses) + 1
        for slot_i, rune_num in enumerate(guess, start=1):
            rx, ry = board.rune_centers[rune_num - 1]
            self.pending_clicks.append(
                (
                    "click_rune",
                    (rx, ry),
                    f"pilih Rune {rune_num} ({slot_i}/{len(guess)}) coba #{attempt_no}",
                    0.12,
                )
            )
        self.pending_clicks.append(
            (
                "click_submit",
                board.seal_submit_center,
                f"klik Segel Tengah submit tebakan {list(guess)}",
                0.22,
            )
        )
        self.history_guesses.append(guess)

    def _pop_next_click(self, now: float) -> SealSolverAction | None:
        if not self.pending_clicks:
            return None
        if self.last_click_at > 0.0 and (now - self.last_click_at) < 0.08:
            return SealSolverAction(
                kind="wait_feedback",
                click_point=None,
                description="Menunggu jeda klik rune Segel Kekkai...",
                wait_seconds=0.05,
            )
        kind, pt, desc, wait_s = self.pending_clicks.pop(0)
        self.last_click_at = now
        if kind == "click_submit":
            self.wait_started_at = now
        return SealSolverAction(
            kind=kind,
            click_point=pt,
            description=desc,
            wait_seconds=wait_s,
        )

    def _choose_consistent_feedback(
        self,
        guess: tuple[int, ...],
        frame_bgr: np.ndarray,
        row_boxes: SealHistoryRowBoxes,
    ) -> tuple[int, int, list[tuple[int, ...]]]:
        g_ranked = read_seal_notice_digit_ranked(_crop_box(frame_bgr, row_boxes.green_box), max_digit=self.level)
        y_ranked = read_seal_notice_digit_ranked(_crop_box(frame_bgr, row_boxes.yellow_box), max_digit=self.level)

        top_g = g_ranked[0][0]
        top_y = y_ranked[0][0]

        # If exact top reading says solved (green == level), accept immediately
        if top_g == self.level and top_y == 0:
            return top_g, 0, [guess]

        min_sum = max(0, 2 * self.level - self.choose)
        best_pair: tuple[int, int] | None = None
        best_filtered: list[tuple[int, ...]] = []
        best_combined_score = -1.0

        for g_val, g_sc in g_ranked[:3]:
            for y_val, y_sc in y_ranked[:3]:
                if (g_val + y_val) < min_sum or (g_val + y_val) > self.level:
                    continue
                if g_val == self.level and y_val == 0:
                    continue
                filtered = filter_seal_candidates(self.candidates, guess, g_val, y_val)
                if not filtered:
                    continue
                comb = float(g_sc) + float(y_sc)
                if comb > best_combined_score:
                    best_combined_score = comb
                    best_pair = (g_val, y_val)
                    best_filtered = filtered

        if best_pair is not None:
            return best_pair[0], best_pair[1], best_filtered

        # Fallback: re-filter full universe in case earlier row OCR had noise
        best_u_pair: tuple[int, int] = (top_g, top_y if top_g + top_y <= self.level else 0)
        best_u_filtered: list[tuple[int, ...]] = []
        best_u_score = -1.0
        for g_val, g_sc in g_ranked[:4]:
            for y_val, y_sc in y_ranked[:4]:
                if (g_val + y_val) < min_sum or (g_val + y_val) > self.level:
                    continue
                if g_val == self.level:
                    continue
                u_filt = filter_seal_candidates(self.universe, guess, g_val, y_val)
                if u_filt and (g_sc + y_sc) > best_u_score:
                    best_u_score = g_sc + y_sc
                    best_u_pair = (g_val, y_val)
                    best_u_filtered = u_filt
        if best_u_filtered:
            return best_u_pair[0], best_u_pair[1], best_u_filtered
        return best_u_pair[0], best_u_pair[1], list(self.candidates or self.universe)

    def step(
        self,
        frame_bgr: np.ndarray,
        now: float,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> SealSolverAction | None:
        """Observe current frame and emit the next Kekkai Seal click/wait action, or None."""
        board = detect_kekkai_seal_board(frame_bgr, offset_x=offset_x, offset_y=offset_y)
        if board is None:
            if self.last_board_seen_at > 0.0 and (now - self.last_board_seen_at) > 1.5:
                self.reset()
            return None

        self.last_board_seen_at = now

        # Count contiguous completed history rows (0..10)
        completed_rows = 0
        for row_boxes in board.history_rows:
            if is_seal_history_row_active(frame_bgr, row_boxes):
                completed_rows += 1
            else:
                break

        # Detect brand-new seal puzzle after previous seal completed
        if completed_rows == 0 and (len(self.recorded_feedback) > 0 or self.solved):
            self.reset()

        if self.solved:
            return SealSolverAction(
                kind="wait_unlock",
                click_point=None,
                description="Segel Kekkai terbuka! Menunggu animasi selesai...",
                wait_seconds=0.14,
            )

        if self.pending_clicks:
            return self._pop_next_click(now)

        if self.waiting_for_row is not None:
            if completed_rows <= self.waiting_for_row:
                if (now - self.wait_started_at) < 1.8:
                    return SealSolverAction(
                        kind="wait_feedback",
                        click_point=None,
                        description="Menunggu hasil cek Segel Kekkai...",
                        wait_seconds=0.10,
                    )
                # Timeout waiting for row feedback: auto-recover
                if completed_rows == 0 and self.level == 3:
                    # 3 runes did not trigger submit -> seal actually requires 5 runes!
                    self.level = 5
                    self.universe = generate_seal_universe(5, self.choose)
                    self.candidates = list(self.universe)
                    self.history_guesses.clear()
                    self.recorded_feedback.clear()
                    first_5 = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=True)
                    self.waiting_for_row = 0
                    self._enqueue_guess(first_5, board, clear_first=True)
                    return self._pop_next_click(now)

                self.retry_submit_count += 1
                self.wait_started_at = now
                if self.retry_submit_count <= 2:
                    return SealSolverAction(
                        kind="click_submit",
                        click_point=board.seal_submit_center,
                        description="klik ulang Segel Tengah (retry submit)",
                        wait_seconds=0.22,
                    )
                cur_guess = (
                    self.history_guesses[-1]
                    if self.history_guesses
                    else choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=True)
                )
                if self.history_guesses:
                    self.history_guesses.pop()
                self.retry_submit_count = 0
                self._enqueue_guess(cur_guess, board, clear_first=True)
                return self._pop_next_click(now)

            # New history row appeared! Read (green, yellow) feedback and compute next Mastermind move
            self.retry_submit_count = 0
            row_idx = completed_rows - 1
            last_guess = self.history_guesses[-1] if self.history_guesses else tuple(range(1, self.level + 1))
            g_cnt, y_cnt, next_cands = self._choose_consistent_feedback(
                last_guess,
                frame_bgr,
                board.history_rows[row_idx],
            )
            self.recorded_feedback.append((last_guess, g_cnt, y_cnt))

            if g_cnt == self.level:
                self.solved = True
                return SealSolverAction(
                    kind="wait_unlock",
                    click_point=None,
                    description=f"Segel Kekkai terbuka ({g_cnt} hijau)! Menunggu animasi...",
                    wait_seconds=0.14,
                )

            self.candidates = next_cands
            next_guess = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=False)
            self.waiting_for_row = completed_rows
            self._enqueue_guess(next_guess, board, clear_first=False)
            return self._pop_next_click(now)

        # Fresh Seal board detected -> initialize level & submit first optimal guess
        self.level = max(2, min(5, int(board.detected_level)))
        self.universe = generate_seal_universe(self.level, self.choose)
        self.candidates = list(self.universe)
        first_guess = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=True)
        self.waiting_for_row = completed_rows
        self._enqueue_guess(first_guess, board, clear_first=False)
        return self._pop_next_click(now)
