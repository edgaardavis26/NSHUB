"""Pure-vision auto-solver for Ninja Saga Kekkai Seal / NinjaMind minigames (msn171, msn134)."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from bot.village_popups import estimate_village_canvas_bounds

# Exact 960x550 stage geometry extracted from 179_mission_171.swf (Mission_171_NM / NinjaMindBase)
STAGE_W_REF = 960.0
STAGE_H_REF = 550.0

# Left cream parchment scroll (DefineShape cid 27 outer vs live inner cream bounds)
LEFT_SCROLL_X0_REL = 49.9
LEFT_SCROLL_Y0_REL = 40.5
LEFT_SCROLL_W_REF = 412.7
LEFT_SCROLL_H_REF = 326.9

LEFT_SCROLL_INNER_X0_REL = 59.0
LEFT_SCROLL_INNER_Y0_REL = 50.0
LEFT_SCROLL_INNER_W_REF = 394.0
LEFT_SCROLL_INNER_H_REF = 312.0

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
CLEAR_BTN_REAL_CENTER_REL = (430.0, 334.0)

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
HISTORY_GREEN_REAL_BOX0_REL = (600.0, 70.0, 636.0, 106.0)
HISTORY_YELLOW_REAL_BOX0_REL = (642.0, 70.0, 678.0, 106.0)
HISTORY_SLOTS_REAL_X_REL = (678.0, 890.0)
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
    rune_slots_box: tuple[int, int, int, int] | None = None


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


@dataclass(frozen=True)
class KekkaiSignpostTarget:
    """Detected wooden signpost arrow portal destination on a Kekkai mission map."""

    side: str  # "left" | "right" | "up" | "down"
    click_point: tuple[int, int]
    box: tuple[int, int, int, int]


def estimate_kekkai_stage_bounds(frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Return the 960x550 Flash stage rect (x0, y0, w, h) strictly above the Friend Bar."""
    cx0, cy0, cw, ch = estimate_village_canvas_bounds(frame_bgr)
    stage_h = min(ch, max(180, int(round(cw * STAGE_H_REF / STAGE_W_REF))))
    return (cx0, cy0, cw, stage_h)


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
    rad_x = max(8, int(round(24.0 * scale_x)))
    rad_y = max(8, int(round(24.0 * scale_y)))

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


def _detect_kekkai_seal_board_core(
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
    is_tall_uncropped = fh >= int(round(min(fw, 960) * 1.15))
    ref_w = min(fw, 960) if is_tall_uncropped else fw
    ref_h = max(180, int(round(ref_w * STAGE_H_REF / STAGE_W_REF))) if is_tall_uncropped else fh
    x_off = max(0, (fw - ref_w) // 2) if is_tall_uncropped else 0
    left_limit = min(fw, x_off + max(60, int(round(ref_w * 0.60))))
    left_cream = cream[:, x_off:left_limit]

    row_counts = left_cream.sum(axis=1)
    row_thresh = max(28, int(round(ref_w * 0.05)))
    active_rows = np.where(row_counts >= row_thresh)[0]
    row_runs = _find_contiguous_runs(active_rows, max_gap=max(18, int(round(ref_h * 0.06))))
    if not row_runs:
        return None

    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0
    for y0, y1 in row_runs:
        rh = y1 - y0 + 1
        if rh < int(ref_h * 0.32):
            continue
        col_counts = left_cream[y0 : y1 + 1, :].sum(axis=0)
        col_thresh = max(18, int(round(rh * 0.12)))
        active_cols = np.where(col_counts >= col_thresh)[0]
        col_runs = _find_contiguous_runs(active_cols, max_gap=max(20, int(round(ref_w * 0.05))))
        if not col_runs:
            continue
        cx0, cx1 = max(col_runs, key=lambda r: r[1] - r[0])
        rw = cx1 - cx0 + 1
        if rw < int(ref_w * 0.25):
            continue
        full_col_counts = cream[y0 : y1 + 1, x_off : min(fw, x_off + ref_w)].sum(axis=0)
        full_active_cols = np.where(full_col_counts >= col_thresh)[0]
        full_runs = _find_contiguous_runs(full_active_cols, max_gap=max(12, int(round(ref_w * 0.025))))
        matched_full = [fr for fr in full_runs if fr[0] <= cx0 <= fr[1]]
        if matched_full:
            full_rw = matched_full[0][1] - matched_full[0][0] + 1
            if full_rw >= int(round(ref_w * 0.66)) and (full_rw / float(max(1, rh))) >= 1.65:
                continue
        aspect = rw / float(max(1, rh))
        center_frac_x = (cx0 + rw * 0.5) / float(ref_w)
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
            best_box = (x_off + cx0, y0, rw, rh)

    if best_box is None:
        return None

    sx, sy, sw, sh = best_box
    scale_x_r = sw / LEFT_SCROLL_INNER_W_REF
    scale_y_r = sh / LEFT_SCROLL_INNER_H_REF
    if scale_x_r <= 0.0 or scale_y_r <= 0.0:
        return None
    if not (0.82 <= (scale_x_r / scale_y_r) <= 1.22):
        return None
    stage_x0_r = sx - LEFT_SCROLL_INNER_X0_REL * scale_x_r
    stage_y0_r = sy - LEFT_SCROLL_INNER_Y0_REL * scale_y_r

    scale_x_s = sw / LEFT_SCROLL_W_REF
    scale_y_s = sh / LEFT_SCROLL_H_REF
    stage_x0_s = sx - LEFT_SCROLL_X0_REL * scale_x_s
    stage_y0_s = sy - LEFT_SCROLL_Y0_REL * scale_y_s

    # Check whether right history panel is the live cream-parchment scroll OR synthetic brown wood board
    wx0_r, wy0_r, wx1_r, wy1_r = _stage_to_frame_box(
        WOOD_PANEL_BOX_REL,
        stage_x0_r,
        stage_y0_r,
        scale_x_r,
        scale_y_r,
        fw,
        fh,
    )
    if (wx1_r - wx0_r) < 40 or (wy1_r - wy0_r) < 80:
        return None
    wood_cream_frac_r = float(cream[wy0_r:wy1_r, wx0_r:wx1_r].mean())

    is_real_cream_scroll = False
    if wood_cream_frac_r >= 0.35:
        gap_x0, gap_y0, gap_x1, gap_y1 = _stage_to_frame_box(
            (472.0, 80.0, 528.0, 340.0),
            stage_x0_r,
            stage_y0_r,
            scale_x_r,
            scale_y_r,
            fw,
            fh,
        )
        if gap_x1 > gap_x0 and gap_y1 > gap_y0 and float(cream[gap_y0:gap_y1, gap_x0:gap_x1].mean()) >= 0.35:
            return None
        bx0, by0, bx1, by1 = _stage_to_frame_box(
            (585.0, 55.0, 650.0, 515.0),
            stage_x0_r,
            stage_y0_r,
            scale_x_r,
            scale_y_r,
            fw,
            fh,
        )
        badge_col = frame_bgr[by0:by1, bx0:bx1]
        if badge_col.size > 0:
            bg_b = badge_col[:, :, 0].astype(np.int16)
            bg_g = badge_col[:, :, 1].astype(np.int16)
            bg_r = badge_col[:, :, 2].astype(np.int16)
            g_mask = ((bg_g >= 95) & ((bg_g - bg_r) >= 18) & ((bg_g - bg_b) >= 12)).astype(np.uint8)
            n_badges, _lb, st_b, _cb = cv2.connectedComponentsWithStats(g_mask, connectivity=8)
            min_badge_area = max(45, int(round(110.0 * scale_x_r * scale_y_r)))
            green_orb_count = sum(1 for lid in range(1, n_badges) if int(st_b[lid, cv2.CC_STAT_AREA]) >= min_badge_area)
            if green_orb_count >= 4:
                is_real_cream_scroll = True

        if not is_real_cream_scroll:
            # Fallback for live right scroll with vertical wooden poles flanking left/right
            pole_l = _stage_to_frame_box((538.0, 40.0, 576.0, 510.0), stage_x0_r, stage_y0_r, scale_x_r, scale_y_r, fw, fh)
            pole_r = _stage_to_frame_box((898.0, 40.0, 940.0, 510.0), stage_x0_r, stage_y0_r, scale_x_r, scale_y_r, fw, fh)
            lp = frame_bgr[pole_l[1] : pole_l[3], pole_l[0] : pole_l[2]]
            rp = frame_bgr[pole_r[1] : pole_r[3], pole_r[0] : pole_r[2]]
            if lp.size > 0 and rp.size > 0:
                lp_ok = float(lp[:, :, 2].mean()) > float(lp[:, :, 1].mean()) + 12.0 > float(lp[:, :, 0].mean()) + 24.0
                rp_ok = float(rp[:, :, 2].mean()) > float(rp[:, :, 1].mean()) + 12.0 > float(rp[:, :, 0].mean()) + 24.0
                if lp_ok and rp_ok:
                    is_real_cream_scroll = True
        if not is_real_cream_scroll:
            return None

    if is_real_cream_scroll:
        stage_x0, stage_y0, scale_x, scale_y = stage_x0_r, stage_y0_r, scale_x_r, scale_y_r
        clear_rel = CLEAR_BTN_REAL_CENTER_REL
        g_box0_rel = HISTORY_GREEN_REAL_BOX0_REL
        y_box0_rel = HISTORY_YELLOW_REAL_BOX0_REL
    else:
        wx0, wy0, wx1, wy1 = _stage_to_frame_box(
            WOOD_PANEL_BOX_REL,
            stage_x0_s,
            stage_y0_s,
            scale_x_s,
            scale_y_s,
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
        stage_x0, stage_y0, scale_x, scale_y = stage_x0_s, stage_y0_s, scale_x_s, scale_y_s
        clear_rel = CLEAR_BTN_CENTER_REL
        g_box0_rel = HISTORY_GREEN_BOX0_REL
        y_box0_rel = HISTORY_YELLOW_BOX0_REL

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
        clear_rel[0],
        clear_rel[1],
        stage_x0,
        stage_y0,
        scale_x,
        scale_y,
    )

    history_rows: list[SealHistoryRowBoxes] = []
    for row_idx in range(HISTORY_MAX_ROWS):
        dy = row_idx * HISTORY_ROW_DY_REL
        g_box = _stage_to_frame_box(
            (g_box0_rel[0], g_box0_rel[1] + dy, g_box0_rel[2], g_box0_rel[3] + dy),
            stage_x0,
            stage_y0,
            scale_x,
            scale_y,
            fw,
            fh,
        )
        y_box = _stage_to_frame_box(
            (y_box0_rel[0], y_box0_rel[1] + dy, y_box0_rel[2], y_box0_rel[3] + dy),
            stage_x0,
            stage_y0,
            scale_x,
            scale_y,
            fw,
            fh,
        )
        slots_box: tuple[int, int, int, int] | None = None
        if is_real_cream_scroll:
            slots_box = _stage_to_frame_box(
                (
                    HISTORY_SLOTS_REAL_X_REL[0],
                    y_box0_rel[1] + dy,
                    HISTORY_SLOTS_REAL_X_REL[1],
                    y_box0_rel[3] + dy,
                ),
                stage_x0,
                stage_y0,
                scale_x,
                scale_y,
                fw,
                fh,
            )
        history_rows.append(SealHistoryRowBoxes(green_box=g_box, yellow_box=y_box, rune_slots_box=slots_box))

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


def detect_kekkai_seal_board(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> KekkaiSealBoard | None:
    """Detect Seal puzzle layout on canonical, scaled, tall-uncropped, or wide-uncropped frames."""
    board = _detect_kekkai_seal_board_core(frame_bgr, offset_x=offset_x, offset_y=offset_y)
    if board is not None or frame_bgr is None or frame_bgr.ndim != 3:
        return board
    fh, fw = frame_bgr.shape[:2]
    is_tall_uncropped = fh >= int(round(min(fw, 960) * 1.15))
    if not is_tall_uncropped and fw >= 1040:
        x_mid = max(0, (fw - 960) // 2)
        sub = frame_bgr[:, x_mid : min(fw, x_mid + 960)]
        if sub.shape[1] >= 480:
            return _detect_kekkai_seal_board_core(sub, offset_x=offset_x + x_mid, offset_y=offset_y)
    return None


def _is_kekkai_open_scroll_or_board(frame_bgr: np.ndarray, sx0: int, sy0: int, sw: int, sh: int) -> bool:
    if detect_kekkai_seal_board(frame_bgr) is not None:
        return True
    stage_roi = frame_bgr[sy0 : sy0 + sh, sx0 : sx0 + sw]
    if stage_roi.size == 0:
        return True
    if float(_is_seal_cream_mask(stage_roi).mean()) > 0.16:
        return True
    sb = stage_roi[:, :, 0]
    sg = stage_roi[:, :, 1]
    sr = stage_roi[:, :, 2]
    white_frac = float(((sr >= 210) & (sg >= 210) & (sb >= 210)).mean())
    return white_frac > 0.25


def is_kekkai_seals_hud_visible(frame_bgr: np.ndarray) -> bool:
    """Return True if the top-center 'Seals: X / 2' header is visible on a Kekkai mission map."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return False
    fh, fw = frame_bgr.shape[:2]
    if fh < 180 or fw < 320:
        return False
    sx0, sy0, sw, sh = estimate_kekkai_stage_bounds(frame_bgr)
    if _is_kekkai_open_scroll_or_board(frame_bgr, sx0, sy0, sw, sh):
        return False
    scale = sw / STAGE_W_REF
    hx0 = max(0, sx0 + int(round(sw * 0.35)))
    hx1 = min(fw, sx0 + int(round(sw * 0.65)))
    if hx1 <= hx0 + 40:
        return False

    min_wc = int(round(220 * scale * scale))
    max_wc = int(round(3800 * scale * scale))
    min_bw = int(round(75 * scale))
    max_bw = int(round(260 * scale))
    min_bh = int(round(10 * scale))
    max_bh = int(round(46 * scale))
    min_blob_area = max(6, int(round(10 * scale * scale)))

    # Scan overlapping upper strips to handle both clean stage crops and frames with top web bars
    for y_start_f in (0.00, 0.04, 0.08, 0.12):
        hy0 = max(0, sy0 + int(round(sh * y_start_f)))
        hy1 = min(fh, sy0 + int(round(sh * (y_start_f + 0.10))))
        if hy1 <= hy0 + 12:
            continue

        top_roi = frame_bgr[hy0:hy1, hx0:hx1]
        b = top_roi[:, :, 0].astype(np.int16)
        g = top_roi[:, :, 1].astype(np.int16)
        r = top_roi[:, :, 2].astype(np.int16)

        bg_frac = float(((r <= 155) & (g <= 165) & (b <= 165)).mean())
        if bg_frac < 0.55:
            continue

        white_mask = (r >= 210) & (g >= 210) & (b >= 210) & (np.abs(r - b) <= 28)
        white_count = int(white_mask.sum())
        if not (min_wc <= white_count <= max_wc):
            continue

        ys, xs = np.where(white_mask)
        if len(xs) == 0:
            continue
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        if not (min_bw <= bw <= max_bw and min_bh <= bh <= max_bh):
            continue
        if (bw / float(max(1, bh))) < 2.8:
            continue
        fill = white_count / float(max(1, bw * bh))
        if not (0.08 <= fill <= 0.48):
            continue

        num_lbl, _lbl, stats, _cents = cv2.connectedComponentsWithStats(white_mask.astype(np.uint8), connectivity=8)
        blobs = sum(1 for lid in range(1, num_lbl) if int(stats[lid, cv2.CC_STAT_AREA]) >= min_blob_area)
        if blobs >= 5:
            return True

    return False


def detect_kekkai_floor_seal(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, tuple[int, int, int, int]] | None:
    """Detect the glowing red-lined + cream-oval Kekkai Seal on the forest floor."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 180 or fw < 320:
        return None
    sx0, sy0, sw, sh = estimate_kekkai_stage_bounds(frame_bgr)
    if _is_kekkai_open_scroll_or_board(frame_bgr, sx0, sy0, sw, sh):
        return None

    scale = sw / STAGE_W_REF
    rx0 = max(0, sx0 + int(round(sw * 0.04)))
    rx1 = min(fw, sx0 + int(round(sw * 0.96)))
    ry0 = max(0, sy0 + int(round(sh * 0.22)))
    ry1 = min(fh, sy0 + int(round(sh * 0.96)))
    if rx1 <= rx0 + 60 or ry1 <= ry0 + 40:
        return None

    play = frame_bgr[ry0:ry1, rx0:rx1]
    pb = play[:, :, 0].astype(np.int16)
    pg = play[:, :, 1].astype(np.int16)
    pr = play[:, :, 2].astype(np.int16)

    red_mask = ((pr >= 150) & (pg <= 110) & (pb <= 110) & ((pr - pg) >= 65) & ((pr - pb) >= 65)).astype(np.uint8) * 255
    kh = max(11, int(round(21.0 * scale)))
    kw = max(13, int(round(25.0 * scale)))
    dil = cv2.dilate(red_mask, np.ones((kh, kw), dtype=np.uint8))

    num_lbl, _lbl, stats, _cents = cv2.connectedComponentsWithStats(dil, connectivity=8)
    best_score = -1.0
    best_result: tuple[int, int, tuple[int, int, int, int]] | None = None
    min_raw_red = max(110, int(round(140.0 * scale * scale)))

    for lid in range(1, num_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        if not (int(round(95 * scale)) <= bw <= int(round(360 * scale))):
            continue
        if not (int(round(55 * scale)) <= bh <= int(round(220 * scale))):
            continue
        aspect = bw / float(max(1, bh))
        if not (1.05 <= aspect <= 3.0):
            continue
        raw_red = int((red_mask[by : by + bh, bx : bx + bw] > 0).sum())
        if raw_red < min_raw_red:
            continue
        red_density = raw_red / float(max(1, bw * bh))
        if red_density > 0.16:
            continue
        sub = play[by : by + bh, bx : bx + bw]
        sb = sub[:, :, 0].astype(np.int16)
        sg = sub[:, :, 1].astype(np.int16)
        sr = sub[:, :, 2].astype(np.int16)
        cream_frac = float(((sr >= 195) & (sg >= 180) & (sb >= 150) & ((sr - sb) <= 65)).mean())
        if not (0.11 <= cream_frac <= 0.78):
            continue
        score = float(raw_red) * cream_frac
        if score > best_score:
            best_score = score
            gx = rx0 + bx
            gy = ry0 + by
            cx = offset_x + gx + bw // 2
            cy = offset_y + gy + bh // 2
            best_result = (cx, cy, (offset_x + gx, offset_y + gy, bw, bh))

    return best_result


def detect_kekkai_map_signpost(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
    *,
    attempt: int = 0,
    prefer_side: str | None = None,
) -> KekkaiSignpostTarget | None:
    """Detect standing wooden signpost arrows on Kekkai maps and return walkable path target (right/left/up/down)."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 180 or fw < 320:
        return None
    sx0, sy0, sw, sh = estimate_kekkai_stage_bounds(frame_bgr)
    if _is_kekkai_open_scroll_or_board(frame_bgr, sx0, sy0, sw, sh):
        return None

    scale = sw / STAGE_W_REF
    stage = frame_bgr[sy0 : sy0 + sh, sx0 : sx0 + sw]
    if stage.size == 0:
        return None

    b = stage[:, :, 0].astype(np.int16)
    g = stage[:, :, 1].astype(np.int16)
    r = stage[:, :, 2].astype(np.int16)
    wood = (
        (r >= 90)
        & (r <= 210)
        & (g >= 46)
        & (g <= 150)
        & (b >= 12)
        & (b <= 88)
        & ((r - g) >= 16)
        & ((g - b) >= 16)
    )
    # Exclude browser nav header, top-left player HUD, and bottom UI strip
    wood[: int(round(sh * 0.09)), :] = False
    wood[: int(round(sh * 0.18)), : int(round(sw * 0.30))] = False
    wood[int(round(sh * 0.88)) :, :] = False

    dk = max(3, int(round(5.0 * scale)))
    dil = cv2.dilate(wood.astype(np.uint8), np.ones((dk, dk), dtype=np.uint8))
    num_lbl, _lbl, stats, _cents = cv2.connectedComponentsWithStats(dil, connectivity=8)
    min_raw = max(320, int(round(450.0 * scale * scale)))
    candidates: list[tuple[float, str, int, int, int, int]] = []

    for lid in range(1, num_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        raw_p = int(wood[by : by + bh, bx : bx + bw].sum())
        if raw_p < min_raw:
            continue
        if not (int(round(32 * scale)) <= bw <= int(round(145 * scale))):
            continue
        if not (int(round(36 * scale)) <= bh <= int(round(160 * scale))):
            continue
        if (bw / float(max(1, bh))) > 1.45:
            continue
        cx_rel = (bx + bw * 0.5) / float(max(1, sw))
        cy_rel = (by + bh * 0.5) / float(max(1, sh))
        if cx_rel >= 0.68:
            side = "right"
        elif cx_rel <= 0.32:
            side = "left"
        elif cy_rel <= 0.36:
            side = "up"
        elif cy_rel >= 0.64:
            side = "down"
        else:
            continue

        top_w = wood[by : by + max(1, int(bh * 0.55)), bx : bx + bw]
        bot_w = wood[by + int(bh * 0.62) : by + bh, bx : bx + bw]
        top_cols = np.where(top_w.any(axis=0))[0]
        bot_cols = np.where(bot_w.any(axis=0))[0]
        t_span = (int(top_cols[-1] - top_cols[0] + 1)) if len(top_cols) else 0
        b_span = (int(bot_cols[-1] - bot_cols[0] + 1)) if len(bot_cols) else bw
        t_shape_bonus = 5000.0 if (t_span > 0 and b_span <= t_span * 0.65) else 0.0
        side_bonus = 100000.0 if (prefer_side is not None and side == prefer_side) else 0.0
        candidates.append((side_bonus + t_shape_bonus + float(raw_p), side, bx, by, bw, bh))

    if not candidates:
        return None

    _score, side, bx, by, bw, bh = max(candidates, key=lambda item: item[0])
    sign_x0 = sx0 + bx
    sign_y0 = sy0 + by
    sign_x1 = sign_x0 + bw
    sign_y1 = sign_y0 + bh

    idx = int(attempt) % 4
    if side == "right":
        base_x = sx0 + sw - int(round(18 * scale))
        base_y = max(
            sy0 + int(round(sh * 0.40)),
            min(sy0 + int(round(sh * 0.68)), sign_y1 + int(round(110 * scale))),
        )
        jitter_tbl = ((0, 0), (-16, 40), (-8, -32), (-24, 75))
    elif side == "left":
        base_x = sx0 + int(round(18 * scale))
        base_y = max(
            sy0 + int(round(sh * 0.40)),
            min(sy0 + int(round(sh * 0.68)), sign_y1 + int(round(95 * scale))),
        )
        jitter_tbl = ((0, 0), (16, 40), (8, -32), (24, 75))
    elif side == "up":
        base_x = sign_x0 + bw // 2
        base_y = max(sy0 + int(round(sh * 0.16)), sign_y0 - int(round(24 * scale)))
        jitter_tbl = ((0, 0), (-24, 12), (24, 12), (0, -12))
    else:  # "down"
        base_x = sign_x0 + bw // 2
        base_y = min(sy0 + int(round(sh * 0.86)), sign_y1 + int(round(55 * scale)))
        jitter_tbl = ((0, 0), (-24, -12), (24, -12), (0, 20))

    jx, jy = jitter_tbl[idx]
    wx = max(sx0 + int(round(12 * scale)), min(sx0 + sw - int(round(12 * scale)), base_x + int(round(jx * scale))))
    wy = max(sy0 + int(round(90 * scale)), min(sy0 + sh - int(round(24 * scale)), base_y + int(round(jy * scale))))
    return KekkaiSignpostTarget(
        side=side,
        click_point=(offset_x + wx, offset_y + wy),
        box=(offset_x + sign_x0, offset_y + sign_y0, bw, bh),
    )


def _find_centered_wooden_modal(
    frame_bgr: np.ndarray,
) -> tuple[int, int, int, int, float] | None:
    """Locate a centered wooden modal dialog and return (wx, wy, bw, bh, scale) in frame coords."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 180 or fw < 320:
        return None
    sx0, sy0, sw, sh = estimate_kekkai_stage_bounds(frame_bgr)
    scale = sw / STAGE_W_REF
    rx0 = max(0, sx0 + int(round(sw * 0.18)))
    rx1 = min(fw, sx0 + int(round(sw * 0.82)))
    ry0 = max(0, sy0 + int(round(sh * 0.10)))
    ry1 = min(fh, sy0 + int(round(sh * 0.96)))
    if rx1 <= rx0 + 80 or ry1 <= ry0 + 60:
        return None

    roi = frame_bgr[ry0:ry1, rx0:rx1]
    sub = roi[::4, ::4]
    sb = sub[:, :, 0].astype(np.int16)
    sg = sub[:, :, 1].astype(np.int16)
    sr = sub[:, :, 2].astype(np.int16)
    sub_wood = (
        (sr >= 85)
        & (sr <= 185)
        & (sg >= 45)
        & (sg <= 125)
        & (sb >= 8)
        & (sb <= 72)
        & ((sr - sg) >= 22)
        & ((sg - sb) >= 22)
    )
    if int(sub_wood.sum()) < max(120, int(round(200.0 * scale * scale))):
        return None

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    wood = (
        (r >= 85)
        & (r <= 185)
        & (g >= 45)
        & (g <= 125)
        & (b >= 8)
        & (b <= 72)
        & ((r - g) >= 22)
        & ((g - b) >= 22)
    ).astype(np.uint8)
    n_lbl, _lbl, stats, _cents = cv2.connectedComponentsWithStats(wood, connectivity=8)
    best_wood: tuple[int, int, int, int, int] | None = None
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if not (int(round(340 * scale)) <= bw <= int(round(660 * scale))):
            continue
        if not (int(round(140 * scale)) <= bh <= int(round(320 * scale))):
            continue
        if (area / float(max(1, bw * bh))) < 0.55:
            continue
        cx_rel = (rx0 + bx + bw * 0.5 - sx0) / float(max(1, sw))
        if not (0.38 <= cx_rel <= 0.62):
            continue
        if best_wood is None or area > best_wood[4]:
            best_wood = (bx, by, bw, bh, area)
    if best_wood is None:
        return None

    bx, by, bw, bh, _area = best_wood
    return (rx0 + bx, ry0 + by, bw, bh, scale)


def _find_modal_circle_button(
    frame_bgr: np.ndarray,
    wx: int,
    wy: int,
    bw: int,
    bh: int,
    scale: float,
    color: str,
    *,
    x_frac_range: tuple[float, float] = (0.18, 0.82),
) -> tuple[int, int, tuple[int, int, int, int], int] | None:
    """Detect a green checkmark or red X circular button in the bottom band of a wooden modal."""
    fh, fw = frame_bgr.shape[:2]
    gx0 = max(0, wx + int(round(bw * x_frac_range[0])))
    gx1 = min(fw, wx + int(round(bw * x_frac_range[1])))
    gy0 = max(0, wy + int(round(bh * 0.55)))
    gy1 = min(fh, wy + int(round(bh * 1.02)))
    if gx1 <= gx0 + 20 or gy1 <= gy0 + 20:
        return None

    btn_roi = frame_bgr[gy0:gy1, gx0:gx1]
    bb = btn_roi[:, :, 0].astype(np.int16)
    bg = btn_roi[:, :, 1].astype(np.int16)
    br = btn_roi[:, :, 2].astype(np.int16)
    if color == "green":
        mask = ((bg >= 115) & ((bg - br) >= 35) & ((bg - bb) >= 30)).astype(np.uint8) * 255
        max_w = int(round(68 * scale))
        min_raw = max(220, int(round(300.0 * scale * scale)))
    else:
        mask = ((br >= 150) & ((br - bg) >= 60) & ((br - bb) >= 60)).astype(np.uint8) * 255
        max_w = int(round(72 * scale))
        min_raw = max(220, int(round(260.0 * scale * scale)))

    k = max(5, int(round(7.0 * scale)))
    dil = cv2.dilate(mask, np.ones((k, k), dtype=np.uint8))
    ng, _lg, st_g, _cg = cv2.connectedComponentsWithStats(dil, connectivity=8)
    best_btn: tuple[int, int, int, int, int] | None = None
    for lid in range(1, ng):
        tx = int(st_g[lid, cv2.CC_STAT_LEFT])
        ty = int(st_g[lid, cv2.CC_STAT_TOP])
        tw = int(st_g[lid, cv2.CC_STAT_WIDTH])
        th = int(st_g[lid, cv2.CC_STAT_HEIGHT])
        if not (int(round(24 * scale)) <= tw <= max_w):
            continue
        if not (int(round(24 * scale)) <= th <= max_w):
            continue
        aspect = tw / float(max(1, th))
        if not (0.65 <= aspect <= 1.55):
            continue
        raw_px = int((mask[ty : ty + th, tx : tx + tw] > 0).sum())
        if raw_px < min_raw:
            continue
        if best_btn is None or raw_px > best_btn[4]:
            best_btn = (tx, ty, tw, th, raw_px)

    if best_btn is None:
        return None
    tx, ty, tw, th, raw_px = best_btn
    return (
        gx0 + tx + tw // 2,
        gy0 + ty + th // 2,
        (gx0 + tx, gy0 + ty, tw, th),
        raw_px,
    )


def detect_battle_revive_cancel(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, tuple[int, int, int, int]] | None:
    """Detect the red X button on the wooden 'Do you want to revive by using 50 token?' dialog."""
    modal = _find_centered_wooden_modal(frame_bgr)
    if modal is None:
        return None
    wx, wy, bw, bh, scale = modal
    green_btn = _find_modal_circle_button(
        frame_bgr, wx, wy, bw, bh, scale, "green", x_frac_range=(0.18, 0.82)
    )
    red_btn = _find_modal_circle_button(
        frame_bgr, wx, wy, bw, bh, scale, "red", x_frac_range=(0.18, 0.82)
    )
    if green_btn is None or red_btn is None:
        return None
    gcx, gcy, _gbox, _gp = green_btn
    rcx, rcy, (rx, ry, rw, rh), _rp = red_btn
    if abs(rcy - gcy) > int(round(26.0 * scale)):
        return None
    if (rcx - gcx) < int(round(45.0 * scale)):
        return None
    g_rel_x = (gcx - wx) / float(max(1, bw))
    r_rel_x = (rcx - wx) / float(max(1, bw))
    if not (0.20 <= g_rel_x <= 0.52 and 0.48 <= r_rel_x <= 0.82):
        return None
    return (
        offset_x + rcx,
        offset_y + rcy,
        (offset_x + rx, offset_y + ry, rw, rh),
    )


def detect_kekkai_popup_ok(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, tuple[int, int, int, int]] | None:
    """Detect the centered green OK button on single-button wooden Kekkai alerts (never Yes/No Red-X popups)."""
    modal = _find_centered_wooden_modal(frame_bgr)
    if modal is None:
        return None
    wx, wy, bw, bh, scale = modal
    # Safety guard: if a red X button is present anywhere in the bottom band, it's a Yes/No token dialog!
    if (
        _find_modal_circle_button(
            frame_bgr, wx, wy, bw, bh, scale, "red", x_frac_range=(0.18, 0.82)
        )
        is not None
    ):
        return None
    green_btn = _find_modal_circle_button(
        frame_bgr, wx, wy, bw, bh, scale, "green", x_frac_range=(0.30, 0.70)
    )
    if green_btn is None:
        return None
    gcx, gcy, (gx, gy, gw, gh), _gp = green_btn
    return (
        offset_x + gcx,
        offset_y + gcy,
        (offset_x + gx, offset_y + gy, gw, gh),
    )


def _crop_box(frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    x0 = max(0, min(fw - 1, box[0]))
    y0 = max(0, min(fh - 1, box[1]))
    x1 = max(x0 + 1, min(fw, box[2]))
    y1 = max(y0 + 1, min(fh, box[3]))
    return frame_bgr[y0:y1, x0:x1]


def is_seal_history_row_active(frame_bgr: np.ndarray, row_boxes: SealHistoryRowBoxes) -> bool:
    """Return True if history_k displays visible greenNotice & yellowNotice badges (and submitted runes on cream scroll)."""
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

    if green_frac < 0.14 or yellow_frac < 0.14:
        return False

    if row_boxes.rune_slots_box is not None:
        slot_crop = _crop_box(frame_bgr, row_boxes.rune_slots_box)
        if slot_crop.size == 0:
            return False
        upper = slot_crop[: max(1, int(round(slot_crop.shape[0] * 0.72))), :]
        if float((~_is_seal_cream_mask(upper)).mean()) < 0.09:
            return False

    return True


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
            Path(r"C:\Windows\Fonts\timesbd.ttf"),
            Path(r"C:\Windows\Fonts\georgiab.ttf"),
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
    """Segment the centered integer glyph (black-in-white-halo, white, or dark) inside a notice badge."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 8:
        return None

    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    yy, xx = np.ogrid[:h, :w]

    rad_core = min(h, w) * 0.5 * 0.74
    core_disk = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad_core * rad_core)
    b_ch = crop_bgr[:, :, 0].astype(np.int16)
    g_ch = crop_bgr[:, :, 1].astype(np.int16)
    r_ch = crop_bgr[:, :, 2].astype(np.int16)
    mn = np.minimum(np.minimum(b_ch, g_ch), r_ch)
    mx = np.maximum(np.maximum(b_ch, g_ch), r_ch)

    # 1. Priority 1: Live Ninja Saga badge (neutral black digit stroke surrounded by white glow halo)
    if core_disk.any():
        white_halo_seed = (mn >= 165) & ((mx - mn) <= 55) & core_disk
        if int(white_halo_seed.sum()) >= 15:
            halo = cv2.dilate(white_halo_seed.astype(np.uint8) * 255, np.ones((7, 7), dtype=np.uint8)) > 0
            fg_halo = ((mx <= 95) & ((mx - mn) <= 45) & halo & core_disk).astype(np.uint8) * 255
            nl_h, lbl_h, st_h, cent_h = cv2.connectedComponentsWithStats(fg_halo, connectivity=8)
            min_h_area = max(6, int(round((h * w) * 0.005)))
            clean_halo = np.zeros_like(fg_halo)
            for lid in range(1, nl_h):
                if int(st_h[lid, cv2.CC_STAT_AREA]) >= min_h_area and (h * 0.18 <= float(cent_h[lid][1]) <= h * 0.88):
                    clean_halo[lbl_h == lid] = 255
            norm_halo = _normalize_glyph_mask(clean_halo)
            if norm_halo is not None:
                return norm_halo

    # 2. Priority 2: Solid white glyph without dark core (e.g. synthetic white-on-orb renders)
    rad_w = min(h, w) * 0.5 * 0.78
    white_disk = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad_w * rad_w)
    if white_disk.any():
        wf = ((mn >= 175) & ((mx - mn) <= 45) & white_disk).astype(np.uint8) * 255
        nl_w, lbl_w, st_w, cent_w = cv2.connectedComponentsWithStats(wf, connectivity=8)
        min_w_area = max(10, int(round((h * w) * 0.01)))
        best_lid = -1
        best_a = 0
        for lid in range(1, nl_w):
            area = int(st_w[lid, cv2.CC_STAT_AREA])
            cy_c = float(cent_w[lid][1])
            if area >= min_w_area and (h * 0.26 <= cy_c <= h * 0.86):
                if area > best_a:
                    best_a = area
                    best_lid = lid
        if best_lid > 0:
            clean_w = np.zeros_like(wf)
            clean_w[lbl_w == best_lid] = 255
            norm_w = _normalize_glyph_mask(clean_w)
            if norm_w is not None:
                return norm_w

    # 3. Priority 3: Dark centered integer glyph on flat/bright circle
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    inner_disk = core_disk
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
    solved_at: float = 0.0
    retry_submit_count: int = 0
    needs_clear: bool = False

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
        self.solved_at = 0.0
        self.retry_submit_count = 0
        self.needs_clear = False

    def mark_popup_dismissed(self, now: float) -> None:
        """Preserve Mastermind state across an interruption popup and Clear stale runes next."""
        self.last_board_seen_at = now
        self.pending_clicks.clear()
        self.needs_clear = True
        if self.waiting_for_row is not None:
            self.wait_started_at = now

    def _enqueue_guess(self, guess: tuple[int, ...], board: KekkaiSealBoard, *, clear_first: bool = False) -> None:
        self.pending_clicks.clear()
        if clear_first:
            self.pending_clicks.append(
                ("click_clear", board.clear_center, "bersihkan rune segel (Clear)", 0.16)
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
                0.65,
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
            if self.solved_at > 0.0 and (now - self.solved_at) >= 3.5:
                self.solved = False
                self.solved_at = 0.0
                tried = set(self.history_guesses)
                remaining = [c for c in self.candidates if c not in tried]
                if not remaining:
                    remaining = [c for c in self.universe if c not in tried]
                if not remaining:
                    remaining = list(self.universe)
                self.candidates = remaining
                next_guess = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=False)
                self.waiting_for_row = completed_rows
                self._enqueue_guess(next_guess, board, clear_first=True)
                return self._pop_next_click(now)
            return SealSolverAction(
                kind="wait_unlock",
                click_point=None,
                description="Segel Kekkai terbuka! Menunggu animasi selesai...",
                wait_seconds=0.25,
            )

        if self.pending_clicks:
            return self._pop_next_click(now)

        if self.needs_clear:
            self.needs_clear = False
            if self.waiting_for_row is not None and completed_rows <= self.waiting_for_row:
                if len(self.history_guesses) > completed_rows:
                    prev_g = self.history_guesses.pop()
                    self._enqueue_guess(prev_g, board, clear_first=True)
                    return self._pop_next_click(now)
            self.last_click_at = now
            return SealSolverAction(
                kind="click_clear",
                click_point=board.clear_center,
                description="bersihkan rune segel setelah popup peringatan (Clear)",
                wait_seconds=0.20,
            )

        if self.waiting_for_row is not None:
            if completed_rows <= self.waiting_for_row:
                if (now - self.wait_started_at) < 1.8:
                    return SealSolverAction(
                        kind="wait_feedback",
                        click_point=None,
                        description="Menunggu hasil cek Segel Kekkai...",
                        wait_seconds=0.10,
                    )
                # Timeout waiting for row feedback: auto-recover safely
                if completed_rows == 0 and self.level == 3 and (
                    board.detected_level == 5 or (self.retry_submit_count >= 2 and (now - self.wait_started_at) >= 2.2)
                ):
                    # 3 runes confirmed not to submit -> seal actually requires 5 runes!
                    self.level = 5
                    self.universe = generate_seal_universe(5, self.choose)
                    self.candidates = list(self.universe)
                    self.history_guesses.clear()
                    self.recorded_feedback.clear()
                    first_5 = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=True)
                    self.waiting_for_row = 0
                    self.retry_submit_count = 0
                    self._enqueue_guess(first_5, board, clear_first=True)
                    return self._pop_next_click(now)

                self.retry_submit_count += 1
                self.wait_started_at = now
                if self.retry_submit_count <= 2:
                    return SealSolverAction(
                        kind="click_submit",
                        click_point=board.seal_submit_center,
                        description="klik ulang Segel Tengah (retry submit)",
                        wait_seconds=0.45,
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

            if self.wait_started_at > 0.0 and (now - self.wait_started_at) < 1.35:
                return SealSolverAction(
                    kind="wait_feedback",
                    click_point=None,
                    description="Menunggu animasi Segel Kekkai selesai...",
                    wait_seconds=0.35,
                )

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
                self.solved_at = now
                return SealSolverAction(
                    kind="wait_unlock",
                    click_point=None,
                    description=f"Segel Kekkai terbuka ({g_cnt} hijau)! Menunggu animasi...",
                    wait_seconds=0.25,
                )

            self.candidates = next_cands
            next_guess = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=False)
            self.waiting_for_row = completed_rows
            self._enqueue_guess(next_guess, board, clear_first=True)
            return self._pop_next_click(now)

        # Fresh Seal board detected -> initialize level & submit first optimal guess
        self.level = max(2, min(5, int(board.detected_level)))
        self.universe = generate_seal_universe(self.level, self.choose)
        self.candidates = list(self.universe)
        first_guess = choose_optimal_seal_guess(self.candidates, self.universe, is_first_guess=True)
        self.waiting_for_row = completed_rows
        self._enqueue_guess(first_guess, board, clear_first=False)
        return self._pop_next_click(now)
