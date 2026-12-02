"""Pure-OpenCV Wolf Defense & Christmas Whack-a-Santa Minigame Solvers (Thanksgiving & Christmas 2026)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from bot.village_popups import estimate_village_canvas_bounds


@dataclass(frozen=True)
class TargetSolverAction:
    """Single action produced by TargetMinigameSolver for an active frame."""

    kind: str  # "shoot_wolf" | "whack_santa" | "wait_wave" | "click_stage_clear_ok" | "click_mission_fail_ok" | "click_rewards_get_ok" | "click_mission_success" | "click_turkey_enter" | "click_xmas_package_back"
    click_point: tuple[int, int] | None
    description: str
    wait_seconds: float = 0.0
    extra_click_points: tuple[tuple[int, int], ...] = ()


def _resolve_stage_rect(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    fh, fw = frame_bgr.shape[:2]
    if stage_rect is not None and len(stage_rect) == 4:
        sx, sy, sw, sh = (int(v) for v in stage_rect)
    else:
        sx, sy, sw, sh = estimate_village_canvas_bounds(frame_bgr)
    sx = max(0, min(fw - 1, sx))
    sy = max(0, min(fh - 1, sy))
    sw = max(1, min(fw - sx, sw))
    sh = max(1, min(fh - sy, sh))
    return sx, sy, sw, sh


def is_wolf_defense_arena(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True when the Thanksgiving 2026 Turkey Wolf-Defense arena is active."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return False
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return False
    st = frame_bgr[sy : sy + sh, sx : sx + sw]

    sky = st[int(sh * 0.01) : int(sh * 0.14), int(sw * 0.35) : int(sw * 0.95)]
    if sky.size == 0:
        return False
    sb = sky[:, :, 0].astype(np.int16)
    sg = sky[:, :, 1].astype(np.int16)
    sr = sky[:, :, 2].astype(np.int16)
    sky_r = float(((sb >= 145) & (sg >= 125) & (sb - sr >= 25)).mean())
    if sky_r < 0.25:
        return False

    road = st[int(sh * 0.28) : int(sh * 0.74), int(sw * 0.30) : int(sw * 0.70)]
    if road.size == 0:
        return False
    rb = road[:, :, 0].astype(np.int16)
    rg = road[:, :, 1].astype(np.int16)
    rr = road[:, :, 2].astype(np.int16)
    road_r = float(((rr >= 175) & (rg >= 135) & (rb >= 80) & (rr - rb >= 35) & (rg - rb >= 15)).mean())
    if road_r < 0.35:
        return False

    gl = st[int(sh * 0.48) : int(sh * 0.90), int(sw * 0.02) : int(sw * 0.22)]
    gr = st[int(sh * 0.48) : int(sh * 0.90), int(sw * 0.78) : int(sw * 0.98)]
    if gl.size == 0 or gr.size == 0:
        return False

    def _grass_ratio(patch: np.ndarray) -> float:
        pb = patch[:, :, 0].astype(np.int16)
        pg = patch[:, :, 1].astype(np.int16)
        pr = patch[:, :, 2].astype(np.int16)
        return float(((pg >= 90) & (pg - pr >= 12) & (pg - pb >= 22)).mean())

    grass_r = 0.5 * (_grass_ratio(gl) + _grass_ratio(gr))
    return grass_r >= 0.25


def detect_wolf_stage_clear_ok(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int] | None:
    """Detect the 'Stage Clear — Congratulations! [OK]' modal between minigame stages."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]

    sky = st[int(sh * 0.01) : int(sh * 0.16), int(sw * 0.40) : int(sw * 0.95)]
    stmp = st[int(sh * 0.16) : int(sh * 0.52), int(sw * 0.10) : int(sw * 0.40)]
    if sky.size == 0 or stmp.size == 0:
        return None

    if float(sky.mean()) > 115.0:
        return None

    sb = stmp[:, :, 0].astype(np.int16)
    sg = stmp[:, :, 1].astype(np.int16)
    sr = stmp[:, :, 2].astype(np.int16)
    red_r = float(((sr >= 135) & (sr - sg >= 55) & (sr - sb >= 55)).mean())
    white_r = float(((sr >= 215) & (sg >= 215) & (sb >= 215)).mean())
    if red_r < 0.06 or white_r < 0.06:
        return None

    ry0, ry1 = int(sh * 0.44), int(sh * 0.66)
    rx0, rx1 = int(sw * 0.34), int(sw * 0.68)
    btn_roi = st[ry0:ry1, rx0:rx1]
    if btn_roi.size == 0:
        return None

    bb = btn_roi[:, :, 0].astype(np.int16)
    bg = btn_roi[:, :, 1].astype(np.int16)
    br = btn_roi[:, :, 2].astype(np.int16)
    gmask = ((bg >= 120) & (bg - br >= 40) & (bg - bb >= 45)).astype(np.uint8) * 255
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(gmask, connectivity=8)
    best: tuple[int, int, int] | None = None
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        fill = float(area) / float(max(1, bw * bh))
        if (
            0.10 <= (bw / float(sw)) <= 0.30
            and 0.022 <= (bh / float(sh)) <= 0.11
            and fill >= 0.45
        ):
            if best is None or area > best[0]:
                best = (
                    area,
                    int(offset_x) + sx + rx0 + bx + bw // 2,
                    int(offset_y) + sy + ry0 + by + bh // 2,
                )
    return (best[1], best[2]) if best is not None else None


def detect_target_mission_fail_ok(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int] | None:
    """Detect the 'Mission Fail — Sorry, try again next time! [OK]' modal."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)

    top_hud = hsv[: int(sh * 0.18), :, 2]
    if top_hud.size == 0 or float(np.mean(top_hud)) > 115.0:
        return None

    st_r = hsv[int(sh * 0.24) : int(sh * 0.62), int(sw * 0.10) : int(sw * 0.38)]
    if st_r.size == 0:
        return None
    st_blue = float(
        np.mean(
            (st_r[:, :, 0] >= 96)
            & (st_r[:, :, 0] <= 122)
            & (st_r[:, :, 1] >= 50)
            & (st_r[:, :, 2] >= 60)
            & (st_r[:, :, 2] <= 180)
        )
    )
    st_white = float(np.mean((st_r[:, :, 1] <= 45) & (st_r[:, :, 2] >= 205)))
    if st_blue < 0.07 or st_white < 0.07:
        return None

    tan = hsv[int(sh * 0.50) : int(sh * 0.64), int(sw * 0.34) : int(sw * 0.82)]
    if tan.size == 0:
        return None
    tan_r = float(
        np.mean(
            (tan[:, :, 0] >= 10)
            & (tan[:, :, 0] <= 24)
            & (tan[:, :, 1] >= 60)
            & (tan[:, :, 1] <= 165)
            & (tan[:, :, 2] >= 115)
            & (tan[:, :, 2] <= 215)
        )
    )
    if tan_r < 0.32:
        return None

    ry0, ry1 = int(sh * 0.58), int(sh * 0.80)
    rx0, rx1 = int(sw * 0.36), int(sw * 0.68)
    ok_h = hsv[ry0:ry1, rx0:rx1]
    if ok_h.size == 0:
        return None
    rmask = (
        (((ok_h[:, :, 0] <= 14) | (ok_h[:, :, 0] >= 170)) & (ok_h[:, :, 1] >= 130) & (ok_h[:, :, 2] >= 90)).astype(
            np.uint8
        )
        * 255
    )
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(rmask, connectivity=8)
    best: tuple[int, int, int] | None = None
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        fill = float(area) / float(max(1, bw * bh))
        if (
            0.10 <= (bw / float(sw)) <= 0.30
            and 0.03 <= (bh / float(sh)) <= 0.13
            and fill >= 0.40
        ):
            if best is None or area > best[0]:
                best = (
                    area,
                    int(offset_x) + sx + rx0 + bx + bw // 2,
                    int(offset_y) + sy + ry0 + by + bh // 2,
                )
    return (best[1], best[2]) if best is not None else None


def detect_turkey_lobby_enter(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int] | None:
    """Detect the Thanksgiving 2026 Mini Game lobby 'Enter (-1 Bullet)' button when bullets > 0."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)

    r1 = hsv[int(sh * 0.22) : int(sh * 0.48), int(sw * 0.62) : int(sw * 0.84)]
    if r1.size == 0:
        return None
    shooter_oy = float(np.mean((r1[:, :, 0] >= 10) & (r1[:, :, 0] <= 35) & (r1[:, :, 1] >= 150) & (r1[:, :, 2] >= 150)))
    if shooter_oy < 0.25:
        return None

    r3 = hsv[int(sh * 0.09) : int(sh * 0.21), int(sw * 0.12) : int(sw * 0.46)]
    if r3.size == 0:
        return None
    gold_bul = float(np.mean((r3[:, :, 0] >= 16) & (r3[:, :, 0] <= 34) & (r3[:, :, 1] >= 90) & (r3[:, :, 2] >= 140)))
    if gold_bul < 0.04:
        return None

    r4 = hsv[int(sh * 0.48) : int(sh * 0.74), int(sw * 0.50) : int(sw * 0.96)]
    if r4.size == 0:
        return None
    rew_warm = float(np.mean((r4[:, :, 0] >= 12) & (r4[:, :, 0] <= 32) & (r4[:, :, 1] >= 60) & (r4[:, :, 2] >= 120)))
    if rew_warm < 0.20:
        return None

    ry0, ry1 = int(sh * 0.70), int(sh * 0.88)
    rx0, rx1 = int(sw * 0.56), int(sw * 0.95)
    r2 = hsv[ry0:ry1, rx0:rx1]
    if r2.size == 0:
        return None
    gmask = ((r2[:, :, 0] >= 42) & (r2[:, :, 0] <= 82) & (r2[:, :, 1] >= 130) & (r2[:, :, 2] >= 90)).astype(np.uint8) * 255
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(gmask, connectivity=8)
    best: tuple[int, int, int] | None = None
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        fill = float(area) / float(max(1, bw * bh))
        if (
            0.16 <= (bw / float(sw)) <= 0.42
            and 0.04 <= (bh / float(sh)) <= 0.15
            and fill >= 0.45
        ):
            if best is None or area > best[0]:
                best = (
                    area,
                    int(offset_x) + sx + rx0 + bx + bw // 2,
                    int(offset_y) + sy + ry0 + by + bh // 2,
                )
    return (best[1], best[2]) if best is not None else None


def detect_christmas_package_back(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int] | None:
    """Detect an accidentally opened Christmas Package shop popup and return its top-right Back button."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)

    lblue = hsv[int(sh * 0.50) : int(sh * 0.78), int(sw * 0.11) : int(sw * 0.48)]
    rgold = hsv[int(sh * 0.50) : int(sh * 0.78), int(sw * 0.54) : int(sw * 0.90)]
    if lblue.size == 0 or rgold.size == 0:
        return None
    lb_r = float(np.mean((lblue[:, :, 0] >= 95) & (lblue[:, :, 0] <= 116) & (lblue[:, :, 1] >= 70) & (lblue[:, :, 2] >= 160)))
    rg_r = float(np.mean((rgold[:, :, 0] >= 14) & (rgold[:, :, 0] <= 28) & (rgold[:, :, 1] >= 90) & (rgold[:, :, 2] >= 140)))
    if lb_r < 0.35 or rg_r < 0.30:
        return None

    ry0, ry1 = int(sh * 0.05), int(sh * 0.22)
    rx0, rx1 = int(sw * 0.85), int(sw * 0.995)
    pb = hsv[ry0:ry1, rx0:rx1]
    if pb.size == 0:
        return None
    pmask = (pb[:, :, 0] >= 150) & (pb[:, :, 0] <= 175) & (pb[:, :, 1] >= 80) & (pb[:, :, 2] >= 120)
    if float(np.mean(pmask)) < 0.05:
        return None
    ys, xs = np.where(pmask)
    return (
        int(offset_x) + sx + rx0 + int(round(float(xs.mean()))),
        int(offset_y) + sy + ry0 + int(round(float(ys.mean()))),
    )


def detect_target_rewards_get_ok(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int] | None:
    """Detect the golden starburst 'Rewards Get [OK]' popup shown upon returning from minigames."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    if detect_wolf_stage_clear_ok(frame_bgr, stage_rect=stage_rect) is not None:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)

    ry0, ry1 = int(sh * 0.45), int(sh * 0.92)
    rx0, rx1 = int(sw * 0.22), int(sw * 0.78)
    roi_h = hsv[ry0:ry1, rx0:rx1]
    if roi_h.size == 0:
        return None
    gmask = ((roi_h[:, :, 0] >= 42) & (roi_h[:, :, 0] <= 82) & (roi_h[:, :, 1] >= 130) & (roi_h[:, :, 2] >= 80)).astype(
        np.uint8
    ) * 255
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(gmask, connectivity=8)

    best: tuple[int, int, int] | None = None
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if bw < 60 or bh < 14:
            continue
        aspect = float(bw) / float(max(1, bh))
        fill = float(area) / float(max(1, bw * bh))
        cx_st = rx0 + bx + bw // 2
        cy_st = ry0 + by + bh // 2
        if not (0.36 <= (cx_st / float(sw)) <= 0.64):
            continue
        if not (0.12 <= (bw / float(sw)) <= 0.46 and 0.025 <= (bh / float(sh)) <= 0.15):
            continue
        if not (2.8 <= aspect <= 7.0 and fill >= 0.65):
            continue

        btn_sub = roi_h[
            by + int(bh * 0.18) : by + int(bh * 0.84),
            bx + int(bw * 0.30) : bx + int(bw * 0.70),
        ]
        if btn_sub.size == 0:
            continue
        ok_white = float(np.mean((btn_sub[:, :, 1] <= 55) & (btn_sub[:, :, 2] >= 195)))
        if ok_white < 0.03:
            continue

        btn_top = ry0 + by
        mx0 = max(0, cx_st - int(round(bw * 1.50)))
        mx1 = min(sw, cx_st + int(round(bw * 1.50)))
        my0 = max(0, btn_top - int(round(bh * 7.6)))
        my1 = min(sh, btn_top + int(round(bh * 2.2)))
        if (mx1 - mx0) < bw * 2 or (my1 - my0) < bh * 5:
            continue

        flank_y0 = max(my0, btn_top - int(round(bh * 5.2)))
        left_flank = hsv[flank_y0:btn_top, mx0 : max(mx0 + 1, cx_st - int(round(bw * 0.44)))]
        right_flank = hsv[flank_y0:btn_top, min(mx1 - 1, cx_st + int(round(bw * 0.44))) : mx1]
        if left_flank.size == 0 or right_flank.size == 0:
            continue

        def _starburst_cream_ratio(patch: np.ndarray) -> float:
            return float(
                np.mean(
                    (patch[:, :, 0] >= 14)
                    & (patch[:, :, 0] <= 38)
                    & (patch[:, :, 1] >= 20)
                    & (patch[:, :, 1] <= 150)
                    & (patch[:, :, 2] >= 170)
                )
            )

        if _starburst_cream_ratio(left_flank) < 0.30 or _starburst_cream_ratio(right_flank) < 0.30:
            continue

        modal_h = hsv[my0:my1, mx0:mx1]
        rich_gold = float(
            np.mean((modal_h[:, :, 0] >= 15) & (modal_h[:, :, 0] <= 34) & (modal_h[:, :, 1] >= 140) & (modal_h[:, :, 2] >= 145))
        )
        if rich_gold < 0.055:
            continue

        slot_y0 = flank_y0
        slot_y1 = max(slot_y0 + 4, btn_top - int(round(bh * 1.0)))
        slot_x0 = max(mx0, cx_st - int(round(bw * 0.90)))
        slot_x1 = min(mx1, cx_st + int(round(bw * 0.90)))
        slot_h = hsv[slot_y0:slot_y1, slot_x0:slot_x1]
        if slot_h.size == 0:
            continue
        slot_blue = float(
            np.mean((slot_h[:, :, 0] >= 92) & (slot_h[:, :, 0] <= 122) & (slot_h[:, :, 1] >= 55) & (slot_h[:, :, 2] >= 65))
        )
        if slot_blue < 0.02:
            continue

        if best is None or area > best[0]:
            best = (area, int(offset_x) + sx + cx_st, int(offset_y) + sy + cy_st)

    return (best[1], best[2]) if best is not None else None


def detect_wolf_targets(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Find running wolf targets sorted closest-to-turkey first (largest bottom y)."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return []
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    scale = sw / 960.0
    rx0 = sx + int(sw * 0.14)
    ry0 = sy + int(sh * 0.20)
    rx1 = sx + int(sw * 0.88)
    ry1 = sy + int(sh * 0.77)
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return []

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    wolf_mask = ((mx >= 20) & (mx <= 155) & ((mx - mn) <= 32)).astype(np.uint8) * 255

    # Exclude static Turkey guard zone at bottom-center
    ty0 = max(0, int(sh * 0.70) - int(sh * 0.20))
    tx0 = max(0, int(sw * 0.40) - int(sw * 0.14))
    tx1 = min(roi.shape[1], int(sw * 0.64) - int(sw * 0.14))
    if tx1 > tx0 and ty0 < roi.shape[0]:
        wolf_mask[ty0:, tx0:tx1] = 0

    k = max(7, int(round(9.0 * scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(wolf_mask, cv2.MORPH_CLOSE, kernel)
    n_lbl, _lbls, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=8)

    min_area = max(420, int(round(520.0 * scale * scale)))
    min_w = max(16, int(round(20.0 * scale)))
    min_h = max(24, int(round(28.0 * scale)))
    max_w = max(80, int(sw * 0.35))
    max_h = max(120, int(sh * 0.50))
    ranked: list[tuple[int, int, int, tuple[int, int, int, int]]] = []
    for lid in range(1, n_lbl):
        x = int(stats[lid, cv2.CC_STAT_LEFT])
        y = int(stats[lid, cv2.CC_STAT_TOP])
        w = int(stats[lid, cv2.CC_STAT_WIDTH])
        h = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < min_area or w < min_w or h < min_h or w > max_w or h > max_h:
            continue
        fill = float(area) / float(max(1, w * h))
        if fill < 0.32:
            continue
        sub = roi[y : y + h, x : x + w]
        white_r = float(((sub[:, :, 0] >= 210) & (sub[:, :, 1] >= 210) & (sub[:, :, 2] >= 210)).mean())
        # Ignore hollow white crosshair cursor ring
        if white_r >= 0.08 and fill < 0.42:
            continue
        cx = int(offset_x) + rx0 + int(round(cents[lid][0]))
        cy = int(offset_y) + ry0 + int(round(cents[lid][1]))
        box = (int(offset_x) + rx0 + x, int(offset_y) + ry0 + y, w, h)
        ranked.append((y + h, cx, cy, box))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [(cx, cy, box) for _bottom_y, cx, cy, box in ranked]


def is_christmas_santa_arena(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True when the Christmas 2026 Whack-a-Santa snowy minigame arena is active."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return False
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return False
    st = frame_bgr[sy : sy + sh, sx : sx + sw]
    hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)

    # 1. Lower snowfield (y=0.22..0.92): white/pale-blue snow
    snow_hsv = hsv[int(sh * 0.22) : int(sh * 0.92), :]
    if snow_hsv.size == 0:
        return False
    snow_r = float(((snow_hsv[:, :, 2] >= 215) & (snow_hsv[:, :, 1] <= 55)).mean())
    if snow_r < 0.58:
        return False

    # 2. Top-right wooden cabin (x=0.55..0.76, y=0.05..0.36)
    cab = st[int(sh * 0.05) : int(sh * 0.36), int(sw * 0.55) : int(sw * 0.76)]
    if cab.size == 0:
        return False
    cb = cab[:, :, 0].astype(np.int16)
    cg = cab[:, :, 1].astype(np.int16)
    cr = cab[:, :, 2].astype(np.int16)
    cab_r = float(((cr >= 85) & (cg >= 40) & (cb <= 95) & ((cr - cb) >= 30)).mean())
    if cab_r < 0.05:
        return False

    # 3. Dark-green pine edge trees on left or right (y=0.02..0.55)
    p_l = st[int(sh * 0.02) : int(sh * 0.55), 0 : int(sw * 0.16)]
    p_r = st[int(sh * 0.02) : int(sh * 0.55), int(sw * 0.80) : sw]

    def _pine_ratio(patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        pb = patch[:, :, 0].astype(np.int16)
        pg = patch[:, :, 1].astype(np.int16)
        pr = patch[:, :, 2].astype(np.int16)
        return float(((pg >= 35) & ((pg - pr) >= 10) & ((pg - pb) >= 8)).mean())

    if max(_pine_ratio(p_l), _pine_ratio(p_r)) < 0.06:
        return False

    # 4. Top-left dark-blue [Buy] box (x=0.18..0.34, y=0.03..0.18)
    buy = st[int(sh * 0.03) : int(sh * 0.18), int(sw * 0.18) : int(sw * 0.34)]
    if buy.size == 0:
        return False
    bb = buy[:, :, 0].astype(np.int16)
    br = buy[:, :, 2].astype(np.int16)
    buy_r = float(((bb >= 75) & ((bb - br) >= 15)).mean())
    return buy_r >= 0.10


def is_target_minigame_arena(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True when either Turkey Wolf-Defense or Christmas Santa arena is active."""
    return is_wolf_defense_arena(frame_bgr, stage_rect=stage_rect) or is_christmas_santa_arena(
        frame_bgr,
        stage_rect=stage_rect,
    )


def detect_purple_santa_targets(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Find Evil Purple Santa targets (excluding Good Red Santa & static pink gift box)."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return []
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return []

    scale = sw / 960.0
    rx0 = sx + int(sw * 0.03)
    ry0 = sy + int(sh * 0.18)
    rx1 = sx + int(sw * 0.95)
    ry1 = sy + int(sh * 0.94)
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return []

    rhsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pmask = (
        (rhsv[:, :, 0] >= 118)
        & (rhsv[:, :, 0] <= 152)
        & (rhsv[:, :, 1] >= 48)
        & (rhsv[:, :, 2] >= 65)
    ).astype(np.uint8) * 255

    # Mask out top-left heart/Buy HUD corner inside ROI
    hud_x = max(0, int(sw * 0.34) - int(sw * 0.03))
    hud_y = max(0, int(sh * 0.21) - int(sh * 0.18))
    if hud_x > 0 and hud_y > 0:
        pmask[:hud_y, :hud_x] = 0

    k = max(9, int(round(17.0 * scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(pmask, cv2.MORPH_CLOSE, kernel)
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(closed, connectivity=8)

    min_raw = max(280, int(round(420.0 * scale * scale)))
    min_w, max_w = int(30 * scale), int(240 * scale)
    min_h, max_h = int(20 * scale), int(240 * scale)
    ranked: list[tuple[int, int, int, tuple[int, int, int, int]]] = []
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        raw_p = int((pmask[by : by + bh, bx : bx + bw] > 0).sum())
        if raw_p < min_raw:
            continue
        sub_h = rhsv[by : by + bh, bx : bx + bw]
        raw_red = int(
            (((sub_h[:, :, 0] <= 10) | (sub_h[:, :, 0] >= 170)) & (sub_h[:, :, 1] >= 120) & (sub_h[:, :, 2] >= 90)).sum()
        )
        if raw_red > raw_p * 0.8:
            continue
        cx = int(offset_x) + rx0 + bx + bw // 2
        cy = int(offset_y) + ry0 + by + int(round(bh * 0.45))
        box = (int(offset_x) + rx0 + bx, int(offset_y) + ry0 + by, bw, bh)
        ranked.append((raw_p, cx, cy, box))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [(cx, cy, box) for _raw_p, cx, cy, box in ranked]


detect_target_stage_clear_ok = detect_wolf_stage_clear_ok


def detect_target_mission_success_scroll(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int] | None:
    """Detect the centered dimmed post-minigame 'Mission Success!' parchment scroll."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]

    top = st[int(sh * 0.01) : int(sh * 0.12), int(sw * 0.35) : int(sw * 0.85)]
    lpatch = st[int(sh * 0.25) : int(sh * 0.54), int(sw * 0.20) : int(sw * 0.35)]
    parch = st[int(sh * 0.24) : int(sh * 0.68), int(sw * 0.20) : int(sw * 0.80)]
    seal = st[int(sh * 0.22) : int(sh * 0.56), int(sw * 0.36) : int(sw * 0.64)]
    msg = st[int(sh * 0.56) : int(sh * 0.72), int(sw * 0.24) : int(sw * 0.76)]
    if top.size == 0 or lpatch.size == 0 or parch.size == 0 or seal.size == 0 or msg.size == 0:
        return None

    if float(top.mean()) > 95.0:
        return None
    if detect_wolf_stage_clear_ok(frame_bgr, stage_rect=stage_rect) is not None:
        return None

    lpb = lpatch[:, :, 0].astype(np.int16)
    lpg = lpatch[:, :, 1].astype(np.int16)
    lpr = lpatch[:, :, 2].astype(np.int16)
    warm_lp = float(((lpr >= 95) & (lpg >= 90) & (lpb >= 55) & (np.abs(lpr - lpg) <= 24) & ((lpr - lpb) >= 18)).mean())
    if warm_lp < 0.65:
        return None

    pb = parch[:, :, 0].astype(np.int16)
    pg = parch[:, :, 1].astype(np.int16)
    pr = parch[:, :, 2].astype(np.int16)
    warm_r = float(((pr >= 100) & (pg >= 92) & (pb >= 60) & ((pr - pb) >= 16)).mean())
    if warm_r < 0.35:
        return None

    sb = seal[:, :, 0].astype(np.int16)
    sg = seal[:, :, 1].astype(np.int16)
    sr = seal[:, :, 2].astype(np.int16)
    red_r = float(((sr >= 125) & ((sr - sg) >= 45) & ((sr - sb) >= 45)).mean())
    if red_r < 0.05:
        return None

    mb = msg[:, :, 0].astype(np.int16)
    mg = msg[:, :, 1].astype(np.int16)
    mr = msg[:, :, 2].astype(np.int16)
    green_r = float(((mg >= 95) & ((mg - mr) >= 25) & ((mg - mb) >= 25)).mean())
    if green_r < 0.03:
        return None

    return (
        int(offset_x) + sx + int(round(sw * 0.50)),
        int(offset_y) + sy + int(round(sh * 0.52)),
    )


class TargetMinigameSolver:
    """Pure-vision solver for Turkey Wolf-Defense & Christmas Whack-a-Santa minigames."""

    def __init__(self) -> None:
        self.last_arena_seen_at: float = 0.0
        self.last_click_at: float = 0.0
        self.last_click_pt: tuple[int, int] | None = None
        self.shots_fired: int = 0
        self.active_mode: str = ""
        self._prev_wolves: list[tuple[int, int]] = []
        self._prev_wolves_at: float = 0.0

    def reset(self) -> None:
        self.last_arena_seen_at = 0.0
        self.last_click_at = 0.0
        self.last_click_pt = None
        self.shots_fired = 0
        self.active_mode = ""
        self._prev_wolves = []
        self._prev_wolves_at = 0.0

    def is_in_active_arena(self, now: float, window_seconds: float = 8.0) -> bool:
        """Return True while the runner was recently inside an active minigame arena."""
        return self.last_arena_seen_at > 0.0 and (float(now) - self.last_arena_seen_at) <= float(window_seconds)

    def _predict_wolf_lead(
        self,
        cx: int,
        cy: int,
        box: tuple[int, int, int, int],
        *,
        now: float,
        min_x: int,
        max_x: int,
        min_y: int,
        max_y: int,
        turkey_x: int,
    ) -> tuple[int, int]:
        """Predict wolf front/chest position along its motion vector toward the turkey."""
        _bx, _by, _bw, bh = box
        lead_dx = int(round((turkey_x - cx) * 0.06))
        lead_dy = max(12, int(round(bh * 0.22)))
        dt = now - self._prev_wolves_at
        if self._prev_wolves and 0.04 <= dt <= 0.85:
            best_prev: tuple[float, int, int] | None = None
            for px, py in self._prev_wolves:
                dy = cy - py
                dist = ((cx - px) ** 2 + dy ** 2) ** 0.5
                if dist <= 145.0 and dy >= -15 and (best_prev is None or dist < best_prev[0]):
                    best_prev = (dist, px, py)
            if best_prev is not None:
                _d, px, py = best_prev
                lead_dx = max(-45, min(45, int(round((cx - px) * 0.45))))
                lead_dy = max(10, min(65, int(round(max(float(bh) * 0.16, (cy - py) * 0.50)))))
        lx = max(min_x, min(max_x, cx + lead_dx))
        ly = max(min_y, min(max_y, cy + lead_dy))
        return (lx, ly)

    def step(
        self,
        frame_bgr: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        stage_rect: tuple[int, int, int, int] | None = None,
    ) -> TargetSolverAction | None:
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
            return None

        if is_wolf_defense_arena(frame_bgr, stage_rect=stage_rect):
            self.last_arena_seen_at = now
            self.active_mode = "wolf_defense"
            sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
            wolves = detect_wolf_targets(
                frame_bgr,
                stage_rect=stage_rect,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if wolves:
                cx, cy, box = wolves[0]
                if (
                    len(wolves) == 1
                    and self.last_click_pt is not None
                    and abs(cx - self.last_click_pt[0]) <= 22
                    and abs(cy - self.last_click_pt[1]) <= 22
                    and (now - self.last_click_at) < 0.035
                ):
                    return TargetSolverAction(
                        kind="wait_wave",
                        click_point=None,
                        description="jeda singkat tembakan serigala minigame Turkey",
                        wait_seconds=0.015,
                    )
                min_x = int(offset_x) + sx + 20
                max_x = int(offset_x) + sx + sw - 20
                min_y = int(offset_y) + sy + int(sh * 0.18)
                max_y = int(offset_y) + sy + int(sh * 0.86)
                turkey_x = int(offset_x) + sx + int(round(sw * 0.50))

                lead1 = self._predict_wolf_lead(
                    cx,
                    cy,
                    box,
                    now=now,
                    min_x=min_x,
                    max_x=max_x,
                    min_y=min_y,
                    max_y=max_y,
                    turkey_x=turkey_x,
                )
                extras: list[tuple[int, int]] = []
                if lead1 != (cx, cy):
                    extras.append(lead1)
                for wx, wy, wbox in wolves[1:3]:
                    extras.append(
                        self._predict_wolf_lead(
                            wx,
                            wy,
                            wbox,
                            now=now,
                            min_x=min_x,
                            max_x=max_x,
                            min_y=min_y,
                            max_y=max_y,
                            turkey_x=turkey_x,
                        )
                    )
                self._prev_wolves = [(w[0], w[1]) for w in wolves[:6]]
                self._prev_wolves_at = now
                self.last_click_at = now
                self.last_click_pt = (cx, cy)
                self.shots_fired += 1
                return TargetSolverAction(
                    kind="shoot_wolf",
                    click_point=(cx, cy),
                    description=f"tembak serigala minigame Turkey (#{self.shots_fired})",
                    wait_seconds=0.0,
                    extra_click_points=tuple(extras[:3]),
                )
            self._prev_wolves = []
            return TargetSolverAction(
                kind="wait_wave",
                click_point=None,
                description="menunggu serigala muncul di minigame Turkey",
                wait_seconds=0.015,
            )

        if is_christmas_santa_arena(frame_bgr, stage_rect=stage_rect):
            self.last_arena_seen_at = now
            self.active_mode = "christmas_santa"
            santas = detect_purple_santa_targets(
                frame_bgr,
                stage_rect=stage_rect,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if santas:
                fresh: list[tuple[int, int]] = []
                for sx_pt, sy_pt, _sbox in santas:
                    if (
                        self.last_click_pt is not None
                        and abs(sx_pt - self.last_click_pt[0]) <= 38
                        and abs(sy_pt - self.last_click_pt[1]) <= 38
                        and (now - self.last_click_at) < 0.12
                    ):
                        continue
                    fresh.append((sx_pt, sy_pt))
                    if len(fresh) >= 3:
                        break
                if not fresh:
                    return TargetSolverAction(
                        kind="wait_wave",
                        click_point=None,
                        description="jeda singkat pukulan Santa Ungu Christmas",
                        wait_seconds=0.015,
                    )
                cx, cy = fresh[0]
                self.last_click_at = now
                self.last_click_pt = (cx, cy)
                self.shots_fired += 1
                return TargetSolverAction(
                    kind="whack_santa",
                    click_point=(cx, cy),
                    description=f"pukul Santa Ungu minigame Christmas (#{self.shots_fired})",
                    wait_seconds=0.0,
                    extra_click_points=tuple(fresh[1:3]),
                )
            return TargetSolverAction(
                kind="wait_wave",
                click_point=None,
                description="menunggu Santa Ungu muncul (hindari Santa Merah)",
                wait_seconds=0.015,
            )

        # Unconditional safe modal checks (verified zero false-positives across all screens)
        ok_pt = detect_wolf_stage_clear_ok(
            frame_bgr,
            stage_rect=stage_rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if ok_pt is not None:
            if (now - self.last_click_at) < 0.28:
                return TargetSolverAction(
                    kind="wait_wave",
                    click_point=None,
                    description="menunggu modal Stage Clear tertutup",
                    wait_seconds=0.10,
                )
            self.last_click_at = now
            self.last_click_pt = ok_pt
            return TargetSolverAction(
                kind="click_stage_clear_ok",
                click_point=ok_pt,
                description="klik OK Stage Clear minigame event",
                wait_seconds=0.18,
            )

        fail_pt = detect_target_mission_fail_ok(
            frame_bgr,
            stage_rect=stage_rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if fail_pt is not None:
            if (now - self.last_click_at) < 0.35:
                return TargetSolverAction(
                    kind="wait_wave",
                    click_point=None,
                    description="menunggu modal Mission Fail tertutup",
                    wait_seconds=0.12,
                )
            self.last_click_at = now
            self.last_click_pt = fail_pt
            return TargetSolverAction(
                kind="click_mission_fail_ok",
                click_point=fail_pt,
                description="klik OK Mission Fail minigame event untuk ulang",
                wait_seconds=0.25,
            )

        pkg_back_pt = detect_christmas_package_back(
            frame_bgr,
            stage_rect=stage_rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if pkg_back_pt is not None:
            if (now - self.last_click_at) < 0.40:
                return TargetSolverAction(
                    kind="wait_wave",
                    click_point=None,
                    description="menunggu popup Christmas Package tertutup",
                    wait_seconds=0.12,
                )
            self.last_click_at = now
            self.last_click_pt = pkg_back_pt
            return TargetSolverAction(
                kind="click_xmas_package_back",
                click_point=pkg_back_pt,
                description="tutup popup Christmas Package yang salah buka (tombol Back)",
                wait_seconds=0.25,
            )

        rg_pt = detect_target_rewards_get_ok(
            frame_bgr,
            stage_rect=stage_rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if rg_pt is not None:
            if (now - self.last_click_at) < 0.35:
                return TargetSolverAction(
                    kind="wait_wave",
                    click_point=None,
                    description="menunggu popup Rewards Get tertutup",
                    wait_seconds=0.12,
                )
            self.last_click_at = now
            self.last_click_pt = rg_pt
            return TargetSolverAction(
                kind="click_rewards_get_ok",
                click_point=rg_pt,
                description="klik OK popup Rewards Get hadiah minigame",
                wait_seconds=0.25,
            )

        if self.last_arena_seen_at > 0.0 and (now - self.last_arena_seen_at) <= 45.0:
            ms_pt = detect_target_mission_success_scroll(
                frame_bgr,
                stage_rect=stage_rect,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if ms_pt is not None:
                if (now - self.last_click_at) < 0.50:
                    return TargetSolverAction(
                        kind="wait_wave",
                        click_point=None,
                        description="menunggu layar Mission Success tertutup",
                        wait_seconds=0.12,
                    )
                self.last_click_at = now
                self.last_click_pt = ms_pt
                return TargetSolverAction(
                    kind="click_mission_success",
                    click_point=ms_pt,
                    description="klik scroll Mission Success minigame event",
                    wait_seconds=0.35,
                )

        return None
