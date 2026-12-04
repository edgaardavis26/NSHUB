"""Pure-vision auto-handler for Ninja Saga Village login/daily/gift modal popups.

Handles Kage's Gift (Claim + X), Daily Login Lucky Draw / Spin (GiftBtn + X),
Emblem Daily Claim (claimBtn / btnOk + X), Request Box (Get All / OK + X), and
announcement overlays that block the Village Mission Room right after login.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class VillagePopupAction:
    """One pure-vision action detected inside a Village modal popup."""

    kind: str  # "claim" | "close_x"
    click_point: tuple[int, int]
    description: str
    box: tuple[int, int, int, int]


def _trim_uniform_pillarbox(
    frame_bgr: np.ndarray,
    rect: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Trim uniform left/right pillarbox margins inside a wide outer player wrapper."""
    rx0, ry0, rw, rh = rect
    if frame_bgr is None or frame_bgr.ndim != 3 or rw < 960 or rh < 200:
        return rect
    if (rw / float(max(1, rh))) <= 1.55:
        return rect
    roi = frame_bgr[ry0 : ry0 + rh, rx0 : rx0 + rw]
    if roi.shape[0] < 100 or roi.shape[1] < 960:
        return rect
    col_std = roi.std(axis=0).mean(axis=1)
    col_mean = roi.mean(axis=0)
    border_mean = 0.5 * (col_mean[:8].mean(axis=0) + col_mean[-8:].mean(axis=0))
    color_diff = np.abs(col_mean - border_mean).mean(axis=1)
    active = np.where((col_std >= 14.0) | (color_diff >= 18.0))[0]
    if len(active) < 600:
        return rect
    tx0 = max(0, int(active[0]) - 2)
    tx1 = min(rw, int(active[-1]) + 3)
    tw = tx1 - tx0
    if tw >= 600 and tw <= (rw - 60) and 1.05 <= (tw / float(rh)) <= 1.85:
        return (rx0 + tx0, ry0, tw, rh)
    return rect


def estimate_village_canvas_bounds(
    frame_bgr: np.ndarray,
    *,
    hud_cp_box: tuple[int, int, int, int] | None = None,
    team_badge_box: tuple[int, int, int, int] | None = None,
    recruit_box: tuple[int, int, int, int] | None = None,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Estimate the 960x780 Flash game canvas rect (x0, y0, w, h) in frame coordinates."""
    fh, fw = frame_bgr.shape[:2]
    if stage_rect is not None and len(stage_rect) == 4:
        sx0, sy0, sw, sh = (int(v) for v in stage_rect)
        if sw >= 300 and sh >= 200:
            cx0 = max(0, min(fw - 100, sx0))
            cy0 = max(0, min(fh - 100, sy0))
            cw = min(fw - cx0, max(300, sw))
            ch = min(fh - cy0, max(200, sh))
            if (cw / float(max(1, ch))) > 1.85:
                return _trim_uniform_pillarbox(frame_bgr, (cx0, cy0, cw, ch))
            return (cx0, cy0, cw, ch)
    # Canonical 960x780 stage anchor coordinates from live Ninja Saga captures:
    # hud_cp_icon center ~= (81, 47), team_badge center ~= (291, 20), btn_recruit y ~= 727
    if hud_cp_box is not None:
        hx, hy, hw, hh = hud_cp_box
        scale = max(0.55, min(2.2, hw / 22.0)) if hw >= 12 else min(fw / 960.0, fh / 780.0)
        cx0 = int(round((hx + hw * 0.5) - 81.0 * scale))
        cy0 = int(round((hy + hh * 0.5) - 47.0 * scale))
        cw = int(round(960.0 * scale))
        ch = int(round(780.0 * scale))
        cx0 = max(0, min(fw - 100, cx0))
        cy0 = max(0, min(fh - 100, cy0))
        cw = min(fw - cx0, max(320, cw))
        ch = min(fh - cy0, max(240, ch))
        return (cx0, cy0, cw, ch)

    if team_badge_box is not None:
        tx, ty, tw, th = team_badge_box
        scale = max(0.55, min(2.2, tw / 51.0)) if tw >= 24 else min(fw / 960.0, fh / 780.0)
        cx0 = int(round((tx + tw * 0.5) - 291.0 * scale))
        cy0 = int(round((ty + th * 0.5) - 20.0 * scale))
        cw = int(round(960.0 * scale))
        ch = int(round(780.0 * scale))
        cx0 = max(0, min(fw - 100, cx0))
        cy0 = max(0, min(fh - 100, cy0))
        cw = min(fw - cx0, max(320, cw))
        ch = min(fh - cy0, max(240, ch))
        return (cx0, cy0, cw, ch)

    if recruit_box is not None:
        rx, ry, rw, rh = recruit_box
        scale = max(0.55, min(2.2, rw / 61.0)) if rw >= 28 else min(fw / 960.0, fh / 780.0)
        cw = min(fw, int(round(960.0 * scale)))
        ch = min(fh, int(round(780.0 * scale)))
        cx0 = max(0, (fw - cw) // 2)
        cy0 = max(0, min(fh - ch, int(round((ry + rh * 0.5) - 727.0 * scale))))
        return (cx0, cy0, cw, ch)

    # Fallback for tall uncropped browser captures (e.g. 1064x1791 with webpage header & footer)
    if fh >= int(round(min(fw, 960) * 1.15)):
        cw = min(fw, 960) if fw >= 960 else fw
        ch = min(fh, int(round(cw * 780.0 / 960.0)))
        cx0 = max(0, (fw - cw) // 2)
        cy0 = max(0, min(fh - ch, int(round(fh * 0.20))))
        return (cx0, cy0, cw, ch)

    # Fallback for wide uncropped browser captures (e.g. 1920x1000 or 1366x768 with uniform side margins)
    if fw >= 1060:
        margin = (fw - 960) // 2
        if margin >= 45:
            left_strip = frame_bgr[:, :margin]
            right_strip = frame_bgr[:, fw - margin :]
            center_strip = frame_bgr[:, margin : margin + 960]
            margin_std = 0.5 * (float(left_strip.std()) + float(right_strip.std()))
            center_std = float(center_strip.std())
            if margin_std < 28.0 and margin_std + 4.0 < center_std:
                ch = min(fh, 780)
                return (margin, 0, 960, ch)
            y_band0 = min(max(0, fh - 20), int(round(fh * 0.14)))
            y_band1 = max(y_band0 + 20, min(fh, int(round(fh * 0.90))))
            l_hsv = cv2.cvtColor(frame_bgr[y_band0:y_band1, :margin], cv2.COLOR_BGR2HSV)
            r_hsv = cv2.cvtColor(frame_bgr[y_band0:y_band1, fw - margin :], cv2.COLOR_BGR2HSV)
            c_hsv = cv2.cvtColor(frame_bgr[y_band0:y_band1, margin : margin + 960], cv2.COLOR_BGR2HSV)
            margin_sat = 0.5 * (float(l_hsv[:, :, 1].mean()) + float(r_hsv[:, :, 1].mean()))
            center_sat = float(c_hsv[:, :, 1].mean())
            if margin_sat < 26.0 and center_sat > margin_sat + 35.0:
                cy0 = min(max(0, fh - 300), int(round(fh * 0.105)))
                ch = min(fh - cy0, 840)
                return (margin, cy0, 960, ch)

    if fw >= 1100 and fh >= 400 and (fw / float(fh)) > 1.55:
        return _trim_uniform_pillarbox(frame_bgr, (0, 0, fw, fh))

    return (0, 0, fw, fh)


def detect_village_popup_claim_button(
    frame_bgr: np.ndarray,
    canvas_rect: tuple[int, int, int, int],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> VillagePopupAction | None:
    """Detect vivid green or crimson Claim/Spin/Get All/OK pill inside a Village modal popup."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    cx0, cy0, cw, ch = canvas_rect
    scale = max(0.55, cw / 960.0)

    # Strictly inside modal popup area and safely ABOVE the bottom Friend / Invite Reward bar (y < 0.81 * ch)
    zx0 = max(0, cx0 + int(round(cw * 0.12)))
    zx1 = min(fw, cx0 + int(round(cw * 0.88)))
    zy0 = max(0, cy0 + int(round(ch * 0.18)))
    zy1 = min(fh, cy0 + int(round(ch * 0.81)))
    if zx1 <= zx0 + 60 or zy1 <= zy0 + 40:
        return None

    roi = frame_bgr[zy0:zy1, zx0:zx1]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    min_w = max(55, int(round(72 * scale)))
    max_w = int(round(300 * scale))
    min_h = max(18, int(round(20 * scale)))
    max_h = int(round(68 * scale))
    min_area = max(500, int(round(700 * scale * scale)))

    # 1. Vivid green pill button (Kage's Gift Claim, Emblem Claim, OK, Get All)
    green_mask = ((g >= 110) & ((g - r) >= 36) & ((g - b) >= 40)).astype(np.uint8) * 255
    n_g, _lg, stats_g, cents_g = cv2.connectedComponentsWithStats(green_mask, connectivity=8)
    best_green: tuple[float, VillagePopupAction] | None = None
    for lid in range(1, n_g):
        bx, by, bw, bh, area = (
            int(stats_g[lid, cv2.CC_STAT_LEFT]),
            int(stats_g[lid, cv2.CC_STAT_TOP]),
            int(stats_g[lid, cv2.CC_STAT_WIDTH]),
            int(stats_g[lid, cv2.CC_STAT_HEIGHT]),
            int(stats_g[lid, cv2.CC_STAT_AREA]),
        )
        if area < min_area or not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        aspect = bw / float(max(1, bh))
        fill_ratio = area / float(max(1, bw * bh))
        if not (1.75 <= aspect <= 7.8 and fill_ratio >= 0.52):
            continue
        fx = zx0 + int(round(float(cents_g[lid][0])))
        fy = zy0 + int(round(float(cents_g[lid][1])))
        center_dist = abs((fx - (cx0 + cw * 0.5)) / float(max(1, cw)))
        score = float(area) * (1.2 - center_dist)
        if best_green is None or score > best_green[0]:
            best_green = (
                score,
                VillagePopupAction(
                    kind="claim",
                    click_point=(offset_x + fx, offset_y + fy),
                    description="auto-claim/spin tombol hijau pada popup harian desa",
                    box=(offset_x + zx0 + bx, offset_y + zy0 + by, bw, bh),
                ),
            )
    if best_green is not None:
        return best_green[1]

    # 2. Crimson/red wide rectangular or oval action pill (Daily Login Lucky Draw GiftBtn / SPIN)
    crimson_mask = ((r >= 120) & (g <= 75) & (b <= 65) & ((r - g) >= 85)).astype(np.uint8) * 255
    n_c, _lc, stats_c, cents_c = cv2.connectedComponentsWithStats(crimson_mask, connectivity=8)
    best_crimson: tuple[float, VillagePopupAction] | None = None
    for lid in range(1, n_c):
        bx, by, bw, bh, area = (
            int(stats_c[lid, cv2.CC_STAT_LEFT]),
            int(stats_c[lid, cv2.CC_STAT_TOP]),
            int(stats_c[lid, cv2.CC_STAT_WIDTH]),
            int(stats_c[lid, cv2.CC_STAT_HEIGHT]),
            int(stats_c[lid, cv2.CC_STAT_AREA]),
        )
        if area < min_area or not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        aspect = bw / float(max(1, bh))
        fill_ratio = area / float(max(1, bw * bh))
        if not (1.65 <= aspect <= 6.8 and fill_ratio >= 0.50):
            continue
        patch = roi[by : by + bh, bx : bx + bw]
        bright_txt = float(((patch[:, :, 2] >= 200) & (patch[:, :, 1] >= 180)).mean())
        if not (0.02 <= bright_txt <= 0.45):
            continue
        fx = zx0 + int(round(float(cents_c[lid][0])))
        fy = zy0 + int(round(float(cents_c[lid][1])))
        if best_crimson is None or float(area) > best_crimson[0]:
            best_crimson = (
                float(area),
                VillagePopupAction(
                    kind="claim",
                    click_point=(offset_x + fx, offset_y + fy),
                    description="auto-spin/claim tombol merah pada popup Daily Login",
                    box=(offset_x + zx0 + bx, offset_y + zy0 + by, bw, bh),
                ),
            )
    if best_crimson is not None:
        return best_crimson[1]

    return None


def detect_village_popup_close_x(
    frame_bgr: np.ndarray,
    canvas_rect: tuple[int, int, int, int],
    *,
    zy1_frac: float = 0.52,
    offset_x: int = 0,
    offset_y: int = 0,
) -> VillagePopupAction | None:
    """Detect standard Ninja Saga red circular 'X' close button on an open Village modal popup."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    cx0, cy0, cw, ch = canvas_rect
    scale = max(0.55, cw / 960.0)

    zx0 = max(0, cx0 + int(round(cw * 0.45)))
    zx1 = min(fw, cx0 + int(round(cw * 0.98)))
    zy0 = max(0, cy0 + int(round(ch * 0.01)))
    zy1 = min(fh, cy0 + int(round(ch * zy1_frac)))
    if zx1 <= zx0 + 30 or zy1 <= zy0 + 30:
        return None

    roi = frame_bgr[zy0:zy1, zx0:zx1]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    red_mask = ((r >= 145) & (g <= 95) & (b <= 95) & ((r - g) >= 80)).astype(np.uint8) * 255
    n_lbl, _lbls, stats, cents = cv2.connectedComponentsWithStats(red_mask, connectivity=8)

    min_sz = max(16, int(round(20 * scale)))
    max_sz = int(round(68 * scale))
    min_area = max(180, int(round(240 * scale * scale)))
    max_area = int(round(4500 * scale * scale))

    best_x: tuple[float, VillagePopupAction] | None = None
    for lid in range(1, n_lbl):
        bx, by, bw, bh, area = (
            int(stats[lid, cv2.CC_STAT_LEFT]),
            int(stats[lid, cv2.CC_STAT_TOP]),
            int(stats[lid, cv2.CC_STAT_WIDTH]),
            int(stats[lid, cv2.CC_STAT_HEIGHT]),
            int(stats[lid, cv2.CC_STAT_AREA]),
        )
        if not (min_area <= area <= max_area and min_sz <= bw <= max_sz and min_sz <= bh <= max_sz):
            continue
        aspect = bw / float(max(1, bh))
        if not (0.72 <= aspect <= 1.38):
            continue
        patch = roi[by : by + bh, bx : bx + bw]
        white_frac = float(((patch[:, :, 0] >= 200) & (patch[:, :, 1] >= 200) & (patch[:, :, 2] >= 200)).mean())
        if not (0.045 <= white_frac <= 0.55):
            continue
        fx = zx0 + int(round(float(cents[lid][0])))
        fy = zy0 + int(round(float(cents[lid][1])))
        score = float(area) * (1.0 - abs(white_frac - 0.20))
        if best_x is None or score > best_x[0]:
            best_x = (
                score,
                VillagePopupAction(
                    kind="close_x",
                    click_point=(offset_x + fx, offset_y + fy),
                    description="tutup popup harian/gift desa (tanda silang X merah)",
                    box=(offset_x + zx0 + bx, offset_y + zy0 + by, bw, bh),
                ),
            )
    return best_x[1] if best_x is not None else None


@dataclass
class VillagePopupHandler:
    """Stateful pure-vision Village popup claim/spin/close coordinator with anti-loop guard."""

    last_claim_pt: tuple[int, int] | None = None
    claim_clicks_at_pt: int = 0
    last_action_at: float = 0.0

    def reset(self) -> None:
        self.last_claim_pt = None
        self.claim_clicks_at_pt = 0
        self.last_action_at = 0.0

    def decide(
        self,
        frame_bgr: np.ndarray,
        now: float,
        *,
        hud_cp_box: tuple[int, int, int, int] | None = None,
        team_badge_box: tuple[int, int, int, int] | None = None,
        recruit_box: tuple[int, int, int, int] | None = None,
        stage_rect: tuple[int, int, int, int] | None = None,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> VillagePopupAction | None:
        """Return next Claim/Spin or Close-X action if a Village modal popup is visible."""
        canvas_rect = estimate_village_canvas_bounds(
            frame_bgr,
            hud_cp_box=hud_cp_box,
            team_badge_box=team_badge_box,
            recruit_box=recruit_box,
            stage_rect=stage_rect,
        )
        claim_act = detect_village_popup_claim_button(
            frame_bgr,
            canvas_rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        close_act = detect_village_popup_close_x(
            frame_bgr,
            canvas_rect,
            offset_x=offset_x,
            offset_y=offset_y,
        )

        if claim_act is not None:
            same_pt = (
                self.last_claim_pt is not None
                and abs(claim_act.click_point[0] - self.last_claim_pt[0]) <= 28
                and abs(claim_act.click_point[1] - self.last_claim_pt[1]) <= 28
                and (now - self.last_action_at) <= 12.0
            )
            if not same_pt:
                self.last_claim_pt = claim_act.click_point
                self.claim_clicks_at_pt = 1
                self.last_action_at = now
                return claim_act
            if self.claim_clicks_at_pt < 2:
                self.claim_clicks_at_pt += 1
                self.last_action_at = now
                return claim_act
            if close_act is not None:
                self.last_action_at = now
                return close_act

        if close_act is not None:
            self.last_action_at = now
            return close_act

        return None
