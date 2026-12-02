"""Pure-OpenCV Wolf Defense / Target-Shooter Minigame Solver (Thanksgiving 2026 Turkey Minigame)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from bot.village_popups import estimate_village_canvas_bounds


@dataclass(frozen=True)
class TargetSolverAction:
    """Single action produced by TargetMinigameSolver for an active frame."""

    kind: str  # "shoot_wolf" | "wait_wave" | "click_stage_clear_ok"
    click_point: tuple[int, int] | None
    description: str
    wait_seconds: float = 0.06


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
    """Detect the 'Stage Clear — Congratulations! [OK]' modal between wolf stages."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 240 or frame_bgr.shape[1] < 320:
        return None
    sx, sy, sw, sh = _resolve_stage_rect(frame_bgr, stage_rect)
    if sw < 240 or sh < 180:
        return None
    st = frame_bgr[sy : sy + sh, sx : sx + sw]

    btn = st[int(sh * 0.51) : int(sh * 0.61), int(sw * 0.41) : int(sw * 0.60)]
    stmp = st[int(sh * 0.20) : int(sh * 0.48), int(sw * 0.14) : int(sw * 0.38)]
    sky = st[int(sh * 0.01) : int(sh * 0.14), int(sw * 0.45) : int(sw * 0.95)]
    if btn.size == 0 or stmp.size == 0 or sky.size == 0:
        return None

    sky_mean = float(sky.mean())
    if sky_mean > 115.0:
        return None

    bb = btn[:, :, 0].astype(np.int16)
    bg = btn[:, :, 1].astype(np.int16)
    br = btn[:, :, 2].astype(np.int16)
    green_r = float(((bg >= 120) & (bg - br >= 40) & (bg - bb >= 45)).mean())
    if green_r < 0.28:
        return None

    sb = stmp[:, :, 0].astype(np.int16)
    sg = stmp[:, :, 1].astype(np.int16)
    sr = stmp[:, :, 2].astype(np.int16)
    red_r = float(((sr >= 135) & (sr - sg >= 55) & (sr - sb >= 55)).mean())
    white_r = float(((sr >= 215) & (sg >= 215) & (sb >= 215)).mean())
    if red_r < 0.08 or white_r < 0.08:
        return None

    return (
        int(offset_x) + sx + int(round(sw * 0.505)),
        int(offset_y) + sy + int(round(sh * 0.56)),
    )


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

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(wolf_mask, cv2.MORPH_CLOSE, kernel)
    n_lbl, _lbls, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=8)

    max_w = max(80, int(sw * 0.35))
    max_h = max(120, int(sh * 0.50))
    ranked: list[tuple[int, int, int, tuple[int, int, int, int]]] = []
    for lid in range(1, n_lbl):
        x = int(stats[lid, cv2.CC_STAT_LEFT])
        y = int(stats[lid, cv2.CC_STAT_TOP])
        w = int(stats[lid, cv2.CC_STAT_WIDTH])
        h = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < 900 or w < 24 or h < 35 or w > max_w or h > max_h:
            continue
        fill = float(area) / float(max(1, w * h))
        if fill < 0.34:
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


class TargetMinigameSolver:
    """Pure-vision solver for the Turkey Wolf-Defense shooter minigame."""

    def __init__(self) -> None:
        self.last_arena_seen_at: float = 0.0
        self.last_click_at: float = 0.0
        self.last_click_pt: tuple[int, int] | None = None
        self.shots_fired: int = 0

    def reset(self) -> None:
        self.last_arena_seen_at = 0.0
        self.last_click_at = 0.0
        self.last_click_pt = None
        self.shots_fired = 0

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
            wolves = detect_wolf_targets(
                frame_bgr,
                stage_rect=stage_rect,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if wolves:
                cx, cy, _box = wolves[0]
                if (
                    self.last_click_pt is not None
                    and abs(cx - self.last_click_pt[0]) <= 35
                    and abs(cy - self.last_click_pt[1]) <= 35
                    and (now - self.last_click_at) < 0.08
                ):
                    return TargetSolverAction(
                        kind="wait_wave",
                        click_point=None,
                        description="jeda singkat tembakan serigala minigame Turkey",
                        wait_seconds=0.05,
                    )
                self.last_click_at = now
                self.last_click_pt = (cx, cy)
                self.shots_fired += 1
                return TargetSolverAction(
                    kind="shoot_wolf",
                    click_point=(cx, cy),
                    description=f"tembak serigala minigame Turkey (#{self.shots_fired})",
                    wait_seconds=0.06,
                )
            return TargetSolverAction(
                kind="wait_wave",
                click_point=None,
                description="menunggu serigala muncul di minigame Turkey",
                wait_seconds=0.06,
            )

        if self.last_arena_seen_at > 0.0 and (now - self.last_arena_seen_at) <= 25.0:
            ok_pt = detect_wolf_stage_clear_ok(
                frame_bgr,
                stage_rect=stage_rect,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if ok_pt is not None:
                if (now - self.last_click_at) < 0.30:
                    return TargetSolverAction(
                        kind="wait_wave",
                        click_point=None,
                        description="menunggu modal Stage Clear tertutup",
                        wait_seconds=0.12,
                    )
                self.last_click_at = now
                self.last_click_pt = ok_pt
                return TargetSolverAction(
                    kind="click_stage_clear_ok",
                    click_point=ok_pt,
                    description="klik OK Stage Clear minigame Turkey",
                    wait_seconds=0.25,
                )

        return None
