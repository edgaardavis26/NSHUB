"""Pure-vision solver for Ninja Saga 'Ujian Klik YinYang Merah' (Red Orb Clicker).

Ported from the standalone RedOrbClicker detector with added multi-scale support
so it works reliably across all Chrome window sizes inside NSHUB (960x540 .. 1920x1080).

Core safety & accuracy guarantees:
- Target: glossy RED circular orb with black border and white half-yinyang/tomoe symbol
  (template stored at ``templates/target_yinyang_red.png``).
- 100% ignores BLUE decoy orbs (and green/yellow/purple/solid-red orbs) via strict
  per-sample hue checks + explicit ``wrong_hue_ratio <= 0.08`` veto.
- Re-verifies the exact orb position right before every click (no blind burst clicking),
  so the instant the red orb disappears or swaps to blue, clicking stops immediately.
- NEVER clicks token purchase buttons (``buy T 30`` / Extra Time / Extra Life).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


ORB_RADIUS = 67
_KIND_RED_MID = 1
_KIND_RED_DARK = 2
_KIND_RED_HIGHLIGHT = 3
_KIND_WHITE = 4
_KIND_BLACK_BORDER = 5

_DEFAULT_TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent / "templates" / "target_yinyang_red.png"
)


@dataclass(frozen=True)
class RedOrbMatch:
    """Single verified red YinYang orb detection in frame coordinates."""

    found: bool
    x: int
    y: int
    scale: float = 1.0
    score: float = 0.0
    red_ratio: float = 0.0
    white_ratio: float = 0.0
    black_ratio: float = 0.0
    wrong_hue_ratio: float = 1.0

    @property
    def radius(self) -> int:
        return max(16, int(round(ORB_RADIUS * self.scale)))


@dataclass(frozen=True)
class RedOrbAction:
    """Decision returned by :class:`RedOrbSolver`."""

    kind: str  # "click_orb" | "click_play" | "wait_orb"
    point: tuple[int, int] | None = None
    box: tuple[int, int, int, int] | None = None
    description: str = ""
    wait_seconds: float = 0.015
    score: float = 0.0


def _classify_template_pixel(r: int, g: int, b: int) -> int:
    if r > 225 and g > 225 and b > 225:
        return _KIND_WHITE
    if r < 20 and g < 20 and b < 20:
        return _KIND_BLACK_BORDER
    if r > 210 and 45 < g < 105 and b < 55 and (r - g) > 130:
        return _KIND_RED_HIGHLIGHT
    if r >= 145 and g < 55 and b < 25 and (r - g) > 100:
        return _KIND_RED_MID
    if 95 <= r < 145 and g < 45 and b < 25 and (r - g) > 70:
        return _KIND_RED_DARK
    return 0


class RedOrbDetector:
    """Vectorized circular masked detector for the Red YinYang orb."""

    def __init__(self, template_bgr: np.ndarray | None = None, template_path: Path | str | None = None) -> None:
        if template_bgr is None:
            path = Path(template_path) if template_path is not None else _DEFAULT_TEMPLATE_PATH
            template_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if template_bgr is None or template_bgr.size == 0:
                raise FileNotFoundError(f"Template target_yinyang_red.png tidak ditemukan di {path}")

        th, tw = template_bgr.shape[:2]
        cx = tw // 2
        cy = th // 2

        dxs: list[int] = []
        dys: list[int] = []
        rs: list[int] = []
        gs: list[int] = []
        bs: list[int] = []
        kinds: list[int] = []

        def _px_kind(px: int, py: int) -> int:
            b, g, r = int(template_bgr[py, px, 0]), int(template_bgr[py, px, 1]), int(template_bgr[py, px, 2])
            return _classify_template_pixel(r, g, b)

        # Interior uniform sample points inside radius <= 61 (avoids background & anti-aliased edges)
        for dy in range(-60, 61, 5):
            for dx in range(-60, 61, 5):
                if dx * dx + dy * dy > 61 * 61:
                    continue
                px = cx + dx
                py = cy + dy
                if px < 2 or py < 2 or px >= tw - 2 or py >= th - 2:
                    continue
                center_kind = _px_kind(px, py)
                if center_kind == 0 or center_kind == _KIND_BLACK_BORDER:
                    continue
                uniform = True
                for oy in (-1, 0, 1):
                    for ox in (-1, 0, 1):
                        if _px_kind(px + ox, py + oy) != center_kind:
                            uniform = False
                            break
                    if not uniform:
                        break
                if not uniform:
                    continue
                b, g, r = int(template_bgr[py, px, 0]), int(template_bgr[py, px, 1]), int(template_bgr[py, px, 2])
                dxs.append(dx)
                dys.append(dy)
                rs.append(r)
                gs.append(g)
                bs.append(b)
                kinds.append(center_kind)

        # Extra sampling inside the dark-red eye dot of the half-yinyang
        existing = set(zip(dxs, dys))
        for dx, dy in ((4, 12), (10, 12), (7, 16), (4, 18)):
            px = cx + dx
            py = cy + dy
            if 0 <= px < tw and 0 <= py < th and _px_kind(px, py) == _KIND_RED_DARK and (dx, dy) not in existing:
                b, g, r = int(template_bgr[py, px, 0]), int(template_bgr[py, px, 1]), int(template_bgr[py, px, 2])
                dxs.append(dx)
                dys.append(dy)
                rs.append(r)
                gs.append(g)
                bs.append(b)
                kinds.append(_KIND_RED_DARK)
                existing.add((dx, dy))

        # Black outline ring at 32 evenly spaced angles around r = 65..67
        for i in range(32):
            ang = (math.tau * i) / 32.0
            added = False
            for rad in (65, 66, 67):
                dx = int(round(math.cos(ang) * rad))
                dy = int(round(math.sin(ang) * rad))
                px = cx + dx
                py = cy + dy
                if 0 <= px < tw and 0 <= py < th:
                    b, g, r = int(template_bgr[py, px, 0]), int(template_bgr[py, px, 1]), int(template_bgr[py, px, 2])
                    if r < 20 and g < 20 and b < 20:
                        dxs.append(dx)
                        dys.append(dy)
                        rs.append(0)
                        gs.append(0)
                        bs.append(0)
                        kinds.append(_KIND_BLACK_BORDER)
                        added = True
                        break
            if not added:
                dx = int(round(math.cos(ang) * 66))
                dy = int(round(math.sin(ang) * 66))
                px = cx + dx
                py = cy + dy
                if 0 <= px < tw and 0 <= py < th:
                    b, g, r = int(template_bgr[py, px, 0]), int(template_bgr[py, px, 1]), int(template_bgr[py, px, 2])
                    if r < 40 and g < 40 and b < 40:
                        dxs.append(dx)
                        dys.append(dy)
                        rs.append(0)
                        gs.append(0)
                        bs.append(0)
                        kinds.append(_KIND_BLACK_BORDER)

        self._dx = np.asarray(dxs, dtype=np.float32)
        self._dy = np.asarray(dys, dtype=np.float32)
        self._r = np.asarray(rs, dtype=np.int16)
        self._g = np.asarray(gs, dtype=np.int16)
        self._b = np.asarray(bs, dtype=np.int16)
        self._kind = np.asarray(kinds, dtype=np.uint8)

        self._is_red_mid = self._kind == _KIND_RED_MID
        self._is_red_dark = self._kind == _KIND_RED_DARK
        self._is_red_hi = self._kind == _KIND_RED_HIGHLIGHT
        self._is_any_red = self._is_red_mid | self._is_red_dark | self._is_red_hi
        self._is_white = self._kind == _KIND_WHITE
        self._is_black = self._kind == _KIND_BLACK_BORDER

        self.red_count = int(np.count_nonzero(self._is_any_red))
        self.white_count = int(np.count_nonzero(self._is_white))
        self.black_count = int(np.count_nonzero(self._is_black))
        self.total_samples = int(self._kind.size)

        if self.red_count < 40 or self.white_count < 25:
            raise ValueError("Template target_yinyang_red.png tidak valid (kurang fitur merah/putih).")

    def evaluate_at(self, frame: np.ndarray, cx: int, cy: int, scale: float = 1.0) -> RedOrbMatch:
        """Evaluate circular masked red YinYang template centered at (cx, cy) with given scale."""
        h, w = frame.shape[:2]
        rad = int(math.ceil(ORB_RADIUS * scale))
        if rad < 14 or cx < rad or cy < rad or cx >= w - rad or cy >= h - rad:
            return RedOrbMatch(found=False, x=cx, y=cy, scale=scale)

        xs = np.rint(cx + self._dx * scale).astype(np.int32)
        ys = np.rint(cy + self._dy * scale).astype(np.int32)
        if xs.min() < 0 or ys.min() < 0 or xs.max() >= w or ys.max() >= h:
            return RedOrbMatch(found=False, x=cx, y=cy, scale=scale)

        px = frame[ys, xs]
        b = px[:, 0].astype(np.int16)
        g = px[:, 1].astype(np.int16)
        r = px[:, 2].astype(np.int16)

        wrong_hue = self._is_any_red & ((b > r + 15) | (g > r + 15))
        wrong_hue_hits = int(np.count_nonzero(wrong_hue))

        red_mid_hits = self._is_red_mid & (~wrong_hue) & (
            (r >= 110)
            & (g <= 90)
            & (b <= 65)
            & ((r - g) >= 65)
            & ((r - b) >= 80)
            & (np.abs(r - self._r) <= 60)
            & (np.abs(g - self._g) <= 50)
            & (np.abs(b - self._b) <= 50)
        )
        red_dark_hits = self._is_red_dark & (~wrong_hue) & (
            (r >= 70)
            & (r <= 195)
            & (g <= 75)
            & (b <= 55)
            & ((r - g) >= 42)
            & ((r - b) >= 52)
            & (np.abs(r - self._r) <= 55)
            & (np.abs(g - self._g) <= 45)
            & (np.abs(b - self._b) <= 45)
        )
        red_hi_hits = self._is_red_hi & (~wrong_hue) & (
            (r >= 165) & (g <= 145) & (b <= 95) & ((r - g) >= 75) & ((r - b) >= 100)
        )
        red_hits = int(np.count_nonzero(red_mid_hits | red_dark_hits | red_hi_hits))

        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        white_hits = int(
            np.count_nonzero(
                self._is_white & (r >= 190) & (g >= 190) & (b >= 190) & ((cmax - cmin) <= 45)
            )
        )
        black_hits = int(
            np.count_nonzero(self._is_black & (r <= 65) & (g <= 65) & (b <= 65))
        )

        red_ratio = red_hits / float(self.red_count)
        white_ratio = white_hits / float(self.white_count)
        black_ratio = (black_hits / float(self.black_count)) if self.black_count > 0 else 1.0
        wrong_hue_ratio = wrong_hue_hits / float(self.red_count)
        score = (red_ratio * 0.48) + (white_ratio * 0.37) + (black_ratio * 0.15)

        min_black = 0.50 if abs(scale - 1.0) <= 0.04 else 0.42
        found = (
            wrong_hue_ratio <= 0.08
            and red_ratio >= 0.72
            and white_ratio >= 0.66
            and black_ratio >= min_black
            and score >= 0.72
        )
        return RedOrbMatch(
            found=found,
            x=cx,
            y=cy,
            scale=scale,
            score=score,
            red_ratio=red_ratio,
            white_ratio=white_ratio,
            black_ratio=black_ratio,
            wrong_hue_ratio=wrong_hue_ratio,
        )

    def _refine(self, frame: np.ndarray, init: RedOrbMatch, allow_scale: bool = True) -> RedOrbMatch:
        best = init
        step_coarse = max(2, int(round(2 * best.scale)))
        for rx in (-2 * step_coarse, -step_coarse, step_coarse, 2 * step_coarse):
            cand = self.evaluate_at(frame, best.x + rx, best.y, best.scale)
            if cand.score > best.score:
                best = cand
        bx = best.x
        for ry in (-2 * step_coarse, -step_coarse, step_coarse, 2 * step_coarse):
            cand = self.evaluate_at(frame, bx, best.y + ry, best.scale)
            if cand.score > best.score:
                best = cand
        if allow_scale:
            bx, by, bs = best.x, best.y, best.scale
            for ds in (-0.04, -0.02, 0.02, 0.04):
                ns = bs + ds
                if 0.35 <= ns <= 1.65:
                    cand = self.evaluate_at(frame, bx, by, ns)
                    if cand.score > best.score:
                        best = cand
        bx, by, bs = best.x, best.y, best.scale
        for ry in (-1, 0, 1):
            for rx in (-1, 0, 1):
                if rx == 0 and ry == 0:
                    continue
                cand = self.evaluate_at(frame, bx + rx, by + ry, bs)
                if cand.score > best.score:
                    best = cand
        return best

    def verify_near(
        self,
        frame: np.ndarray,
        center_x: int,
        center_y: int,
        scale: float = 1.0,
        search_radius: int = 6,
    ) -> RedOrbMatch:
        """Ultra-fast local verification right before clicking."""
        best = self.evaluate_at(frame, center_x, center_y, scale)
        if best.found and best.score >= 0.90:
            return best
        for dy in range(-search_radius, search_radius + 1, 2):
            for dx in range(-search_radius, search_radius + 1, 2):
                if dx == 0 and dy == 0:
                    continue
                m = self.evaluate_at(frame, center_x + dx, center_y + dy, scale)
                if m.score > best.score and (m.found or not best.found):
                    best = m
        return best

    def _anchor_candidates_at_scale(
        self,
        fast_red: np.ndarray,
        fast_white: np.ndarray,
        scale: float,
        stride: int = 4,
    ) -> list[tuple[int, int, float]]:
        h, w = fast_red.shape
        rad = int(math.ceil(ORB_RADIUS * scale))
        if w < rad * 2 + 2 or h < rad * 2 + 2:
            return []

        ys = np.arange(rad, h - rad, stride, dtype=np.int32)
        xs = np.arange(rad, w - rad, stride, dtype=np.int32)
        if ys.size == 0 or xs.size == 0:
            return []

        dx50 = int(round(50 * scale))
        dy4 = int(round(4 * scale))
        dy52 = int(round(52 * scale))
        dx4 = int(round(4 * scale))
        dy10 = int(round(10 * scale))
        dx20 = int(round(20 * scale))
        dy16 = int(round(16 * scale))

        r1 = fast_red[np.ix_(ys - dy4, xs - dx50)]
        r2 = fast_red[np.ix_(ys - dy4, xs + dx50)]
        r3 = fast_red[np.ix_(ys + dy52, xs)]
        red_ok = (r1.astype(np.uint8) + r2.astype(np.uint8) + r3.astype(np.uint8)) >= 2

        w1 = fast_white[np.ix_(ys - dy10, xs - dx4)]
        w2 = fast_white[np.ix_(ys + dy16, xs - dx20)]
        hit = red_ok & (w1 | w2)

        hy, hx = np.nonzero(hit)
        if hy.size == 0:
            return []
        return [(int(xs[ix]), int(ys[iy]), scale) for iy, ix in zip(hy, hx)]

    def find_all(
        self,
        frame: np.ndarray,
        preferred_scale: float | None = None,
    ) -> list[RedOrbMatch]:
        """Find all matching Red YinYang orbs across the frame (multi-scale, blue-immune)."""
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return []

        h, w = frame.shape[:2]
        if w < 64 or h < 64:
            return []

        b = frame[:, :, 0].astype(np.int16)
        g = frame[:, :, 1].astype(np.int16)
        r = frame[:, :, 2].astype(np.int16)

        fast_red = (r >= 90) & ((r - g) >= 50) & ((r - b) >= 65) & (b <= 75)
        if int(np.count_nonzero(fast_red)) < 120:
            return []

        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        fast_white = (r >= 190) & (g >= 190) & (b >= 190) & ((cmax - cmin) <= 45)
        if int(np.count_nonzero(fast_white)) < 40:
            return []

        candidates: list[tuple[int, int, float]] = []

        # Stage 1A: Contour-based scale-free proposals (red blobs inside black border -> instant scale estimate)
        red_u8 = fast_red.astype(np.uint8) * 255
        contours, _ = cv2.findContours(red_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 32 or bh < 32 or bw > 240 or bh > 240:
                continue
            aspect = bw / float(bh)
            if not (0.62 <= aspect <= 1.60):
                continue
            cx = bx + bw // 2
            cy = by + bh // 2
            est_scale = max(bw, bh) / float(2.0 * (ORB_RADIUS - 3))
            if 0.35 <= est_scale <= 1.65:
                candidates.append((cx, cy, est_scale))
                if abs(est_scale - 1.0) <= 0.10:
                    candidates.append((cx, cy, 1.0))

        # Stage 1B: Vectorized anchor scan (handles orbs surrounded by flames/red background)
        scan_scales: list[float] = []
        if preferred_scale is not None and 0.35 <= preferred_scale <= 1.65:
            scan_scales.append(round(preferred_scale, 3))
        if not any(abs(s - 1.0) < 0.04 for s in scan_scales):
            scan_scales.append(1.0)
        # Include common Chrome canvas scales if contour proposals didn't already cover them
        for extra_s in (0.68, 0.80, 0.55):
            if not any(abs(s - extra_s) < 0.07 for s in scan_scales):
                scan_scales.append(extra_s)

        for sc in scan_scales:
            candidates.extend(self._anchor_candidates_at_scale(fast_red, fast_white, sc, stride=4))

        results: list[RedOrbMatch] = []
        for cx, cy, sc in candidates:
            # Skip candidates already covered by a high-confidence match
            covered = False
            for prev in results:
                ddx = prev.x - cx
                ddy = prev.y - cy
                cover_r = max(24, int(round(48 * prev.scale)))
                if prev.score >= 0.96 and (ddx * ddx + ddy * ddy) < cover_r * cover_r:
                    covered = True
                    break
            if covered:
                continue

            coarse = self.evaluate_at(frame, cx, cy, sc)
            if coarse.wrong_hue_ratio > 0.08 or coarse.score < 0.52:
                continue

            best = self._refine(frame, coarse, allow_scale=True)
            if not best.found:
                continue

            merge_r = max(36, int(round(90 * best.scale)))
            merged = False
            for i, prev in enumerate(results):
                ddx = prev.x - best.x
                ddy = prev.y - best.y
                if ddx * ddx + ddy * ddy < merge_r * merge_r:
                    if best.score > prev.score:
                        results[i] = best
                    merged = True
                    break
            if not merged:
                results.append(best)

        results.sort(key=lambda m: m.score, reverse=True)
        return results


_SHARED_DETECTOR: RedOrbDetector | None = None


def get_shared_red_orb_detector() -> RedOrbDetector | None:
    """Return lazily loaded singleton :class:`RedOrbDetector`."""
    global _SHARED_DETECTOR
    if _SHARED_DETECTOR is not None:
        return _SHARED_DETECTOR
    try:
        _SHARED_DETECTOR = RedOrbDetector()
    except Exception:
        return None
    return _SHARED_DETECTOR


def is_red_orb_screen(frame: np.ndarray, detector: RedOrbDetector | None = None) -> bool:
    """Return True if a verified Red YinYang orb is currently visible."""
    det = detector or get_shared_red_orb_detector()
    if det is None or frame is None or frame.size == 0:
        return False
    return bool(det.find_all(frame))


class RedOrbSolver:
    """Stateful ultra-fast solver for 'Ujian Klik YinYang Merah'.

    Locks onto the detected red YinYang orb and re-verifies it on every single frame
    right before clicking, guaranteeing zero accidental clicks on blue decoy orbs.
    """

    def __init__(self, detector: RedOrbDetector | None = None) -> None:
        self._detector = detector
        self._has_lock: bool = False
        self._lock_x: int = 0
        self._lock_y: int = 0
        self._lock_scale: float = 1.0
        self._preferred_scale: float | None = None
        self._last_active_at: float = 0.0
        self._last_orb_seen_at: float = 0.0
        self._last_play_click_at: float = 0.0
        self._total_clicks: int = 0

    def reset(self) -> None:
        self._has_lock = False
        self._lock_x = 0
        self._lock_y = 0
        self._lock_scale = 1.0
        self._last_active_at = 0.0
        self._last_orb_seen_at = 0.0
        self._last_play_click_at = 0.0
        self._total_clicks = 0

    def _get_detector(self) -> RedOrbDetector | None:
        if self._detector is not None:
            return self._detector
        self._detector = get_shared_red_orb_detector()
        return self._detector

    def is_recently_active(self, now: float, window_seconds: float = 8.0) -> bool:
        return self._last_active_at > 0.0 and (now - self._last_active_at) <= window_seconds

    def step(
        self,
        frame: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        allow_play_modal: bool = True,
    ) -> RedOrbAction | None:
        """Inspect one frame and return the next click or wait action."""
        if frame is None or frame.size == 0:
            return None

        det = self._get_detector()
        if det is None:
            return None

        match: RedOrbMatch | None = None

        # 1. Fast local re-verification right before clicking (stops instantly if orb vanished or turned blue!)
        if self._has_lock:
            verified = det.verify_near(
                frame,
                self._lock_x,
                self._lock_y,
                scale=self._lock_scale,
                search_radius=max(6, int(round(6 * self._lock_scale))),
            )
            if verified.found:
                match = verified
            else:
                self._has_lock = False

        # 2. Full frame scan when no lock or lock dropped
        if match is None:
            found_list = det.find_all(frame, preferred_scale=self._preferred_scale)
            if found_list:
                match = found_list[0]

        if match is not None and match.found:
            self._has_lock = True
            self._lock_x = match.x
            self._lock_y = match.y
            self._lock_scale = match.scale
            self._preferred_scale = match.scale
            self._last_active_at = now
            self._last_orb_seen_at = now
            self._total_clicks += 1

            rad = match.radius
            box = (
                max(0, match.x - rad),
                max(0, match.y - rad),
                rad * 2,
                rad * 2,
            )
            return RedOrbAction(
                kind="click_orb",
                point=(offset_x + match.x, offset_y + match.y),
                box=box,
                description=(
                    f"Klik YinYang Merah #{self._total_clicks} "
                    f"(skor={match.score * 100:.0f}%, skala={match.scale:.2f})"
                ),
                wait_seconds=0.015,
                score=match.score,
            )

        # 3. Stay in rapid poll while waiting for the next red orb to appear (between waves/blue decoys)
        if self._last_orb_seen_at > 0.0 and (now - self._last_orb_seen_at) <= 2.5:
            return RedOrbAction(
                kind="wait_orb",
                description="Menunggu bola YinYang Merah berikutnya (abaikan bola biru)",
                wait_seconds=0.025,
            )

        return None
