"""Pure-vision auto-solvers for Ninja Saga TP card-matching minigames (msn170..174)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

# Exact 960x780 stage geometry extracted from 94_mission_174.swf (MemoryTestBase3: msn172, msn174)
SCROLL_X0_REL = 100.0
SCROLL_Y0_REL = 44.0
SCROLL_W_REF = 773.0
SCROLL_H_REF = 360.0

SCROLL_START_CENTER_REL = (489.8, 139.9)
SCROLL_START_BOX_REL = (380.0, 104.0, 600.0, 176.0)

SCROLL_ICON_XS_REL: tuple[float, ...] = (147.6, 222.4, 297.1, 371.9, 446.6, 521.4, 596.1, 670.8, 745.6, 820.6)
SCROLL_ICON_Y_REL = 352.5

SCROLL_DECK_XS_REL: tuple[float, ...] = (148.4, 223.7, 299.0, 374.3, 449.6, 524.9, 600.2, 675.5, 750.8, 826.2)
SCROLL_DECK_Y_REL = 476.2

CARD_CROP_HALF_W_REF = 24.0
CARD_CROP_HALF_H_REF = 30.0

# Exact 960x780 stage geometry extracted from 137_mission_170.swf (MemoryFishingBase: msn170, msn173)
PAIR_START_CENTER_REL = (490.0, 325.2)
PAIR_START_BOX_REL = (365.0, 285.0, 615.0, 365.0)
PAIR_GRID_XS_REL: tuple[float, ...] = (343.5, 413.0, 482.5, 551.9, 621.5)
PAIR_GRID_YS_REL: tuple[float, ...] = (183.5, 275.7, 366.9, 460.5)


@dataclass(frozen=True)
class ScrollCardBoard:
    """Detected MemoryTestBase3 scroll board geometry in screen/frame coordinates."""

    gx: float
    gy: float
    scale: float
    scroll_box: tuple[int, int, int, int]
    start_visible: bool
    start_center: tuple[int, int]
    icon_centers: tuple[tuple[int, int], ...]
    deck_centers: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class CardSolverAction:
    """One pure-vision minigame action returned by a card solver."""

    kind: str  # "click_start" | "click_card" | "wait_reveal" | "wait_result"
    click_point: tuple[int, int] | None
    description: str
    wait_seconds: float = 0.08


def _is_cream_scroll_mask(frame_bgr: np.ndarray) -> np.ndarray:
    b = frame_bgr[:, :, 0]
    g = frame_bgr[:, :, 1]
    r = frame_bgr[:, :, 2]
    return (r >= 240) & (g >= 240) & (b >= 180) & (b <= 232)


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


def crop_card_face(
    frame_bgr: np.ndarray,
    cx: int,
    cy: int,
    half_w: int,
    half_h: int,
) -> np.ndarray | None:
    """Extract canonical 36x44 BGR crop of a card interior centered at (cx, cy)."""
    fh, fw = frame_bgr.shape[:2]
    x0 = cx - half_w
    x1 = cx + half_w
    y0 = cy - half_h
    y1 = cy + half_h
    if x0 < 0 or y0 < 0 or x1 > fw or y1 > fh or (x1 - x0) < 12 or (y1 - y0) < 12:
        return None
    patch = frame_bgr[y0:y1, x0:x1]
    return cv2.resize(patch, (36, 44), interpolation=cv2.INTER_AREA)


def _patch_cream_frac_and_std(
    frame_bgr: np.ndarray,
    cx: int,
    cy: int,
    half_w: int,
    half_h: int,
) -> tuple[float, float] | None:
    fh, fw = frame_bgr.shape[:2]
    x0, x1 = cx - half_w, cx + half_w
    y0, y1 = cy - half_h, cy + half_h
    if x0 < 0 or y0 < 0 or x1 > fw or y1 > fh or (x1 - x0) < 10 or (y1 - y0) < 10:
        return None
    patch = frame_bgr[y0:y1, x0:x1]
    cream = (patch[:, :, 2] >= 232) & (patch[:, :, 1] >= 232) & (patch[:, :, 0] >= 165) & (patch[:, :, 0] <= 232)
    return float(cream.mean()), float(patch.std())


def _is_card_back_like(crop_bgr: np.ndarray) -> bool:
    """Detect face-down Ninja Saga card back signature (high dark/orange contrast, low bright sky/teal)."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    dark_frac = float((hsv[:, :, 2] <= 75).mean())
    warm_mask = ((hsv[:, :, 0] <= 26) | (hsv[:, :, 0] >= 160)) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 110)
    warm_frac = float(warm_mask.mean())
    std_val = float(crop_bgr.std())
    return std_val >= 45.0 and dark_frac >= 0.20 and warm_frac >= 0.12


def card_similarity(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
    """Compute shift-tolerant normalized similarity in [-1.0, 1.0] between two canonical card crops."""
    if crop_a is None or crop_b is None or crop_a.shape != crop_b.shape or crop_a.shape[0] < 24 or crop_a.shape[1] < 20:
        return -1.0
    if float(crop_a.std()) < 4.0 or float(crop_b.std()) < 4.0:
        return -1.0

    # Match central 28x36 core inside full 36x44 patch to absorb +/-4px Flash alignment jitter.
    core_b = crop_b[4:40, 4:32]
    if float(core_b.std()) < 4.0:
        return -1.0

    res_bgr = cv2.matchTemplate(crop_a, core_b, cv2.TM_CCOEFF_NORMED)
    score_bgr = float(res_bgr.max())

    hsv_a = cv2.cvtColor(crop_a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(core_b, cv2.COLOR_BGR2HSV)
    if float(hsv_a[:, :, 1].std()) >= 6.0 and float(hsv_b[:, :, 1].std()) >= 6.0:
        res_sat = cv2.matchTemplate(hsv_a[:, :, 1], hsv_b[:, :, 1], cv2.TM_CCOEFF_NORMED)
        score_sat = float(res_sat.max())
        return 0.72 * score_bgr + 0.28 * score_sat
    return score_bgr


def match_target_sequence_to_deck(
    target_crops: Sequence[np.ndarray],
    deck_crops: Sequence[np.ndarray],
) -> list[int]:
    """Assign each target card crop cleanly to a distinct deck index [0..len(deck)-1]."""
    m = len(target_crops)
    n = len(deck_crops)
    if m == 0 or n == 0:
        return []

    scores = [[card_similarity(t, d) for d in deck_crops] for t in target_crops]
    if m <= n and m <= 6:
        memo: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}

        def _solve(row: int, used_mask: int) -> tuple[float, tuple[int, ...]]:
            if row == m:
                return 0.0, ()
            key = (row, used_mask)
            if key in memo:
                return memo[key]
            best_total = -1e9
            best_seq: tuple[int, ...] = ()
            row_scores = scores[row]
            for col in range(n):
                if used_mask & (1 << col):
                    continue
                sub_score, sub_seq = _solve(row + 1, used_mask | (1 << col))
                total = row_scores[col] + sub_score
                if total > best_total:
                    best_total = total
                    best_seq = (col,) + sub_seq
            memo[key] = (best_total, best_seq)
            return best_total, best_seq

        _tot, best_assign = _solve(0, 0)
        return list(best_assign)

    used: set[int] = set()
    out: list[int] = []
    for row in range(m):
        avail = [col for col in range(n) if col not in used] or list(range(n))
        best_col = max(avail, key=lambda c: scores[row][c])
        used.add(best_col)
        out.append(best_col)
    return out


def detect_scroll_card_board(
    frame_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
) -> ScrollCardBoard | None:
    """Detect the MemoryTestBase3 cream parchment scroll + 10 lower card slots cleanly."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 320 or frame_bgr.shape[1] < 480:
        return None
    fh, fw = frame_bgr.shape[:2]
    cream = _is_cream_scroll_mask(frame_bgr)
    row_thresh = max(160, int(fw * 0.22))
    scroll_rows = np.where(cream.sum(axis=1) >= row_thresh)[0]
    runs = _find_contiguous_runs(scroll_rows, max_gap=max(28, int(fh * 0.08)))
    if not runs:
        return None

    best_rect: tuple[int, int, int, int] | None = None
    best_area = 0
    for ry0, ry1 in runs:
        band_h = ry1 - ry0 + 1
        if band_h < 140:
            continue
        col_thresh = max(100, int(band_h * 0.42))
        scroll_cols = np.where(cream[ry0 : ry1 + 1, :].sum(axis=0) >= col_thresh)[0]
        if len(scroll_cols) == 0:
            continue
        rx0, rx1 = int(scroll_cols[0]), int(scroll_cols[-1])
        sw = rx1 - rx0 + 1
        if sw < 320:
            continue
        aspect = sw / float(max(1, band_h))
        if 1.75 <= aspect <= 2.65:
            area = sw * band_h
            if area > best_area:
                best_area = area
                best_rect = (rx0, ry0, sw, band_h)

    if best_rect is None:
        return None

    sx0, sy0, sw, sh = best_rect
    scale = sw / SCROLL_W_REF
    gx = sx0 - SCROLL_X0_REL * scale
    gy = sy0 - SCROLL_Y0_REL * scale

    half_w = max(8, int(round(CARD_CROP_HALF_W_REF * scale)))
    half_h = max(10, int(round(CARD_CROP_HALF_H_REF * scale)))

    deck_valid = 0
    deck_centers: list[tuple[int, int]] = []
    for bx in SCROLL_DECK_XS_REL:
        cx_l = int(round(gx + bx * scale))
        cy_l = int(round(gy + SCROLL_DECK_Y_REL * scale))
        stats = _patch_cream_frac_and_std(frame_bgr, cx_l, cy_l, half_w, half_h)
        if stats is not None and stats[0] < 0.55 and stats[1] >= 28.0:
            deck_valid += 1
        deck_centers.append((offset_x + cx_l, offset_y + cy_l))

    if deck_valid < 8:
        return None

    icon_centers = tuple(
        (offset_x + int(round(gx + ix * scale)), offset_y + int(round(gy + SCROLL_ICON_Y_REL * scale)))
        for ix in SCROLL_ICON_XS_REL
    )

    bx0 = max(0, int(round(gx + SCROLL_START_BOX_REL[0] * scale)))
    by0 = max(0, int(round(gy + SCROLL_START_BOX_REL[1] * scale)))
    bx1 = min(fw, int(round(gx + SCROLL_START_BOX_REL[2] * scale)))
    by1 = min(fh, int(round(gy + SCROLL_START_BOX_REL[3] * scale)))
    start_visible = False
    if bx1 > bx0 + 20 and by1 > by0 + 14:
        roi = frame_bgr[by0:by1, bx0:bx1]
        red_btn = (roi[:, :, 2] >= 100) & (roi[:, :, 1] <= 48) & (roi[:, :, 0] <= 42)
        start_visible = float(red_btn.mean()) >= 0.16

    start_center = (
        offset_x + int(round(gx + SCROLL_START_CENTER_REL[0] * scale)),
        offset_y + int(round(gy + SCROLL_START_CENTER_REL[1] * scale)),
    )
    return ScrollCardBoard(
        gx=float(gx) + offset_x,
        gy=float(gy) + offset_y,
        scale=float(scale),
        scroll_box=(offset_x + sx0, offset_y + sy0, sw, sh),
        start_visible=start_visible,
        start_center=start_center,
        icon_centers=icon_centers,
        deck_centers=tuple(deck_centers),
    )


@dataclass
class ScrollCardSequenceSolver:
    """Pure-vision solver for TP Missions msn172 & msn174 (scroll sequence memory)."""

    state: str = "idle"
    card_back_ref: np.ndarray | None = None
    observed_targets: dict[int, tuple[float, np.ndarray]] = field(default_factory=dict)
    deck_crops: list[np.ndarray] = field(default_factory=list)
    answer_queue: list[int] = field(default_factory=list)
    round_started_at: float = 0.0
    next_click_at: float = 0.0
    cooldown_until: float = 0.0
    last_board_seen_at: float = 0.0

    def reset(self) -> None:
        self.state = "idle"
        self.observed_targets.clear()
        self.deck_crops.clear()
        self.answer_queue.clear()
        self.round_started_at = 0.0
        self.next_click_at = 0.0
        self.cooldown_until = 0.0
        self.last_board_seen_at = 0.0

    def _clear_round_buffers(self, now: float) -> None:
        self.observed_targets.clear()
        self.deck_crops.clear()
        self.answer_queue.clear()
        self.round_started_at = now
        self.next_click_at = 0.0

    def _is_back_crop(self, crop: np.ndarray) -> bool:
        if self.card_back_ref is not None and card_similarity(crop, self.card_back_ref) >= 0.72:
            return True
        return _is_card_back_like(crop)

    def step(
        self,
        frame_bgr: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> CardSolverAction | None:
        board = detect_scroll_card_board(frame_bgr, offset_x=offset_x, offset_y=offset_y)
        if board is None:
            if self.last_board_seen_at > 0.0 and (now - self.last_board_seen_at) > 3.0:
                self.reset()
            return None

        self.last_board_seen_at = now
        half_w = max(8, int(round(CARD_CROP_HALF_W_REF * board.scale)))
        half_h = max(10, int(round(CARD_CROP_HALF_H_REF * board.scale)))

        if board.start_visible:
            d0_x, d0_y = board.deck_centers[0]
            back_sample = crop_card_face(frame_bgr, d0_x - offset_x, d0_y - offset_y, half_w, half_h)
            if back_sample is not None and float(back_sample.std()) >= 25.0:
                self.card_back_ref = back_sample
            self._clear_round_buffers(now)
            self.state = "observing"
            return CardSolverAction(
                kind="click_start",
                click_point=board.start_center,
                description="klik Start ronde misi kartu (TP)",
                wait_seconds=0.14,
            )

        if self.state == "cooldown":
            if now >= self.cooldown_until:
                self.state = "idle"
            return CardSolverAction(
                kind="wait_result",
                click_point=None,
                description="menunggu hasil ronde kartu...",
                wait_seconds=0.10,
            )

        if self.state == "answering":
            if now < self.next_click_at:
                return CardSolverAction(
                    kind="wait_reveal",
                    click_point=None,
                    description="jeda antar klik kartu jawaban",
                    wait_seconds=0.04,
                )
            if not self.answer_queue:
                self.state = "cooldown"
                self.cooldown_until = now + 0.90
                return CardSolverAction(
                    kind="wait_result",
                    click_point=None,
                    description="jawaban kartu terkirim",
                    wait_seconds=0.12,
                )
            deck_idx = self.answer_queue.pop(0)
            self.next_click_at = now + 0.22
            if not self.answer_queue:
                self.state = "cooldown"
                self.cooldown_until = now + 0.90
            return CardSolverAction(
                kind="click_card",
                click_point=board.deck_centers[deck_idx],
                description=f"klik kartu urutan #{deck_idx + 1}",
                wait_seconds=0.06,
            )

        # Idle (if user clicked Start manually) or Observing reveal countdown
        if self.state == "idle":
            self._clear_round_buffers(now)
            self.state = "observing"

        if self.round_started_at > 0.0 and (now - self.round_started_at) > 25.0:
            self._clear_round_buffers(now)

        current_deck: list[np.ndarray] = []
        non_back_count = 0
        for dx, dy in board.deck_centers:
            crop = crop_card_face(frame_bgr, dx - offset_x, dy - offset_y, half_w, half_h)
            if crop is None:
                current_deck = []
                break
            current_deck.append(crop)
            if not self._is_back_crop(crop):
                non_back_count += 1
        if len(current_deck) == 10 and non_back_count >= 8:
            self.deck_crops = current_deck

        flipped_count = 0
        for idx, (ix, iy) in enumerate(board.icon_centers):
            lx, ly = ix - offset_x, iy - offset_y
            stats = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
            if stats is None or stats[0] >= 0.55 or stats[1] < 35.0:
                continue
            crop = crop_card_face(frame_bgr, lx, ly, half_w, half_h)
            if crop is None:
                continue
            is_back = self._is_back_crop(crop)
            if not is_back:
                sharp = float(crop.std())
                prev = self.observed_targets.get(idx)
                if prev is None or sharp > prev[0]:
                    self.observed_targets[idx] = (sharp, crop)
            elif idx in self.observed_targets:
                flipped_count += 1

        # Also count slots that visually shifted far from their stored face-up crop as flipped.
        if self.observed_targets and flipped_count < len(self.observed_targets):
            flipped_count = 0
            for idx, (_s, stored_crop) in self.observed_targets.items():
                ix, iy = board.icon_centers[idx]
                cur = crop_card_face(frame_bgr, ix - offset_x, iy - offset_y, half_w, half_h)
                if cur is None:
                    continue
                if self._is_back_crop(cur) or card_similarity(cur, stored_crop) < 0.62:
                    flipped_count += 1

        if (
            len(self.observed_targets) >= 2
            and len(self.deck_crops) == 10
            and flipped_count >= len(self.observed_targets)
        ):
            ordered_keys = sorted(self.observed_targets.keys())
            targets = [self.observed_targets[k][1] for k in ordered_keys]
            self.answer_queue = match_target_sequence_to_deck(targets, self.deck_crops)
            self.state = "answering"
            self.next_click_at = now + 0.12
            return CardSolverAction(
                kind="wait_reveal",
                click_point=None,
                description=f"kartu siap! menjawab {len(self.answer_queue)} urutan kartu...",
                wait_seconds=0.05,
            )

        return CardSolverAction(
            kind="wait_reveal",
            click_point=None,
            description=f"menghafal {len(self.observed_targets)} simbol kartu (deck={'OK' if len(self.deck_crops)==10 else '...'})",
            wait_seconds=0.08,
        )


@dataclass
class MemoryPairGridSolver:
    """Pure-vision solver for TP Missions msn170 & msn173 (5x4 20-card memory pair grid)."""

    known_faces: dict[int, np.ndarray] = field(default_factory=dict)
    card_back_ref: np.ndarray | None = None
    solved: set[int] = field(default_factory=set)
    pending_first_idx: int | None = None
    pending_pair_second: int | None = None
    last_click_at: float = 0.0

    def reset(self) -> None:
        self.known_faces.clear()
        self.solved.clear()
        self.card_back_ref = None
        self.pending_first_idx = None
        self.pending_pair_second = None
        self.last_click_at = 0.0

    def _slot_centers(self, fw: int, fh: int, ox: int, oy: int) -> tuple[float, list[tuple[int, int]]]:
        scale = min(fw / 960.0, fh / 780.0) if fw >= 480 else 1.0
        gx = (fw - 960.0 * scale) / 2.0
        gy = 0.0
        centers: list[tuple[int, int]] = []
        for ry in PAIR_GRID_YS_REL:
            for rx in PAIR_GRID_XS_REL:
                centers.append((ox + int(round(gx + rx * scale)), oy + int(round(gy + ry * scale))))
        return scale, centers

    def step(
        self,
        frame_bgr: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> CardSolverAction | None:
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 320 or frame_bgr.shape[1] < 480:
            return None
        fh, fw = frame_bgr.shape[:2]
        scale, centers = self._slot_centers(fw, fh, offset_x, offset_y)
        gx = (fw - 960.0 * scale) / 2.0

        sx0 = max(0, int(round(gx + PAIR_START_BOX_REL[0] * scale)))
        sy0 = max(0, int(round(PAIR_START_BOX_REL[1] * scale)))
        sx1 = min(fw, int(round(gx + PAIR_START_BOX_REL[2] * scale)))
        sy1 = min(fh, int(round(PAIR_START_BOX_REL[3] * scale)))
        if sx1 > sx0 + 20 and sy1 > sy0 + 16:
            s_roi = frame_bgr[sy0:sy1, sx0:sx1]
            red_btn = (s_roi[:, :, 2] >= 100) & (s_roi[:, :, 1] <= 48) & (s_roi[:, :, 0] <= 42)
            if float(red_btn.mean()) >= 0.22:
                self.reset()
                scx = offset_x + int(round(gx + PAIR_START_CENTER_REL[0] * scale))
                scy = offset_y + int(round(PAIR_START_CENTER_REL[1] * scale))
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_start",
                    click_point=(scx, scy),
                    description="klik Start misi kartu berpasangan (5x4)",
                    wait_seconds=0.18,
                )

        half_w = max(8, int(round(CARD_CROP_HALF_W_REF * scale)))
        half_h = max(10, int(round(CARD_CROP_HALF_H_REF * scale)))

        crops: list[np.ndarray | None] = []
        valid_cards = 0
        for cx, cy in centers:
            lx, ly = cx - offset_x, cy - offset_y
            st = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
            crop = crop_card_face(frame_bgr, lx, ly, half_w, half_h)
            if crop is not None and st is not None and st[1] >= 24.0:
                valid_cards += 1
            crops.append(crop)

        if valid_cards < 10:
            return None

        if self.card_back_ref is None:
            for crop in crops:
                if crop is not None and _is_card_back_like(crop):
                    self.card_back_ref = crop
                    break

        face_up_indices: list[int] = []
        for idx, crop in enumerate(crops):
            if crop is None:
                continue
            st = _patch_cream_frac_and_std(frame_bgr, centers[idx][0] - offset_x, centers[idx][1] - offset_y, half_w, half_h)
            if st is None or st[0] >= 0.55 or st[1] < 24.0:
                self.solved.add(idx)
                continue
            is_back = (
                self.card_back_ref is not None and card_similarity(crop, self.card_back_ref) >= 0.78
            ) or _is_card_back_like(crop)
            if not is_back:
                face_up_indices.append(idx)
                self.known_faces[idx] = crop

        if (now - self.last_click_at) < 0.24:
            return CardSolverAction(kind="wait_reveal", click_point=None, description="jeda balik kartu", wait_seconds=0.05)

        if self.pending_pair_second is not None:
            idx2 = self.pending_pair_second
            self.pending_pair_second = None
            if self.pending_first_idx is not None:
                self.solved.add(self.pending_first_idx)
                self.solved.add(idx2)
                self.pending_first_idx = None
            self.last_click_at = now
            return CardSolverAction(
                kind="click_card",
                click_point=centers[idx2],
                description=f"pasangkan kartu #{idx2 + 1}",
                wait_seconds=0.14,
            )

        # If one unknown card just flipped face-up, check if its pair is already known!
        if self.pending_first_idx is not None and self.pending_first_idx in self.known_faces:
            first_crop = self.known_faces[self.pending_first_idx]
            best_idx: int | None = None
            best_sim = 0.84
            for k_idx, k_crop in self.known_faces.items():
                if k_idx == self.pending_first_idx or k_idx in self.solved:
                    continue
                sim = card_similarity(first_crop, k_crop)
                if sim >= best_sim:
                    best_sim = sim
                    best_idx = k_idx
            first_idx = self.pending_first_idx
            self.pending_first_idx = None
            if best_idx is not None:
                self.solved.add(first_idx)
                self.solved.add(best_idx)
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[best_idx],
                    description=f"cocokkan pasangan #{first_idx + 1} -> #{best_idx + 1}",
                    wait_seconds=0.14,
                )

        # Look for any known matching pair not yet solved
        known_unsolved = [i for i in sorted(self.known_faces) if i not in self.solved and i not in face_up_indices]
        for i_pos, idx_a in enumerate(known_unsolved):
            for idx_b in known_unsolved[i_pos + 1 :]:
                if card_similarity(self.known_faces[idx_a], self.known_faces[idx_b]) >= 0.84:
                    self.pending_first_idx = idx_a
                    self.pending_pair_second = idx_b
                    self.last_click_at = now
                    return CardSolverAction(
                        kind="click_card",
                        click_point=centers[idx_a],
                        description=f"buka pasangan hafalan #{idx_a + 1}",
                        wait_seconds=0.08,
                    )

        # Otherwise probe next unseen unsolved card
        for idx in range(len(centers)):
            if idx not in self.solved and idx not in self.known_faces and idx not in face_up_indices:
                self.pending_first_idx = idx
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[idx],
                    description=f"buka kartu #{idx + 1}",
                    wait_seconds=0.08,
                )

        # Fallback: click any unsolved face-down card
        for idx in range(len(centers)):
            if idx not in self.solved and idx not in face_up_indices:
                self.pending_first_idx = idx
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[idx],
                    description=f"buka ulang kartu #{idx + 1}",
                    wait_seconds=0.08,
                )

        return None
