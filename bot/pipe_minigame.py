"""Pure-vision solver for Ninja Saga 'Ujian Sambung Ujung' (Pipe Puzzle Solver).

Ported directly from the standalone PipePuzzleSolver (BoardDetector + SolverEngine):
- Auto-detects the square orange/lit pipe grid (5x5 through 15x15) using integral images
  and vectorized multi-cell alignment scoring.
- Classifies every pipe tile (Straight, Elbow, T-Shape, Cross) and its current orientation.
- Detects Start (glowing yellow icon) and End (white icon) ports on any of the 4 outer edges.
- Computes the exact minimum-click simple path using fast Dijkstra + exact A* simple-path
  fallback with reverse-Dijkstra heuristic and arbitrary-precision visited bitmask.
- Dispatches rotation clicks steadily (~100ms apart so Flash registers every 90° CW turn)
  and waits cleanly for stage transition so solved tiles are never double-rotated.

Safety invariant:
- NEVER clicks token purchase buttons (``buy T 30`` / Extra Time / Extra Life).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
import heapq
import math

import cv2
import numpy as np


class DirMask(IntFlag):
    NONE = 0
    UP = 1
    RIGHT = 2
    DOWN = 4
    LEFT = 8


class PipeType(IntEnum):
    EMPTY = 0
    STRAIGHT = 1
    ELBOW = 2
    TSHAPE = 3
    CROSS = 4


INDEX_TO_MASK: tuple[DirMask, ...] = (
    DirMask.UP,
    DirMask.RIGHT,
    DirMask.DOWN,
    DirMask.LEFT,
)
DR: tuple[int, ...] = (-1, 0, 1, 0)
DC: tuple[int, ...] = (0, 1, 0, -1)

ELBOW_MASKS_CW: tuple[DirMask, ...] = (
    DirMask.UP | DirMask.RIGHT,
    DirMask.RIGHT | DirMask.DOWN,
    DirMask.DOWN | DirMask.LEFT,
    DirMask.LEFT | DirMask.UP,
)
STRAIGHT_MASKS: tuple[DirMask, ...] = (
    DirMask.LEFT | DirMask.RIGHT,
    DirMask.UP | DirMask.DOWN,
)
T_MASKS_CW: tuple[DirMask, ...] = (
    DirMask.UP | DirMask.RIGHT | DirMask.DOWN,
    DirMask.RIGHT | DirMask.DOWN | DirMask.LEFT,
    DirMask.DOWN | DirMask.LEFT | DirMask.UP,
    DirMask.LEFT | DirMask.UP | DirMask.RIGHT,
)
CROSS_MASKS: tuple[DirMask, ...] = (
    DirMask.UP | DirMask.RIGHT | DirMask.DOWN | DirMask.LEFT,
)

_MASK_TO_DIR_INDEX: dict[DirMask, int] = {
    DirMask.UP: 0,
    DirMask.RIGHT: 1,
    DirMask.DOWN: 2,
    DirMask.LEFT: 3,
}

_ELBOW_INDEX: dict[DirMask, int] = {m: i for i, m in enumerate(ELBOW_MASKS_CW)}
_T_INDEX: dict[DirMask, int] = {m: i for i, m in enumerate(T_MASKS_CW)}


def classify_mask(mask: DirMask) -> PipeType:
    bits = int(mask).bit_count()
    if bits == 0:
        return PipeType.EMPTY
    if bits == 4:
        return PipeType.CROSS
    if bits == 3:
        return PipeType.TSHAPE
    if bits == 2:
        if mask == (DirMask.LEFT | DirMask.RIGHT) or mask == (DirMask.UP | DirMask.DOWN):
            return PipeType.STRAIGHT
        return PipeType.ELBOW
    return PipeType.EMPTY


def valid_orientations(ptype: PipeType) -> tuple[DirMask, ...]:
    if ptype == PipeType.STRAIGHT:
        return STRAIGHT_MASKS
    if ptype == PipeType.ELBOW:
        return ELBOW_MASKS_CW
    if ptype == PipeType.TSHAPE:
        return T_MASKS_CW
    if ptype == PipeType.CROSS:
        return CROSS_MASKS
    return ()


def rotation_clicks(
    ptype: PipeType,
    current_mask: DirMask,
    target_mask: DirMask,
    clockwise: bool = True,
) -> int:
    if current_mask == target_mask:
        return 0
    if ptype == PipeType.CROSS:
        return 0
    if ptype == PipeType.STRAIGHT:
        return 0 if current_mask == target_mask else 1
    if ptype == PipeType.ELBOW:
        cur = _ELBOW_INDEX.get(current_mask, -1)
        tgt = _ELBOW_INDEX.get(target_mask, -1)
        if cur < 0 or tgt < 0:
            return 999
        return ((tgt - cur) % 4) if clockwise else ((cur - tgt) % 4)
    if ptype == PipeType.TSHAPE:
        cur = _T_INDEX.get(current_mask, -1)
        tgt = _T_INDEX.get(target_mask, -1)
        if cur < 0 or tgt < 0:
            return 999
        return ((tgt - cur) % 4) if clockwise else ((cur - tgt) % 4)
    return 999


def rotate_cw(mask: DirMask, steps: int = 1) -> DirMask:
    m = mask
    for _ in range(steps % 4):
        nxt = DirMask.NONE
        if m & DirMask.UP:
            nxt |= DirMask.RIGHT
        if m & DirMask.RIGHT:
            nxt |= DirMask.DOWN
        if m & DirMask.DOWN:
            nxt |= DirMask.LEFT
        if m & DirMask.LEFT:
            nxt |= DirMask.UP
        m = nxt
    return m


def mask_to_short_str(mask: DirMask) -> str:
    s = ""
    if mask & DirMask.UP:
        s += "U"
    if mask & DirMask.RIGHT:
        s += "R"
    if mask & DirMask.DOWN:
        s += "D"
    if mask & DirMask.LEFT:
        s += "L"
    return s or "--"


# ---------------------------------------------------------------------------
# Board & Solution data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellInfo:
    pipe_type: PipeType
    current_mask: DirMask
    score_up: float = 0.0
    score_right: float = 0.0
    score_down: float = 0.0
    score_left: float = 0.0
    is_lit: bool = False


@dataclass(frozen=True)
class PortInfo:
    row: int = 0
    col: int = 0
    edge: DirMask = DirMask.NONE
    found: bool = False
    confidence: float = 0.0
    yellow_glow: float = 0.0


@dataclass
class PipeBoard:
    rows: int
    cols: int
    cells: list[list[CellInfo]]
    start_port: PortInfo = field(default_factory=PortInfo)
    end_port: PortInfo = field(default_factory=PortInfo)
    grid_rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (x, y, w, h)
    cell_size: float = 0.0
    alignment_score_per_cell: float = -1e9
    debug_info: str = ""

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        gx, gy, gw, gh = self.grid_rect
        cw = gw / max(1, self.cols)
        ch = gh / max(1, self.rows)
        return (int(round(gx + (col + 0.5) * cw)), int(round(gy + (row + 0.5) * ch)))

    @property
    def valid_pipe_ratio(self) -> float:
        total = self.rows * self.cols
        if total <= 0:
            return 0.0
        non_empty = sum(
            1
            for r in range(self.rows)
            for c in range(self.cols)
            if self.cells[r][c].pipe_type != PipeType.EMPTY
        )
        return non_empty / float(total)


@dataclass(frozen=True)
class SolutionStep:
    row: int
    col: int
    pipe_type: PipeType
    current_mask: DirMask
    target_mask: DirMask
    enter_dir: DirMask
    exit_dir: DirMask
    clicks_needed: int


@dataclass
class PipeSolveResult:
    found: bool = False
    total_clicks: int = 0
    tiles_to_click: int = 0
    path: list[SolutionStep] = field(default_factory=list)
    error_message: str = ""
    used_exact_simple_path_fallback: bool = False


@dataclass(frozen=True)
class PipeAction:
    """Decision returned by :class:`PipePuzzleSolver`."""

    kind: str  # "click_pipe" | "click_play" | "wait_stable" | "wait_stage"
    point: tuple[int, int] | None = None
    box: tuple[int, int, int, int] | None = None
    description: str = ""
    wait_seconds: float = 0.10


# ---------------------------------------------------------------------------
# Fast vectorized BoardDetector
# ---------------------------------------------------------------------------

@dataclass
class _PreparedImage:
    width: int
    height: int
    frame: np.ndarray
    orange_sat: np.ndarray  # shape (H+1, W+1), int32
    any_pipe_sat: np.ndarray  # shape (H+1, W+1), int32
    has_rough_bounds: bool = False
    rough_min_x: int = 0
    rough_max_x: int = 0
    rough_min_y: int = 0
    rough_max_y: int = 0


def _find_major_range_1d(counts: np.ndarray, peak_threshold: int, min_band_len: int) -> tuple[int, int]:
    length = int(counts.shape[0])
    min_idx = length
    max_idx = -1
    i = 0
    while i < length:
        if counts[i] <= 2:
            i += 1
            continue
        b_start = i
        b_max = 0
        while i < length and counts[i] > 2:
            val = int(counts[i])
            if val > b_max:
                b_max = val
            i += 1
        b_end = i - 1
        b_len = b_end - b_start + 1
        if b_max >= peak_threshold and b_len >= min_band_len:
            if b_start < min_idx:
                min_idx = b_start
            if b_end > max_idx:
                max_idx = b_end
    if min_idx > max_idx:
        best_p = int(np.argmax(counts))
        min_idx = max(0, best_p - length // 4)
        max_idx = min(length - 1, best_p + length // 4)
    return min_idx, max_idx


def _prepare_image(frame: np.ndarray) -> _PreparedImage:
    h, w = frame.shape[:2]
    b = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)

    is_orange = (r > 140) & (g > 70) & ((r - b) > 45) & ((r - g) > 12)
    is_lit = (r > 195) & (g > 185) & (b > 105)
    is_any = is_orange | is_lit

    orange_u8 = is_orange.astype(np.uint8)
    any_u8 = is_any.astype(np.uint8)
    orange_sat = cv2.integral(orange_u8, sdepth=cv2.CV_32S)
    any_pipe_sat = cv2.integral(any_u8, sdepth=cv2.CV_32S)

    prep = _PreparedImage(
        width=w,
        height=h,
        frame=frame,
        orange_sat=orange_sat,
        any_pipe_sat=any_pipe_sat,
    )

    row_orange = orange_u8.sum(axis=1)
    max_row_o = int(row_orange.max()) if row_orange.size else 0
    if max_row_o < 20:
        return prep

    min_band_y = max(5, h // 120)
    min_band_x = max(5, w // 120)

    row_thresh = max(14, int(max_row_o * 0.22))
    rough_min_y, rough_max_y = _find_major_range_1d(row_orange, row_thresh, min_band_y)

    col_in_y = orange_u8[rough_min_y : rough_max_y + 1, :].sum(axis=0)
    max_col_o = int(col_in_y.max()) if col_in_y.size else 0
    if max_col_o < 14:
        return prep
    col_thresh = max(14, int(max_col_o * 0.22))
    rough_min_x, rough_max_x = _find_major_range_1d(col_in_y, col_thresh, min_band_x)

    row_in_x = orange_u8[:, rough_min_x : rough_max_x + 1].sum(axis=1)
    max_row_in_x = int(row_in_x.max()) if row_in_x.size else 0
    row_thresh2 = max(14, int(max_row_in_x * 0.22))
    rough_min_y, rough_max_y = _find_major_range_1d(row_in_x, row_thresh2, min_band_y)

    while rough_min_x > 0 and col_in_y[rough_min_x - 1] > 2:
        rough_min_x -= 1
    while rough_max_x < w - 1 and col_in_y[rough_max_x + 1] > 2:
        rough_max_x += 1
    while rough_min_y > 0 and row_in_x[rough_min_y - 1] > 2:
        rough_min_y -= 1
    while rough_max_y < h - 1 and row_in_x[rough_max_y + 1] > 2:
        rough_max_y += 1

    rough_w = rough_max_x - rough_min_x + 1
    rough_h = rough_max_y - rough_min_y + 1
    if rough_w < 40 or rough_h < 40:
        return prep

    prep.has_rough_bounds = True
    prep.rough_min_x = rough_min_x
    prep.rough_max_x = rough_max_x
    prep.rough_min_y = rough_min_y
    prep.rough_max_y = rough_max_y
    return prep


def _rect_density_scalar(sat: np.ndarray, w: int, h: int, x0: float, y0: float, x1: float, y1: float) -> float:
    ix0 = max(0, min(w, int(round(x0))))
    iy0 = max(0, min(h, int(round(y0))))
    ix1 = max(0, min(w, int(round(x1))))
    iy1 = max(0, min(h, int(round(y1))))
    area = (ix1 - ix0) * (iy1 - iy0)
    if area <= 0:
        return 0.0
    total = int(sat[iy1, ix1] - sat[iy0, ix1] - sat[iy1, ix0] + sat[iy0, ix0])
    return total / float(area)


def _rect_density_grid(
    sat: np.ndarray,
    w: int,
    h: int,
    xs0: np.ndarray,
    ys0: np.ndarray,
    xs1: np.ndarray,
    ys1: np.ndarray,
) -> np.ndarray:
    """Vectorized 2D rect density for all (rows, cols) grid cells at once."""
    ix0 = np.clip(np.rint(xs0).astype(np.int32), 0, w)
    iy0 = np.clip(np.rint(ys0).astype(np.int32), 0, h)
    ix1 = np.clip(np.rint(xs1).astype(np.int32), 0, w)
    iy1 = np.clip(np.rint(ys1).astype(np.int32), 0, h)

    dx = np.maximum(0, ix1 - ix0)
    dy = np.maximum(0, iy1 - iy0)
    area = np.outer(dy, dx).astype(np.float64)
    sums = (
        sat[np.ix_(iy1, ix1)]
        - sat[np.ix_(iy0, ix1)]
        - sat[np.ix_(iy1, ix0)]
        + sat[np.ix_(iy0, ix0)]
    ).astype(np.float64)
    return np.where(area > 0.0, sums / np.maximum(1.0, area), 0.0)


def _score_grid_candidate(
    any_sat: np.ndarray,
    orange_sat: np.ndarray,
    w: int,
    h: int,
    x0: float,
    y0: float,
    s: float,
    rows: int,
    cols: int,
) -> float:
    cx = x0 + np.arange(cols, dtype=np.float64) * s
    cy = y0 + np.arange(rows, dtype=np.float64) * s

    center = _rect_density_grid(any_sat, w, h, cx + s * 0.36, cy + s * 0.36, cx + s * 0.64, cy + s * 0.64)
    score = float(np.sum(center * 3.5) - np.count_nonzero(center < 0.20) * 4.0)

    c_tl = _rect_density_grid(any_sat, w, h, cx + s * 0.05, cy + s * 0.05, cx + s * 0.24, cy + s * 0.24)
    c_tr = _rect_density_grid(any_sat, w, h, cx + s * 0.76, cy + s * 0.05, cx + s * 0.95, cy + s * 0.24)
    c_bl = _rect_density_grid(any_sat, w, h, cx + s * 0.05, cy + s * 0.76, cx + s * 0.24, cy + s * 0.95)
    c_br = _rect_density_grid(any_sat, w, h, cx + s * 0.76, cy + s * 0.76, cx + s * 0.95, cy + s * 0.95)
    score -= float(np.sum(c_tl + c_tr + c_bl + c_br) * 6.5)

    s_u = _rect_density_grid(any_sat, w, h, cx + s * 0.36, cy + s * 0.05, cx + s * 0.64, cy + s * 0.25)
    s_r = _rect_density_grid(any_sat, w, h, cx + s * 0.75, cy + s * 0.36, cx + s * 0.95, cy + s * 0.64)
    s_d = _rect_density_grid(any_sat, w, h, cx + s * 0.36, cy + s * 0.75, cx + s * 0.64, cy + s * 0.95)
    s_l = _rect_density_grid(any_sat, w, h, cx + s * 0.05, cy + s * 0.36, cx + s * 0.25, cy + s * 0.64)

    arms = np.stack((s_u, s_r, s_d, s_l), axis=-1)
    arms.sort(axis=-1)
    score += float(np.sum((arms[:, :, 2] + arms[:, :, 3]) * 1.4 - (arms[:, :, 0] + arms[:, :, 1]) * 2.5))

    pad = max(8.0, s * 0.25)
    gw = cols * s
    gh = rows * s
    out_l = _rect_density_scalar(orange_sat, w, h, x0 - pad, y0, x0 - 2.0, y0 + gh)
    out_r = _rect_density_scalar(orange_sat, w, h, x0 + gw + 2.0, y0, x0 + gw + pad, y0 + gh)
    out_t = _rect_density_scalar(orange_sat, w, h, x0, y0 - pad, x0 + gw, y0 - 2.0)
    out_b = _rect_density_scalar(orange_sat, w, h, x0, y0 + gh + 2.0, x0 + gw, y0 + gh + pad)
    score -= (out_l + out_r + out_t + out_b) * (rows * cols * 4.0)
    return score


def _coarse_find_grid(prep: _PreparedImage, rows: int, cols: int) -> tuple[int, float, float, float, float]:
    w, h = prep.width, prep.height
    rough_w = float(prep.rough_max_x - prep.rough_min_x + 1)
    rough_h = float(prep.rough_max_y - prep.rough_min_y + 1)

    s_base = max(rough_w / cols, rough_h / rows)
    s_min = max(10.0, s_base * 0.94)
    s_max = max(rough_w / max(1.0, cols - 0.78), rough_h / max(1.0, rows - 0.78)) * 1.04
    if s_max < s_min + 1.5:
        s_max = s_min + 3.0

    best_score = -1e18
    best_x = float(prep.rough_min_x)
    best_y = float(prep.rough_min_y)
    best_s = s_base

    s_steps = 10 if rows >= 10 else 14
    max_xy_steps = 6 if rows >= 10 else 8

    for si in range(s_steps + 1):
        s = s_min + (s_max - s_min) * si / s_steps
        grid_w = s * cols
        grid_h = s * rows

        x_low = min(prep.rough_min_x, prep.rough_max_x + 1 - grid_w) - 0.04 * s
        x_high = max(prep.rough_min_x, prep.rough_max_x + 1 - grid_w) + 0.04 * s
        x_center = (prep.rough_min_x + prep.rough_max_x + 1 - grid_w) * 0.5
        x_low = max(0.0, min(x_low, x_center - 0.06 * s))
        x_high = min(w - grid_w, max(x_high, x_center + 0.06 * s))

        y_low = min(prep.rough_min_y, prep.rough_max_y + 1 - grid_h) - 0.04 * s
        y_high = max(prep.rough_min_y, prep.rough_max_y + 1 - grid_h) + 0.04 * s
        y_center = (prep.rough_min_y + prep.rough_max_y + 1 - grid_h) * 0.5
        y_low = max(0.0, min(y_low, y_center - 0.06 * s))
        y_high = min(h - grid_h, max(y_high, y_center + 0.06 * s))

        if x_high < x_low:
            m = max(0.0, min(w - grid_w, x_center))
            x_low = x_high = m
        if y_high < y_low:
            m = max(0.0, min(h - grid_h, y_center))
            y_low = y_high = m

        x_steps = max(1, min(max_xy_steps, int(math.ceil((x_high - x_low) / max(2.0, s * 0.07)))))
        y_steps = max(1, min(max_xy_steps, int(math.ceil((y_high - y_low) / max(2.0, s * 0.07)))))

        for xi in range(x_steps + 1):
            cx0 = x_low + (x_high - x_low) * xi / x_steps
            for yi in range(y_steps + 1):
                cy0 = y_low + (y_high - y_low) * yi / y_steps
                sc = _score_grid_candidate(prep.any_pipe_sat, prep.orange_sat, w, h, cx0, cy0, s, rows, cols)
                if sc > best_score:
                    best_score = sc
                    best_x = cx0
                    best_y = cy0
                    best_s = s

    return (rows, best_x, best_y, best_s, best_score / float(rows * cols))


def _refine_grid_local(
    prep: _PreparedImage,
    rows: int,
    cols: int,
    best_x: float,
    best_y: float,
    best_s: float,
) -> tuple[float, float, float, float]:
    w, h = prep.width, prep.height
    best_score = _score_grid_candidate(prep.any_pipe_sat, prep.orange_sat, w, h, best_x, best_y, best_s, rows, cols)
    step_s = max(0.35, best_s * 0.025)
    step_xy = max(1.0, best_s * 0.04)

    for _ in range(3):
        cur_x, cur_y, cur_s = best_x, best_y, best_s
        for ds in (-2, -1, 0, 1, 2):
            ns = cur_s + ds * step_s
            if ns < 10.0:
                continue
            for dx in (-2, -1, 0, 1, 2):
                nx = cur_x + dx * step_xy
                if nx < 0.0 or nx + ns * cols > w:
                    continue
                for dy in (-2, -1, 0, 1, 2):
                    ny = cur_y + dy * step_xy
                    if ny < 0.0 or ny + ns * rows > h:
                        continue
                    sc = _score_grid_candidate(prep.any_pipe_sat, prep.orange_sat, w, h, nx, ny, ns, rows, cols)
                    if sc > best_score:
                        best_score = sc
                        best_x = nx
                        best_y = ny
                        best_s = ns
        step_s *= 0.45
        step_xy *= 0.45

    return best_x, best_y, best_s, best_score / float(rows * cols)


@dataclass(frozen=True)
class _PortCandidate:
    row: int
    col: int
    edge: DirMask
    cap_score: float
    body_bright: float
    yellow_glow: float
    combined_score: float


def _measure_cap(frame: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    h, w = frame.shape[:2]
    ix0 = max(0, int(math.floor(x0)))
    iy0 = max(0, int(math.floor(y0)))
    ix1 = min(w, int(math.ceil(x1)))
    iy1 = min(h, int(math.ceil(y1)))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    roi = frame[iy0:iy1, ix0:ix1]
    hit = (roi[:, :, 2] > 195) & (roi[:, :, 1] > 195) & (roi[:, :, 0] > 150)
    return float(np.count_nonzero(hit)) / float(hit.size)


def _measure_body_and_glow(frame: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
    h, w = frame.shape[:2]
    ix0 = max(0, int(math.floor(x0)))
    iy0 = max(0, int(math.floor(y0)))
    ix1 = min(w, int(math.ceil(x1)))
    iy1 = min(h, int(math.ceil(y1)))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0
    roi = frame[iy0:iy1, ix0:ix1]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    bright = (r > 205) & (g > 205) & (b > 155)
    yglow = (r > 100) & (g > 100) & (np.abs(r - g) < 48) & ((np.minimum(r, g) - b) > 30)
    tot = float(b.size)
    return float(np.count_nonzero(bright)) / tot, float(np.count_nonzero(yglow)) / tot


def _evaluate_port_slot(
    frame: np.ndarray,
    row: int,
    col: int,
    edge: DirMask,
    cap_x0: float,
    cap_y0: float,
    cap_x1: float,
    cap_y1: float,
    body_x0: float,
    body_y0: float,
    body_x1: float,
    body_y1: float,
) -> _PortCandidate:
    cap_bright = _measure_cap(frame, cap_x0, cap_y0, cap_x1, cap_y1)
    body_bright, body_yellow = _measure_body_and_glow(frame, body_x0, body_y0, body_x1, body_y1)
    combined = cap_bright * 0.70 + body_bright * 0.30
    if cap_bright < 0.14:
        combined *= 0.1
    return _PortCandidate(
        row=row,
        col=col,
        edge=edge,
        cap_score=cap_bright,
        body_bright=body_bright,
        yellow_glow=body_yellow,
        combined_score=combined,
    )


def _is_same_icon_bleed(a: _PortCandidate, b: _PortCandidate) -> bool:
    if a.edge != b.edge:
        return False
    if abs(a.row - b.row) + abs(a.col - b.col) > 1:
        return False
    return (a.yellow_glow > 0.04) == (b.yellow_glow > 0.04)


def _detect_ports(frame: np.ndarray, board: PipeBoard) -> None:
    gx, gy, gw, gh = board.grid_rect
    gr_right = gx + gw
    gr_bottom = gy + gh
    rows, cols = board.rows, board.cols
    cw = gw / max(1, cols)
    ch = gh / max(1, rows)
    cap_reach_x = max(cw * 0.25, 10.0)
    cap_reach_y = max(ch * 0.25, 10.0)
    body_reach_x = max(cw * 1.25, 55.0)
    body_reach_y = max(ch * 1.25, 55.0)

    candidates: list[_PortCandidate] = []
    for r in range(rows):
        candidates.append(
            _evaluate_port_slot(
                frame, r, 0, DirMask.LEFT,
                gx - cap_reach_x, gy + (r + 0.34) * ch, gx - 1.0, gy + (r + 0.66) * ch,
                gx - body_reach_x, gy + (r + 0.05) * ch, gx - cw * 0.12, gy + (r + 0.95) * ch,
            )
        )
        candidates.append(
            _evaluate_port_slot(
                frame, r, cols - 1, DirMask.RIGHT,
                gr_right + 1.0, gy + (r + 0.34) * ch, gr_right + cap_reach_x, gy + (r + 0.66) * ch,
                gr_right + cw * 0.12, gy + (r + 0.05) * ch, gr_right + body_reach_x, gy + (r + 0.95) * ch,
            )
        )
    for c in range(cols):
        candidates.append(
            _evaluate_port_slot(
                frame, 0, c, DirMask.UP,
                gx + (c + 0.34) * cw, gy - cap_reach_y, gx + (c + 0.66) * cw, gy - 1.0,
                gx + (c + 0.05) * cw, gy - body_reach_y, gx + (c + 0.95) * cw, gy - ch * 0.12,
            )
        )
        candidates.append(
            _evaluate_port_slot(
                frame, rows - 1, c, DirMask.DOWN,
                gx + (c + 0.34) * cw, gr_bottom + 1.0, gx + (c + 0.66) * cw, gr_bottom + cap_reach_y,
                gx + (c + 0.05) * cw, gr_bottom + ch * 0.12, gx + (c + 0.95) * cw, gr_bottom + body_reach_y,
            )
        )

    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    valid = [c for c in candidates if c.cap_score >= 0.14]

    if len(valid) >= 2:
        p0 = valid[0]
        p1 = valid[1]
        if _is_same_icon_bleed(p0, p1):
            for cand in valid[2:]:
                if not _is_same_icon_bleed(p0, cand):
                    p1 = cand
                    break
        if p0.yellow_glow >= p1.yellow_glow:
            start_c, end_c = p0, p1
        else:
            start_c, end_c = p1, p0
        board.start_port = PortInfo(
            row=start_c.row,
            col=start_c.col,
            edge=start_c.edge,
            found=True,
            confidence=start_c.combined_score,
            yellow_glow=start_c.yellow_glow,
        )
        board.end_port = PortInfo(
            row=end_c.row,
            col=end_c.col,
            edge=end_c.edge,
            found=True,
            confidence=end_c.combined_score,
            yellow_glow=end_c.yellow_glow,
        )
    elif len(valid) == 1:
        p0 = valid[0]
        port = PortInfo(
            row=p0.row,
            col=p0.col,
            edge=p0.edge,
            found=True,
            confidence=p0.combined_score,
            yellow_glow=p0.yellow_glow,
        )
        if p0.yellow_glow > 0.03:
            board.start_port = port
        else:
            board.end_port = port


def _build_board_from_grid(
    prep: _PreparedImage,
    rows: int,
    cols: int,
    grid_rect: tuple[float, float, float, float],
    score_per_cell: float,
    diag: str,
) -> PipeBoard:
    gx, gy, gw, gh = grid_rect
    cells: list[list[CellInfo]] = [
        [CellInfo(pipe_type=PipeType.EMPTY, current_mask=DirMask.NONE) for _ in range(cols)]
        for _ in range(rows)
    ]
    board = PipeBoard(
        rows=rows,
        cols=cols,
        cells=cells,
        grid_rect=grid_rect,
        cell_size=(gw / max(1, cols) + gh / max(1, rows)) * 0.5,
        alignment_score_per_cell=score_per_cell,
        debug_info=diag,
    )
    if gw < 30.0 or gh < 30.0:
        return board

    w, h = prep.width, prep.height
    cw = gw / cols
    ch = gh / rows
    cx_arr = gx + np.arange(cols, dtype=np.float64) * cw
    cy_arr = gy + np.arange(rows, dtype=np.float64) * ch

    s_u_grid = _rect_density_grid(prep.any_pipe_sat, w, h, cx_arr + cw * 0.36, cy_arr + ch * 0.05, cx_arr + cw * 0.64, cy_arr + ch * 0.25)
    s_r_grid = _rect_density_grid(prep.any_pipe_sat, w, h, cx_arr + cw * 0.75, cy_arr + ch * 0.36, cx_arr + cw * 0.95, cy_arr + ch * 0.64)
    s_d_grid = _rect_density_grid(prep.any_pipe_sat, w, h, cx_arr + cw * 0.36, cy_arr + ch * 0.75, cx_arr + cw * 0.64, cy_arr + ch * 0.95)
    s_l_grid = _rect_density_grid(prep.any_pipe_sat, w, h, cx_arr + cw * 0.05, cy_arr + ch * 0.36, cx_arr + cw * 0.25, cy_arr + ch * 0.64)
    center_orange_grid = _rect_density_grid(prep.orange_sat, w, h, cx_arr + cw * 0.38, cy_arr + ch * 0.38, cx_arr + cw * 0.62, cy_arr + ch * 0.62)
    center_any_grid = _rect_density_grid(prep.any_pipe_sat, w, h, cx_arr + cw * 0.38, cy_arr + ch * 0.38, cx_arr + cw * 0.62, cy_arr + ch * 0.62)

    thresh = 0.26
    for r in range(rows):
        for c in range(cols):
            s_u = float(s_u_grid[r, c])
            s_r = float(s_r_grid[r, c])
            s_d = float(s_d_grid[r, c])
            s_l = float(s_l_grid[r, c])
            c_orange = float(center_orange_grid[r, c])
            c_any = float(center_any_grid[r, c])
            is_lit = c_any > 0.30 and c_orange < c_any * 0.35

            mask = DirMask.NONE
            if s_u >= thresh:
                mask |= DirMask.UP
            if s_r >= thresh:
                mask |= DirMask.RIGHT
            if s_d >= thresh:
                mask |= DirMask.DOWN
            if s_l >= thresh:
                mask |= DirMask.LEFT

            if int(mask).bit_count() == 1 and c_any > 0.25:
                arr = (s_u, s_r, s_d, s_l)
                order = sorted(range(4), key=lambda k: arr[k], reverse=True)
                if arr[order[1]] > 0.10:
                    mask = INDEX_TO_MASK[order[0]] | INDEX_TO_MASK[order[1]]

            board.cells[r][c] = CellInfo(
                pipe_type=classify_mask(mask),
                current_mask=mask,
                score_up=s_u,
                score_right=s_r,
                score_down=s_d,
                score_left=s_l,
                is_lit=is_lit,
            )

    _detect_ports(prep.frame, board)
    return board


def detect_pipe_board(
    frame: np.ndarray,
    *,
    min_dim: int = 5,
    max_dim: int = 12,
    min_alignment_score: float = 0.85,
) -> PipeBoard | None:
    """Auto-detect Pipe Puzzle grid (min_dim..max_dim) + Start/End ports from a BGR frame."""
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return None
    prep = _prepare_image(frame)
    if not prep.has_rough_bounds:
        return None

    coarse_list = [_coarse_find_grid(prep, n, n) for n in range(min_dim, max_dim + 1)]
    coarse_list.sort(key=lambda item: item[4], reverse=True)

    best: PipeBoard | None = None
    best_metric = -1e18

    for dim, cx, cy, cs, _coarse_spc in coarse_list[:2]:
        rx, ry, rs, fine_spc = _refine_grid_local(prep, dim, dim, cx, cy, cs)
        grid_rect = (rx, ry, rs * dim, rs * dim)
        diag = f"AutoGrid {dim}x{dim}: ({rx:.1f},{ry:.1f}) cell={rs:.1f}px score/cell={fine_spc:.2f}"
        cand = _build_board_from_grid(prep, dim, dim, grid_rect, fine_spc, diag)
        metric = cand.alignment_score_per_cell + (0.30 if (cand.start_port.found and cand.end_port.found) else 0.0)
        if best is None or metric > best_metric:
            best_metric = metric
            best = cand

    if best is None:
        return None
    if best.alignment_score_per_cell < min_alignment_score:
        return None
    if best.valid_pipe_ratio < 0.65:
        return None
    return best


def is_pipe_puzzle_screen(frame: np.ndarray) -> bool:
    """Return True if frame cleanly displays an active Pipe Puzzle board with both ports."""
    board = detect_pipe_board(frame)
    return bool(board is not None and board.start_port.found and board.end_port.found)


# ---------------------------------------------------------------------------
# Exact Minimum-Click Solver (Dijkstra + Reverse-Heuristic Simple-Path A*)
# ---------------------------------------------------------------------------

_COST_CLICK = 10000
_COST_TILE_CLICKED = 100
_COST_STEP = 1
_INF = 10**9


def _state_id(r: int, c: int, enter_dir: int, cols: int) -> int:
    return ((r * cols + c) << 2) | enter_dir


def _is_simple_path(steps: list[SolutionStep]) -> bool:
    seen: set[tuple[int, int]] = set()
    for st in steps:
        pos = (st.row, st.col)
        if pos in seen:
            return False
        seen.add(pos)
    return True


def _compute_reverse_heuristic(board: PipeBoard, clockwise: bool) -> list[int]:
    R, C = board.rows, board.cols
    total_states = R * C * 4
    h = [_INF] * total_states

    er, ec = board.end_port.row, board.end_port.col
    e_exit = _MASK_TO_DIR_INDEX.get(board.end_port.edge, -1)
    if e_exit < 0:
        return h
    e_exit_mask = INDEX_TO_MASK[e_exit]

    pq: list[tuple[int, int]] = []
    end_cell = board.cells[er][ec]
    for ori in valid_orientations(end_cell.pipe_type):
        if (ori & e_exit_mask) == 0:
            continue
        clicks = rotation_clicks(end_cell.pipe_type, end_cell.current_mask, ori, clockwise)
        cost = clicks * _COST_CLICK + (_COST_TILE_CLICKED if clicks > 0 else 0) + _COST_STEP
        for enter_dir in range(4):
            if enter_dir == e_exit or (ori & INDEX_TO_MASK[enter_dir]) == 0:
                continue
            sid = _state_id(er, ec, enter_dir, C)
            if cost < h[sid]:
                h[sid] = cost
                heapq.heappush(pq, (cost, sid))

    while pq:
        d, v = heapq.heappop(pq)
        if d > h[v]:
            continue
        v_enter = v & 3
        cell_idx = v >> 2
        vr, vc = divmod(cell_idx, C)

        pr = vr + DR[v_enter]
        pc = vc + DC[v_enter]
        if pr < 0 or pr >= R or pc < 0 or pc >= C:
            continue

        p_exit = (v_enter + 2) & 3
        p_exit_mask = INDEX_TO_MASK[p_exit]
        p_cell = board.cells[pr][pc]
        for ori in valid_orientations(p_cell.pipe_type):
            if (ori & p_exit_mask) == 0:
                continue
            clicks = rotation_clicks(p_cell.pipe_type, p_cell.current_mask, ori, clockwise)
            edge_cost = clicks * _COST_CLICK + (_COST_TILE_CLICKED if clicks > 0 else 0) + _COST_STEP
            for p_enter in range(4):
                if p_enter == p_exit or (ori & INDEX_TO_MASK[p_enter]) == 0:
                    continue
                u = _state_id(pr, pc, p_enter, C)
                nd = d + edge_cost
                if nd < h[u]:
                    h[u] = nd
                    heapq.heappush(pq, (nd, u))
    return h


def _solve_exact_simple_path_astar(
    board: PipeBoard,
    clockwise: bool,
    h: list[int],
    max_expansions: int = 250000,
) -> list[SolutionStep] | None:
    R, C = board.rows, board.cols
    sr, sc = board.start_port.row, board.start_port.col
    s_enter = _MASK_TO_DIR_INDEX[board.start_port.edge]
    er, ec = board.end_port.row, board.end_port.col
    e_exit = _MASK_TO_DIR_INDEX[board.end_port.edge]

    start_sid = _state_id(sr, sc, s_enter, C)
    if h[start_sid] >= _INF:
        return None

    # Node tuple stored in parent table: (parent_idx, r, c, enter_dir, exit_dir, target_mask, clicks, visited_mask, g, is_goal)
    nodes: list[tuple[int, int, int, int, int, DirMask, int, int, int, bool]] = []
    start_mask = 1 << (sr * C + sc)
    nodes.append((-1, sr, sc, s_enter, -1, DirMask.NONE, 0, start_mask, 0, False))

    open_pq: list[tuple[int, int]] = [(h[start_sid], 0)]
    best_g: dict[tuple[int, int], int] = {(start_sid, start_mask): 0}

    expansions = 0
    while open_pq and expansions < max_expansions:
        _f, idx = heapq.heappop(open_pq)
        _pidx, r, c, enter_dir, _ex, _tm, _cl, vmask, g_cost, is_goal = nodes[idx]
        if is_goal:
            steps: list[SolutionStep] = []
            cur_idx = idx
            while cur_idx > 0:
                p_idx, _nr, _nc, _ned, ex_dir, t_mask, cl_needed, _vm, _gg, _ig = nodes[cur_idx]
                _, pr, pc, p_enter, *_ = nodes[p_idx]
                cell = board.cells[pr][pc]
                steps.append(
                    SolutionStep(
                        row=pr,
                        col=pc,
                        pipe_type=cell.pipe_type,
                        current_mask=cell.current_mask,
                        target_mask=t_mask,
                        enter_dir=INDEX_TO_MASK[p_enter],
                        exit_dir=INDEX_TO_MASK[ex_dir],
                        clicks_needed=cl_needed,
                    )
                )
                cur_idx = p_idx
            steps.reverse()
            return steps

        expansions += 1
        enter_mask = INDEX_TO_MASK[enter_dir]
        cell = board.cells[r][c]
        for ori in valid_orientations(cell.pipe_type):
            if (ori & enter_mask) == 0:
                continue
            clicks = rotation_clicks(cell.pipe_type, cell.current_mask, ori, clockwise)
            edge_cost = clicks * _COST_CLICK + (_COST_TILE_CLICKED if clicks > 0 else 0) + _COST_STEP
            ng = g_cost + edge_cost

            for exit_dir in range(4):
                if exit_dir == enter_dir or (ori & INDEX_TO_MASK[exit_dir]) == 0:
                    continue
                if r == er and c == ec and exit_dir == e_exit:
                    goal_idx = len(nodes)
                    nodes.append((idx, r, c, enter_dir, exit_dir, ori, clicks, vmask, ng, True))
                    heapq.heappush(open_pq, (ng, goal_idx))
                else:
                    nr = r + DR[exit_dir]
                    nc = c + DC[exit_dir]
                    if nr < 0 or nr >= R or nc < 0 or nc >= C:
                        continue
                    bit = 1 << (nr * C + nc)
                    if vmask & bit:
                        continue
                    n_enter = (exit_dir + 2) & 3
                    n_sid = _state_id(nr, nc, n_enter, C)
                    nh = h[n_sid]
                    if nh >= _INF:
                        continue
                    next_mask = vmask | bit
                    key = (n_sid, next_mask)
                    prev_best = best_g.get(key)
                    if prev_best is not None and prev_best <= ng:
                        continue
                    best_g[key] = ng
                    nxt_idx = len(nodes)
                    nodes.append((idx, nr, nc, n_enter, exit_dir, ori, clicks, next_mask, ng, False))
                    heapq.heappush(open_pq, (ng + nh, nxt_idx))

    return None


def solve_pipe_board(board: PipeBoard | None, clockwise: bool = True) -> PipeSolveResult:
    """Compute the minimum-click connected simple path from StartPort to EndPort."""
    res = PipeSolveResult()
    if board is None or board.rows <= 0 or board.cols <= 0:
        res.error_message = "Board tidak valid."
        return res
    if not board.start_port.found or not board.end_port.found:
        res.error_message = "Posisi Start (kuning) atau End (putih) belum terdeteksi."
        return res

    R, C = board.rows, board.cols
    sr, sc = board.start_port.row, board.start_port.col
    s_enter = _MASK_TO_DIR_INDEX.get(board.start_port.edge, -1)
    er, ec = board.end_port.row, board.end_port.col
    e_exit = _MASK_TO_DIR_INDEX.get(board.end_port.edge, -1)
    if s_enter < 0 or e_exit < 0:
        res.error_message = "Arah port Start/End tidak valid."
        return res

    total_states = R * C * 4
    goal_id = total_states
    dist = [_INF] * (total_states + 1)
    parent: list[tuple[int, int, int, int, DirMask, int] | None] = [None] * (total_states + 1)

    start_id = _state_id(sr, sc, s_enter, C)
    dist[start_id] = 0
    pq: list[tuple[int, int]] = [(0, start_id)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == goal_id:
            break

        enter_dir = u & 3
        cell_idx = u >> 2
        r, c = divmod(cell_idx, C)
        cell = board.cells[r][c]
        enter_mask = INDEX_TO_MASK[enter_dir]

        for ori in valid_orientations(cell.pipe_type):
            if (ori & enter_mask) == 0:
                continue
            clicks = rotation_clicks(cell.pipe_type, cell.current_mask, ori, clockwise)
            edge_cost = clicks * _COST_CLICK + (_COST_TILE_CLICKED if clicks > 0 else 0) + _COST_STEP

            for exit_dir in range(4):
                if exit_dir == enter_dir or (ori & INDEX_TO_MASK[exit_dir]) == 0:
                    continue
                if r == er and c == ec and exit_dir == e_exit:
                    nd = d + edge_cost
                    if nd < dist[goal_id]:
                        dist[goal_id] = nd
                        parent[goal_id] = (r, c, enter_dir, exit_dir, ori, clicks)
                        heapq.heappush(pq, (nd, goal_id))
                else:
                    nr = r + DR[exit_dir]
                    nc = c + DC[exit_dir]
                    if nr < 0 or nr >= R or nc < 0 or nc >= C:
                        continue
                    n_enter = (exit_dir + 2) & 3
                    v = _state_id(nr, nc, n_enter, C)
                    nd = d + edge_cost
                    if nd < dist[v]:
                        dist[v] = nd
                        parent[v] = (r, c, enter_dir, exit_dir, ori, clicks)
                        heapq.heappush(pq, (nd, v))

    if dist[goal_id] >= _INF:
        res.error_message = "Tidak ada jalur yang menghubungkan Start dan End."
        return res

    # Reconstruct Dijkstra walk
    walk: list[SolutionStep] = []
    cur = goal_id
    guard = 0
    while cur != start_id and parent[cur] is not None and guard < 600:
        guard += 1
        pr, pc, p_enter, ex_dir, t_mask, cl_needed = parent[cur]  # type: ignore[misc]
        cell = board.cells[pr][pc]
        walk.append(
            SolutionStep(
                row=pr,
                col=pc,
                pipe_type=cell.pipe_type,
                current_mask=cell.current_mask,
                target_mask=t_mask,
                enter_dir=INDEX_TO_MASK[p_enter],
                exit_dir=INDEX_TO_MASK[ex_dir],
                clicks_needed=cl_needed,
            )
        )
        cur = _state_id(pr, pc, p_enter, C)
    walk.reverse()

    if _is_simple_path(walk):
        res.found = True
        res.path = walk
        res.total_clicks = sum(s.clicks_needed for s in walk)
        res.tiles_to_click = sum(1 for s in walk if s.clicks_needed > 0)
        return res

    # Self-intersection detected -> run exact simple-path A*
    if R * C <= 256:
        heuristic = _compute_reverse_heuristic(board, clockwise)
        simple_walk = _solve_exact_simple_path_astar(board, clockwise, heuristic)
        if simple_walk is not None:
            res.found = True
            res.path = simple_walk
            res.used_exact_simple_path_fallback = True
            res.total_clicks = sum(s.clicks_needed for s in simple_walk)
            res.tiles_to_click = sum(1 for s in simple_walk if s.clicks_needed > 0)
            return res

    res.error_message = "Tidak ditemukan jalur sederhana (tanpa persilangan pipa)."
    return res


# ---------------------------------------------------------------------------
# Stateful NSHUB Solver for 'Ujian Sambung Ujung'
# ---------------------------------------------------------------------------

def _board_fingerprint(frame: np.ndarray, grid_rect: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    gx, gy, gw, gh = grid_rect
    x0 = max(0, min(w - 1, int(round(gx))))
    y0 = max(0, min(h - 1, int(round(gy))))
    x1 = max(x0 + 1, min(w, int(round(gx + gw))))
    y1 = max(y0 + 1, min(h, int(round(gy + gh))))
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def _board_signature(board: PipeBoard) -> tuple:
    return (
        board.rows,
        board.cols,
        (board.start_port.row, board.start_port.col, int(board.start_port.edge)),
        (board.end_port.row, board.end_port.col, int(board.end_port.edge)),
        tuple(int(board.cells[r][c].current_mask) for r in range(board.rows) for c in range(board.cols)),
    )


class PipePuzzleSolver:
    """Stateful solver for Ninja Saga 'Ujian Sambung Ujung' (Pipe Puzzle)."""

    def __init__(self, clockwise: bool = True, click_interval_seconds: float = 0.10) -> None:
        self.clockwise = clockwise
        self.click_interval_seconds = max(0.05, float(click_interval_seconds))
        self._pending_clicks: list[tuple[int, int, tuple[int, int, int, int], str]] = []
        self._last_active_at: float = 0.0
        self._last_play_click_at: float = 0.0
        self._solved_fp: np.ndarray | None = None
        self._solved_at: float = 0.0
        self._solved_grid_rect: tuple[float, float, float, float] | None = None
        self._stable_sig: tuple | None = None
        self._stable_hits: int = 0
        self._stages_solved: int = 0

    def reset(self) -> None:
        self._pending_clicks.clear()
        self._last_active_at = 0.0
        self._last_play_click_at = 0.0
        self._solved_fp = None
        self._solved_at = 0.0
        self._solved_grid_rect = None
        self._stable_sig = None
        self._stable_hits = 0
        self._stages_solved = 0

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
        require_stability_frames: int = 2,
    ) -> PipeAction | None:
        """Inspect one frame and return the next pipe click or wait action."""
        if frame is None or frame.size == 0:
            return None

        # 1. Dispatch queued rotation clicks for the currently solved board
        if self._pending_clicks:
            cx, cy, box, desc = self._pending_clicks.pop(0)
            self._last_active_at = now
            if not self._pending_clicks:
                self._solved_at = now
                if self._solved_grid_rect is not None:
                    self._solved_fp = _board_fingerprint(frame, self._solved_grid_rect)
                self._stages_solved += 1
            return PipeAction(
                kind="click_pipe",
                point=(offset_x + cx, offset_y + cy),
                box=box,
                description=desc,
                wait_seconds=self.click_interval_seconds,
            )

        # 2. If we just finished clicking a board, wait briefly for Flash's light-up/stage transition
        if self._solved_at > 0.0:
            elapsed = now - self._solved_at
            if elapsed < 0.70:
                self._last_active_at = now
                return PipeAction(
                    kind="wait_stage",
                    description="Menunggu koneksi pipa & transisi stage berikutnya",
                    wait_seconds=0.12,
                )

        # 3. Detect active Pipe Puzzle board
        board = detect_pipe_board(frame)
        if board is not None and board.start_port.found and board.end_port.found:
            self._last_active_at = now
            sol = solve_pipe_board(board, clockwise=self.clockwise)

            if sol.found and sol.total_clicks == 0:
                # Already connected! Wait for stage completion animation.
                self._stable_sig = None
                self._stable_hits = 0
                return PipeAction(
                    kind="wait_stage",
                    description=f"Pipa {board.rows}x{board.cols} sudah tersambung (0 klik) — menunggu lanjut stage",
                    wait_seconds=0.15,
                )

            if sol.found and sol.total_clicks > 0:
                # Guard against re-clicking an unchanged board right after finishing a queue
                if self._solved_fp is not None and (now - self._solved_at) < 1.35:
                    cur_fp = _board_fingerprint(frame, board.grid_rect)
                    if float(np.mean(np.abs(cur_fp - self._solved_fp))) < 5.0:
                        return PipeAction(
                            kind="wait_stage",
                            description="Menunggu animasi selesai sebelum verifikasi ulang board",
                            wait_seconds=0.14,
                        )

                sig = _board_signature(board)
                if sig == self._stable_sig:
                    self._stable_hits += 1
                else:
                    self._stable_sig = sig
                    self._stable_hits = 1

                if self._stable_hits < max(1, require_stability_frames):
                    return PipeAction(
                        kind="wait_stable",
                        description=f"Konfirmasi board pipa {board.rows}x{board.cols} ({sol.total_clicks} klik)...",
                        wait_seconds=0.06,
                    )

                # Build exact click queue in path order (Start -> End)
                self._solved_fp = None
                self._solved_at = 0.0
                self._solved_grid_rect = board.grid_rect
                self._stable_sig = None
                self._stable_hits = 0

                cell_half = max(10, int(round(board.cell_size * 0.45)))
                queue: list[tuple[int, int, tuple[int, int, int, int], str]] = []
                click_num = 0
                for st in sol.path:
                    if st.clicks_needed <= 0:
                        continue
                    cx, cy = board.cell_center(st.row, st.col)
                    box = (max(0, cx - cell_half), max(0, cy - cell_half), cell_half * 2, cell_half * 2)
                    for k in range(1, st.clicks_needed + 1):
                        click_num += 1
                        desc = (
                            f"Putar pipa ({st.row + 1},{st.col + 1}) "
                            f"[{k}/{st.clicks_needed}] {mask_to_short_str(st.current_mask)}→{mask_to_short_str(st.target_mask)} "
                            f"({click_num}/{sol.total_clicks})"
                        )
                        queue.append((cx, cy, box, desc))

                self._pending_clicks = queue
                if self._pending_clicks:
                    cx, cy, box, desc = self._pending_clicks.pop(0)
                    if not self._pending_clicks:
                        self._solved_at = now
                        self._solved_fp = _board_fingerprint(frame, board.grid_rect)
                        self._stages_solved += 1
                    return PipeAction(
                        kind="click_pipe",
                        point=(offset_x + cx, offset_y + cy),
                        box=box,
                        description=desc,
                        wait_seconds=self.click_interval_seconds,
                    )

        # Clear stale post-solve timer if the board disappeared (e.g. exam finished)
        if self._solved_at > 0.0 and (now - self._solved_at) >= 0.70:
            self._solved_fp = None
            self._solved_at = 0.0
            self._solved_grid_rect = None
        return None
