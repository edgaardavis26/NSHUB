"""Pure-vision auto-solvers for Ninja Saga TP card-matching minigames (msn170..174)."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Sequence

import cv2
import numpy as np

# 10 Canonical Ninja Saga hand seals (user-verified order 1..10)
CANONICAL_HAND_SEALS: tuple[tuple[int, str, str, str, str], ...] = (
    (1, "Hare", "卯", "U", "01_hare.png"),
    (2, "Dragon", "辰", "Tatsu", "02_dragon.png"),
    (3, "Ram", "未", "Hitsuji", "03_ram.png"),
    (4, "Bird", "酉", "Tori", "04_bird.png"),
    (5, "Dog", "戌", "Inu", "05_dog.png"),
    (6, "Boar", "亥", "I", "06_boar.png"),
    (7, "Snake", "巳", "Mi", "07_snake.png"),
    (8, "Ox", "丑", "Ushi", "08_ox.png"),
    (9, "Rat", "子", "Ne", "09_rat.png"),
    (10, "Tiger", "寅", "Tora", "10_tiger.png"),
)
_HAND_SEALS_DIR = Path(__file__).resolve().parent.parent / "data" / "hand_seals"
_CANONICAL_SEALS_CACHE: list[tuple[str, np.ndarray]] | None = None
_JUTSU_SEALS_PATH = Path(__file__).resolve().parent.parent / "data" / "tp_jutsu_seals.json"
_JUTSU_SEALS_CACHE: list[tuple[str, int, tuple[str, ...]]] | None = None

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
    warm_diff = (r.astype(np.int16) - b.astype(np.int16)) >= 12
    return (r >= 230) & (g >= 225) & (b >= 145) & (b <= 235) & warm_diff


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
    # Include both cream parchment and pale yellow swirl clouds (warm_diff >= 10) while excluding white/grey card faces.
    warm = (patch[:, :, 2].astype(np.int16) - patch[:, :, 0].astype(np.int16)) >= 10
    cream = (patch[:, :, 2] >= 225) & (patch[:, :, 1] >= 220) & (patch[:, :, 0] >= 125) & (patch[:, :, 0] <= 238) & warm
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


def pair_card_similarity(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
    """Symmetric, border-stripped + Lab-chroma similarity in [-1.0, 1.0] for 5x4/5x2 pair faces."""
    if crop_a is None or crop_b is None or crop_a.shape != crop_b.shape or crop_a.shape[0] < 24 or crop_a.shape[1] < 20:
        return -1.0
    if float(crop_a.std()) < 4.0 or float(crop_b.std()) < 4.0:
        return -1.0

    def _one_way(src: np.ndarray, ref: np.ndarray) -> float:
        # Strip shared outer card frame (5px inset on 36x44 -> 26x34 inner icon core)
        core = ref[5:39, 5:31]
        if float(core.std()) < 4.0:
            return -1.0
        res = cv2.matchTemplate(src, core, cv2.TM_CCOEFF_NORMED)
        _, max_bgr, _, max_loc = cv2.minMaxLoc(res)
        mx, my = max_loc
        sub = src[my : my + core.shape[0], mx : mx + core.shape[1]]
        ch_diff = np.abs(sub.astype(np.float32) - core.astype(np.float32)).max(axis=2)
        flat = np.sort(ch_diff.ravel())
        top_k = max(1, len(flat) // 5)
        fg_color_sim = 1.0 - float(flat[-top_k:].mean()) / 255.0
        lab_s = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_c = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma_diff = np.sqrt((lab_s[:, :, 1] - lab_c[:, :, 1]) ** 2 + (lab_s[:, :, 2] - lab_c[:, :, 2]) ** 2)
        chroma_flat = np.sort(chroma_diff.ravel())
        chroma_sim = max(0.0, 1.0 - float(chroma_flat[-top_k:].mean()) / 120.0)
        return 0.45 * float(max_bgr) + 0.30 * fg_color_sim + 0.25 * chroma_sim

    return 0.5 * (_one_way(crop_a, crop_b) + _one_way(crop_b, crop_a))


def seal_card_similarity(target_bgr: np.ndarray, deck_bgr: np.ndarray) -> float:
    """Color-agnostic, multi-scale edge+luma similarity for scroll hand-seal matching."""
    if (
        target_bgr is None
        or deck_bgr is None
        or target_bgr.shape != deck_bgr.shape
        or target_bgr.shape[0] < 24
        or target_bgr.shape[1] < 20
    ):
        return -1.0
    if float(target_bgr.std()) < 4.0 or float(deck_bgr.std()) < 4.0:
        return -1.0

    gt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gd = cv2.cvtColor(deck_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gt_b = cv2.GaussianBlur(gt, (3, 3), 0.5)
    gd_b = cv2.GaussianBlur(gd, (3, 3), 0.5)
    et = np.hypot(cv2.Sobel(gt_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gt_b, cv2.CV_32F, 0, 1, ksize=3))
    ed = np.hypot(cv2.Sobel(gd_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gd_b, cv2.CV_32F, 0, 1, ksize=3))

    # Focus on upper-center hand gesture region, excluding bottom fire glow and outer frame.
    core_g = gt[4:32, 5:31]
    core_e = et[4:32, 5:31]
    if float(core_g.std()) < 3.0:
        return card_similarity(target_bgr, deck_bgr)

    best = -1.0
    search_g = gd[0:38, :]
    search_e = ed[0:38, :]
    for sc in (0.84, 0.92, 1.0, 1.08):
        tw = max(14, int(round(core_g.shape[1] * sc)))
        th = max(16, int(round(core_g.shape[0] * sc)))
        if tw >= search_g.shape[1] or th >= search_g.shape[0]:
            continue
        cg = cv2.resize(core_g, (tw, th), interpolation=cv2.INTER_AREA)
        ce = cv2.resize(core_e, (tw, th), interpolation=cv2.INTER_AREA)
        rg = cv2.matchTemplate(search_g, cg, cv2.TM_CCOEFF_NORMED)
        re = cv2.matchTemplate(search_e, ce, cv2.TM_CCOEFF_NORMED)
        val = float((0.50 * rg + 0.50 * re).max())
        if val > best:
            best = val
    return best if best > -1.0 else card_similarity(target_bgr, deck_bgr)


def load_canonical_hand_seals() -> list[tuple[str, np.ndarray]]:
    """Load and cache the 10 canonical 36x44 Ninja Saga hand-seal sprites (Hare..Tiger)."""
    global _CANONICAL_SEALS_CACHE
    if _CANONICAL_SEALS_CACHE is not None:
        return _CANONICAL_SEALS_CACHE
    out: list[tuple[str, np.ndarray]] = []
    if _HAND_SEALS_DIR.is_dir():
        for _num, name, _kanji, _romaji, fname in CANONICAL_HAND_SEALS:
            p = _HAND_SEALS_DIR / fname
            if not p.is_file():
                continue
            img = cv2.imread(str(p))
            if img is not None and img.size > 0:
                out.append((name, cv2.resize(img, (36, 44), interpolation=cv2.INTER_AREA)))
    _CANONICAL_SEALS_CACHE = out
    return out


def _symmetric_seal_similarity(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
    return 0.5 * (seal_card_similarity(crop_a, crop_b) + seal_card_similarity(crop_b, crop_a))


def classify_canonical_seal_names(
    crops: Sequence[np.ndarray],
) -> list[str] | None:
    """Identify each crop's Ninja Saga seal name ('Hare'..'Tiger') when canonical sprites match cleanly."""
    seals = load_canonical_hand_seals()
    if len(seals) != 10 or not crops:
        return None
    scores = [[_symmetric_seal_similarity(c, s_img) for _nm, s_img in seals] for c in crops]
    best_per_crop = [max(row) for row in scores]
    if (sum(best_per_crop) / float(len(best_per_crop))) < 0.45:
        return None
    return [seals[max(range(10), key=lambda j: row[j])][0] for row in scores]


def load_tp_jutsu_seals() -> list[tuple[str, int, tuple[str, ...]]]:
    """Load and cache all official TP Seal jutsu -> hand-seal sequences from data/tp_jutsu_seals.json."""
    global _JUTSU_SEALS_CACHE
    if _JUTSU_SEALS_CACHE is not None:
        return _JUTSU_SEALS_CACHE
    out: list[tuple[str, int, tuple[str, ...]]] = []
    if _JUTSU_SEALS_PATH.is_file():
        try:
            raw = json.loads(_JUTSU_SEALS_PATH.read_text(encoding="utf-8"))
            for item in raw.get("jutsus") or []:
                nm = " ".join(str(item.get("name") or "").split())
                seals_tup = tuple(str(s).strip() for s in (item.get("seals") or []) if str(s).strip())
                cnt = int(item.get("seal_count") or len(seals_tup))
                if nm and seals_tup and len(seals_tup) == cnt:
                    out.append((nm, cnt, seals_tup))
        except Exception:
            out = []
    _JUTSU_SEALS_CACHE = out
    return out


def _normalize_jutsu_name(text: str) -> str:
    s = str(text or "").strip().lower()
    if not s:
        return ""
    s = s.replace("’", "'").replace("'", "")
    # Trim trailing shuriken pin OCR noise like 'Dual Water Sphere 1' / 'I' / '|'
    s = re.sub(r"[\s:|\-]+(?:1|l|i|\d+)$", "", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_jutsu_name_from_ocr(
    raw_text: str,
    *,
    seal_count: int | None = None,
) -> tuple[str, tuple[str, ...]] | None:
    """Match an OCR'd Ninjutsu banner string to `(canonical_name, seals_tuple)` cleanly."""
    norm_obs = _normalize_jutsu_name(raw_text)
    if len(norm_obs) < 4:
        return None
    entries = load_tp_jutsu_seals()
    if not entries:
        return None
    candidates = [e for e in entries if seal_count is None or e[1] == int(seal_count)]
    if not candidates:
        return None

    obs_joined = norm_obs.replace(" ", "")
    scored: list[tuple[float, str, tuple[str, ...]]] = []
    for nm, _cnt, seals_tup in candidates:
        norm_cand = _normalize_jutsu_name(nm)
        if norm_obs == norm_cand or obs_joined == norm_cand.replace(" ", ""):
            return nm, seals_tup
        sim = max(
            SequenceMatcher(None, norm_obs, norm_cand).ratio(),
            SequenceMatcher(None, obs_joined, norm_cand.replace(" ", "")).ratio(),
        )
        scored.append((sim, nm, seals_tup))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_sim, best_nm, best_seals = scored[0]
    second_sim = scored[1][0] if len(scored) > 1 else 0.0
    if best_sim >= 0.84 and (best_sim - second_sim) >= 0.06:
        return best_nm, best_seals
    return None


def resolve_deck_indices_from_seal_names(
    seal_names: Sequence[str],
    deck_crops: Sequence[np.ndarray],
) -> list[int] | None:
    """Map canonical seal names ('Hare'..'Tiger') to exact 0-based deck indices via 1-to-1 DP."""
    seals = load_canonical_hand_seals()
    if len(seals) != 10 or len(deck_crops) != 10 or not seal_names:
        return None
    name_to_seal_idx = {nm: i for i, (nm, _im) in enumerate(seals)}
    if any(sn not in name_to_seal_idx for sn in seal_names):
        return None

    deck_canon = [[seal_card_similarity(d, s_img) for _nm, s_img in seals] for d in deck_crops]
    avg_best = sum(max(row) for row in deck_canon) / 10.0
    if avg_best < 0.72:
        return None

    memo: dict[int, tuple[float, tuple[int, ...]]] = {}

    def _solve(r: int, mask: int) -> tuple[float, tuple[int, ...]]:
        if r == 10:
            return 0.0, ()
        if mask in memo:
            return memo[mask]
        best_t = -1e9
        best_s: tuple[int, ...] = ()
        row = deck_canon[r]
        for c in range(10):
            if mask & (1 << c):
                continue
            sub_t, sub_s = _solve(r + 1, mask | (1 << c))
            tot = row[c] + sub_t
            if tot > best_t:
                best_t = tot
                best_s = (c,) + sub_s
        memo[mask] = (best_t, best_s)
        return best_t, best_s

    _, deck_to_seal = _solve(0, 0)
    seal_to_deck = {s_idx: d_idx for d_idx, s_idx in enumerate(deck_to_seal)}
    return [seal_to_deck[name_to_seal_idx[sn]] for sn in seal_names]


def detect_scroll_jutsu_from_frame(
    frame_bgr: np.ndarray,
    board: ScrollCardBoard,
    *,
    seal_count: int | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[str, tuple[str, ...]] | None:
    """OCR the tan Ninjutsu name banner inside ScrollCardBoard and look up its seals."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    x0 = max(0, int(round((board.gx - offset_x) + 372.0 * board.scale)))
    x1 = min(fw, int(round((board.gx - offset_x) + 640.0 * board.scale)))
    y0 = max(0, int(round((board.gy - offset_y) + 245.0 * board.scale)))
    y1 = min(fh, int(round((board.gy - offset_y) + 295.0 * board.scale)))
    if x1 <= x0 + 30 or y1 <= y0 + 12:
        return None
    roi = frame_bgr[y0:y1, x0:x1]
    try:
        from bot.mission_ocr import ocr_dark_banner_crops_batch

        texts = ocr_dark_banner_crops_batch([roi], timeout=2.0)
    except Exception:
        return None
    raw = texts[0] if texts else ""
    if not raw:
        return None
    return match_jutsu_name_from_ocr(raw, seal_count=seal_count)


def match_target_sequence_to_deck(
    target_crops: Sequence[np.ndarray],
    deck_crops: Sequence[np.ndarray],
) -> list[int]:
    """Assign each target card crop cleanly to its matching deck index [0..len(deck)-1]."""
    m = len(target_crops)
    n = len(deck_crops)
    if m == 0 or n == 0:
        return []

    scores = [[seal_card_similarity(t, d) for d in deck_crops] for t in target_crops]

    # When 10 canonical Ninja Saga seal sprites match this deck cleanly (>= 0.72 avg),
    # fuse canonical prototype classification (Hare..Tiger) with direct target-vs-deck similarity.
    seals = load_canonical_hand_seals()
    if len(seals) == 10 and n == 10:
        deck_canon = [[seal_card_similarity(d, s_img) for _nm, s_img in seals] for d in deck_crops]
        avg_deck_best = sum(max(row) for row in deck_canon) / 10.0
        if avg_deck_best >= 0.72:
            # Solve 1-to-1 canonical assignment for the 10-card deck via bitmask DP
            d_memo: dict[int, tuple[float, tuple[int, ...]]] = {}

            def _solve_deck(r: int, mask: int) -> tuple[float, tuple[int, ...]]:
                if r == 10:
                    return 0.0, ()
                if mask in d_memo:
                    return d_memo[mask]
                best_t = -1e9
                best_s: tuple[int, ...] = ()
                d_row = deck_canon[r]
                for c in range(10):
                    if mask & (1 << c):
                        continue
                    sub_t, sub_s = _solve_deck(r + 1, mask | (1 << c))
                    tot = d_row[c] + sub_t
                    if tot > best_t:
                        best_t = tot
                        best_s = (c,) + sub_s
                d_memo[mask] = (best_t, best_s)
                return best_t, best_s

            _, deck_to_seal = _solve_deck(0, 0)
            target_canon = [[_symmetric_seal_similarity(t, s_img) for _nm, s_img in seals] for t in target_crops]
            for r in range(m):
                for col in range(10):
                    seal_idx = deck_to_seal[col]
                    scores[r][col] = 0.45 * scores[r][col] + 0.55 * target_canon[r][seal_idx]

    if m <= n and n <= 12:
        memo: dict[int, tuple[float, tuple[int, ...]]] = {}

        def _solve(row: int, used_mask: int) -> tuple[float, tuple[int, ...]]:
            if row == m:
                return 0.0, ()
            if used_mask in memo:
                return memo[used_mask]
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
            memo[used_mask] = (best_total, best_seq)
            return best_total, best_seq

        _tot, best_assign = _solve(0, 0)
        out = list(best_assign)
    else:
        used: set[int] = set()
        out = []
        for row in range(m):
            avail = [col for col in range(n) if col not in used] or list(range(n))
            best_col = max(avail, key=lambda c: scores[row][c])
            used.add(best_col)
            out.append(best_col)

    # Safeguard for repeated handsigns in an 8/10-card skill: if forcing distinctness
    # paired a target with a noticeably weaker card while an already-used deck card is
    # a clear exact match (>= 0.92 and margin >= 0.20), allow reusing that exact card.
    for row in range(m):
        best_any = max(range(n), key=lambda c: scores[row][c])
        if scores[row][best_any] >= 0.92 and (scores[row][best_any] - scores[row][out[row]]) >= 0.20:
            out[row] = best_any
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
    row_thresh = max(115, int(fw * 0.15))
    scroll_rows = np.where(cream.sum(axis=1) >= row_thresh)[0]
    runs = _find_contiguous_runs(scroll_rows, max_gap=max(28, int(fh * 0.08)))
    if not runs:
        return None

    candidate_bands: list[tuple[int, int]] = list(runs)
    bridge_gap = max(115, int(fh * 0.16))
    for i in range(len(runs) - 1):
        if runs[i + 1][0] - runs[i][1] <= bridge_gap:
            candidate_bands.append((runs[i][0], runs[i + 1][1]))

    best_rect: tuple[int, int, int, int] | None = None
    best_area = 0
    for ry0, ry1 in candidate_bands:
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
            # Reject split two-parchment screens (e.g. Kekkai Seal puzzle: left scroll + gap + right scroll)
            col_fill = cream[ry0 : ry1 + 1, rx0 : rx1 + 1].mean(axis=0)
            mid_start = int(sw * 0.15)
            mid_end = max(mid_start + 1, int(sw * 0.85))
            mid_fill = col_fill[mid_start:mid_end]
            max_gap_cols = 0
            cur_gap = 0
            for frac in mid_fill:
                if frac < 0.04:
                    cur_gap += 1
                    if cur_gap > max_gap_cols:
                        max_gap_cols = cur_gap
                else:
                    cur_gap = 0
            if max_gap_cols >= max(56, int(sw * 0.09)):
                continue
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
    icon_back_ref: np.ndarray | None = None
    observed_targets: dict[int, tuple[float, np.ndarray]] = field(default_factory=dict)
    last_answered_targets: dict[int, np.ndarray] = field(default_factory=dict)
    deck_crops: list[np.ndarray] = field(default_factory=list)
    answer_queue: list[int] = field(default_factory=list)
    answer_labels: list[str] = field(default_factory=list)
    detected_jutsu_name: str = ""
    detected_jutsu_seals: list[str] = field(default_factory=list)
    ocr_checked_for_count: int = 0
    round_started_at: float = 0.0
    last_reveal_at: float = 0.0
    next_click_at: float = 0.0
    cooldown_started_at: float = 0.0
    cooldown_until: float = 0.0
    last_board_seen_at: float = 0.0

    def reset(self) -> None:
        self.state = "idle"
        self.card_back_ref = None
        self.icon_back_ref = None
        self.observed_targets.clear()
        self.last_answered_targets.clear()
        self.deck_crops.clear()
        self.answer_queue.clear()
        self.answer_labels.clear()
        self.detected_jutsu_name = ""
        self.detected_jutsu_seals.clear()
        self.ocr_checked_for_count = 0
        self.round_started_at = 0.0
        self.last_reveal_at = 0.0
        self.next_click_at = 0.0
        self.cooldown_started_at = 0.0
        self.cooldown_until = 0.0
        self.last_board_seen_at = 0.0

    def _clear_round_buffers(self, now: float) -> None:
        self.observed_targets.clear()
        self.deck_crops.clear()
        self.answer_queue.clear()
        self.answer_labels.clear()
        self.detected_jutsu_name = ""
        self.detected_jutsu_seals.clear()
        self.ocr_checked_for_count = 0
        self.round_started_at = now
        self.last_reveal_at = 0.0
        self.next_click_at = 0.0

    def _is_back_crop(self, crop: np.ndarray) -> bool:
        if self.card_back_ref is not None and card_similarity(crop, self.card_back_ref) >= 0.72:
            return True
        return _is_card_back_like(crop)

    def _is_icon_back_crop(self, crop: np.ndarray) -> bool:
        """Recognize upper target card backs, including brightened/glowing card #1."""
        if self.icon_back_ref is not None and card_similarity(crop, self.icon_back_ref) >= 0.72:
            return True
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
            if back_sample is not None and _is_card_back_like(back_sample):
                self.card_back_ref = back_sample
            for ix, iy in board.icon_centers:
                lx, ly = ix - offset_x, iy - offset_y
                stats = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
                if stats is None or stats[0] >= 0.55 or stats[1] < 35.0:
                    continue
                icon_sample = crop_card_face(frame_bgr, lx, ly, half_w, half_h)
                if icon_sample is None:
                    continue
                if _is_card_back_like(icon_sample):
                    self.icon_back_ref = icon_sample
                    break
            self.last_answered_targets.clear()
            self._clear_round_buffers(now)
            self.state = "observing"
            return CardSolverAction(
                kind="click_start",
                click_point=board.start_center,
                description="klik Start ronde misi kartu (TP)",
                wait_seconds=0.14,
            )

        target_half_w = max(9, int(round(26.0 * board.scale)))
        target_half_h = max(11, int(round(32.0 * board.scale)))

        if self.state == "cooldown":
            ready_next = False
            if now >= self.cooldown_until:
                if (now - self.cooldown_started_at) >= 12.0 or not self.last_answered_targets:
                    ready_next = True
                else:
                    # Wait while finished round's upper seals stay unchanged; transition on READY/all-backs/new cards.
                    upper_non_empty: list[tuple[int, np.ndarray, np.ndarray]] = []
                    for idx, (ix, iy) in enumerate(board.icon_centers):
                        lx, ly = ix - offset_x, iy - offset_y
                        st_u = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
                        if st_u is None or st_u[0] >= 0.55 or st_u[1] < 35.0:
                            continue
                        u_crop = crop_card_face(frame_bgr, lx, ly, half_w, half_h)
                        if u_crop is None:
                            continue
                        if self.icon_back_ref is None and _is_card_back_like(u_crop) and float(u_crop.std()) >= 65.0:
                            self.icon_back_ref = u_crop
                        u_wide = crop_card_face(frame_bgr, lx, ly, target_half_w, target_half_h)
                        upper_non_empty.append((idx, u_crop, u_wide if u_wide is not None else u_crop))

                    face_up_matches_old = 0
                    changed_or_all_back = len(upper_non_empty) != len(self.last_answered_targets)
                    for idx, u_crop, u_match in upper_non_empty:
                        if self._is_icon_back_crop(u_crop):
                            continue
                        old_crop = self.last_answered_targets.get(idx)
                        if old_crop is not None and card_similarity(u_match, old_crop) >= 0.72:
                            face_up_matches_old += 1
                        else:
                            changed_or_all_back = True
                    if changed_or_all_back or face_up_matches_old == 0:
                        ready_next = True

            if not ready_next:
                return CardSolverAction(
                    kind="wait_result",
                    click_point=None,
                    description="menunggu hasil ronde kartu...",
                    wait_seconds=0.10,
                )
            self.last_answered_targets.clear()
            self._clear_round_buffers(now)
            self.state = "observing"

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
                self.cooldown_started_at = now
                self.cooldown_until = now + 1.50
                return CardSolverAction(
                    kind="wait_result",
                    click_point=None,
                    description="jawaban kartu terkirim",
                    wait_seconds=0.12,
                )
            deck_idx = self.answer_queue.pop(0)
            seal_lbl = self.answer_labels.pop(0) if self.answer_labels else ""
            self.next_click_at = now + 0.22
            if not self.answer_queue:
                self.state = "cooldown"
                self.cooldown_started_at = now
                self.cooldown_until = now + 1.50
            lbl_suffix = f" [{seal_lbl}]" if seal_lbl else ""
            return CardSolverAction(
                kind="click_card",
                click_point=board.deck_centers[deck_idx],
                description=f"klik kartu urutan #{deck_idx + 1}{lbl_suffix}",
                wait_seconds=0.06,
            )

        # Idle (if user clicked Start manually) or Observing reveal countdown
        if self.state == "idle":
            self._clear_round_buffers(now)
            self.state = "observing"

        if self.round_started_at > 0.0:
            if self.observed_targets:
                stalled_reveal = (
                    (now - self.round_started_at) > 75.0
                    and (self.last_reveal_at <= 0.0 or (now - self.last_reveal_at) > 25.0)
                )
                if stalled_reveal:
                    self._clear_round_buffers(now)
            elif (now - self.round_started_at) > 45.0:
                self._clear_round_buffers(now)

        deck_half_w = max(10, int(round(28.0 * board.scale)))
        deck_half_h = max(12, int(round(36.0 * board.scale)))

        current_deck: list[np.ndarray] = []
        non_back_count = 0
        for dx, dy in board.deck_centers:
            lx_d, ly_d = dx - offset_x, dy - offset_y
            back_probe = crop_card_face(frame_bgr, lx_d, ly_d, half_w, half_h)
            crop_wide = crop_card_face(frame_bgr, lx_d, ly_d, deck_half_w, deck_half_h)
            crop = crop_wide if crop_wide is not None else back_probe
            if crop is None:
                current_deck = []
                break
            current_deck.append(crop)
            if back_probe is not None and not self._is_back_crop(back_probe):
                non_back_count += 1
        if len(current_deck) == 10 and non_back_count >= 8:
            self.deck_crops = current_deck

        # Pass 1: locate active upper slots & discover card-back reference BEFORE classifying slot #1 (which dims grey).
        upper_slots: list[tuple[int, int, int, np.ndarray]] = []
        for idx, (ix, iy) in enumerate(board.icon_centers):
            lx, ly = ix - offset_x, iy - offset_y
            stats = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
            if stats is None or stats[0] >= 0.55 or stats[1] < 35.0:
                continue
            crop = crop_card_face(frame_bgr, lx, ly, half_w, half_h)
            if crop is None:
                continue
            if self.icon_back_ref is None and _is_card_back_like(crop) and float(crop.std()) >= 65.0:
                self.icon_back_ref = crop
            upper_slots.append((idx, lx, ly, crop))

        # Pass 2: record target seals vs count flipped face-down backs.
        active_upper_slots = len(upper_slots)
        if active_upper_slots in (2, 4, 6, 8, 10) and self.ocr_checked_for_count != active_upper_slots:
            self.ocr_checked_for_count = active_upper_slots
            ocr_hit = detect_scroll_jutsu_from_frame(
                frame_bgr,
                board,
                seal_count=active_upper_slots,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if ocr_hit is not None:
                self.detected_jutsu_name = ocr_hit[0]
                self.detected_jutsu_seals = list(ocr_hit[1])

        flipped_count = 0
        face_down_upper_count = 0
        for idx, lx, ly, crop in upper_slots:
            is_back = self._is_icon_back_crop(crop)
            if not is_back:
                self.last_reveal_at = now
                match_wide = crop_card_face(frame_bgr, lx, ly, target_half_w, target_half_h)
                match_crop = match_wide if match_wide is not None else crop
                sharp = float(crop.std())
                prev = self.observed_targets.get(idx)
                if prev is None or sharp > prev[0]:
                    self.observed_targets[idx] = (sharp, match_crop)
            else:
                face_down_upper_count += 1
                if idx in self.observed_targets:
                    flipped_count += 1

        # Also count slots that visually shifted far from their stored face-up crop as flipped.
        if self.observed_targets and flipped_count < len(self.observed_targets):
            flipped_count = 0
            for idx, (_s, stored_crop) in self.observed_targets.items():
                ix, iy = board.icon_centers[idx]
                cur = crop_card_face(frame_bgr, ix - offset_x, iy - offset_y, half_w, half_h)
                if cur is None:
                    continue
                cur_wide = crop_card_face(frame_bgr, ix - offset_x, iy - offset_y, target_half_w, target_half_h)
                cur_match = cur_wide if cur_wide is not None else cur
                if self._is_icon_back_crop(cur) or card_similarity(cur_match, stored_crop) < 0.62:
                    flipped_count += 1

        # Check if deck is colored active (answering phase vs greyscale preview phase)
        deck_is_active_colored = False
        if len(self.deck_crops) == 10 and non_back_count >= 8 and len(current_deck) == 10:
            avg_sat = sum(float(cv2.cvtColor(dc, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) for dc in current_deck) / 10.0
            deck_is_active_colored = avg_sat >= 20.0

        ocr_midround_ready = (
            len(self.detected_jutsu_seals) == active_upper_slots >= 2
            and face_down_upper_count == active_upper_slots
            and deck_is_active_colored
        )
        all_upper_captured = len(self.observed_targets) >= max(2, active_upper_slots)
        reveal_settled = self.last_reveal_at > 0.0 and (now - self.last_reveal_at) >= 1.50
        normal_ready = (
            len(self.observed_targets) >= 2
            and len(self.deck_crops) == 10
            and flipped_count >= len(self.observed_targets)
            and (all_upper_captured or reveal_settled)
        )
        if normal_ready or ocr_midround_ready:
            ocr_queue: list[int] | None = None
            if len(self.detected_jutsu_seals) == active_upper_slots and len(self.deck_crops) == 10:
                ocr_queue = resolve_deck_indices_from_seal_names(self.detected_jutsu_seals, self.deck_crops)

            if ocr_queue is not None and len(ocr_queue) == active_upper_slots:
                self.answer_queue = ocr_queue
                self.answer_labels = list(self.detected_jutsu_seals)
                if self.observed_targets:
                    self.last_answered_targets = {k: self.observed_targets[k][1] for k in sorted(self.observed_targets)}
                else:
                    self.last_answered_targets = {
                        upper_slots[pos][0]: self.deck_crops[d_idx]
                        for pos, d_idx in enumerate(ocr_queue)
                        if pos < len(upper_slots)
                    }
                src_note = f" (Kamus OCR: {self.detected_jutsu_name})"
            else:
                ordered_keys = sorted(self.observed_targets.keys())
                targets = [self.observed_targets[k][1] for k in ordered_keys]
                self.last_answered_targets = {k: self.observed_targets[k][1] for k in ordered_keys}
                self.answer_queue = match_target_sequence_to_deck(targets, self.deck_crops)
                self.answer_labels = classify_canonical_seal_names(targets) or []
                src_note = ""

            self.state = "answering"
            self.next_click_at = now + 0.12
            seq_desc = f" [{' -> '.join(self.answer_labels)}]" if self.answer_labels else ""
            return CardSolverAction(
                kind="wait_reveal",
                click_point=None,
                description=f"kartu siap! menjawab {len(self.answer_queue)} urutan kartu{src_note}{seq_desc}...",
                wait_seconds=0.05,
            )

        return CardSolverAction(
            kind="wait_reveal",
            click_point=None,
            description=(
                f"menghafal {len(self.observed_targets)} simbol kartu "
                f"(jutsu={self.detected_jutsu_name or '...'}, deck={'OK' if len(self.deck_crops)==10 else '...'})"
            ),
            wait_seconds=0.08,
        )


def _detect_pair_grid_origin(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> tuple[float, float, float, bool]:
    """Return (scale, gx, gy, on_cream_scroll) for MemoryPairGridSolver."""
    fh, fw = frame_bgr.shape[:2]
    b = frame_bgr[:, :, 0]
    g = frame_bgr[:, :, 1]
    r = frame_bgr[:, :, 2]
    cream_mask = ((r >= 235) & (g >= 230) & (b >= 140) & (b <= 232)).astype(np.uint8) * 255
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(cream_mask, connectivity=8)
    best_rect: tuple[int, int, int, int] | None = None
    best_area = 0
    for lid in range(1, n_lbl):
        sx0 = int(stats[lid, cv2.CC_STAT_LEFT])
        sy0 = int(stats[lid, cv2.CC_STAT_TOP])
        sw = int(stats[lid, cv2.CC_STAT_WIDTH])
        sh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if sw < 340 or sh < 210 or area < 60000:
            continue
        aspect = sw / float(max(1, sh))
        if 1.30 <= aspect <= 2.05 and area > best_area:
            best_area = area
            best_rect = (sx0, sy0, sw, sh)
    if best_rect is not None:
        sx0, sy0, sw, _sh = best_rect
        scale = sw / 616.0
        gx = sx0 - 176.0 * scale
        gy = sy0 - 134.0 * scale
        return scale, gx, gy, True

    if stage_rect is not None and len(stage_rect) == 4:
        rx0, ry0, rw, rh = (int(v) for v in stage_rect)
        if rw >= 300 and rh >= 200:
            scale = rw / 960.0
            return scale, float(rx0), float(ry0), False

    if fh >= int(round(min(fw, 960) * 1.15)):
        cw = min(fw, 960) if fw >= 960 else fw
        scale = cw / 960.0
        gx = (fw - 960.0 * scale) / 2.0
        gy = float(int(round(fh * 0.20)))
        return scale, gx, gy, False

    if fw >= 1060:
        margin = (fw - 960) // 2
        if margin >= 45:
            margin_std = 0.5 * (float(frame_bgr[:, :margin].std()) + float(frame_bgr[:, fw - margin :].std()))
            center_std = float(frame_bgr[:, margin : margin + 960].std())
            if margin_std < 28.0 and margin_std + 4.0 < center_std:
                return 1.0, float(margin), 0.0, False

    scale = min(fw / 960.0, fh / 780.0) if fw >= 480 else 1.0
    gx = (fw - 960.0 * scale) / 2.0
    return scale, gx, 0.0, False


def _detect_pair_start_button(
    frame_bgr: np.ndarray,
    gx: float,
    gy: float,
    scale: float,
    offset_x: int,
    offset_y: int,
    *,
    on_cream_scroll: bool,
) -> tuple[int, int] | None:
    """Detect the red Start button on a 5x4 or 5x2 cream-scroll pair card minigame."""
    fh, fw = frame_bgr.shape[:2]
    sx0 = max(0, int(round(gx + PAIR_START_BOX_REL[0] * scale)))
    sy0 = max(0, int(round(gy + PAIR_START_BOX_REL[1] * scale)))
    sx1 = min(fw, int(round(gx + PAIR_START_BOX_REL[2] * scale)))
    sy1 = min(fh, int(round(gy + PAIR_START_BOX_REL[3] * scale)))
    if sx1 > sx0 + 20 and sy1 > sy0 + 16:
        s_roi = frame_bgr[sy0:sy1, sx0:sx1]
        red_btn = (s_roi[:, :, 2] >= 100) & (s_roi[:, :, 1] <= 48) & (s_roi[:, :, 0] <= 42)
        if float(red_btn.mean()) >= 0.22:
            scx = offset_x + int(round(gx + PAIR_START_CENTER_REL[0] * scale))
            scy = offset_y + int(round(gy + PAIR_START_CENTER_REL[1] * scale))
            return (scx, scy)

    if on_cream_scroll:
        rx0 = max(0, int(round(gx + 340.0 * scale)))
        rx1 = min(fw, int(round(gx + 640.0 * scale)))
        ry0 = max(0, int(round(gy + 165.0 * scale)))
        ry1 = min(fh, int(round(gy + 430.0 * scale)))
        if rx1 > rx0 + 80 and ry1 > ry0 + 28:
            roi = frame_bgr[ry0:ry1, rx0:rx1]
            red_mask = ((roi[:, :, 2] >= 100) & (roi[:, :, 1] <= 48) & (roi[:, :, 0] <= 42)).astype(np.uint8) * 255
            n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
            best_center: tuple[int, int] | None = None
            best_area = 0
            for lid in range(1, n_lbl):
                bw = int(stats[lid, cv2.CC_STAT_WIDTH])
                bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
                area = int(stats[lid, cv2.CC_STAT_AREA])
                if bw < int(round(110.0 * scale)) or bh < int(round(28.0 * scale)):
                    continue
                ar = bw / float(max(1, bh))
                fill = area / float(max(1, bw * bh))
                if 2.0 <= ar <= 5.5 and fill >= 0.38 and area > best_area:
                    best_area = area
                    bx = int(stats[lid, cv2.CC_STAT_LEFT])
                    by = int(stats[lid, cv2.CC_STAT_TOP])
                    best_center = (offset_x + rx0 + bx + bw // 2, offset_y + ry0 + by + bh // 2)
            if best_center is not None:
                return best_center
    return None


def _detect_dynamic_pair_cards_on_scroll(
    frame_bgr: np.ndarray,
    gx: float,
    gy: float,
    scale: float,
    offset_x: int,
    offset_y: int,
    *,
    min_cards: int = 6,
) -> list[tuple[int, int]]:
    """Dynamically detect 5x2 (10 cards), 5x4 (20 cards), or late-game remaining tiles inside the cream scroll."""
    fh, fw = frame_bgr.shape[:2]
    rx0 = max(0, int(round(gx + 185.0 * scale)))
    rx1 = min(fw, int(round(gx + 785.0 * scale)))
    ry0 = max(0, int(round(gy + 140.0 * scale)))
    ry1 = min(fh, int(round(gy + 510.0 * scale)))
    if rx1 <= rx0 + 120 or ry1 <= ry0 + 80:
        return []
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    b = roi[:, :, 0]
    g = roi[:, :, 1]
    r = roi[:, :, 2]
    warm = (r.astype(np.int16) - b.astype(np.int16)) >= 10
    cream = (r >= 225) & (g >= 220) & (b >= 125) & (b <= 238) & warm
    non_cream = (~cream).astype(np.uint8) * 255
    n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(non_cream, connectivity=8)

    raw_centers: list[tuple[int, int]] = []
    min_w, max_w = int(round(34.0 * scale)), int(round(88.0 * scale))
    min_h, max_h = int(round(44.0 * scale)), int(round(112.0 * scale))
    for lid in range(1, n_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        ar = bw / float(max(1, bh))
        fill = area / float(max(1, bw * bh))
        if not (0.50 <= ar <= 1.10 and fill >= 0.50):
            continue
        ix0, ix1 = min(roi.shape[1] - 1, bx + 4), max(bx + 5, bx + bw - 4)
        iy0, iy1 = min(roi.shape[0] - 1, by + 4), max(by + 5, by + bh - 4)
        interior = roi[iy0:iy1, ix0:ix1]
        if interior.size == 0 or float(interior.std()) < 22.0:
            continue
        raw_centers.append((offset_x + rx0 + bx + bw // 2, offset_y + ry0 + by + bh // 2))

    if not (max(2, min_cards) <= len(raw_centers) <= 22):
        return []
    raw_centers.sort(key=lambda pt: pt[1])
    rows: list[list[tuple[int, int]]] = []
    row_tol = 35.0 * scale
    for pt in raw_centers:
        placed = False
        for row in rows:
            anchor_y = sum(p[1] for p in row) / float(len(row))
            if abs(pt[1] - anchor_y) <= row_tol:
                row.append(pt)
                placed = True
                break
        if not placed:
            rows.append([pt])
    if not (1 <= len(rows) <= 4):
        return []
    if min_cards >= 6:
        rows_with_cards = sum(1 for row in rows if len(row) >= 3)
        if len(rows) < 2 or rows_with_cards < 2:
            return []
    rows.sort(key=lambda row: sum(p[1] for p in row) / float(len(row)))
    ordered: list[tuple[int, int]] = []
    for row in rows:
        row.sort(key=lambda pt: pt[0])
        ordered.extend(row)
    return ordered


def is_pair_card_board_visible(
    frame_bgr: np.ndarray,
    *,
    stage_rect: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True only when a cream scroll AND either the 5x4/5x2 Start button or active card grid are present."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 320 or frame_bgr.shape[1] < 480:
        return False
    scale, gx, gy, on_cream_scroll = _detect_pair_grid_origin(frame_bgr, stage_rect=stage_rect)
    if not on_cream_scroll:
        return False

    if _detect_pair_start_button(frame_bgr, gx, gy, scale, 0, 0, on_cream_scroll=True) is not None:
        return True
    if len(_detect_dynamic_pair_cards_on_scroll(frame_bgr, gx, gy, scale, 0, 0, min_cards=2)) >= 2:
        return True

    half_w = max(8, int(round(CARD_CROP_HALF_W_REF * scale)))
    half_h = max(10, int(round(CARD_CROP_HALF_H_REF * scale)))
    active_tiles = 0
    for ry in PAIR_GRID_YS_REL:
        for rx in PAIR_GRID_XS_REL:
            lx = int(round(gx + rx * scale))
            ly = int(round(gy + ry * scale))
            st = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
            if st is not None and st[0] < 0.55 and st[1] >= 24.0:
                active_tiles += 1
    return active_tiles >= 2


@dataclass
class MemoryPairGridSolver:
    """Pure-vision solver for TP Missions msn170 (5x4), msn173 (5x2), & Daily msn225 (5x4)."""

    known_faces: dict[int, np.ndarray] = field(default_factory=dict)
    known_face_sharpness: dict[int, float] = field(default_factory=dict)
    card_back_ref: np.ndarray | None = None
    solved: set[int] = field(default_factory=set)
    paired_until: dict[int, float] = field(default_factory=dict)
    dynamic_centers: list[tuple[int, int]] = field(default_factory=list)
    rejected_pairs: set[tuple[int, int]] = field(default_factory=set)
    empty_seen_counts: dict[int, int] = field(default_factory=dict)
    pending_first_idx: int | None = None
    pending_pair_second: int | None = None
    last_clicked_idx: int | None = None
    attempted_pair: tuple[int, int] | None = None
    pair_first_retries: int = 0
    last_click_at: float = 0.0

    def reset(self) -> None:
        self.known_faces.clear()
        self.known_face_sharpness.clear()
        self.solved.clear()
        self.paired_until.clear()
        self.dynamic_centers.clear()
        self.rejected_pairs.clear()
        self.empty_seen_counts.clear()
        self.card_back_ref = None
        self.pending_first_idx = None
        self.pending_pair_second = None
        self.last_clicked_idx = None
        self.attempted_pair = None
        self.pair_first_retries = 0
        self.last_click_at = 0.0

    def _slot_centers(
        self,
        scale: float,
        gx: float,
        gy: float,
        ox: int,
        oy: int,
    ) -> list[tuple[int, int]]:
        centers: list[tuple[int, int]] = []
        for ry in PAIR_GRID_YS_REL:
            for rx in PAIR_GRID_XS_REL:
                centers.append((ox + int(round(gx + rx * scale)), oy + int(round(gy + ry * scale))))
        return centers

    def step(
        self,
        frame_bgr: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        stage_rect: tuple[int, int, int, int] | None = None,
    ) -> CardSolverAction | None:
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 320 or frame_bgr.shape[1] < 480:
            return None
        scale, gx, gy, on_cream_scroll = _detect_pair_grid_origin(frame_bgr, stage_rect=stage_rect)

        start_pt = _detect_pair_start_button(
            frame_bgr,
            gx,
            gy,
            scale,
            offset_x,
            offset_y,
            on_cream_scroll=on_cream_scroll,
        )
        if start_pt is not None:
            self.reset()
            self.last_click_at = now
            return CardSolverAction(
                kind="click_start",
                click_point=start_pt,
                description="klik Start misi kartu berpasangan (5x4/5x2)",
                wait_seconds=0.18,
            )

        def _compute_centers() -> list[tuple[int, int]]:
            if not on_cream_scroll:
                return self._slot_centers(scale, gx, gy, offset_x, offset_y)
            if self.dynamic_centers:
                return list(self.dynamic_centers)
            dyn = _detect_dynamic_pair_cards_on_scroll(
                frame_bgr, gx, gy, scale, offset_x, offset_y
            )
            if len(dyn) in (10, 20):
                return dyn
            return dyn if len(dyn) >= 6 else self._slot_centers(scale, gx, gy, offset_x, offset_y)

        centers = _compute_centers()
        half_w = max(8, int(round(CARD_CROP_HALF_W_REF * scale)))
        half_h = max(10, int(round(CARD_CROP_HALF_H_REF * scale)))

        def _scan_grid(cur_centers: list[tuple[int, int]]) -> tuple[list[np.ndarray | None], list[tuple[float, float] | None], list[int]]:
            out_crops: list[np.ndarray | None] = []
            out_stats: list[tuple[float, float] | None] = []
            out_active: list[int] = []
            for idx, (cx, cy) in enumerate(cur_centers):
                lx, ly = cx - offset_x, cy - offset_y
                st = _patch_cream_frac_and_std(frame_bgr, lx, ly, half_w, half_h)
                crop = crop_card_face(frame_bgr, lx, ly, half_w, half_h)
                out_stats.append(st)
                if crop is not None and st is not None and st[0] < 0.55 and st[1] >= 24.0:
                    out_active.append(idx)
                out_crops.append(crop)
            return out_crops, out_stats, out_active

        crops, slot_stats, active_indices = _scan_grid(centers)

        if on_cream_scroll:
            reappeared_solved = [
                idx
                for idx in range(len(centers))
                if idx in self.solved and slot_stats[idx] is not None and slot_stats[idx][0] < 0.30 and slot_stats[idx][1] >= 35.0
            ]
            if len(reappeared_solved) >= 2:
                self.reset()
                centers = _compute_centers()
                crops, slot_stats, active_indices = _scan_grid(centers)
            elif len(reappeared_solved) == 1:
                self.solved.discard(reappeared_solved[0])
                self.empty_seen_counts.pop(reappeared_solved[0], None)
            if len(active_indices) < 2:
                if (
                    self.card_back_ref is not None
                    and self.last_clicked_idx is not None
                    and (now - self.last_click_at) < 0.70
                    and 0 <= self.last_clicked_idx < len(slot_stats)
                    and slot_stats[self.last_clicked_idx] is not None
                    and slot_stats[self.last_clicked_idx][0] < 0.85
                ):
                    return CardSolverAction(
                        kind="wait_reveal",
                        click_point=None,
                        description="tunggu animasi balik kartu selesai",
                        wait_seconds=0.06,
                    )
                if self.card_back_ref is not None and len(active_indices) == 0:
                    for idx, st in enumerate(slot_stats):
                        if st is None or (st[0] >= 0.85 and st[1] < 36.0):
                            self.solved.add(idx)
                            self.empty_seen_counts.pop(idx, None)
                            self.known_faces.pop(idx, None)
                            self.known_face_sharpness.pop(idx, None)
                return None
        elif len(active_indices) < 10:
            return None

        if self.card_back_ref is None:
            if on_cream_scroll:
                if len(active_indices) == 2:
                    c0, c1 = active_indices
                    target_idx = c1 if self.pending_first_idx == c0 else c0
                    self.pending_first_idx = None if self.pending_first_idx == c0 else c0
                    self.paired_until[c0] = now + 1.35
                    self.paired_until[c1] = now + 1.35
                    self.last_clicked_idx = target_idx
                    self.last_click_at = now
                    return CardSolverAction(
                        kind="click_card",
                        click_point=centers[target_idx],
                        description=f"pasangkan 2 kartu terakhir #{target_idx + 1}",
                        wait_seconds=0.14,
                    )
                if 2 < len(active_indices) < 6 and (now - self.last_click_at) < 0.80:
                    return CardSolverAction(
                        kind="wait_reveal",
                        click_point=None,
                        description="menunggu kartu dibagikan...",
                        wait_seconds=0.06,
                    )
                cand_pool = [idx for idx in active_indices if crops[idx] is not None]
                min_peers = 1 if len(cand_pool) <= 4 else 2
            else:
                cand_pool = [
                    idx for idx in active_indices if crops[idx] is not None and _is_card_back_like(crops[idx])
                ]
                if len(cand_pool) < 4:
                    return None
                min_peers = 3

            # Require mutually identical card-back textures so menus/UI buttons never masquerade as card backs
            best_back_idx: int | None = None
            best_peers = -1
            for cand_idx in cand_pool:
                cand_crop = crops[cand_idx]
                assert cand_crop is not None
                peers = sum(
                    1
                    for other_idx in cand_pool
                    if other_idx != cand_idx and card_similarity(cand_crop, crops[other_idx]) >= 0.80
                )
                if peers > best_peers:
                    best_peers = peers
                    best_back_idx = cand_idx
            if best_back_idx is None or best_peers < min_peers:
                return None
            self.card_back_ref = crops[best_back_idx]
            if on_cream_scroll and len(centers) >= 6:
                self.dynamic_centers = list(centers)

        active_set = set(active_indices)
        face_up_indices: list[int] = []
        mid_flip_indices: list[int] = []
        for idx, crop in enumerate(crops):
            st = slot_stats[idx]
            just_clicked = idx == self.last_clicked_idx and (now - self.last_click_at) < 0.70
            is_pure_empty = (crop is None) or (st is None) or (st[0] >= 0.85) or (st[0] >= 0.72 and st[1] < 40.0)
            if is_pure_empty and not just_clicked:
                self.solved.add(idx)
                self.empty_seen_counts.pop(idx, None)
                self.known_faces.pop(idx, None)
                self.known_face_sharpness.pop(idx, None)
                continue
            assert crop is not None and st is not None
            is_partial_empty = is_pure_empty or st[0] >= 0.55 or st[1] < 24.0
            if is_partial_empty:
                self.empty_seen_counts[idx] = self.empty_seen_counts.get(idx, 0) + 1
                if just_clicked:
                    mid_flip_indices.append(idx)
                elif st[1] < 38.0 or self.empty_seen_counts[idx] >= 2:
                    self.solved.add(idx)
                continue
            self.empty_seen_counts.pop(idx, None)

            if self.card_back_ref is not None:
                is_back = card_similarity(crop, self.card_back_ref) >= 0.74
            else:
                is_back = _is_card_back_like(crop)
            if not is_back:
                face_up_indices.append(idx)
                cream_frac = float(st[0])
                quality = float(crop.std()) * (1.0 - min(0.85, cream_frac * 2.0))
                if cream_frac > 0.22 and idx in self.known_faces:
                    continue
                prev_quality = self.known_face_sharpness.get(idx, 0.0)
                if idx not in self.known_faces or quality >= prev_quality * 0.94:
                    prev_crop = self.known_faces.get(idx)
                    self.known_faces[idx] = crop
                    self.known_face_sharpness[idx] = quality
                    if prev_crop is not None and quality > prev_quality * 1.08 and pair_card_similarity(prev_crop, crop) < 0.88:
                        self.rejected_pairs = {p for p in self.rejected_pairs if idx not in p}

        if mid_flip_indices and on_cream_scroll:
            return CardSolverAction(
                kind="wait_reveal",
                click_point=None,
                description="tunggu animasi balik kartu selesai",
                wait_seconds=0.06,
            )

        # Auto-learn mismatched pairs as soon as both flip back face-down unsolved
        if len(face_up_indices) == 0 and self.attempted_pair is not None:
            pa, pb = self.attempted_pair
            if pa not in self.solved and pb not in self.solved and pa in active_indices and pb in active_indices:
                self.rejected_pairs.add((min(pa, pb), max(pa, pb)))
                self.paired_until.pop(pa, None)
                self.paired_until.pop(pb, None)
            self.attempted_pair = None

        if len(face_up_indices) >= 2:
            if self.last_clicked_idx in face_up_indices or self.pending_first_idx in face_up_indices:
                self.attempted_pair = (
                    min(face_up_indices[0], face_up_indices[1]),
                    max(face_up_indices[0], face_up_indices[1]),
                )
            self.pending_first_idx = None
            self.pending_pair_second = None
            self.pair_first_retries = 0
            if on_cream_scroll and (now - self.last_click_at) < 1.85:
                return CardSolverAction(
                    kind="wait_reveal",
                    click_point=None,
                    description="tunggu 2 kartu tertutup kembali",
                    wait_seconds=0.08,
                )

        if (now - self.last_click_at) < 0.32:
            return CardSolverAction(kind="wait_reveal", click_point=None, description="jeda balik kartu", wait_seconds=0.05)

        if len(face_up_indices) == 1 and on_cream_scroll:
            open_idx = face_up_indices[0]
            open_st = slot_stats[open_idx]
            if open_st is not None and open_st[0] > 0.22 and (now - self.last_click_at) < 0.60:
                return CardSolverAction(kind="wait_reveal", click_point=None, description="tunggu kartu terbuka penuh", wait_seconds=0.05)

        def _is_unavailable(i: int) -> bool:
            return (i not in active_set) or (i in self.solved) or (now < self.paired_until.get(i, 0.0))

        def _pair_key(a: int, b: int) -> tuple[int, int]:
            return (min(a, b), max(a, b))

        def _best_partner_for(target_idx: int, pool: Sequence[int]) -> tuple[int | None, float, float]:
            t_crop = self.known_faces.get(target_idx)
            if t_crop is None:
                return None, -1.0, -1.0
            scored: list[tuple[float, int]] = []
            for k_idx in pool:
                if k_idx == target_idx or _is_unavailable(k_idx) or _pair_key(target_idx, k_idx) in self.rejected_pairs:
                    continue
                k_crop = self.known_faces.get(k_idx)
                if k_crop is None:
                    continue
                scored.append((pair_card_similarity(t_crop, k_crop), k_idx))
            if not scored:
                return None, -1.0, -1.0
            scored.sort(reverse=True)
            best_s, best_i = scored[0]
            second_s = scored[1][0] if len(scored) > 1 else -1.0
            return best_i, best_s, second_s

        def _is_confident(best_s: float, second_s: float) -> bool:
            return best_s >= 0.82 or (best_s >= 0.78 and (best_s - second_s) >= 0.08)

        def _best_global_pair(pool: Sequence[int]) -> tuple[int, int] | None:
            pair_scores: list[tuple[float, int, int]] = []
            best_by_node: dict[int, list[tuple[float, int]]] = {i: [] for i in pool}
            for pos_a, idx_a in enumerate(pool):
                for idx_b in pool[pos_a + 1 :]:
                    if _pair_key(idx_a, idx_b) in self.rejected_pairs:
                        continue
                    sim = pair_card_similarity(self.known_faces[idx_a], self.known_faces[idx_b])
                    pair_scores.append((sim, idx_a, idx_b))
                    best_by_node[idx_a].append((sim, idx_b))
                    best_by_node[idx_b].append((sim, idx_a))
            if not pair_scores:
                return None
            for node_list in best_by_node.values():
                node_list.sort(reverse=True)
            pair_scores.sort(reverse=True)
            for sim, idx_a, idx_b in pair_scores:
                if sim >= 0.82:
                    return (idx_a, idx_b)
                la = best_by_node[idx_a]
                lb = best_by_node[idx_b]
                mutual = bool(la and lb and la[0][1] == idx_b and lb[0][1] == idx_a)
                sec_a = la[1][0] if len(la) > 1 else -1.0
                sec_b = lb[1][0] if len(lb) > 1 else -1.0
                if mutual and sim >= 0.78 and (sim - max(sec_a, sec_b)) >= 0.08:
                    return (idx_a, idx_b)
            return None

        # State B: Exactly 1 card is currently face-up -> finish THIS pair before anything else!
        if len(face_up_indices) == 1:
            open_idx = face_up_indices[0]
            if self.pending_pair_second is not None:
                idx2 = self.pending_pair_second
                self.pending_pair_second = None
                self.pending_first_idx = None
                self.pair_first_retries = 0
                if (
                    idx2 != open_idx
                    and not _is_unavailable(idx2)
                    and _pair_key(open_idx, idx2) not in self.rejected_pairs
                    and (
                        idx2 not in self.known_faces
                        or open_idx not in self.known_faces
                        or pair_card_similarity(self.known_faces[open_idx], self.known_faces[idx2]) >= 0.72
                    )
                ):
                    self.attempted_pair = _pair_key(open_idx, idx2)
                    self.paired_until[open_idx] = now + 1.85
                    self.paired_until[idx2] = now + 1.85
                    self.last_clicked_idx = idx2
                    self.last_click_at = now
                    return CardSolverAction(
                        kind="click_card",
                        click_point=centers[idx2],
                        description=f"pasangkan kartu #{idx2 + 1}",
                        wait_seconds=0.14,
                    )

            known_pool = [k for k in sorted(self.known_faces) if k != open_idx and not _is_unavailable(k)]
            avail_others = [k for k in range(len(centers)) if k != open_idx and not _is_unavailable(k)]
            best_idx, best_sim, second_sim = _best_partner_for(open_idx, known_pool)
            if best_idx is not None and (_is_confident(best_sim, second_sim) or len(avail_others) == 1):
                self.pending_first_idx = None
                self.pending_pair_second = None
                self.pair_first_retries = 0
                self.attempted_pair = _pair_key(open_idx, best_idx)
                self.paired_until[open_idx] = now + 1.85
                self.paired_until[best_idx] = now + 1.85
                self.last_clicked_idx = best_idx
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[best_idx],
                    description=f"cocokkan pasangan #{open_idx + 1} -> #{best_idx + 1}",
                    wait_seconds=0.14,
                )

            pick: int | None = None
            unseen_others = [k for k in avail_others if k not in self.known_faces]
            if unseen_others:
                pick = unseen_others[0]
            elif best_idx is not None:
                pick = best_idx
            elif avail_others:
                non_rej = [k for k in avail_others if _pair_key(open_idx, k) not in self.rejected_pairs]
                pick = non_rej[0] if non_rej else avail_others[0]
            if pick is not None:
                self.pending_first_idx = None
                self.pending_pair_second = None
                self.pair_first_retries = 0
                self.attempted_pair = _pair_key(open_idx, pick)
                self.last_clicked_idx = pick
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[pick],
                    description=f"buka kartu #{pick + 1}",
                    wait_seconds=0.10,
                )

        # State C: 0 cards face-up (or >1 synthetic non-scroll fallback)
        if self.pending_pair_second is not None:
            if not on_cream_scroll:
                idx2 = self.pending_pair_second
                self.pending_pair_second = None
                if self.pending_first_idx is not None:
                    self.paired_until[self.pending_first_idx] = now + 1.35
                    self.paired_until[idx2] = now + 1.35
                    self.pending_first_idx = None
                self.last_clicked_idx = idx2
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[idx2],
                    description=f"pasangkan kartu #{idx2 + 1}",
                    wait_seconds=0.14,
                )
            if (
                self.pending_first_idx is not None
                and not _is_unavailable(self.pending_first_idx)
                and self.pair_first_retries < 2
            ):
                self.pair_first_retries += 1
                self.last_clicked_idx = self.pending_first_idx
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[self.pending_first_idx],
                    description=f"buka ulang kartu pertama #{self.pending_first_idx + 1}",
                    wait_seconds=0.10,
                )
            self.pending_first_idx = None
            self.pending_pair_second = None
            self.pair_first_retries = 0

        avail_all = [i for i in range(len(centers)) if not _is_unavailable(i)]
        if len(avail_all) == 2 and on_cream_scroll:
            a0, a1 = avail_all
            self.pending_first_idx = a0
            self.pending_pair_second = a1
            self.pair_first_retries = 0
            self.last_clicked_idx = a0
            self.last_click_at = now
            return CardSolverAction(
                kind="click_card",
                click_point=centers[a0],
                description=f"buka pasangan hafalan #{a0 + 1}",
                wait_seconds=0.10,
            )

        known_unsolved = [i for i in sorted(self.known_faces) if not _is_unavailable(i) and i not in face_up_indices]
        best_pair = _best_global_pair(known_unsolved)
        if best_pair is not None:
            idx_a, idx_b = best_pair
            self.pending_first_idx = idx_a
            self.pending_pair_second = idx_b
            self.pair_first_retries = 0
            self.last_clicked_idx = idx_a
            self.last_click_at = now
            return CardSolverAction(
                kind="click_card",
                click_point=centers[idx_a],
                description=f"buka pasangan hafalan #{idx_a + 1}",
                wait_seconds=0.10,
            )

        # Probe next unseen unsolved card
        for idx in range(len(centers)):
            if not _is_unavailable(idx) and idx not in self.known_faces and idx not in face_up_indices:
                self.pending_first_idx = idx
                self.pending_pair_second = None
                self.pair_first_retries = 0
                self.last_clicked_idx = idx
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[idx],
                    description=f"buka kartu #{idx + 1}",
                    wait_seconds=0.10,
                )

        # End-game fallback when all remaining cards are already known (none cleared 0.82 yet)
        if len(known_unsolved) >= 2:
            fallback_pairs: list[tuple[float, int, int]] = []
            for p_a, ia in enumerate(known_unsolved):
                for ib in known_unsolved[p_a + 1 :]:
                    if _pair_key(ia, ib) in self.rejected_pairs:
                        continue
                    sim_fb = pair_card_similarity(self.known_faces[ia], self.known_faces[ib])
                    if sim_fb >= 0.50:
                        fallback_pairs.append((sim_fb, ia, ib))
            if fallback_pairs:
                fallback_pairs.sort(reverse=True)
                _s, fa, fb = fallback_pairs[0]
                self.pending_first_idx = fa
                self.pending_pair_second = fb
                self.pair_first_retries = 0
                self.last_clicked_idx = fa
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[fa],
                    description=f"buka pasangan hafalan #{fa + 1}",
                    wait_seconds=0.10,
                )
            # Clear stale rejections involving remaining cards & re-capture lowest-quality card
            rem_set = set(known_unsolved)
            self.rejected_pairs = {p for p in self.rejected_pairs if p[0] not in rem_set and p[1] not in rem_set}
            weakest = min(known_unsolved, key=lambda idx: self.known_face_sharpness.get(idx, 0.0))
            self.known_faces.pop(weakest, None)
            self.known_face_sharpness.pop(weakest, None)
            self.pending_first_idx = weakest
            self.pending_pair_second = None
            self.pair_first_retries = 0
            self.last_clicked_idx = weakest
            self.last_click_at = now
            return CardSolverAction(
                kind="click_card",
                click_point=centers[weakest],
                description=f"buka ulang kartu #{weakest + 1}",
                wait_seconds=0.10,
            )

        # Final fallback: click any unsolved face-down card
        for idx in range(len(centers)):
            if not _is_unavailable(idx) and idx not in face_up_indices:
                self.pending_first_idx = idx
                self.pending_pair_second = None
                self.pair_first_retries = 0
                self.last_clicked_idx = idx
                self.last_click_at = now
                return CardSolverAction(
                    kind="click_card",
                    click_point=centers[idx],
                    description=f"buka ulang kartu #{idx + 1}",
                    wait_seconds=0.10,
                )

        return None


@dataclass
class SpeedMatchingSolver:
    """Pure-vision solver for SpeedMatchingBase2 missions (e.g. msn224 Sorting Out Recipe)."""

    last_click_at: float = 0.0

    def reset(self) -> None:
        self.last_click_at = 0.0

    def step(
        self,
        frame_bgr: np.ndarray,
        now: float,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        stage_rect: tuple[int, int, int, int] | None = None,
    ) -> CardSolverAction | None:
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 320 or frame_bgr.shape[1] < 480:
            return None
        fh, fw = frame_bgr.shape[:2]
        scale, gx, gy, on_cream_scroll = _detect_pair_grid_origin(frame_bgr, stage_rect=stage_rect)
        if not on_cream_scroll:
            return None

        # Guard against dark brown "Are you sure want to abort this mission?" dialog
        ab_x0 = max(0, int(round(gx + 260.0 * scale)))
        ab_x1 = min(fw, int(round(gx + 690.0 * scale)))
        ab_y0 = max(0, int(round(gy + 210.0 * scale)))
        ab_y1 = min(fh, int(round(gy + 390.0 * scale)))
        if ab_x1 > ab_x0 + 40 and ab_y1 > ab_y0 + 40:
            ab_roi = frame_bgr[ab_y0:ab_y1, ab_x0:ab_x1]
            brown = (
                (ab_roi[:, :, 2] >= 80)
                & (ab_roi[:, :, 2] <= 175)
                & (ab_roi[:, :, 1] >= 40)
                & (ab_roi[:, :, 1] <= 110)
                & (ab_roi[:, :, 0] <= 55)
            )
            if float(brown.mean()) >= 0.35:
                return None

        # Confirm lavender/lilac Question strip inside cream scroll
        qx0_band = max(0, int(round(gx + 312.0 * scale)))
        qx1_band = min(fw, int(round(gx + 700.0 * scale)))
        qy0_band = max(0, int(round(gy + 128.0 * scale)))
        qy1_band = min(fh, int(round(gy + 235.0 * scale)))
        if qx1_band <= qx0_band + 80 or qy1_band <= qy0_band + 36:
            return None
        lav_roi = frame_bgr[qy0_band:qy1_band, qx0_band:qx1_band]
        r_l = lav_roi[:, :, 2].astype(np.int16)
        g_l = lav_roi[:, :, 1].astype(np.int16)
        b_l = lav_roi[:, :, 0].astype(np.int16)
        lav_mask = (r_l >= 190) & (g_l >= 180) & (b_l >= 190) & (np.abs(r_l - b_l) <= 35) & ((r_l - g_l) >= 3)
        if float(lav_mask.mean()) < 0.16:
            return None

        lav_rows = np.where(lav_mask.mean(axis=1) >= 0.18)[0]
        if len(lav_rows) < 28:
            return None
        q_top = qy0_band + int(lav_rows[0])
        q_bot = qy0_band + int(lav_rows[-1]) + 1

        # Segment individual card squares strictly to the right of "Question" text
        cx_s0 = max(0, int(round(gx + 392.0 * scale)))
        cx_s1 = min(fw, int(round(gx + 680.0 * scale)))
        iy0 = min(fh - 12, q_top + max(6, int(round(10.0 * scale))))
        iy1 = min(fh, q_top + max(30, int(round(62.0 * scale))))
        if iy1 <= iy0 + 20 or cx_s1 <= cx_s0 + 50:
            return None

        q_strip = frame_bgr[iy0:iy1, cx_s0:cx_s1]
        bg = np.median(q_strip.reshape(-1, 3), axis=0)
        non_bg = (np.abs(q_strip.astype(np.float32) - bg).sum(axis=2) > 45.0).mean(axis=0) > 0.25

        min_cw = max(24, int(round(36.0 * scale)))
        max_cw = int(round(82.0 * scale))
        slots: list[tuple[int, int]] = []
        in_run = False
        run_s = 0
        for i, flag in enumerate(non_bg):
            if flag and not in_run:
                run_s = i
                in_run = True
            elif not flag and in_run:
                if min_cw <= (i - run_s) <= max_cw:
                    slots.append((cx_s0 + run_s, cx_s0 + i))
                in_run = False
        if in_run and min_cw <= (len(non_bg) - run_s) <= max_cw:
            slots.append((cx_s0 + run_s, cx_s0 + len(non_bg)))
        if len(slots) < 2:
            return None

        pad_x = max(4, int(round(7.0 * scale)))
        pad_y = max(4, int(round(6.0 * scale)))
        cy0 = min(iy1 - 12, iy0 + pad_y)
        cy1 = max(cy0 + 12, iy1 - pad_y)
        q_crops: list[np.ndarray] = []
        for sx0, sx1 in slots:
            if (sx1 - pad_x) <= (sx0 + pad_x + 12):
                return None
            crop = frame_bgr[cy0:cy1, sx0 + pad_x : sx1 - pad_x]
            if crop.size == 0 or float(crop.std()) < 14.0:
                return None
            q_crops.append(crop)

        # Evaluate choices A, B, C below Question strip
        row_h = max(48, int(round(90.0 * scale)))
        row_offsets = (("A", 86.0), ("B", 184.0), ("C", 282.0))
        tol_x = max(8, int(round(12.0 * scale)))
        scored: list[tuple[float, str, int]] = []
        for label, rel_dy in row_offsets:
            ry0 = max(0, q_top + int(round(rel_dy * scale)))
            ry1 = min(fh, ry0 + row_h)
            if ry1 <= ry0 + (cy1 - cy0) + 4:
                continue
            card_sims: list[float] = []
            for (sx0, sx1), qc in zip(slots, q_crops):
                ux0 = max(0, sx0 - tol_x)
                ux1 = min(fw, sx1 + tol_x)
                if ux1 <= ux0 + qc.shape[1]:
                    card_sims.append(-1.0)
                    continue
                patch = frame_bgr[ry0:ry1, ux0:ux1]
                res = cv2.matchTemplate(patch, qc, cv2.TM_CCOEFF_NORMED)
                card_sims.append(float(res.max()))
            if card_sims:
                combined = 0.45 * min(card_sims) + 0.55 * (sum(card_sims) / float(len(card_sims)))
                row_mid_y = (ry0 + ry1) // 2
                scored.append((combined, label, row_mid_y))

        if len(scored) < 2:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_lbl, best_y = scored[0]
        second_score = scored[1][0]
        if best_score < 0.78 or (best_score - second_score) < 0.10:
            return None

        if (now - self.last_click_at) < 0.45:
            return CardSolverAction(
                kind="wait_reveal",
                click_point=None,
                description="jeda transisi soal SpeedMatching",
                wait_seconds=0.08,
            )

        click_x = offset_x + int(round(gx + 525.0 * scale))
        click_y = offset_y + best_y
        self.last_click_at = now
        return CardSolverAction(
            kind="click_speed_choice",
            click_point=(click_x, click_y),
            description=f"pilih jawaban {best_lbl} ({best_score:.2f})",
            wait_seconds=0.22,
        )
