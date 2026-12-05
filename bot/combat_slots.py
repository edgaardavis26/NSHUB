"""Universal 8-Basic + 3-Talent slot detector, HP/CP meter reader, Thanksgiving/Eudemon/Char-Slot detectors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random
from typing import Iterable, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.config import (
    EUDEMON_MONSTER_BY_KEY,
    EUDEMON_MONSTERS,
    THANKSGIVING_ENEMY_BY_KEY,
    normalize_eudemon_monster,
    normalize_priority_skill,
    normalize_thanksgiving_enemy,
)
from bot.vision import LoadedTemplate, MatchResult, TemplateMatcher

# Native Flash battle layout uses a fixed 960px-wide stage anchored around btn_attack (436, 358).
STAGE_ATTACK_X = 436
STAGE_ATTACK_Y = 358
SLOT_SIZE = 47
ATTACK_SIZE = (52, 53)
CHARGE_OFFSET = (0, 55, 52, 56)

HP_BAR_REL = (73, 26, 248, 37)  # x0, y0, x1_inclusive, y1_inclusive inside stage
CP_BAR_REL = (73, 40, 248, 49)
SP_BAR_REL = (73, 72, 251, 84)
BAR_WIDTH = HP_BAR_REL[2] - HP_BAR_REL[0] + 1  # 176px
SAGE_TOGGLE_OFFSET = (328, 36, 58, 54)  # relative to anchor_box (right of B8)

BASIC_SLOT_OFFSETS: tuple[tuple[str, int, int], ...] = (
    ("B1", -215, 39),
    ("B2", -162, 39),
    ("B3", -109, 39),
    ("B4", -56, 39),
    ("B5", 117, 39),
    ("B6", 170, 39),
    ("B7", 223, 39),
    ("B8", 276, 39),
)

# Deterministic order across the 8-box ring around the center Talent emblem:
# top row -> upper sides -> lower sides -> bottom row.
TALENT_RING_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 2, -264),
    (1, 58, -264),
    (2, -45, -217),
    (3, 105, -217),
    (4, -45, -161),
    (5, 105, -161),
    (6, 2, -114),
    (7, 59, -114),
)

# 5 Thanksgiving event boss cards (w=960 card width=156, height=325, horizontal pitch ~171px).
CARD_WIDTH = 156
CARD_HEIGHT = 325
CARD_PITCH_X = 171
PUMPKIN_TO_HEART_PLUS_REL = (-357, 79)

# Eudemon Garden modal geometry relative to eudemon_garden_header
EUDEMON_ROW_OFFSET_X = 36
EUDEMON_ROW_OFFSET_Y = 68
EUDEMON_ROW_PITCH_Y = 77
EUDEMON_ROW_W = 220
EUDEMON_ROW_H = 48
EUDEMON_PAGE_DIGIT_REL = (140, 468, 16, 18)
EUDEMON_NEXT_ARROW_REL = (202, 448, 56, 46)
EUDEMON_PREV_ARROW_REL = (52, 448, 56, 46)
EUDEMON_BATTLE_BTN_REL = (622, 474, 112, 33)

# Character Selection 6-slot grid relative to popup_select_character
CHAR_SLOT1_OFFSET_X = 348
CHAR_SLOT1_OFFSET_Y = 144
CHAR_COL_PITCH_X = 299
CHAR_ROW_PITCH_Y = 104
CHAR_SLOT_W = 280
CHAR_SLOT_H = 86
CHAR_PLAY_FALLBACK_REL = (638, 460, 120, 39)


@dataclass(frozen=True)
class SlotState:
    """Detected state of one universal battle action or jutsu slot."""

    slot_id: str
    kind: str  # "basic" | "talent" | "attack" | "charge"
    box: tuple[int, int, int, int]
    center: tuple[int, int]
    status: str  # "ready" | "cooldown" | "empty"
    ring_index: int | None = None
    gray_mean: float = 0.0
    sat_p80: float = 0.0
    v_p90: float = 0.0
    gx_mean: float = 0.0
    color_frac: float = 0.0

    def to_match_result(self) -> MatchResult:
        return MatchResult(
            name=f"slot_{self.slot_id}",
            matched=(self.status == "ready"),
            score=1.0 if self.status == "ready" else 0.0,
            box=self.box,
            center=self.center,
            reason="ok" if self.status == "ready" else self.status,
        )


@dataclass(frozen=True)
class BattleHudSnapshot:
    """Full structural snapshot of Ninja Saga battle controls, HP/CP bars, and slots."""

    anchor_box: tuple[int, int, int, int]
    anchor_source: str
    hp_ratio: float | None
    cp_ratio: float | None
    basic_slots: dict[str, SlotState]
    talent_slots: dict[str, SlotState]
    ring_slots: dict[int, SlotState]
    attack_slot: SlotState
    charge_slot: SlotState
    status_clues: tuple[str, ...] = ()
    sp_ratio: float | None = None
    sage_mode_active: bool = False
    sage_toggle_box: tuple[int, int, int, int] | None = None

    @property
    def equipped_slot_count(self) -> int:
        basic_equipped = sum(1 for s in self.basic_slots.values() if s.status != "empty")
        return basic_equipped + len(self.talent_slots)

    def get_slot(self, slot_id: str) -> SlotState | None:
        if slot_id in self.basic_slots:
            return self.basic_slots[slot_id]
        if slot_id in self.talent_slots:
            return self.talent_slots[slot_id]
        if slot_id == "attack":
            return self.attack_slot
        if slot_id == "charge":
            return self.charge_slot
        return None


@dataclass(frozen=True)
class CombatDecision:
    """Result of status-aware + priority + interleaved combat planning."""

    action_key: str  # e.g. "T1", "B2", "attack", "charge"
    slot: SlotState
    reason: str
    used_hp_cp_adjustment: bool = False
    skill_kind: str = "other"  # "basic" | "talent" | "attack" | "charge"


def _box_center(x: int, y: int, w: int, h: int) -> tuple[int, int]:
    return (int(x + w // 2), int(y + h // 2))


def _canonicalize_attack_box(
    box: tuple[int, int, int, int],
    scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Normalize a matched btn_attack box (e.g. NSHUB 38x39) to canonical 52x53*scale frame."""
    bx, by, bw, bh = box
    can_w = max(24, int(round(ATTACK_SIZE[0] * scale)))
    can_h = max(24, int(round(ATTACK_SIZE[1] * scale)))
    if abs(bw - can_w) <= 2 and abs(bh - can_h) <= 2:
        return (int(bx), int(by), int(bw), int(bh))
    cx = bx + bw // 2
    cy = by + bh // 2
    ax = max(0, int(round(cx - can_w / 2.0)))
    ay = max(0, int(round(cy - can_h / 2.0)))
    return (ax, ay, can_w, can_h)


def _canonicalize_attack_from_charge(
    chg_box: tuple[int, int, int, int],
    scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Derive canonical 52x53*scale btn_attack box from any matched btn_charge template size."""
    cx, cy, cw, ch = chg_box
    can_w = max(24, int(round(ATTACK_SIZE[0] * scale)))
    can_h = max(24, int(round(ATTACK_SIZE[1] * scale)))
    chg_cx = cx + cw / 2.0
    chg_cy = cy + ch / 2.0
    atk_cx = chg_cx
    atk_cy = chg_cy - (57.0 * scale)
    ax = max(0, int(round(atk_cx - can_w / 2.0)))
    ay = max(0, int(round(atk_cy - can_h / 2.0)))
    return (ax, ay, can_w, can_h)


def _has_battle_bar_slots(
    frame_bgr: np.ndarray,
    ax: int,
    ay: int,
    *,
    scale: float = 1.0,
) -> bool:
    """Verify at least 2 basic jutsu slots near (ax, ay) look like real framed battle icons."""
    fh, fw = frame_bgr.shape[:2]
    slot_sz = max(24, int(round(SLOT_SIZE * scale)))
    if (
        ax < int(round(215 * scale))
        or ax + int(round(276 * scale)) + slot_sz > fw
        or ay < int(round(120 * scale))
        or ay + int(round(110 * scale)) > fh
    ):
        return False
    valid_slots = 0
    for _slot_id, dx, dy in BASIC_SLOT_OFFSETS:
        sx = ax + int(round(dx * scale))
        sy = ay + int(round(dy * scale))
        if sx < 0 or sy < 0 or sx + slot_sz > fw or sy + slot_sz > fh:
            continue
        patch = frame_bgr[sy : sy + slot_sz, sx : sx + slot_sz]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        border_min = float(min(gray[0, :].mean(), gray[-1, :].mean(), gray[:, 0].mean(), gray[:, -1].mean()))
        if float(gray.std()) >= 18.0 and border_min < 150.0:
            valid_slots += 1
            if valid_slots >= 2:
                return True
    return False


def locate_battle_anchor_with_scale(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    hint_scale: float | None = None,
    allow_multiscale: bool = True,
) -> tuple[tuple[int, int, int, int], str, float] | None:
    """Locate native btn_attack anchor box with stage scale across 1.0x, paired gray, single gray & multi-scale."""
    t_atk = templates.get("btn_attack")
    t_chg = templates.get("btn_charge")
    if t_atk is None and t_chg is None:
        return None

    if t_atk is not None and t_atk.width >= 36 and t_atk.height >= 36:
        res_atk = matcher.inspect(frame_bgr, t_atk)
        if res_atk.matched and res_atk.box is not None:
            return (_canonicalize_attack_box(res_atk.box, 1.0), "btn_attack", 1.0)

    if t_chg is not None and t_chg.width >= 36 and t_chg.height >= 36:
        res_chg = matcher.inspect(frame_bgr, t_chg)
        if res_chg.matched and res_chg.box is not None:
            can_box = _canonicalize_attack_from_charge(res_chg.box, 1.0)
            if can_box[0] >= 0 and can_box[1] >= 0:
                return (can_box, "btn_charge", 1.0)

    gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    fh, fw = gray_full.shape[:2]
    y_off = fh // 3 if fh >= 440 else 0
    gray_frame = gray_full[y_off:]
    sub_h = gray_frame.shape[0]
    gray_atk = (
        (t_atk.full_gray if t_atk.full_gray is not None else cv2.cvtColor(t_atk.bgr, cv2.COLOR_BGR2GRAY))
        if (t_atk and t_atk.width >= 36)
        else None
    )
    gray_chg = (
        (t_chg.full_gray if t_chg.full_gray is not None else cv2.cvtColor(t_chg.bgr, cv2.COLOR_BGR2GRAY))
        if (t_chg and t_chg.width >= 36)
        else None
    )

    half_bot: np.ndarray | None = None
    hy_off = 0
    if fh >= 440 and fw >= 680:
        half_scr_gray = matcher._get_half_gray(frame_bgr)
        hy_off = half_scr_gray.shape[0] // 3
        half_bot = half_scr_gray[hy_off:]

    def _match_gray_with_half(tmpl_gray: np.ndarray, scale: float) -> tuple[float, tuple[int, int]]:
        sw = max(24, int(round(tmpl_gray.shape[1] * scale))) if abs(scale - 1.0) > 1e-3 else tmpl_gray.shape[1]
        sh = max(24, int(round(tmpl_gray.shape[0] * scale))) if abs(scale - 1.0) > 1e-3 else tmpl_gray.shape[0]
        if sub_h < sh or fw < sw:
            return (0.0, (0, 0))
        hl = (0, 0)
        if half_bot is not None:
            h_sw = max(12, int(round(sw * 0.5)))
            h_sh = max(12, int(round(sh * 0.5)))
            if half_bot.shape[0] >= h_sh and half_bot.shape[1] >= h_sw:
                hr = cv2.resize(tmpl_gray, (h_sw, h_sh), interpolation=cv2.INTER_AREA)
                _, hs, _, hl = cv2.minMaxLoc(cv2.matchTemplate(half_bot, hr, cv2.TM_CCOEFF_NORMED))
                if not np.isfinite(hs) or hs < 0.48:
                    return (float(hs) if np.isfinite(hs) else 0.0, (int(hl[0]) * 2, int(hl[1]) * 2))
        r_t = (
            tmpl_gray
            if abs(scale - 1.0) <= 1e-3
            else cv2.resize(
                tmpl_gray,
                (sw, sh),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
            )
        )
        if half_bot is not None:
            px_f = int(hl[0]) * 2
            py_f = (int(hl[1]) + hy_off) * 2 - y_off
            pad = 20
            rx0 = max(0, px_f - pad)
            ry0 = max(0, py_f - pad)
            rx1 = min(fw, px_f + sw + pad)
            ry1 = min(sub_h, py_f + sh + pad)
            if (rx1 - rx0) >= sw and (ry1 - ry0) >= sh:
                _, ls, _, ll = cv2.minMaxLoc(
                    cv2.matchTemplate(gray_frame[ry0:ry1, rx0:rx1], r_t, cv2.TM_CCOEFF_NORMED)
                )
                return (float(ls), (rx0 + int(ll[0]), ry0 + int(ll[1])))
        _, s_full, _, l_full = cv2.minMaxLoc(cv2.matchTemplate(gray_frame, r_t, cv2.TM_CCOEFF_NORMED))
        return (float(s_full), (int(l_full[0]), int(l_full[1])))

    score_atk = 0.0
    score_chg = 0.0
    loc_atk = (0, 0)
    loc_chg = (0, 0)

    if gray_atk is not None:
        score_atk, loc_atk = _match_gray_with_half(gray_atk, 1.0)
    if gray_chg is not None:
        score_chg, loc_chg = _match_gray_with_half(gray_chg, 1.0)

    if gray_atk is not None and gray_chg is not None and t_atk is not None and sub_h >= max(gray_atk.shape[0], gray_chg.shape[0]):
        ax_raw, ay_raw = int(loc_atk[0]), int(loc_atk[1]) + y_off
        cx_raw, cy_raw = int(loc_chg[0]), int(loc_chg[1]) + y_off
        can_box = _canonicalize_attack_box((ax_raw, ay_raw, t_atk.width, t_atk.height), 1.0)
        if (
            abs(cx_raw - ax_raw) <= 6
            and 48 <= (cy_raw - ay_raw) <= 64
            and (
                (score_atk >= 0.72 and score_chg >= 0.72)
                or (
                    score_atk >= 0.62
                    and score_chg >= 0.62
                    and _has_battle_bar_slots(frame_bgr, can_box[0], can_box[1], scale=1.0)
                )
            )
        ):
            return (can_box, "paired_gray", 1.0)

    if gray_atk is not None and t_atk is not None and score_atk >= 0.76:
        ax_raw, ay_raw = int(loc_atk[0]), int(loc_atk[1]) + y_off
        can_box = _canonicalize_attack_box((ax_raw, ay_raw, t_atk.width, t_atk.height), 1.0)
        if fh >= ay_raw + t_atk.height and _has_battle_bar_slots(frame_bgr, can_box[0], can_box[1], scale=1.0):
            return (can_box, "single_attack_gray", 1.0)

    if gray_chg is not None and t_chg is not None and score_chg >= 0.76:
        cx_raw, cy_raw = int(loc_chg[0]), int(loc_chg[1]) + y_off
        can_box = _canonicalize_attack_from_charge((cx_raw, cy_raw, t_chg.width, t_chg.height), 1.0)
        if can_box[0] >= 0 and can_box[1] >= 0 and _has_battle_bar_slots(frame_bgr, can_box[0], can_box[1], scale=1.0):
            return (can_box, "single_charge_gray", 1.0)

    if allow_multiscale and gray_atk is not None and gray_chg is not None and half_bot is not None:
        base_scales = (
            1.10,
            1.15,
            1.20,
            1.25,
            0.95,
            0.90,
            1.30,
            0.85,
            0.80,
            0.75,
            1.35,
            1.40,
            1.50,
            0.70,
            0.65,
        )
        scale_candidates: list[float] = []
        if hint_scale is not None and 0.55 <= float(hint_scale) <= 1.85 and abs(float(hint_scale) - 1.0) > 0.02:
            scale_candidates.append(round(float(hint_scale), 2))
        for s_item in base_scales:
            if all(abs(s_item - prev) > 0.015 for prev in scale_candidates):
                scale_candidates.append(s_item)
        for scale in scale_candidates:
            sw = max(24, int(round(gray_atk.shape[1] * scale)))
            sh = max(24, int(round(gray_atk.shape[0] * scale)))
            if sub_h < sh + int(round(65 * scale)) or fw < sw:
                continue
            s_a, l_a = _match_gray_with_half(gray_atk, scale)
            if s_a < 0.68:
                continue
            s_c, l_c = _match_gray_with_half(gray_chg, scale)
            if s_c < 0.68:
                continue
            ax_raw, ay_raw = int(l_a[0]), int(l_a[1]) + y_off
            cx_raw, cy_raw = int(l_c[0]), int(l_c[1]) + y_off
            can_box = _canonicalize_attack_box((ax_raw, ay_raw, sw, sh), scale)
            exp_dy = int(round(55 * scale))
            if (
                abs(cx_raw - ax_raw) <= int(round(6 * scale))
                and abs((cy_raw - ay_raw) - exp_dy) <= int(round(8 * scale))
                and _has_battle_bar_slots(frame_bgr, can_box[0], can_box[1], scale=scale)
            ):
                return (can_box, f"paired_gray_{scale:.2f}x", scale)

    return None


def locate_battle_anchor(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
) -> tuple[tuple[int, int, int, int], str] | None:
    """Locate the native btn_attack anchor box using attack, charge, or paired gray NCC."""
    found = locate_battle_anchor_with_scale(frame_bgr, matcher, templates)
    if found is None:
        return None
    return (found[0], found[1])


def classify_slot_patch(patch_bgr: np.ndarray, *, check_empty: bool = True) -> tuple[str, dict[str, float]]:
    """Classify one battle slot crop into 'empty', 'cooldown', or 'ready'."""
    h, w = patch_bgr.shape[:2]
    margin_x = max(2, min(6, w // 7))
    margin_y = max(2, min(6, h // 7))
    interior = patch_bgr[margin_y : max(margin_y + 1, h - margin_y), margin_x : max(margin_x + 1, w - margin_x)]
    hsv = cv2.cvtColor(interior, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY).astype(np.float32)

    gx = float(np.abs(gray[:, 1:] - gray[:, :-1]).mean()) if gray.shape[1] > 1 else 0.0
    sat_p80 = float(np.percentile(hsv[:, :, 1], 80))
    v_p90 = float(np.percentile(hsv[:, :, 2], 90))
    color_frac = float((hsv[:, :, 1] > 35).mean())
    g_mean = float(gray.mean())

    stats = {
        "gray_mean": g_mean,
        "sat_p80": sat_p80,
        "v_p90": v_p90,
        "gx_mean": gx,
        "color_frac": color_frac,
    }

    if check_empty and gx < 4.5 and color_frac < 0.08 and sat_p80 < 20.0 and g_mean > 125.0:
        return ("empty", stats)
    if color_frac < 0.08 and sat_p80 < 25.0:
        return ("cooldown", stats)
    if v_p90 < 145.0 or (v_p90 < 155.0 and g_mean < 54.0):
        return ("cooldown", stats)
    return ("ready", stats)


def detect_hp_cp_sp_ratios(
    frame_bgr: np.ndarray,
    anchor_box: tuple[int, int, int, int],
    *,
    scale: float = 1.0,
) -> tuple[float | None, float | None, float | None]:
    """Read player HP, CP, and Senjutsu SP fill percentages (0.0..1.0) from top-left battle HUD bars.

    Automatically adapts to both classic HUD and Senior Ninja Tutor / Sage Mode HUD
    (where the extra SP bar shifts HP/CP vertically by ~8-10px relative to btn_attack).
    """
    ax, ay, _, _ = anchor_box
    sc = max(0.5, float(scale))
    sx = int(round(ax - STAGE_ATTACK_X * sc))
    sy = int(round(ay - STAGE_ATTACK_Y * sc))
    fh, fw = frame_bgr.shape[:2]
    x0 = sx + int(round(HP_BAR_REL[0] * sc))
    x1 = sx + int(round(251 * sc))
    if sx < 0 or sy < 0 or x0 < 0 or x1 >= fw or sy + int(round(62 * sc)) >= fh:
        return (None, None, None)

    bar_w = max(16.0, float(x1 - x0 + 1))

    def _find_bar_in_window(
        y_rel_lo: int,
        y_rel_hi: int,
        mode: str,
        *,
        fallback_y_rel: tuple[int, int] | None = None,
    ) -> tuple[float | None, int | None]:
        wy0 = max(0, sy + int(round(y_rel_lo * sc)))
        wy1 = min(fh, sy + int(round(y_rel_hi * sc)) + 1)
        if wy1 <= wy0 + 3:
            return (None, None)
        win = frame_bgr[wy0:wy1, x0 : x1 + 1]
        if win.size == 0:
            return (None, None)

        b = win[:, :, 0].astype(np.int32)
        g = win[:, :, 1].astype(np.int32)
        r = win[:, :, 2].astype(np.int32)
        if mode == "hp":
            mask = (r - np.maximum(g, b) > 70) & (r > 130)
        elif mode == "cp":
            mask = (b - r > 55) & (b > 110)
        else:  # "sp" orange bar
            mask = (r > 180) & (g > 75) & (g < 175) & (b < 60)

        row_counts = mask.sum(axis=1)
        band_h = max(4, int(round(7 * sc)))
        best_r0 = -1
        best_sum = 0
        max_r0 = max(0, mask.shape[0] - band_h)
        for r0 in range(0, max_r0 + 1):
            s = int(row_counts[r0 : r0 + band_h].sum())
            if s > best_sum:
                best_sum = s
                best_r0 = r0

        if best_r0 >= 0 and best_sum >= max(10, int(round(12 * sc))):
            sub = mask[best_r0 : best_r0 + band_h, :]
            col_counts = sub.sum(axis=0)
            min_rows = 3 if sub.shape[0] >= 6 else 2
            active_cols = np.where(col_counts >= min_rows)[0]
            if len(active_cols) >= 2:
                mid_y = sub.shape[0] // 2
                if sub[:mid_y].any() and sub[mid_y:].any():
                    rightmost = int(active_cols[-1])
                    max_gap = max(18, int(round(28 * sc)))
                    while len(active_cols) >= 2 and active_cols[-1] - active_cols[-2] > max_gap:
                        active_cols = active_cols[:-1]
                        rightmost = int(active_cols[-1])
                    ratio = float(min(1.0, max(0.0, (rightmost + 1) / bar_w)))
                    band_bot_rel = int(round((wy0 + best_r0 + band_h - sy) / sc))
                    return (ratio, band_bot_rel)

        # Fallback: genuinely empty dark bar track ONLY inside the expected narrow strip
        if fallback_y_rel is not None:
            fy0 = max(0, sy + int(round(fallback_y_rel[0] * sc)))
            fy1 = min(fh, sy + int(round(fallback_y_rel[1] * sc)) + 1)
            if fy1 > fy0 + 2:
                strip = frame_bgr[fy0:fy1, x0 : x1 + 1]
                gray_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                if float(gray_strip.mean()) < 115.0:
                    return (0.0, fallback_y_rel[1])
        return (None, None)

    hp_ratio, hp_bot = _find_bar_in_window(
        22,
        46,
        "hp",
        fallback_y_rel=(HP_BAR_REL[1], HP_BAR_REL[3]),
    )
    cp_lo = max(36, (hp_bot - 1) if hp_bot is not None else 36)
    cp_fb = (hp_bot + 2, hp_bot + 11) if hp_bot is not None else (CP_BAR_REL[1], CP_BAR_REL[3])
    cp_ratio, cp_bot = _find_bar_in_window(cp_lo, 62, "cp", fallback_y_rel=cp_fb)

    sp_ratio: float | None = None
    if sy + int(round(88 * sc)) < fh:
        sp_lo = max(66, (cp_bot + 8) if cp_bot is not None else 68)
        sp_ratio, _ = _find_bar_in_window(sp_lo, 88, "sp", fallback_y_rel=None)

    return (hp_ratio, cp_ratio, sp_ratio)


def detect_hp_cp_ratios(
    frame_bgr: np.ndarray,
    anchor_box: tuple[int, int, int, int],
) -> tuple[float | None, float | None]:
    """Read player HP and CP fill percentages (0.0..1.0) from top-left battle HUD bars."""
    hp_r, cp_r, _sp_r = detect_hp_cp_sp_ratios(frame_bgr, anchor_box, scale=1.0)
    return (hp_r, cp_r)


def detect_sage_mode_state(
    frame_bgr: np.ndarray,
    anchor_box: tuple[int, int, int, int],
    *,
    scale: float = 1.0,
    basic_slots: Mapping[str, SlotState] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Detect whether the Senjutsu/Sage Mode toggle button is present and whether Sage Mode bar is active.

    Returns ``(sage_mode_active, sage_toggle_box_abs)``:
    - In Normal Jutsu mode (with Senjutsu unlocked): yellow/orange tomoe '9' circle right of B8 -> ``(False, box)``.
    - In Sage Mode (Senjutsu bar open): outer 4 slots B1/B2/B7/B8 disappear (bare background) and
      toggle button turns into a red circle with white handsign + yellow arrow -> ``(True, box)``.
    """
    ax, ay, _, _ = anchor_box
    fh, fw = frame_bgr.shape[:2]
    sc = max(0.5, float(scale))
    tx = ax + int(round(SAGE_TOGGLE_OFFSET[0] * sc))
    ty = ay + int(round(SAGE_TOGGLE_OFFSET[1] * sc))
    tw = max(24, int(round(SAGE_TOGGLE_OFFSET[2] * sc)))
    th = max(24, int(round(SAGE_TOGGLE_OFFSET[3] * sc)))
    if tx < 0 or ty < 0 or tx + tw > fw or ty + th > fh:
        return (False, None)

    roi = frame_bgr[ty : ty + th, tx : tx + tw]
    if roi.size == 0:
        return (False, None)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    orange_yellow = float(((h_ch >= 8) & (h_ch <= 32) & (s_ch >= 120) & (v_ch >= 140)).mean())
    pure_red = float((((h_ch <= 10) | (h_ch >= 168)) & (s_ch >= 120) & (v_ch >= 110)).mean())
    white_px = float(((s_ch <= 55) & (v_ch >= 190)).mean())

    abs_box = (tx + offset_x, ty + offset_y, tw, th)

    outer_missing = 0
    if basic_slots:
        for sid in ("B1", "B2", "B7", "B8"):
            st = basic_slots.get(sid)
            if st is not None and st.gx_mean < 4.0 and st.v_p90 < 120.0:
                outer_missing += 1

    # Active Sage Mode bar: outer 4 normal slots gone AND red handsign return button visible
    if outer_missing >= 3 and pure_red >= 0.10 and orange_yellow < 0.14:
        return (True, abs_box)
    if outer_missing == 4 and pure_red >= 0.08 and white_px >= 0.015 and orange_yellow < 0.14:
        return (True, abs_box)

    # Normal Jutsu bar with Senjutsu/Sage Mode toggle button present (yellow/orange tomoe '9')
    if orange_yellow >= 0.16 and pure_red >= 0.04:
        return (False, abs_box)

    return (False, None)


def inspect_battle_hud(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    hint_scale: float | None = None,
    allow_multiscale: bool = True,
) -> BattleHudSnapshot | None:
    """Analyze the universal Ninja Saga battle HUD (8 Basic + up to 3 Talent + HP/CP + Attack/Charge)."""
    anchor = locate_battle_anchor_with_scale(
        frame_bgr,
        matcher,
        templates,
        hint_scale=hint_scale,
        allow_multiscale=allow_multiscale,
    )
    if anchor is None:
        return None
    anchor_box, anchor_source, scale = anchor
    ax, ay, aw, ah = anchor_box
    fh, fw = frame_bgr.shape[:2]

    slot_sz = max(24, int(round(SLOT_SIZE * scale)))
    if fw < int(round(680 * scale)) or fh < int(round(440 * scale)):
        return None
    if (
        ax < int(round(215 * scale))
        or ax + int(round(276 * scale)) + slot_sz > fw
        or ay + int(round((55 + 56) * scale)) > fh
        or ay < int(round(264 * scale))
    ):
        return None

    basic_slots: dict[str, SlotState] = {}
    for slot_id, dx, dy in BASIC_SLOT_OFFSETS:
        sx = ax + int(round(dx * scale))
        sy = ay + int(round(dy * scale))
        patch = frame_bgr[sy : sy + slot_sz, sx : sx + slot_sz]
        status, stats = classify_slot_patch(patch, check_empty=True)
        abs_box = (sx + offset_x, sy + offset_y, slot_sz, slot_sz)
        basic_slots[slot_id] = SlotState(
            slot_id=slot_id,
            kind="basic",
            box=abs_box,
            center=_box_center(*abs_box),
            status=status,
            **stats,
        )

    ring_slots: dict[int, SlotState] = {}
    talent_slots: dict[str, SlotState] = {}
    for ring_idx, dx, dy in TALENT_RING_OFFSETS:
        sx = ax + int(round(dx * scale))
        sy = ay + int(round(dy * scale))
        patch = frame_bgr[sy : sy + slot_sz, sx : sx + slot_sz]
        status, stats = classify_slot_patch(patch, check_empty=True)
        abs_box = (sx + offset_x, sy + offset_y, slot_sz, slot_sz)
        ring_state = SlotState(
            slot_id=f"R{ring_idx}",
            kind="talent",
            box=abs_box,
            center=_box_center(*abs_box),
            status=status,
            ring_index=ring_idx,
            **stats,
        )
        ring_slots[ring_idx] = ring_state
        t_id = f"T{ring_idx + 1}"
        talent_slots[t_id] = SlotState(
            slot_id=t_id,
            kind="talent",
            box=abs_box,
            center=_box_center(*abs_box),
            status=status,
            ring_index=ring_idx,
            **stats,
        )

    equipped_basic = [s for s in basic_slots.values() if s.status != "empty"]
    equipped_talents = [s for s in talent_slots.values() if s.status != "empty"]
    if not equipped_basic and not equipped_talents:
        return None

    atk_patch = frame_bgr[ay : ay + ah, ax : ax + aw]
    atk_status, atk_stats = classify_slot_patch(atk_patch, check_empty=False)
    abs_atk = (ax + offset_x, ay + offset_y, aw, ah)
    attack_slot = SlotState(
        slot_id="attack",
        kind="attack",
        box=abs_atk,
        center=_box_center(*abs_atk),
        status=atk_status,
        **atk_stats,
    )

    cx = max(0, ax + int(round(CHARGE_OFFSET[0] * scale)))
    cy = ay + int(round(CHARGE_OFFSET[1] * scale))
    cw = max(24, int(round(CHARGE_OFFSET[2] * scale)))
    ch = max(24, int(round(CHARGE_OFFSET[3] * scale)))
    chg_patch = frame_bgr[cy : cy + ch, cx : cx + cw]
    chg_status, chg_stats = classify_slot_patch(chg_patch, check_empty=False)
    abs_chg = (cx + offset_x, cy + offset_y, cw, ch)
    charge_slot = SlotState(
        slot_id="charge",
        kind="charge",
        box=abs_chg,
        center=_box_center(*abs_chg),
        status=chg_status,
        **chg_stats,
    )

    hp_ratio, cp_ratio, sp_ratio = detect_hp_cp_sp_ratios(frame_bgr, anchor_box, scale=scale)
    sage_active, sage_toggle_box = detect_sage_mode_state(
        frame_bgr,
        anchor_box,
        scale=scale,
        basic_slots=basic_slots,
        offset_x=offset_x,
        offset_y=offset_y,
    )
    if sage_active:
        for sid in ("B1", "B2", "B7", "B8"):
            old_s = basic_slots.get(sid)
            if old_s is not None and old_s.status != "empty":
                basic_slots[sid] = SlotState(
                    slot_id=old_s.slot_id,
                    kind=old_s.kind,
                    box=old_s.box,
                    center=old_s.center,
                    status="empty",
                    ring_index=old_s.ring_index,
                    gray_mean=old_s.gray_mean,
                    sat_p80=old_s.sat_p80,
                    v_p90=old_s.v_p90,
                    gx_mean=old_s.gx_mean,
                    color_frac=old_s.color_frac,
                )

    clues: list[str] = []
    if sage_active:
        clues.append("sage_mode_active")
    if equipped_basic and all(s.status != "ready" for s in equipped_basic):
        clues.append("all_basic_unavailable")
    if atk_status != "ready":
        clues.append("attack_disabled")
    if chg_status != "ready":
        clues.append("charge_disabled")

    return BattleHudSnapshot(
        anchor_box=(ax + offset_x, ay + offset_y, aw, ah),
        anchor_source=anchor_source,
        hp_ratio=hp_ratio,
        cp_ratio=cp_ratio,
        basic_slots=basic_slots,
        talent_slots=talent_slots,
        ring_slots=ring_slots,
        attack_slot=attack_slot,
        charge_slot=charge_slot,
        status_clues=tuple(clues),
        sp_ratio=sp_ratio,
        sage_mode_active=sage_active,
        sage_toggle_box=sage_toggle_box,
    )


def _expand_priority_candidates(
    code: str,
    hud: BattleHudSnapshot,
    rng: random.Random,
    last_skill_kind: str | None,
    interleave_talent_basic: bool,
) -> list[SlotState]:
    norm = normalize_priority_skill(code)
    if norm == "NONE":
        return []
    ready_basics = [s for s in hud.basic_slots.values() if s.status == "ready"]
    ready_talents = [s for s in hud.talent_slots.values() if s.status == "ready"]

    if norm in hud.basic_slots:
        s = hud.basic_slots[norm]
        return [s] if s.status == "ready" else []
    if norm in hud.talent_slots:
        s = hud.talent_slots[norm]
        return [s] if s.status == "ready" else []
    if norm == "T_ANY":
        pool = list(ready_talents)
        rng.shuffle(pool)
        return pool
    if norm == "B_ANY":
        pool = list(ready_basics)
        rng.shuffle(pool)
        return pool
    if norm == "AUTO":
        if interleave_talent_basic and last_skill_kind == "basic" and ready_talents:
            pool = list(ready_talents)
            rng.shuffle(pool)
            return pool
        if interleave_talent_basic and last_skill_kind == "talent" and ready_basics:
            pool = list(ready_basics)
            rng.shuffle(pool)
            return pool
        pool = ready_talents + ready_basics
        rng.shuffle(pool)
        return pool
    return []


def _pick_from_priority_chain(
    chain: Iterable[str],
    slot_map: Mapping[str, SlotState],
    ready_list: list[SlotState],
    blocked: set[str],
    remaining_skills_random: bool,
    rng: random.Random,
    kind_label: str,
) -> tuple[SlotState, str] | None:
    if not ready_list:
        return None
    for raw_code in tuple(chain)[:3]:
        norm = normalize_priority_skill(raw_code)
        if norm == "NONE":
            continue
        if norm in slot_map:
            cand = slot_map[norm]
            if cand.status == "ready" and cand.slot_id not in blocked:
                return (cand, f"{kind_label}_{norm}")
        elif norm in ("AUTO", "B_ANY", "T_ANY"):
            chosen = rng.choice(ready_list) if remaining_skills_random else ready_list[0]
            return (chosen, f"{kind_label}_{norm}")
    chosen = rng.choice(ready_list) if remaining_skills_random else ready_list[0]
    reason = f"{kind_label}_remaining_random" if remaining_skills_random else f"{kind_label}_remaining_ordered"
    return (chosen, reason)


def choose_combat_action(
    hud: BattleHudSnapshot,
    *,
    priority_skills: Iterable[str],
    use_jutsu: bool = True,
    use_talent: bool = True,
    jutsu_priority: Iterable[str] | None = None,
    talent_priority: Iterable[str] | None = None,
    remaining_skills_random: bool = True,
    interleave_talent_basic: bool = True,
    smart_hp_cp_awareness: bool = True,
    low_cp_threshold: float = 0.18,
    low_hp_threshold: float = 0.35,
    restriction_active: bool = False,
    blocked_actions: Iterable[str] = (),
    last_skill_kind: str | None = None,
    rng: random.Random | None = None,
) -> CombatDecision | None:
    """Choose the next Ninja Saga battle action respecting status effects, HP/CP, Jutsu+Talent priorities & interleaving."""
    rand = rng or random.Random()
    blocked = {str(x) for x in blocked_actions}

    attack_ok = hud.attack_slot.status == "ready" and "attack" not in blocked
    charge_ok = hud.charge_slot.status == "ready" and "charge" not in blocked

    ready_basics = (
        [
            s for s in hud.basic_slots.values()
            if s.status == "ready" and s.slot_id not in blocked
        ]
        if use_jutsu
        else []
    )
    ready_talents = (
        [
            s for s in hud.talent_slots.values()
            if s.status == "ready" and s.slot_id not in blocked
        ]
        if use_talent
        else []
    )
    all_ready_skills = ready_basics + ready_talents

    if "charge_disabled" in hud.status_clues and not all_ready_skills and attack_ok:
        return CombatDecision(
            action_key="attack",
            slot=hud.attack_slot,
            reason="status_meridians_seal_attack",
            skill_kind="attack",
        )

    if restriction_active:
        if attack_ok:
            return CombatDecision(
                action_key="attack",
                slot=hud.attack_slot,
                reason="status_restriction_attack",
                skill_kind="attack",
            )
        if charge_ok:
            return CombatDecision(
                action_key="charge",
                slot=hud.charge_slot,
                reason="status_restriction_charge",
                skill_kind="charge",
            )
        return None

    hp_cp_adjusted = False
    if smart_hp_cp_awareness:
        cp_low = hud.cp_ratio is not None and hud.cp_ratio <= low_cp_threshold
        hp_low = hud.hp_ratio is not None and hud.hp_ratio <= low_hp_threshold
        if cp_low and charge_ok and (not all_ready_skills or hud.cp_ratio <= max(0.08, low_cp_threshold * 0.7)):
            return CombatDecision(
                action_key="charge",
                slot=hud.charge_slot,
                reason=f"low_cp_charge({hud.cp_ratio:.0%})",
                used_hp_cp_adjustment=True,
                skill_kind="charge",
            )
        if cp_low and not charge_ok and not all_ready_skills and attack_ok:
            return CombatDecision(
                action_key="attack",
                slot=hud.attack_slot,
                reason=f"low_cp_charge_disabled_attack({hud.cp_ratio:.0%})",
                used_hp_cp_adjustment=True,
                skill_kind="attack",
            )
        if hp_low:
            hp_cp_adjusted = True

    if jutsu_priority is not None and talent_priority is None:
        # Simplified Universal Mode:
        # 1) Try explicit Jutsu priority entries (AT1..AT8 or Attack Biasa) in order
        if use_jutsu:
            for raw_code in tuple(jutsu_priority)[:3]:
                norm = normalize_priority_skill(raw_code)
                if norm in ("NONE", "B_ANY", "AUTO", "T_ANY"):
                    continue
                if norm == "attack":
                    if attack_ok:
                        return CombatDecision(
                            action_key="attack",
                            slot=hud.attack_slot,
                            reason="jutsu_attack",
                            used_hp_cp_adjustment=hp_cp_adjusted,
                            skill_kind="attack",
                        )
                    continue
                if norm in hud.basic_slots:
                    cand = hud.basic_slots[norm]
                    if cand.status == "ready" and cand.slot_id not in blocked:
                        return CombatDecision(
                            action_key=cand.slot_id,
                            slot=cand,
                            reason=f"jutsu_{norm}",
                            used_hp_cp_adjustment=hp_cp_adjusted,
                            skill_kind=cand.kind,
                        )

        # 2) Pool selection:
        # - Random + Talent -> random across ready 8 Jutsu + 8 Talent
        # - Random only     -> random across ready 8 Jutsu (without Talent)
        # - Talent only     -> random across ready 8 Talent, then ordered AT1..AT8
        # - Neither         -> ordered AT1..AT8
        chosen: SlotState | None = None
        reason = ""
        if remaining_skills_random and use_talent:
            pool = (ready_basics if use_jutsu else []) + ready_talents
            if pool:
                chosen = rand.choice(pool)
                reason = "universal_random_jutsu_and_talent" if use_jutsu else "universal_random_talent"
        elif remaining_skills_random and not use_talent:
            if ready_basics:
                chosen = rand.choice(ready_basics)
                reason = "universal_random_jutsu"
        elif not remaining_skills_random and use_talent:
            if ready_talents:
                chosen = rand.choice(ready_talents)
                reason = "universal_random_talent"
            elif ready_basics:
                chosen = ready_basics[0]
                reason = "universal_ordered_jutsu"
        else:
            if ready_basics:
                chosen = ready_basics[0]
                reason = "universal_ordered_jutsu"

        if chosen is not None:
            return CombatDecision(
                action_key=chosen.slot_id,
                slot=chosen,
                reason=reason,
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind=chosen.kind,
            )

        if attack_ok:
            return CombatDecision(
                action_key="attack",
                slot=hud.attack_slot,
                reason="fallback_attack",
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind="attack",
            )
        if charge_ok:
            return CombatDecision(
                action_key="charge",
                slot=hud.charge_slot,
                reason="fallback_charge",
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind="charge",
            )
        return None

    if jutsu_priority is not None or talent_priority is not None:
        j_pick = (
            _pick_from_priority_chain(
                jutsu_priority or (),
                hud.basic_slots,
                ready_basics,
                blocked,
                remaining_skills_random,
                rand,
                "jutsu",
            )
            if use_jutsu
            else None
        )
        t_pick = (
            _pick_from_priority_chain(
                talent_priority or (),
                hud.talent_slots,
                ready_talents,
                blocked,
                remaining_skills_random,
                rand,
                "talent",
            )
            if use_talent
            else None
        )
        picked_pair: tuple[SlotState, str] | None = None
        if j_pick and t_pick:
            if interleave_talent_basic:
                if last_skill_kind == "basic":
                    picked_pair = (t_pick[0], f"interleave_{t_pick[1]}")
                elif last_skill_kind == "talent":
                    picked_pair = (j_pick[0], f"interleave_{j_pick[1]}")
                elif hp_cp_adjusted and smart_hp_cp_awareness:
                    picked_pair = t_pick
                else:
                    picked_pair = j_pick
            elif hp_cp_adjusted and smart_hp_cp_awareness:
                picked_pair = t_pick
            else:
                picked_pair = j_pick
        elif j_pick:
            picked_pair = j_pick
        elif t_pick:
            picked_pair = t_pick

        if picked_pair is not None:
            chosen, reason = picked_pair
            return CombatDecision(
                action_key=chosen.slot_id,
                slot=chosen,
                reason=reason,
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind=chosen.kind,
            )

        if attack_ok:
            return CombatDecision(
                action_key="attack",
                slot=hud.attack_slot,
                reason="fallback_attack",
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind="attack",
            )
        if charge_ok:
            return CombatDecision(
                action_key="charge",
                slot=hud.charge_slot,
                reason="fallback_charge",
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind="charge",
            )
        return None

    explicit_priority_ids: list[str] = []
    for raw_code in tuple(priority_skills)[:3]:
        norm = normalize_priority_skill(raw_code)
        if norm in hud.basic_slots or norm in hud.talent_slots:
            explicit_priority_ids.append(norm)
        candidates = [
            s for s in _expand_priority_candidates(norm, hud, rand, last_skill_kind, interleave_talent_basic)
            if s.slot_id not in blocked
        ]
        if candidates:
            chosen = candidates[0]
            return CombatDecision(
                action_key=chosen.slot_id,
                slot=chosen,
                reason=f"priority_{norm}",
                used_hp_cp_adjustment=hp_cp_adjusted,
                skill_kind=chosen.kind,
            )

    remaining_basics = [s for s in ready_basics if s.slot_id not in explicit_priority_ids]
    remaining_talents = [s for s in ready_talents if s.slot_id not in explicit_priority_ids]
    remaining_all = remaining_basics + remaining_talents

    if remaining_all:
        pool: list[SlotState]
        reason = "remaining_random"
        if interleave_talent_basic and remaining_basics and remaining_talents:
            if last_skill_kind == "basic":
                pool = remaining_talents
                reason = "interleave_talent_after_basic"
            elif last_skill_kind == "talent":
                pool = remaining_basics
                reason = "interleave_basic_after_talent"
            elif hp_cp_adjusted and smart_hp_cp_awareness:
                pool = remaining_talents
                reason = "low_hp_talent_first"
            else:
                pool = remaining_basics
                reason = "interleave_basic_opening"
        elif hp_cp_adjusted and smart_hp_cp_awareness and remaining_talents:
            pool = remaining_talents
            reason = "low_hp_talent"
        else:
            pool = remaining_all
            reason = "remaining_random" if remaining_skills_random else "remaining_ordered"

        chosen = rand.choice(pool) if remaining_skills_random else pool[0]
        return CombatDecision(
            action_key=chosen.slot_id,
            slot=chosen,
            reason=reason,
            used_hp_cp_adjustment=hp_cp_adjusted,
            skill_kind=chosen.kind,
        )

    if attack_ok:
        return CombatDecision(
            action_key="attack",
            slot=hud.attack_slot,
            reason="fallback_attack",
            used_hp_cp_adjustment=hp_cp_adjusted,
            skill_kind="attack",
        )
    if charge_ok:
        return CombatDecision(
            action_key="charge",
            slot=hud.charge_slot,
            reason="fallback_charge",
            used_hp_cp_adjustment=hp_cp_adjusted,
            skill_kind="charge",
        )
    return None


def detect_thanksgiving_enemy_card(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    enemy_key: str,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> MatchResult:
    """Locate the selected Thanksgiving boss card (Turkey/Pumpkin/Fairy/Yam/Corn) reliably."""
    norm_key = normalize_thanksgiving_enemy(enemy_key)
    _key, _label, tmpl_name, slot_idx = THANKSGIVING_ENEMY_BY_KEY[norm_key]

    tmpl = templates.get(tmpl_name)
    if tmpl is not None:
        direct = matcher.inspect(frame_bgr, tmpl, offset_x=offset_x, offset_y=offset_y)
        if direct.matched and direct.box is not None:
            return direct

    t_pumpkin = templates.get("enemy_pumpkin")
    if t_pumpkin is not None and norm_key != "pumpkin":
        pump_res = matcher.inspect(frame_bgr, t_pumpkin, offset_x=0, offset_y=0)
        if pump_res.matched and pump_res.box is not None:
            px, py, pw, ph = pump_res.box
            tx = int(round(px + (slot_idx - 1) * CARD_PITCH_X))
            ty = py
            fh, fw = frame_bgr.shape[:2]
            if 0 <= tx and tx + pw <= fw and 0 <= ty and ty + ph <= fh:
                abs_box = (tx + offset_x, ty + offset_y, pw, ph)
                return MatchResult(
                    name=tmpl_name,
                    matched=True,
                    score=pump_res.score,
                    box=abs_box,
                    center=_box_center(*abs_box),
                    reason="pumpkin_grid_anchor",
                )

    t_plus = templates.get("btn_heart_plus")
    if t_plus is not None:
        plus_res = matcher.inspect(frame_bgr, t_plus, offset_x=0, offset_y=0)
        if plus_res.matched and plus_res.box is not None:
            hx, hy, _, _ = plus_res.box
            pump_x = hx + PUMPKIN_TO_HEART_PLUS_REL[0]
            pump_y = hy + PUMPKIN_TO_HEART_PLUS_REL[1]
            tx = int(round(pump_x + (slot_idx - 1) * CARD_PITCH_X))
            ty = pump_y
            fh, fw = frame_bgr.shape[:2]
            if 0 <= tx and tx + CARD_WIDTH <= fw and 0 <= ty and ty + CARD_HEIGHT <= fh:
                card_roi = frame_bgr[ty : ty + CARD_HEIGHT, tx : tx + CARD_WIDTH]
                if float(card_roi.std()) >= 18.0:
                    abs_box = (tx + offset_x, ty + offset_y, CARD_WIDTH, CARD_HEIGHT)
                    return MatchResult(
                        name=tmpl_name,
                        matched=True,
                        score=plus_res.score,
                        box=abs_box,
                        center=_box_center(*abs_box),
                        reason="heart_bar_grid_anchor",
                    )

    return MatchResult(name=tmpl_name, matched=False, score=0.0, reason="not_found")


@lru_cache(maxsize=1)
def _digit_template_bank() -> dict[str, list[np.ndarray]]:
    """Build normalized 14x18 glyph templates for digits 0-9 using standard Windows/Flash fonts."""
    bank: dict[str, list[np.ndarray]] = {}
    font_candidates = (
        Path("C:/Windows/Fonts/verdana.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/comicbd.ttf"),
    )
    for fp in font_candidates:
        if not fp.exists():
            continue
        try:
            fnt = ImageFont.truetype(str(fp), 22)
        except Exception:
            continue
        for ch in "0123456789":
            im = Image.new("L", (32, 32), 0)
            ImageDraw.Draw(im).text((4, 2), ch, font=fnt, fill=255)
            arr = np.array(im)
            ys, xs = np.where(arr > 60)
            if len(ys):
                crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                resized = cv2.resize(crop, (14, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                bank.setdefault(ch, []).append(resized)

    if not bank:
        for ch in "0123456789":
            canvas = np.zeros((32, 32), dtype=np.uint8)
            cv2.putText(canvas, ch, (4, 24), cv2.FONT_HERSHEY_DUPLEX, 0.8, 255, 2, cv2.LINE_AA)
            ys, xs = np.where(canvas > 60)
            if len(ys):
                crop = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                resized = cv2.resize(crop, (14, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                bank.setdefault(ch, []).append(resized)
    return bank


def read_digits_in_roi(
    roi_bgr: np.ndarray,
    *,
    min_contrast: float = 28.0,
    max_gap: int = 6,
    bridge_1px_gap: bool = False,
) -> str:
    """Segment and classify crisp Flash digits ('0'..'9') inside a small ROI."""
    if roi_bgr.size == 0 or roi_bgr.shape[0] < 6 or roi_bgr.shape[1] < 4:
        return ""
    is_single_ch = roi_bgr.ndim == 2
    gray = roi_bgr if is_single_ch else cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    p15 = float(np.percentile(gray, 15))
    mx_val = float(gray.max())
    if mx_val - p15 < min_contrast:
        return ""
    floor_t = 55.0 if is_single_ch else 100.0
    thresh = max(floor_t, p15 + 0.44 * (mx_val - p15))
    fg = gray >= thresh
    cols = fg.sum(axis=0) > 0

    raw_segs: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for c_i, active in enumerate(cols):
        if active and not in_seg:
            if raw_segs and (c_i - raw_segs[-1][1]) > max_gap:
                break
            in_seg = True
            seg_start = c_i
        elif not active and in_seg:
            in_seg = False
            if c_i - seg_start >= 2:
                raw_segs.append((seg_start, c_i))
    if in_seg and len(cols) - seg_start >= 2:
        raw_segs.append((seg_start, len(cols)))

    segments: list[tuple[int, int]] = []
    for seg in raw_segs:
        if bridge_1px_gap and segments and (seg[0] - segments[-1][1]) == 1:
            comb_x0, comb_x1 = segments[-1][0], seg[1]
            ys_comb = np.where(fg[:, comb_x0:comb_x1].any(axis=1))[0]
            h_comb = int(ys_comb.max() - ys_comb.min() + 1) if len(ys_comb) else 0
            if h_comb > 0 and (comb_x1 - comb_x0) <= int(round(h_comb * 1.32)):
                segments[-1] = (comb_x0, comb_x1)
                continue
        segments.append(seg)

    bank = _digit_template_bank()
    digits: list[str] = []
    for sx0, sx1 in segments:
        sub = fg[:, sx0:sx1]
        ys = np.where(sub.any(axis=1))[0]
        if not len(ys):
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        w = sx1 - sx0
        h = y1 - y0
        if h < 6 or (w / max(1.0, float(h))) > 1.85:
            continue
        aspect = w / max(1.0, float(h))
        if aspect <= 0.45 and float(sub[y0:y1, :].mean()) >= 0.35:
            digits.append("1")
            continue

        patch = gray[y0:y1, sx0:sx1].astype(np.float32)
        p_min, p_max = float(patch.min()), float(patch.max())
        if p_max - p_min < 22.0:
            continue
        norm = (patch - p_min) / (p_max - p_min)
        resized = cv2.resize(norm, (14, 18), interpolation=cv2.INTER_AREA)
        a_norm = resized - resized.mean()
        na = float(np.linalg.norm(a_norm))
        if na < 1e-6:
            continue

        best_ch = "?"
        best_score = -1.0
        floor_sub = 55.0 if is_single_ch else 95.0
        sub_bin = (patch >= max(floor_sub, p_min + 0.42 * (p_max - p_min))).astype(np.float32)
        sh, sw = sub_bin.shape
        y_mid = max(2, sh // 2)
        left_w = max(2, sw // 3)
        right_x0 = max(0, sw - left_w)
        left_top_rows = int((sub_bin[1:y_mid, :left_w].any(axis=1)).sum())
        left_bot_rows = int((sub_bin[y_mid : max(y_mid + 1, sh - 1), :left_w].any(axis=1)).sum())
        left_both_lit = left_top_rows >= 2 and left_bot_rows >= 2
        right_top_rows = int((sub_bin[1:y_mid, right_x0:].any(axis=1)).sum())
        right_bot_rows = int((sub_bin[y_mid : max(y_mid + 1, sh - 1), right_x0:].any(axis=1)).sum())
        right_both_lit = right_top_rows >= 2 and right_bot_rows >= 2
        right_bot = float(sub_bin[max(0, (2 * sh) // 3) :, max(0, (2 * sw) // 3) :].mean())

        for ch, tmpls in bank.items():
            for tmpl in tmpls:
                b_norm = tmpl - tmpl.mean()
                nb = float(np.linalg.norm(b_norm))
                score = float((a_norm * b_norm).sum() / (na * nb)) if nb > 1e-6 else 0.0
                if ch == "1" and aspect > 0.54:
                    score -= 0.30
                if ch != "1" and aspect < 0.48:
                    score -= 0.25
                if ch == "8" and left_both_lit and right_both_lit:
                    score += 0.12
                if ch == "3" and left_both_lit:
                    score -= 0.14
                if ch == "2" and left_top_rows <= 1 and right_bot >= 0.45:
                    score += 0.05
                if score > best_score:
                    best_score = score
                    best_ch = ch
        if best_score >= 0.34:
            digits.append(best_ch)
    return "".join(digits)


@dataclass(frozen=True)
class TeamPartyStatus:
    """Detected Team party badge state (e.g., 0/2, 1/2, 2/2)."""

    badge_box: tuple[int, int, int, int]
    current_count: int
    max_count: int

    @property
    def is_full(self) -> bool:
        return self.current_count >= self.max_count


def locate_team_badge(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
) -> tuple[int, int, int, int] | None:
    """Locate the top-left 'Team X/2' badge right of the HP/CP/EXP HUD (works even dimmed)."""
    t_badge = templates.get("team_badge")
    if t_badge is None:
        return None

    fh, fw = frame_bgr.shape[:2]
    if fw < t_badge.width or fh < t_badge.height:
        return None
    g_tmpl = t_badge.full_gray if t_badge.full_gray is not None else cv2.cvtColor(t_badge.bgr, cv2.COLOR_BGR2GRAY)

    # 1. Prioritized top-left HUD zone right next to HP/CP/EXP bar
    if fw >= 480 and fh >= 180:
        hx1 = min(fw, 480)
        hy1 = min(fh, 150)
        hud_roi = frame_bgr[0:hy1, 0:hx1]
        if hud_roi.shape[0] >= t_badge.height and hud_roi.shape[1] >= t_badge.width:
            res_hud = matcher.inspect(hud_roi, t_badge, offset_x=0, offset_y=0)
            if res_hud.matched and res_hud.box is not None:
                return res_hud.box
            g_hud = cv2.cvtColor(hud_roi, cv2.COLOR_BGR2GRAY)
            _, h_score, _, h_loc = cv2.minMaxLoc(cv2.matchTemplate(g_hud, g_tmpl, cv2.TM_CCOEFF_NORMED))
            if h_score >= 0.68:
                return (int(h_loc[0]), int(h_loc[1]), t_badge.width, t_badge.height)

    # 2. Full-frame fallback (synthetic or cropped test frames)
    res = matcher.inspect(frame_bgr, t_badge, offset_x=0, offset_y=0)
    if res.matched and res.box is not None:
        return res.box

    g_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g_frame, g_tmpl, cv2.TM_CCOEFF_NORMED))
    if score >= 0.72:
        bx, by = int(loc[0]), int(loc[1])
        return (bx, by, t_badge.width, t_badge.height)

    # 3. Spatial anchor fallback from hud_cp_icon (verified village delta dx=+196, dy=-37)
    t_cp = templates.get("hud_cp_icon")
    if t_cp is not None and fw >= t_cp.width and fh >= t_cp.height:
        cp_box: tuple[int, int, int, int] | None = None
        res_cp = matcher.inspect(frame_bgr, t_cp, offset_x=0, offset_y=0)
        if res_cp.matched and res_cp.box is not None:
            cp_box = res_cp.box
        else:
            g_cp_tmpl = t_cp.full_gray if t_cp.full_gray is not None else cv2.cvtColor(t_cp.bgr, cv2.COLOR_BGR2GRAY)
            _, cp_sc, _, cp_loc = cv2.minMaxLoc(cv2.matchTemplate(g_frame, g_cp_tmpl, cv2.TM_CCOEFF_NORMED))
            if cp_sc >= 0.72:
                cp_box = (int(cp_loc[0]), int(cp_loc[1]), t_cp.width, t_cp.height)
        if cp_box is not None:
            est_x = cp_box[0] + 196
            est_y = cp_box[1] - 37
            rx0 = max(0, est_x - 24)
            ry0 = max(0, est_y - 24)
            rx1 = min(fw, est_x + t_badge.width + 24)
            ry1 = min(fh, est_y + t_badge.height + 24)
            if (rx1 - rx0) >= t_badge.width and (ry1 - ry0) >= t_badge.height:
                g_sub = g_frame[ry0:ry1, rx0:rx1]
                _, sub_sc, _, sub_loc = cv2.minMaxLoc(cv2.matchTemplate(g_sub, g_tmpl, cv2.TM_CCOEFF_NORMED))
                if sub_sc >= 0.58:
                    return (rx0 + int(sub_loc[0]), ry0 + int(sub_loc[1]), t_badge.width, t_badge.height)
    return None


def _classify_team_counter_by_templates(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    templates: Mapping[str, LoadedTemplate],
) -> int | None:
    """Distinguish Team 0/2, 1/2, and 2/2 using exact counter templates (left-digit weighted)."""
    keys = ((0, "team_badge_0_2"), (1, "team_badge_1_2"), (2, "team_badge_2_2"))
    if not all(k in templates for _, k in keys):
        return None

    bx, by, bw, _ = box
    s = bw / 51.0
    fh, fw = frame_bgr.shape[:2]
    y0 = max(0, by + int(round(32 * s)))
    y1 = min(fh, by + int(round(54 * s)))
    x0 = max(0, bx + int(round(8 * s)))
    x1 = min(fw, bx + int(round(46 * s)))
    if (y1 - y0) < 10 or (x1 - x0) < 16:
        return None

    g_roi = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    scored: list[tuple[float, float, int]] = []
    for cnt, tname in keys:
        t_cnt = templates[tname]
        g_ref = t_cnt.full_gray if t_cnt.full_gray is not None else cv2.cvtColor(t_cnt.bgr, cv2.COLOR_BGR2GRAY)
        if abs(s - 1.0) > 0.04:
            nw = max(8, int(round(g_ref.shape[1] * s)))
            nh = max(6, int(round(g_ref.shape[0] * s)))
            g_ref = cv2.resize(g_ref, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)
        th, tw = g_ref.shape[:2]
        if g_roi.shape[0] < th or g_roi.shape[1] < tw:
            continue
        res = cv2.matchTemplate(g_roi, g_ref, cv2.TM_CCOEFF_NORMED)
        _, full_val, _, max_loc = cv2.minMaxLoc(res)
        full_score = float(full_val) if np.isfinite(full_val) else 0.0
        mx, my = int(max_loc[0]), int(max_loc[1])
        tw_l = max(8, int(round(tw * 0.52)))
        left_patch = g_roi[my : my + th, mx : mx + tw_l].astype(np.float32)
        left_ref = g_ref[:, :tw_l].astype(np.float32)
        a_l = left_patch - float(left_patch.mean())
        b_l = left_ref - float(left_ref.mean())
        denom = float(np.linalg.norm(a_l)) * float(np.linalg.norm(b_l))
        left_score = float((a_l * b_l).sum() / denom) if denom > 1e-6 else full_score
        combined = 0.45 * full_score + 0.55 * left_score
        scored.append((combined, full_score, cnt))

    if len(scored) < 2:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored[0][1] >= 0.70 and (scored[0][0] - scored[1][0]) >= 0.03:
        return scored[0][2]
    return None


def _classify_team_counter_digit(patch_gray: np.ndarray) -> str | None:
    """Classify the counter digit ('0', '1', or '2') inside the Team badge counter box."""
    if patch_gray.size == 0 or patch_gray.shape[0] < 5 or patch_gray.shape[1] < 3:
        return None
    p15 = float(np.percentile(patch_gray, 15))
    mx = float(patch_gray.max())
    if mx - p15 < 24.0:
        return None
    fg = patch_gray >= max(45.0, p15 + 0.42 * (mx - p15))
    cols = np.where(fg.sum(axis=0) > 0)[0]
    rows = np.where(fg.sum(axis=1) > 0)[0]
    if not len(cols) or not len(rows):
        return None
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    w, h = x1 - x0, y1 - y0
    if h < 5:
        return None
    aspect = w / max(1.0, float(h))
    crop = fg[y0:y1, x0:x1]
    if aspect <= 0.48:
        return "1"

    last_row_fill = float(crop[h - 1, :].mean())
    center_fill = float(crop[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3].mean())
    left_mid_fill = float(crop[h // 4 : (3 * h) // 4, : max(1, w // 3)].mean())
    right_mid_fill = float(crop[h // 4 : (3 * h) // 4, max(0, (2 * w) // 3) :].mean())

    bank = _digit_template_bank()
    sub_g = patch_gray[y0:y1, x0:x1].astype(np.float32)
    norm = (sub_g - sub_g.min()) / max(1.0, float(sub_g.max() - sub_g.min()))
    resized = cv2.resize(norm, (14, 18), interpolation=cv2.INTER_AREA)
    a_norm = resized - resized.mean()
    na = float(np.linalg.norm(a_norm))
    if na < 1e-6:
        return None
    best = ("0", -1.0)
    for ch in ("0", "1", "2"):
        for tmpl in bank.get(ch, ()):
            b_norm = tmpl - tmpl.mean()
            nb = float(np.linalg.norm(b_norm))
            sc = float((a_norm * b_norm).sum() / (na * nb)) if nb > 1e-6 else 0.0
            if ch == "1" and aspect > 0.54:
                sc -= 0.30
            if ch == "2" and last_row_fill >= 0.72:
                sc += 0.18
            if ch == "0" and last_row_fill >= 0.78:
                sc -= 0.18
            if ch == "0" and center_fill <= 0.25 and left_mid_fill >= 0.45 and right_mid_fill >= 0.45:
                sc += 0.16
            if sc > best[1]:
                best = (ch, sc)
    return best[0] if best[1] >= 0.28 else None


def detect_team_party_status(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> TeamPartyStatus | None:
    """Detect current Team party fill ('0/2', '1/2', '2/2') from the Team circular badge."""
    box = locate_team_badge(frame_bgr, matcher, templates)
    if box is None:
        return None
    bx, by, bw, _ = box
    abs_box = (bx + offset_x, by + offset_y, box[2], box[3])

    tmpl_cnt = _classify_team_counter_by_templates(frame_bgr, box, templates)
    if tmpl_cnt is not None:
        return TeamPartyStatus(badge_box=abs_box, current_count=tmpl_cnt, max_count=2)

    s = bw / 51.0
    fh, fw = frame_bgr.shape[:2]

    cy0 = max(0, by + int(round(37 * s)))
    cy1 = min(fh, by + int(round(49 * s)))
    cx0 = max(0, bx + int(round(14 * s)))
    cx1 = min(fw, bx + int(round(41 * s)))
    if cy1 - cy0 < 6 or cx1 - cx0 < 10:
        return None

    band = cv2.cvtColor(frame_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY)
    p15 = float(np.percentile(band, 15))
    mx = float(band.max())
    if mx - p15 < 24.0:
        return None
    fg = (band >= max(45.0, p15 + 0.42 * (mx - p15))).astype(np.uint8)
    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)

    comps: list[list[int | float]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 3 or (h < 5 and w < 3):
            continue
        cx = float(centroids[lbl][0])
        comps.append([x, y, x + w, y + h, cx])

    if not comps:
        return None
    comps.sort(key=lambda item: float(item[4]))
    merged: list[list[int | float]] = [comps[0]]
    for comp in comps[1:]:
        prev = merged[-1]
        comb_w = max(int(prev[2]), int(comp[2])) - min(int(prev[0]), int(comp[0]))
        if abs(float(comp[4]) - float(prev[4])) <= 2.5 or comb_w <= int(round(8 * s)):
            prev[0] = min(int(prev[0]), int(comp[0]))
            prev[1] = min(int(prev[1]), int(comp[1]))
            prev[2] = max(int(prev[2]), int(comp[2]))
            prev[3] = max(int(prev[3]), int(comp[3]))
            prev[4] = (float(prev[0]) + float(prev[2])) / 2.0
        else:
            merged.append(comp)

    left_box = merged[0]
    lx0, ly0, lx1, ly1 = int(left_box[0]), int(left_box[1]), int(left_box[2]), int(left_box[3])
    left_w = lx1 - lx0
    split_merged = False
    cur_digit = _classify_team_counter_digit(band[ly0:ly1, lx0:lx1])
    if (cur_digit is None or (len(merged) == 2 and left_w >= int(round(8 * s)))) and left_w >= int(round(7 * s)):
        sub_band = band[ly0:ly1, lx0:lx1]
        half_h = max(2, sub_band.shape[0] // 2)
        col_top_means = sub_band[:half_h, :].mean(axis=0)
        x_lo = max(3, int(round(4 * s)))
        x_hi = min(left_w - 2, max(x_lo + 1, int(round(7 * s))))
        if x_hi > x_lo:
            valley_rel = x_lo + int(np.argmin(col_top_means[x_lo:x_hi]))
            cand_digit = _classify_team_counter_digit(band[ly0:ly1, lx0 : lx0 + valley_rel])
            if cand_digit is not None:
                cur_digit = cand_digit
                split_merged = True
    if cur_digit is None:
        return None

    max_val = 2
    effective_len = len(merged) + (1 if split_merged else 0)
    if effective_len >= 3:
        right_box = merged[-1]
        rx0, ry0, rx1, ry1 = int(right_box[0]), int(right_box[1]), int(right_box[2]), int(right_box[3])
        max_digit = _classify_team_counter_digit(band[ry0:ry1, rx0:rx1])
        if max_digit in {"1", "2", "3", "4"}:
            max_val = int(max_digit)

    cur_val = int(cur_digit)
    abs_box = (bx + offset_x, by + offset_y, box[2], box[3])
    return TeamPartyStatus(badge_box=abs_box, current_count=cur_val, max_count=max_val)


# ---------------------------------------------------------------------------
# Eudemon Garden (Hunting House -> Eudemon Garden) Detectors & Row Anchors
# ---------------------------------------------------------------------------


def locate_eudemon_header(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> MatchResult | None:
    """Locate the top-left 'Eudemon Garden' title bar inside the open Eudemon modal."""
    t_hdr = templates.get("eudemon_garden_header")
    if t_hdr is None:
        return None
    res = matcher.inspect(frame_bgr, t_hdr, offset_x=offset_x, offset_y=offset_y)
    return res if res.matched and res.box is not None else None


def detect_eudemon_page(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    header_box: tuple[int, int, int, int] | None = None,
) -> int | None:
    """Detect current Eudemon Garden monster list page (1 or 2), or None if undetermined."""
    fh, fw = frame_bgr.shape[:2]
    if header_box is None:
        hdr = locate_eudemon_header(frame_bgr, matcher, templates)
        header_box = hdr.box if hdr is not None else None

    if header_box is not None:
        hx, hy, _, _ = header_box
        dx, dy, dw, dh = EUDEMON_PAGE_DIGIT_REL
        x0 = max(0, hx + dx)
        y0 = max(0, hy + dy)
        x1 = min(fw, x0 + dw)
        y1 = min(fh, y0 + dh)
        if x1 - x0 >= 6 and y1 - y0 >= 8:
            digit_txt = read_digits_in_roi(frame_bgr[y0:y1, x0:x1], min_contrast=24.0, max_gap=4)
            if digit_txt in {"1", "2"}:
                return int(digit_txt)

    for _k, _lbl, tmpl_name, pg, _row in EUDEMON_MONSTERS:
        if pg != 1:
            continue
        t_mon = templates.get(tmpl_name)
        if t_mon is not None:
            r_mon = matcher.inspect(frame_bgr, t_mon)
            if r_mon.matched:
                return 1

    t_next = templates.get("btn_eudemon_page_next")
    next_matched = False
    if t_next is not None:
        r_next = matcher.inspect(frame_bgr, t_next)
        if r_next.matched:
            next_matched = True
            return 1

    if header_box is not None and not next_matched:
        hx, hy, _, _ = header_box
        px, py, pw, ph = EUDEMON_PREV_ARROW_REL
        nx, ny, nw, nh = EUDEMON_NEXT_ARROW_REL
        if (
            hx + px >= 0
            and hy + py >= 0
            and hx + px + pw <= fw
            and hy + py + ph <= fh
            and hx + nx + nw <= fw
            and hy + ny + nh <= fh
        ):
            prev_roi = frame_bgr[hy + py : hy + py + ph, hx + px : hx + px + pw]
            next_roi = frame_bgr[hy + ny : hy + ny + nh, hx + nx : hx + nx + nw]
            if float(prev_roi.std()) >= 24.0 and float(next_roi.std()) < 18.0:
                return 2

    return None


def locate_eudemon_page_arrow(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    direction: str,
    *,
    header_box: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> MatchResult | None:
    """Locate the Eudemon Garden pagination arrow ('next' = '>', 'prev' = '<')."""
    if direction == "next":
        t_next = templates.get("btn_eudemon_page_next")
        if t_next is not None:
            res = matcher.inspect(frame_bgr, t_next, offset_x=offset_x, offset_y=offset_y)
            if res.matched and res.box is not None:
                return res

    if header_box is None:
        hdr = locate_eudemon_header(frame_bgr, matcher, templates)
        header_box = hdr.box if hdr is not None else None
    if header_box is None:
        return None

    hx, hy, _, _ = header_box
    fh, fw = frame_bgr.shape[:2]
    rel = EUDEMON_NEXT_ARROW_REL if direction == "next" else EUDEMON_PREV_ARROW_REL
    ax = hx + rel[0]
    ay = hy + rel[1]
    aw, ah = rel[2], rel[3]
    if ax < 0 or ay < 0 or ax + aw > fw or ay + ah > fh:
        return None
    abs_box = (ax + offset_x, ay + offset_y, aw, ah)
    return MatchResult(
        name="btn_eudemon_page_next" if direction == "next" else "btn_eudemon_page_prev",
        matched=True,
        score=0.9,
        box=abs_box,
        center=_box_center(*abs_box),
        reason="eudemon_header_arrow_anchor",
    )


def detect_eudemon_selected_row(
    frame_bgr: np.ndarray,
    header_box: tuple[int, int, int, int] | None,
) -> int | None:
    """Detect which monster row (0..4) has the orange selection arrow, or None if not visible."""
    if header_box is None:
        return None
    hx, hy, _, _ = header_box
    fh, fw = frame_bgr.shape[:2]
    ax0 = max(0, hx - 18)
    ax1 = min(fw, hx + 34)
    if ax1 - ax0 < 16:
        return None

    counts: list[int] = []
    for row_idx in range(5):
        cy = hy + 92 + row_idx * EUDEMON_ROW_PITCH_Y
        y0 = max(0, cy - 16)
        y1 = min(fh, cy + 16)
        if y1 - y0 < 12:
            counts.append(0)
            continue
        patch = frame_bgr[y0:y1, ax0:ax1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        orange = int(((hsv[:, :, 0] <= 26) & (hsv[:, :, 1] > 145) & (hsv[:, :, 2] > 145)).sum())
        counts.append(orange)

    best_idx = int(np.argmax(counts))
    best_cnt = counts[best_idx]
    second_cnt = max((c for i, c in enumerate(counts) if i != best_idx), default=0)
    if best_cnt >= 120 and best_cnt >= max(second_cnt * 3, second_cnt + 80):
        return best_idx
    return None


def detect_eudemon_monster_row(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    monster_key: str,
    *,
    header_box: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> MatchResult:
    """Locate the target Eudemon monster row on its page (template first, header anchor fallback)."""
    norm_key = normalize_eudemon_monster(monster_key)
    _key, _label, tmpl_name, target_page, row_idx = EUDEMON_MONSTER_BY_KEY[norm_key]

    if header_box is None:
        hdr = locate_eudemon_header(frame_bgr, matcher, templates)
        header_box = hdr.box if hdr is not None else None

    current_page = detect_eudemon_page(frame_bgr, matcher, templates, header_box=header_box)
    if current_page is not None and current_page != target_page:
        return MatchResult(name=tmpl_name, matched=False, score=0.0, reason="wrong_page")

    tmpl = templates.get(tmpl_name)
    if tmpl is not None:
        direct = matcher.inspect(frame_bgr, tmpl, offset_x=offset_x, offset_y=offset_y)
        if direct.matched and direct.box is not None:
            return direct

    if header_box is not None:
        hx, hy, _, _ = header_box
        fh, fw = frame_bgr.shape[:2]
        rx = hx + EUDEMON_ROW_OFFSET_X
        ry = hy + EUDEMON_ROW_OFFSET_Y + row_idx * EUDEMON_ROW_PITCH_Y
        if 0 <= rx and rx + EUDEMON_ROW_W <= fw and 0 <= ry and ry + EUDEMON_ROW_H <= fh:
            row_roi = frame_bgr[ry : ry + EUDEMON_ROW_H, rx : rx + EUDEMON_ROW_W]
            if float(row_roi.std()) >= 14.0:
                abs_box = (rx + offset_x, ry + offset_y, EUDEMON_ROW_W, EUDEMON_ROW_H)
                return MatchResult(
                    name=tmpl_name,
                    matched=True,
                    score=0.9,
                    box=abs_box,
                    center=_box_center(*abs_box),
                    reason="eudemon_header_row_anchor",
                )

    return MatchResult(name=tmpl_name, matched=False, score=0.0, reason="not_found")


def is_eudemon_battle_disabled(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    header_box: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True when Eudemon Garden's Battle button is grey/disabled (x0 attempts left)."""
    t_btn = templates.get("btn_eudemon_battle")
    if t_btn is not None:
        res = matcher.inspect(frame_bgr, t_btn)
        if res.matched:
            return False
        if res.reason.startswith(("brightness_mismatch", "desaturated", "color_shift")):
            return True
        if frame_bgr.shape[0] >= t_btn.height and frame_bgr.shape[1] >= t_btn.width:
            g_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            g_tmpl = t_btn.full_gray if t_btn.full_gray is not None else cv2.cvtColor(t_btn.bgr, cv2.COLOR_BGR2GRAY)
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g_frame, g_tmpl, cv2.TM_CCOEFF_NORMED))
            if score >= 0.78:
                bx, by = int(loc[0]), int(loc[1])
                roi = frame_bgr[by : by + t_btn.height, bx : bx + t_btn.width]
                mean_sat = float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
                if mean_sat < 65.0:
                    return True

    if header_box is None:
        hdr = locate_eudemon_header(frame_bgr, matcher, templates)
        header_box = hdr.box if hdr is not None else None
    if header_box is not None:
        hx, hy, _, _ = header_box
        bx, by, bw, bh = EUDEMON_BATTLE_BTN_REL
        fh, fw = frame_bgr.shape[:2]
        if hx + bx >= 0 and hy + by >= 0 and hx + bx + bw <= fw and hy + by + bh <= fh:
            roi = frame_bgr[hy + by : hy + by + bh, hx + bx : hx + bx + bw]
            mean_sat = float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
            if float(roi.std()) >= 15.0 and mean_sat < 65.0:
                return True

    return False


# ---------------------------------------------------------------------------
# Character Selection (1 2 / 3 4 / 5 6 Grid + Play) Detectors
# ---------------------------------------------------------------------------


def locate_select_character_banner(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> MatchResult | None:
    """Locate the 'Select Character' scroll banner on the 6-slot character selector."""
    t_sc = templates.get("popup_select_character")
    if t_sc is None:
        return None
    res = matcher.inspect(frame_bgr, t_sc, offset_x=offset_x, offset_y=offset_y)
    return res if res.matched and res.box is not None else None


def compute_character_slot_box(
    header_box: tuple[int, int, int, int],
    slot_num: int,
) -> tuple[int, int, int, int]:
    """Compute the clickable bounding box for character slot 1..6 (grid: 1 2 / 3 4 / 5 6)."""
    slot = min(6, max(1, int(slot_num)))
    hx, hy, _, _ = header_box
    col = (slot - 1) % 2
    row = (slot - 1) // 2
    cx = hx + CHAR_SLOT1_OFFSET_X + col * CHAR_COL_PITCH_X
    cy = hy + CHAR_SLOT1_OFFSET_Y + row * CHAR_ROW_PITCH_Y
    return (cx - CHAR_SLOT_W // 2, cy - CHAR_SLOT_H // 2, CHAR_SLOT_W, CHAR_SLOT_H)


def detect_character_play_button(
    frame_bgr: np.ndarray,
    matcher: TemplateMatcher,
    templates: Mapping[str, LoadedTemplate],
    *,
    header_box: tuple[int, int, int, int] | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
    prefer_anchor_fallback: bool = False,
) -> MatchResult | None:
    """Locate the green 'Play' button below the 6 character slots."""
    if header_box is None:
        hdr = locate_select_character_banner(
            frame_bgr, matcher, templates, offset_x=offset_x, offset_y=offset_y
        )
        header_box = hdr.box if hdr is not None else None

    anchor_box: tuple[int, int, int, int] | None = None
    if header_box is not None:
        hx, hy, _, _ = header_box
        fh, fw = frame_bgr.shape[:2]
        local_hx = hx - offset_x if (offset_x > 0 and hx >= offset_x) else hx
        local_hy = hy - offset_y if (offset_y > 0 and hy >= offset_y) else hy
        px = local_hx + CHAR_PLAY_FALLBACK_REL[0]
        py = local_hy + CHAR_PLAY_FALLBACK_REL[1]
        pw, ph = CHAR_PLAY_FALLBACK_REL[2], CHAR_PLAY_FALLBACK_REL[3]
        if 0 <= px and px + pw <= fw and 0 <= py and py + ph <= fh:
            anchor_box = (px + offset_x, py + offset_y, pw, ph)

    if not prefer_anchor_fallback:
        for play_name in ("btn_play_character", "btn_char_play"):
            t_play = templates.get(play_name)
            if t_play is not None:
                res = matcher.inspect(frame_bgr, t_play, offset_x=offset_x, offset_y=offset_y)
                if res.matched and res.box is not None:
                    if anchor_box is not None and res.center is not None:
                        ax, ay = _box_center(*anchor_box)
                        if abs(res.center[0] - ax) > 180 or abs(res.center[1] - ay) > 100:
                            continue
                    return res

    if anchor_box is not None:
        return MatchResult(
            name="btn_play_character",
            matched=True,
            score=0.85,
            box=anchor_box,
            center=_box_center(*anchor_box),
            reason="select_char_play_anchor",
        )
    return None
