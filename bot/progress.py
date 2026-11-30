"""Ninja Saga XP curve, HUD Level/XP reader, ETA tracker, and dynamic friend-name matcher."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.vision import LoadedTemplate, MatchResult, TemplateMatcher

# Exact verified Ninja Saga XP-to-next-level anchors:
# Lv44->45: 178,850 | Lv45->46: 197,801 | Lv46->47: 218,657 | Lv47->48: 241,587 | Lv54->55: 479,982
KNOWN_LEVEL_XP: dict[int, int] = {
    44: 178850,
    45: 197801,
    46: 218657,
    47: 241587,
    54: 479982,
    55: 528656,
}

# Quadratic log-XP fit on exact verified points (0.00% error across Lv44..Lv54)
_FIT_LV = np.array([44.0, 45.0, 47.0, 54.0], dtype=np.float64)
_FIT_LOG_XP = np.log(np.array([178850.0, 197801.0, 241587.0, 479982.0], dtype=np.float64))
_LOG_XP_POLY = np.polyfit(_FIT_LV, _FIT_LOG_XP, 2)

DEFAULT_MISSION_XP: dict[str, int] = {
    "assassins_plot": 17329,
    "blacksmith_trouble": 11630,
    "rock_village": 6880,
    "turkey_pumpkin": 15000,
}

DEFAULT_MISSION_GOLD: dict[str, int] = {
    "assassins_plot": 2400,
    "blacksmith_trouble": 2200,
    "rock_village": 1400,
    "turkey_pumpkin": 0,
}

KNOWN_FRIEND_PRESETS: tuple[str, ...] = (
    "Wyz, emdiphi",
    "Wyz",
    "emdiphi",
    "hfsif",
    "Wyz, hfsif",
    "emdiphi, hfsif",
)


def xp_required_for_level(level: int) -> int:
    """Return XP required to advance from `level` to `level + 1` in Ninja Saga."""
    lv = max(1, int(level))
    if lv in KNOWN_LEVEL_XP:
        return KNOWN_LEVEL_XP[lv]
    return max(100, int(round(math.exp(float(np.polyval(_LOG_XP_POLY, float(lv)))))))


def infer_level_from_max_xp(max_xp: int) -> int | None:
    """Infer character level (1..100) from the denominator of the HUD XP bar."""
    if max_xp < 100:
        return None
    best_lv: int | None = None
    best_rel_err = 1.0
    for lv in range(1, 101):
        expected = xp_required_for_level(lv)
        rel_err = abs(expected - max_xp) / float(expected)
        if rel_err < best_rel_err:
            best_rel_err = rel_err
            best_lv = lv
    if best_lv is not None and best_rel_err <= 0.020:
        return best_lv
    return None


def xp_remaining_to_level(
    current_level: int,
    current_xp: int,
    max_xp: int,
    target_level: int,
) -> int:
    """Calculate total remaining XP needed to reach `target_level`."""
    if target_level <= current_level:
        return 0
    rem = max(0, max_xp - current_xp)
    for lv in range(current_level + 1, target_level):
        rem += xp_required_for_level(lv)
    return rem


def format_duration_short(seconds: float | None) -> str:
    """Format seconds cleanly in Indonesian compact notation (e.g. '42d', '12m 15d', '1j 24m')."""
    if seconds is None or seconds < 0:
        return "--"
    total = int(round(seconds))
    if total < 60:
        return f"{total}d"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}d"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}j {rem_mins:02d}m"


def parse_friend_names_text(raw: str) -> tuple[str, ...]:
    """Parse comma-separated friend names while preserving user casing for dynamic search."""
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            items.append(cleaned)
    return tuple(items)


@lru_cache(maxsize=64)
def _load_system_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


@lru_cache(maxsize=128)
def _render_outlined_glyph(ch: str, font_size: int) -> np.ndarray:
    font = _load_system_font(font_size)
    tmp = Image.new("L", (36, 36), 100)
    draw = ImageDraw.Draw(tmp)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                draw.text((8 + dx, 4 + dy), ch, fill=0, font=font)
    draw.text((8, 4), ch, fill=255, font=font)
    arr = np.asarray(tmp, dtype=np.uint8)
    ys, xs = np.where((arr < 40) | (arr > 200))
    if len(xs) == 0:
        return arr
    return arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


@lru_cache(maxsize=256)
def _render_name_mask(text: str, font_size: int) -> np.ndarray:
    font = _load_system_font(font_size)
    tmp = Image.new("L", (180, 32), 0)
    draw = ImageDraw.Draw(tmp)
    draw.text((8, 4), text, fill=255, font=font)
    arr = np.asarray(tmp, dtype=np.uint8)
    ys, xs = np.where(arr > 90)
    if len(xs) == 0:
        return arr
    return arr[
        max(0, int(ys.min()) - 2) : int(ys.max()) + 3,
        max(0, int(xs.min()) - 2) : int(xs.max()) + 3,
    ]


@dataclass(frozen=True)
class HudStats:
    """Character level & XP parsed from the top-left Ninja Saga HUD bar."""

    level: int
    current_xp: int
    max_xp: int


def _read_hud_badge_level(frame: np.ndarray, lx: int, ly: int) -> int | None:
    """Read bright yellow 'Lv XX' badge digits above-left of hud_cp_icon to cross-check HUD level."""
    lv_roi = frame[
        max(0, ly - 38) : max(1, ly - 12),
        max(0, lx - 52) : min(frame.shape[1], lx + 4),
    ]
    if lv_roi.shape[0] < 12 or lv_roi.shape[1] < 16:
        return None
    hsv = cv2.cvtColor(lv_roi, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 42)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 145)
    ).astype(np.uint8) * 255
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs: list[tuple[int, int, int, int]] = []
    for i in range(1, n_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 10 <= bh <= 24 and 3 <= bw <= 20 and area >= 18:
            blobs.append((bx, by, bw, bh))
    blobs.sort()
    if not (1 <= len(blobs) <= 3):
        return None
    refs = _load_italic_digit_refs()
    if not refs:
        return None
    digits: list[str] = []
    scores: list[float] = []
    for bx, by, bw, bh in blobs:
        crop = mask[by : by + bh, bx : bx + bw]
        norm = cv2.resize(crop, (14, 18), interpolation=cv2.INTER_AREA)
        best_ch, best_sc = "", -1.0
        for ch, rimg, _ar in refs:
            sc = float(cv2.matchTemplate(norm, rimg, cv2.TM_CCOEFF_NORMED)[0, 0])
            if sc > best_sc:
                best_sc, best_ch = sc, ch
        if not best_ch:
            return None
        digits.append(best_ch)
        scores.append(best_sc)
    if (sum(scores) / len(scores)) < 0.42:
        return None
    val = int("".join(digits))
    return val if 1 <= val <= 100 else None


def read_hud_xp_and_level(
    frame: np.ndarray,
    ox: int,
    oy: int,
    matcher: TemplateMatcher,
    hud_cp_tmpl: LoadedTemplate | None,
) -> HudStats | None:
    """Read exact `current_xp / max_xp` and infer `level` from the top-left character bar."""
    if hud_cp_tmpl is None:
        return None
    roi_h = min(frame.shape[0], max(hud_cp_tmpl.height + 50, int(frame.shape[0] * 0.30)))
    roi_w = min(frame.shape[1], max(hud_cp_tmpl.width + 220, int(frame.shape[1] * 0.45)))
    hud_roi = frame[:roi_h, :roi_w]
    if hud_roi.shape[0] < hud_cp_tmpl.height or hud_roi.shape[1] < hud_cp_tmpl.width:
        return None

    res = matcher.inspect(hud_roi, hud_cp_tmpl, offset_x=ox, offset_y=oy)
    if not (res.matched and res.box is not None):
        return None

    fx, fy, fw, fh = res.box
    lx = fx - ox
    ly = fy - oy
    xp_x0 = lx + fw + 4
    xp_x1 = min(frame.shape[1], xp_x0 + 168)
    xp_y0 = max(0, ly + fh - 1)
    xp_y1 = min(frame.shape[0], ly + fh + 18)
    if (xp_x1 - xp_x0) < 60 or (xp_y1 - xp_y0) < 12:
        return None

    xp_gray = cv2.cvtColor(frame[xp_y0:xp_y1, xp_x0:xp_x1], cv2.COLOR_BGR2GRAY)
    best_str = ""
    best_rank = 0.0
    for fsz in (11, 12, 13):
        hits: list[tuple[float, int, str, int]] = []
        for ch in "0123456789/":
            tmpl = _render_outlined_glyph(ch, fsz)
            if tmpl.shape[0] > xp_gray.shape[0] or tmpl.shape[1] > xp_gray.shape[1]:
                continue
            rm = cv2.matchTemplate(xp_gray, tmpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(rm >= 0.58)
            for y, x in zip(ys, xs):
                hits.append((float(rm[y, x]), int(x), ch, tmpl.shape[1]))
        hits.sort(reverse=True)
        picked: list[tuple[float, int, str, int]] = []
        for sc, x, ch, w in hits:
            if all(abs(x - px) >= max(4, int(min(w, pw) * 0.55)) for _, px, _, pw in picked):
                picked.append((sc, x, ch, w))
        picked.sort(key=lambda t: t[1])
        slash_idxs = [idx for idx, item in enumerate(picked) if item[2] == "/"]
        if not slash_idxs:
            continue
        si = slash_idxs[0]
        slash_x = picked[si][1]
        contiguous: list[tuple[float, int, str, int]] = [picked[si]]
        prev_x = slash_x
        for li in range(si - 1, -1, -1):
            max_gap = 14 if prev_x == slash_x else 12
            if (prev_x - picked[li][1]) <= max_gap:
                contiguous.insert(0, picked[li])
                prev_x = picked[li][1]
            else:
                break
        prev_x = slash_x
        for ri in range(si + 1, len(picked)):
            max_gap = 14 if prev_x == slash_x else 12
            if (picked[ri][1] - prev_x) <= max_gap:
                contiguous.append(picked[ri])
                prev_x = picked[ri][1]
            else:
                break

        candidate = "".join(t[2] for t in contiguous)
        avg = sum(t[0] for t in contiguous) / len(contiguous)
        rank = avg * float(min(len(candidate), 12))
        if "/" in candidate and len(candidate) >= 5 and rank > best_rank:
            best_rank = rank
            best_str = candidate

    if "/" not in best_str:
        return None
    parts = best_str.split("/")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit() or len(parts[1]) < 3:
        return None
    curr_xp = int(parts[0])
    max_xp = int(parts[1])
    if max_xp <= 0 or curr_xp > max_xp * 1.05:
        return None
    lv = infer_level_from_max_xp(max_xp)
    if lv is None:
        return None
    badge_lv = _read_hud_badge_level(frame, lx, ly)
    if badge_lv is not None and abs(badge_lv - lv) > 1:
        return None
    return HudStats(level=lv, current_xp=min(curr_xp, max_xp), max_xp=max_xp)


def find_all_recruit_buttons(
    frame: np.ndarray,
    ox: int,
    oy: int,
    btn_recruit_tmpl: LoadedTemplate,
    min_score: float = 0.82,
) -> list[MatchResult]:
    """Locate all visible orange 'Recruit' buttons in the bottom friendlist bar."""
    if frame.shape[0] < btn_recruit_tmpl.height or frame.shape[1] < btn_recruit_tmpl.width:
        return []
    res_map = cv2.matchTemplate(frame, btn_recruit_tmpl.bgr, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res_map >= min_score)
    candidates = sorted(
        [(float(res_map[y, x]), int(x), int(y)) for y, x in zip(ys, xs)],
        reverse=True,
    )
    rw, rh = btn_recruit_tmpl.width, btn_recruit_tmpl.height
    picked: list[MatchResult] = []
    for sc, x, y in candidates:
        if all(abs(x - (m.box[0] - ox)) > rw // 2 or abs(y - (m.box[1] - oy)) > rh // 2 for m in picked if m.box):
            box = (ox + x, oy + y, rw, rh)
            picked.append(
                MatchResult(
                    name="btn_recruit",
                    matched=True,
                    score=sc,
                    box=box,
                    center=(box[0] + rw // 2, box[1] + rh // 2),
                    reason="ok",
                )
            )
    picked.sort(key=lambda m: m.box[0] if m.box else 0)
    return picked


@dataclass(frozen=True)
class FriendCard:
    """One friend card detected in the bottom Ninja Saga friendlist bar."""

    name: str
    level: int | None
    recruit_box: tuple[int, int, int, int]

    @property
    def dropdown_label(self) -> str:
        return f"{self.name} (Lv {self.level})" if self.level is not None else self.name


FRIEND_DISPLAY_NAMES: dict[str, str] = {
    "wyz": "Wyz",
    "emdiphi": "emdiphi",
    "mrdng": "Mr.DNG",
    "siim": "siim",
    "hfsif": "hfsif",
}


@lru_cache(maxsize=1)
def _load_italic_digit_refs() -> tuple[tuple[str, np.ndarray, float], ...]:
    refs: list[tuple[str, np.ndarray, float]] = []
    for fp in (
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if not Path(fp).exists():
            continue
        font = ImageFont.truetype(fp, 18)
        for ch in "0123456789":
            tmp = Image.new("L", (32, 32), 0)
            ImageDraw.Draw(tmp).text((6, 4), ch, fill=255, font=font)
            arr = np.asarray(tmp, dtype=np.uint8)
            ys, xs = np.where(arr > 110)
            if len(xs) == 0:
                continue
            crop = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
            norm = cv2.resize(crop, (14, 18), interpolation=cv2.INTER_AREA)
            refs.append((ch, norm, crop.shape[1] / float(crop.shape[0])))
    return tuple(refs)


def read_friend_card_level(frame: np.ndarray, lx: int, ly: int, bw: int) -> int | None:
    """Read the yellow level integer ('Lv XX') from the blue bar directly above a friend's Recruit button."""
    y0 = max(0, ly - 44)
    y1 = max(y0 + 1, ly - 24)
    x0 = min(frame.shape[1] - 1, lx + 22)
    x1 = min(frame.shape[1], lx + bw + 2)
    if (x1 - x0) < 12 or (y1 - y0) < 10:
        return None
    lv_roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(lv_roi, cv2.COLOR_BGR2HSV)
    ymask = ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 120)).astype(
        np.uint8
    ) * 255
    n, _, stats, _ = cv2.connectedComponentsWithStats(ymask)
    comps: list[tuple[int, int, int, int]] = []
    for k in range(1, n):
        cx, cy, cw, ch, area = stats[k]
        if ch >= 10 and area >= 12:
            comps.append((int(cx), int(cy), int(cw), int(ch)))
    if not comps or len(comps) > 3:
        return None
    comps.sort(key=lambda c: c[0])
    refs = _load_italic_digit_refs()
    if not refs:
        return None
    digits: list[str] = []
    for cx, cy, cw, ch in comps:
        blob = ymask[cy : cy + ch, cx : cx + cw]
        aspect = cw / float(ch)
        norm = cv2.resize(blob, (14, 18), interpolation=cv2.INTER_AREA)
        best_ch, best_sc = "", -1.0
        for digit_ch, rnorm, raspect in refs:
            sc = float(cv2.matchTemplate(norm, rnorm, cv2.TM_CCOEFF_NORMED)[0, 0]) - abs(aspect - raspect) * 0.45
            if sc > best_sc:
                best_sc, best_ch = sc, digit_ch
        if best_ch:
            digits.append(best_ch)
    raw = "".join(digits)
    if raw.isdigit():
        lv = int(raw)
        if 1 <= lv <= 100:
            return lv
    return None


def scan_friendlist_cards(
    frame: np.ndarray,
    ox: int,
    oy: int,
    btn_recruit_tmpl: LoadedTemplate | None,
    templates: dict[str, LoadedTemplate],
) -> list[FriendCard]:
    """Scan all visible friend cards in the bottom bar and read each friend's name & level."""
    if btn_recruit_tmpl is None:
        return []
    buttons = find_all_recruit_buttons(frame, ox, oy, btn_recruit_tmpl)
    if not buttons:
        return []

    friend_tmpls = {
        k[len("friend_") :]: v
        for k, v in templates.items()
        if k.startswith("friend_")
    }
    cards: list[FriendCard] = []
    for idx, btn in enumerate(buttons, start=1):
        assert btn.box is not None
        lx = btn.box[0] - ox
        ly = btn.box[1] - oy
        bw = btn.box[2]
        lv = read_friend_card_level(frame, lx, ly, bw)

        # Identify friend name from the username strip directly above Recruit
        strip = frame[
            max(0, ly - 26) : max(1, ly + 2),
            max(0, lx - 10) : min(frame.shape[1], lx + bw + 10),
        ]
        matched_name: str | None = None
        best_sc = 0.78
        for fkey, ftmpl in friend_tmpls.items():
            if strip.shape[0] >= ftmpl.height and strip.shape[1] >= ftmpl.width:
                sc = float(cv2.matchTemplate(strip, ftmpl.bgr, cv2.TM_CCOEFF_NORMED).max())
                if sc > best_sc:
                    best_sc = sc
                    matched_name = FRIEND_DISPLAY_NAMES.get(fkey, fkey)
        cards.append(
            FriendCard(
                name=matched_name or f"Teman #{idx}",
                level=lv,
                recruit_box=btn.box,
            )
        )
    return cards


def filter_eligible_friends(cards: list[FriendCard], my_level: int | None) -> list[FriendCard]:
    """Return ONLY friends whose level is <= my_level (sorted highest eligible level first)."""
    if my_level is None:
        eligible = list(cards)
    else:
        known = [c for c in cards if c.level is not None]
        if known:
            eligible = [c for c in known if c.level is not None and c.level <= my_level]
        else:
            eligible = list(cards)
    eligible.sort(key=lambda c: (c.level if c.level is not None else 0), reverse=True)
    return eligible


def pick_smart_recruit_cards(
    cards: list[FriendCard],
    my_level: int | None,
    limit: int = 2,
) -> list[FriendCard]:
    """Pick up to `limit` friend cards whose level is closest to `my_level` without exceeding it."""
    if my_level is None:
        candidates = [c for c in cards if c.level is not None] or list(cards)
    else:
        candidates = [c for c in cards if c.level is not None and c.level <= my_level]
    candidates.sort(key=lambda c: (c.level if c.level is not None else -1), reverse=True)
    return candidates[: max(0, limit)]


def strip_level_suffix(label: str) -> str:
    """Convert dropdown label 'Wyz (Lv 48)' -> 'Wyz'."""
    cleaned = label.strip()
    if "(" in cleaned:
        cleaned = cleaned.split("(", 1)[0].strip()
    return cleaned


def find_recruit_button_by_custom_name(
    frame: np.ndarray,
    ox: int,
    oy: int,
    friend_name: str,
    btn_recruit_tmpl: LoadedTemplate | None,
) -> MatchResult | None:
    """Dynamically locate a custom friend's Recruit button by matching rendered text above each button."""
    if btn_recruit_tmpl is None or not friend_name.strip():
        return None
    buttons = find_all_recruit_buttons(frame, ox, oy, btn_recruit_tmpl)
    if not buttons:
        return None

    rw = btn_recruit_tmpl.width
    scored: list[tuple[float, MatchResult]] = []
    for btn in buttons:
        assert btn.box is not None
        lx = btn.box[0] - ox
        ly = btn.box[1] - oy
        # Inspect both the bottom yellow name (just above Recruit) and top white name (above avatar)
        strips = [
            frame[max(0, ly - 24) : max(1, ly - 1), max(0, lx - 6) : min(frame.shape[1], lx + rw + 6)],
            frame[max(0, ly - 122) : max(1, ly - 96), max(0, lx - 6) : min(frame.shape[1], lx + rw + 6)],
        ]
        best_for_btn = 0.0
        for strip in strips:
            if strip.shape[0] < 10 or strip.shape[1] < 20:
                continue
            hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
            smask = (hsv[:, :, 2] > 155).astype(np.uint8) * 255
            for fsz in (11, 12, 13, 14):
                tmask = _render_name_mask(friend_name.strip(), fsz)
                if tmask.shape[0] <= smask.shape[0] and tmask.shape[1] <= smask.shape[1]:
                    sc = float(cv2.matchTemplate(smask, tmask, cv2.TM_CCOEFF_NORMED).max())
                    if sc > best_for_btn:
                        best_for_btn = sc
        scored.append((best_for_btn, btn))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_btn = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    if top_score >= 0.34 and (len(scored) == 1 or (top_score - runner_up) >= 0.03):
        return top_btn
    return None


@dataclass
class ProgressSnapshot:
    """Live mission timing, XP/Gold rate, & target-level ETA snapshot for HUD display."""

    last_run_seconds: float | None = None
    avg_run_seconds: float | None = None
    current_level: int | None = None
    current_xp: int | None = None
    max_xp: int | None = None
    target_level: int | None = None
    avg_xp_per_run: float | None = None
    xp_remaining: int | None = None
    missions_to_target: int | None = None
    eta_seconds: float | None = None
    runs_completed: int = 0
    session_elapsed_seconds: float = 0.0
    start_level: int | None = None
    total_xp_gained: int = 0
    total_gold_gained: int = 0
    xp_per_minute: float | None = None
    xp_per_hour: float | None = None
    gold_per_hour: float | None = None


class MissionProgressTracker:
    """Tracks per-mission durations, XP/Gold rates, and ETA to target level."""

    def __init__(
        self,
        *,
        mission_mode: str = "turkey_pumpkin",
        target_level: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.mission_mode = mission_mode
        self.target_level = target_level
        self._clock = clock
        self.session_started_at: float = float(clock())
        self.run_durations: list[float] = []
        self.xp_gains: list[int] = []
        self.current_level: int | None = None
        self.current_xp: int | None = None
        self.max_xp: int | None = None
        self.start_level: int | None = None
        self.runs_completed: int = 0
        self.total_xp_gained: int = 0
        self.total_gold_gained: int = 0
        self._last_recorded_level: int | None = None
        self._last_recorded_xp: int | None = None
        self._last_recorded_max_xp: int | None = None

    def update_hud_stats(self, stats: HudStats) -> None:
        if self.start_level is None:
            self.start_level = stats.level
        if self._last_recorded_level is not None and self._last_recorded_xp is not None:
            if stats.level == self._last_recorded_level and stats.current_xp > self._last_recorded_xp:
                delta = stats.current_xp - self._last_recorded_xp
                if 500 <= delta <= 250000:
                    self.xp_gains.append(delta)
            elif stats.level > self._last_recorded_level and self._last_recorded_max_xp is not None:
                delta = max(0, self._last_recorded_max_xp - self._last_recorded_xp) + stats.current_xp
                if 500 <= delta <= 400000:
                    self.xp_gains.append(delta)
        self.current_level = stats.level
        self.current_xp = stats.current_xp
        self.max_xp = stats.max_xp
        self._last_recorded_level = stats.level
        self._last_recorded_xp = stats.current_xp
        self._last_recorded_max_xp = stats.max_xp

    def record_run_duration(self, duration_seconds: float) -> None:
        if duration_seconds >= 1.0:
            self.run_durations.append(float(duration_seconds))

    def record_mission_completed(
        self,
        mission_mode: str | None = None,
        duration_seconds: float | None = None,
    ) -> None:
        mode = mission_mode or self.mission_mode
        self.runs_completed += 1
        xp_gain = self.xp_gains[-1] if self.xp_gains else int(DEFAULT_MISSION_XP.get(mode, 15000))
        self.total_xp_gained += max(0, int(xp_gain))
        self.total_gold_gained += int(DEFAULT_MISSION_GOLD.get(mode, 0))
        if duration_seconds is not None:
            self.record_run_duration(duration_seconds)

    def snapshot(self, now: float | None = None) -> ProgressSnapshot:
        elapsed = max(0.0, (float(self._clock()) if now is None else float(now)) - self.session_started_at)
        last_dur = self.run_durations[-1] if self.run_durations else None
        avg_dur = (sum(self.run_durations) / len(self.run_durations)) if self.run_durations else None
        avg_xp = (
            (sum(self.xp_gains) / len(self.xp_gains))
            if self.xp_gains
            else float(DEFAULT_MISSION_XP.get(self.mission_mode, 15000))
        )
        avg_gold = float(DEFAULT_MISSION_GOLD.get(self.mission_mode, 0))

        xp_per_min: float | None = None
        xp_per_hr: float | None = None
        gold_per_hr: float | None = None
        if avg_dur is not None and avg_dur > 0:
            xp_per_hr = (avg_xp / avg_dur) * 3600.0
            xp_per_min = (avg_xp / avg_dur) * 60.0
            gold_per_hr = (avg_gold / avg_dur) * 3600.0
        elif self.total_xp_gained > 0 and elapsed >= 5.0:
            xp_per_hr = (self.total_xp_gained / elapsed) * 3600.0
            xp_per_min = (self.total_xp_gained / elapsed) * 60.0
            gold_per_hr = (self.total_gold_gained / elapsed) * 3600.0

        xp_rem: int | None = None
        missions_rem: int | None = None
        eta_sec: float | None = None
        if (
            self.target_level is not None
            and self.current_level is not None
            and self.current_xp is not None
            and self.max_xp is not None
        ):
            xp_rem = xp_remaining_to_level(
                self.current_level,
                self.current_xp,
                self.max_xp,
                self.target_level,
            )
            if xp_rem == 0:
                missions_rem = 0
                eta_sec = 0.0
            elif avg_xp > 0:
                missions_rem = int(math.ceil(xp_rem / avg_xp))
                if avg_dur is not None:
                    eta_sec = missions_rem * avg_dur

        return ProgressSnapshot(
            last_run_seconds=last_dur,
            avg_run_seconds=avg_dur,
            current_level=self.current_level,
            current_xp=self.current_xp,
            max_xp=self.max_xp,
            target_level=self.target_level,
            avg_xp_per_run=avg_xp,
            xp_remaining=xp_rem,
            missions_to_target=missions_rem,
            eta_seconds=eta_sec,
            runs_completed=self.runs_completed,
            session_elapsed_seconds=elapsed,
            start_level=self.start_level,
            total_xp_gained=self.total_xp_gained,
            total_gold_gained=self.total_gold_gained,
            xp_per_minute=xp_per_min,
            xp_per_hour=xp_per_hr,
            gold_per_hour=gold_per_hr,
        )
