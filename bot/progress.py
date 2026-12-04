"""Ninja Saga XP curve, HUD Level/XP reader, ETA tracker, and dynamic friend-name matcher."""

from __future__ import annotations

import difflib
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.mission_ocr import ocr_title_crops_batch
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
    "fierce_cats": 18950,
    "save_the_temple": 40290,
    "turkey_pumpkin": 15000,
    "eudemon_garden": 0,
    "hunting_house": 0,
    "daily_tp_routine": 0,
}

DEFAULT_MISSION_GOLD: dict[str, int] = {
    "assassins_plot": 2400,
    "blacksmith_trouble": 2200,
    "rock_village": 1400,
    "fierce_cats": 3000,
    "save_the_temple": 3500,
    "turkey_pumpkin": 0,
    "eudemon_garden": 0,
    "hunting_house": 0,
    "daily_tp_routine": 0,
}


def resolve_default_mission_rewards(
    mission_mode: str,
    base_dir: Path | None = None,
) -> tuple[int, int]:
    """Return baseline (xp, gold) for built-in or catalog (`cat_*`) mission keys."""
    mode = str(mission_mode or "").strip()
    if mode in DEFAULT_MISSION_XP or mode in DEFAULT_MISSION_GOLD:
        return (
            int(DEFAULT_MISSION_XP.get(mode, 15000)),
            int(DEFAULT_MISSION_GOLD.get(mode, 0)),
        )
    if mode.startswith(("cat_", "msn")):
        try:
            from bot.game_catalog import get_catalog_mission_by_key

            cm = get_catalog_mission_by_key(base_dir, mode)
            if cm is not None:
                return (max(0, int(cm.xp)), max(0, int(cm.gold)))
        except Exception:
            pass
    return (15000, 0)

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
        ocr_xp_hits = ocr_title_crops_batch([frame[xp_y0:xp_y1, xp_x0:xp_x1]], timeout=2.0)
        raw_ocr_xp = (ocr_xp_hits[0] if ocr_xp_hits else "").replace(" ", "")
        m_xp = re.search(r"(\d{1,8})[/.,|]+(\d{3,8})", raw_ocr_xp)
        if m_xp is None:
            return None
        best_str = f"{m_xp.group(1)}/{m_xp.group(2)}"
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
    if picked:
        return picked
    return _find_recruit_buttons_ocr_fallback(frame, ox, oy)


def _find_recruit_buttons_ocr_fallback(
    frame: np.ndarray,
    ox: int,
    oy: int,
) -> list[MatchResult]:
    """Locate orange 'Recruit' buttons via color + WinRT OCR when Ruffle/PPAPI fonts differ."""
    if frame.ndim != 3 or frame.shape[0] < 200 or frame.shape[1] < 320:
        return []
    fh, fw = frame.shape[:2]
    y_start = int(fh * 0.62)
    roi = frame[y_start:fh, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange_mask = ((hsv[:, :, 0] >= 4) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 145)).astype(
        np.uint8
    ) * 255
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(orange_mask)

    boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, n_lbl):
        cx, cy, cw, ch, area = stats[idx]
        if cw < 36 or cw > 98 or ch < 14 or ch > 38:
            continue
        aspect = float(cw) / float(max(1, ch))
        if 1.8 <= aspect <= 4.2 and area >= int(cw * ch * 0.45):
            boxes.append((int(cx), y_start + int(cy), int(cw), int(ch)))
    if not boxes:
        return []

    # Group stacked (Recruit above Visit) orange buttons per friend column
    boxes.sort(key=lambda b: (b[0], b[1]))
    cols: list[list[tuple[int, int, int, int]]] = []
    for b in boxes:
        cx_mid = b[0] + b[2] * 0.5
        if cols and abs((cols[-1][0][0] + cols[-1][0][2] * 0.5) - cx_mid) <= 22:
            cols[-1].append(b)
        else:
            cols.append([b])

    upper_cands: list[tuple[int, int, int, int]] = []
    for col in cols:
        col.sort(key=lambda b: b[1])
        if len(col) >= 2 and (col[-1][1] - col[0][1]) >= 18:
            upper_cands.append(col[0])
    if not upper_cands:
        return []

    # Verify via WinRT OCR on up to 3 stacked upper buttons so unrelated orange bars never match
    probe_crops = [frame[b[1] : b[1] + b[3], b[0] : b[0] + b[2]] for b in upper_cands[:3]]
    texts = ocr_title_crops_batch(probe_crops, timeout=2.5)
    if not any("recruit" in re.sub(r"[^a-z]+", "", t.lower()) or "recru" in re.sub(r"[^a-z]+", "", t.lower()) for t in texts):
        return []

    med_y = float(np.median([b[1] for b in upper_cands]))
    result: list[MatchResult] = []
    for x, y, w, h in upper_cands:
        if abs(y - med_y) > 14:
            continue
        box = (ox + x, oy + y, w, h)
        result.append(
            MatchResult(
                name="btn_recruit",
                matched=True,
                score=0.90,
                box=box,
                center=(box[0] + w // 2, box[1] + h // 2),
                reason="ocr_recruit_orange_button",
            )
        )
    result.sort(key=lambda m: m.box[0] if m.box else 0)
    return result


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

FRIEND_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "siim": ("opang67", "opang7"),
    "opang67": ("siim",),
    "opang7": ("siim",),
    "mrdng": ("bangdanz", "Mr.DNG"),
    "mr.dng": ("bangdanz", "mrdng"),
    "bangdanz": ("Mr.DNG", "mrdng"),
    "edgaardavis": ("edgaar", "edqaar"),
    "edgaar": ("edgaardavis",),
    "edqaar": ("edgaardavis", "edgaar"),
    "rama": ("Angelic War", "Anqelic War"),
    "angelicwar": ("rama",),
    "anqelicwar": ("rama",),
}


def _friend_candidate_names(friend_name: str) -> tuple[str, ...]:
    """Return the user-entered friend name plus any known top/bottom display aliases."""
    raw = friend_name.strip()
    if not raw:
        return ()
    norm = "".join(ch for ch in raw.lower() if ch.isalnum())
    candidates: list[str] = [raw]
    seen = {raw.lower()}
    for key in (raw.lower(), norm):
        for alias in FRIEND_NAME_ALIASES.get(key, ()):
            if alias.lower() not in seen:
                seen.add(alias.lower())
                candidates.append(alias)
    return tuple(candidates)


@lru_cache(maxsize=1)
def _load_italic_digit_refs() -> tuple[tuple[str, np.ndarray, float], ...]:
    """Load upright Flash-matching digit references (Verdana/Tahoma/Arial) for friend card levels."""
    refs: list[tuple[str, np.ndarray, float]] = []
    for fp in (
        r"C:\Windows\Fonts\verdana.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if not Path(fp).exists():
            continue
        font = ImageFont.truetype(fp, 20)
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


def _preprocess_name_crop_for_ocr(
    strip: np.ndarray,
    *,
    top_white: bool = False,
    mode: str = "smooth",
) -> np.ndarray:
    """Upscale 4x bicubic first so thin ~10px Ninja Saga text stays unbroken, then extract crisp dark-on-white text."""
    up = cv2.resize(strip, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2].astype(np.float32)
    s_chan = hsv[:, :, 1]
    if top_white:
        v_chan = np.where(s_chan < 95, v_chan, v_chan * 0.25)

    if mode == "sharp":
        thr_val = 190 if top_white else 145
        mask = (v_chan >= thr_val).astype(np.uint8) * 255
        if top_white:
            mask = ((v_chan >= 185) & (s_chan < 75)).astype(np.uint8) * 255
        inv = 255 - mask
    else:
        lo = float(np.percentile(v_chan, 20))
        hi = max(lo + 25.0, float(np.percentile(v_chan, 98)))
        norm = np.clip((v_chan - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        inv = 255 - norm

    return cv2.copyMakeBorder(inv, 20, 20, 28, 28, cv2.BORDER_CONSTANT, value=255)


def _normalize_ocr_fuzzy(text: str) -> str:
    """Fold common 10px bitmap OCR confusions (q/g, 0/o, 1/i/l, rn/m, vv/w) for resilient comparison."""
    alnum = "".join(ch for ch in (text or "").strip().lower() if ch.isalnum())
    alnum = alnum.replace("rn", "m").replace("vv", "w")
    return alnum.translate(str.maketrans({"q": "g", "0": "o", "1": "l", "i": "l"}))


def _ocr_read_quality(text: str) -> float:
    alnum = "".join(ch for ch in text if ch.isalnum())
    if len(alnum) < 2:
        return 0.0
    letters = sum(1 for ch in alnum if ch.isalpha())
    return float(len(alnum)) + (letters / float(len(alnum))) * 2.0


def _pick_best_ocr_name(bot_smooth: str, bot_sharp: str, top_smooth: str) -> str:
    """Pick the cleanest friend name from 3 OCR passes (smooth bottom, sharp bottom, smooth top)."""
    bs = _sanitize_ocr_username(bot_smooth)
    bh = _sanitize_ocr_username(bot_sharp)
    ts = _sanitize_ocr_username(top_smooth)

    if bs and bh and _normalize_ocr_fuzzy(bs) == _normalize_ocr_fuzzy(bh) and len(bs) >= 2:
        return bs
    if bs and len(bs) >= 3 and (not ts or len(ts) < 3):
        return bs
    if (not bs or len(bs) < 3) and ts and len(ts) >= 3:
        return ts
    cands = [c for c in (bs, ts, bh) if c]
    if not cands:
        return ""
    return max(cands, key=_ocr_read_quality)


def _sanitize_ocr_username(text: str) -> str:
    """Strip OCR noise/bullet symbols while preserving valid Ninja Saga username characters."""
    cleaned = re.sub(r"[^A-Za-z0-9 ._' -]", "", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-'")
    if len(cleaned) < 2:
        return ""
    return cleaned


def _batch_ocr_windows_winrt(images: list[np.ndarray]) -> list[str]:
    """Run Windows built-in WinRT OCR over a batch of preprocessed crops in one PowerShell call."""
    if not images or sys.platform != "win32":
        return [""] * len(images)
    results = [""] * len(images)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            paths: list[str] = []
            for idx, img in enumerate(images):
                p = tmp_dir / f"ocr_{idx}.png"
                cv2.imwrite(str(p), img)
                paths.append(str(p))

            ps_dir = str(tmp_dir).replace("'", "''")
            ps_script = (
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]; "
                "$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]; "
                "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]; "
                "$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]; "
                "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { "
                "$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
                "$_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation*' })[0]; "
                "function Await($op, $t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(); $task.Result }; "
                "$eng = $null; "
                "try { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US')) } catch {}; "
                "if ($null -eq $eng) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }; "
                "if ($null -eq $eng) { $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages; if ($langs.Count -gt 0) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0]) } }; "
                "if ($null -eq $eng) { exit 0 }; "
                f"$files = Get-ChildItem -LiteralPath '{ps_dir}' -Filter 'ocr_*.png' | Sort-Object {{ [int]($_.BaseName -replace 'ocr_','') }}; "
                "foreach ($f in $files) { "
                "$idx = $f.BaseName -replace 'ocr_',''; "
                "try { "
                "$sf = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile]); "
                "$st = Await ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); "
                "$dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($st)) ([Windows.Graphics.Imaging.BitmapDecoder]); "
                "$bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); "
                "$res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult]); "
                "Write-Output (\"$idx|\" + $res.Text); "
                "$st.Dispose() "
                "} catch { Write-Output \"$idx|\" } }"
            )
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8.0,
                creationflags=creation_flags,
            )
            for line in (proc.stdout or "").splitlines():
                if "|" not in line:
                    continue
                idx_str, txt = line.split("|", 1)
                if idx_str.strip().isdigit():
                    pos = int(idx_str.strip())
                    if 0 <= pos < len(results):
                        results[pos] = _sanitize_ocr_username(txt)
    except Exception:
        pass
    return results


def scan_friendlist_cards(
    frame: np.ndarray,
    ox: int,
    oy: int,
    btn_recruit_tmpl: LoadedTemplate | None,
    templates: dict[str, LoadedTemplate],
    *,
    read_names: bool = True,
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
    levels: list[int | None] = []
    matched_names: list[str | None] = []
    ocr_meta: list[tuple[int, int]] = []  # (card_idx, pass_id: 0=bot_smooth, 1=bot_sharp, 2=top_smooth)
    ocr_crops: list[np.ndarray] = []

    for idx, btn in enumerate(buttons):
        assert btn.box is not None
        lx = btn.box[0] - ox
        ly = btn.box[1] - oy
        bw = btn.box[2]
        levels.append(read_friend_card_level(frame, lx, ly, bw))

        if not read_names:
            matched_names.append(None)
            continue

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
        matched_names.append(matched_name)
        if matched_name is None:
            bot_crop = frame[
                max(0, ly - 23) : max(1, ly - 2),
                max(0, lx - 14) : min(frame.shape[1], lx + bw + 14),
            ]
            top_crop = frame[
                max(0, ly - 126) : max(1, ly - 108),
                max(0, lx - 14) : min(frame.shape[1], lx + bw + 14),
            ]
            if bot_crop.shape[0] >= 8 and bot_crop.shape[1] >= 16:
                ocr_meta.append((idx, 0))
                ocr_crops.append(_preprocess_name_crop_for_ocr(bot_crop, top_white=False, mode="smooth"))
                ocr_meta.append((idx, 1))
                ocr_crops.append(_preprocess_name_crop_for_ocr(bot_crop, top_white=False, mode="sharp"))
            if top_crop.shape[0] >= 8 and top_crop.shape[1] >= 16:
                ocr_meta.append((idx, 2))
                ocr_crops.append(_preprocess_name_crop_for_ocr(top_crop, top_white=True, mode="smooth"))

    if read_names and ocr_crops:
        texts = _batch_ocr_windows_winrt(ocr_crops)
        per_card: dict[int, list[str]] = {}
        for (card_idx, pass_id), text in zip(ocr_meta, texts):
            bucket = per_card.setdefault(card_idx, ["", "", ""])
            bucket[pass_id] = text
        for card_idx, (bs, bh, ts) in per_card.items():
            picked = _pick_best_ocr_name(bs, bh, ts)
            if picked:
                matched_names[card_idx] = picked

    cards: list[FriendCard] = []
    for idx, btn in enumerate(buttons, start=1):
        assert btn.box is not None
        cards.append(
            FriendCard(
                name=matched_names[idx - 1] or f"Teman #{idx}",
                level=levels[idx - 1],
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
    """Dynamically locate a custom friend's Recruit button by matching rendered text & OCR above each button."""
    if btn_recruit_tmpl is None or not friend_name.strip():
        return None
    buttons = find_all_recruit_buttons(frame, ox, oy, btn_recruit_tmpl)
    if not buttons:
        return None

    candidate_names = _friend_candidate_names(friend_name)
    rw = btn_recruit_tmpl.width
    scored: list[tuple[float, MatchResult]] = []
    for btn in buttons:
        assert btn.box is not None
        lx = btn.box[0] - ox
        ly = btn.box[1] - oy
        # Inspect both the bottom yellow name (just above Recruit) and top white name (strictly above avatar head)
        strips = [
            (
                False,
                frame[max(0, ly - 24) : max(1, ly - 1), max(0, lx - 6) : min(frame.shape[1], lx + rw + 6)],
            ),
            (
                True,
                frame[max(0, ly - 126) : max(1, ly - 108), max(0, lx - 6) : min(frame.shape[1], lx + rw + 6)],
            ),
        ]
        best_for_btn = 0.0
        for is_top, strip in strips:
            if strip.shape[0] < 10 or strip.shape[1] < 20:
                continue
            hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
            if is_top:
                smask = ((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 65)).astype(np.uint8) * 255
            else:
                smask = (hsv[:, :, 2] > 155).astype(np.uint8) * 255
            for cname in candidate_names:
                for fsz in (11, 12, 13, 14):
                    tmask = _render_name_mask(cname, fsz)
                    if tmask.shape[0] <= smask.shape[0] and tmask.shape[1] <= smask.shape[1]:
                        sc = float(cv2.matchTemplate(smask, tmask, cv2.TM_CCOEFF_NORMED).max())
                        if sc > best_for_btn:
                            best_for_btn = sc
        scored.append((best_for_btn, btn))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_btn = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    if top_score >= 0.42 and (len(scored) == 1 or (top_score - runner_up) >= 0.05):
        return top_btn

    # OCR fallback: batch-OCR both bottom yellow & top white username strips for all visible cards
    if candidate_names and sys.platform == "win32":
        ocr_meta: list[int] = []
        ocr_crops: list[np.ndarray] = []
        for idx, btn in enumerate(buttons):
            assert btn.box is not None
            lx = btn.box[0] - ox
            ly = btn.box[1] - oy
            bot_crop = frame[max(0, ly - 24) : max(1, ly - 1), max(0, lx - 10) : min(frame.shape[1], lx + rw + 10)]
            top_crop = frame[max(0, ly - 126) : max(1, ly - 108), max(0, lx - 10) : min(frame.shape[1], lx + rw + 10)]
            if bot_crop.shape[0] >= 8 and bot_crop.shape[1] >= 16:
                ocr_meta.append(idx)
                ocr_crops.append(_preprocess_name_crop_for_ocr(bot_crop, top_white=False, mode="smooth"))
            if top_crop.shape[0] >= 8 and top_crop.shape[1] >= 16:
                ocr_meta.append(idx)
                ocr_crops.append(_preprocess_name_crop_for_ocr(top_crop, top_white=True, mode="smooth"))

        if ocr_crops:
            ocr_texts = _batch_ocr_windows_winrt(ocr_crops)
            best_idx: int | None = None
            best_ratio = 0.0
            for btn_idx, txt in zip(ocr_meta, ocr_texts):
                obs_low = txt.strip().lower()
                obs_alnum = "".join(ch for ch in obs_low if ch.isalnum())
                obs_fuzzy = _normalize_ocr_fuzzy(obs_low)
                if not obs_alnum or obs_low.startswith("teman #"):
                    continue
                for cname in candidate_names:
                    tgt_low = cname.strip().lower()
                    tgt_alnum = "".join(ch for ch in tgt_low if ch.isalnum())
                    tgt_fuzzy = _normalize_ocr_fuzzy(tgt_low)
                    if not tgt_alnum:
                        continue
                    if obs_alnum == tgt_alnum or (tgt_fuzzy and obs_fuzzy == tgt_fuzzy):
                        ratio = 1.0
                    elif (
                        tgt_alnum in obs_alnum
                        or obs_alnum in tgt_alnum
                        or (tgt_fuzzy and (tgt_fuzzy in obs_fuzzy or obs_fuzzy in tgt_fuzzy))
                    ):
                        ratio = 0.92
                    else:
                        ratio = max(
                            difflib.SequenceMatcher(None, tgt_low, obs_low).ratio(),
                            difflib.SequenceMatcher(None, tgt_alnum, obs_alnum).ratio(),
                            difflib.SequenceMatcher(None, tgt_fuzzy, obs_fuzzy).ratio(),
                        )
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_idx = btn_idx
            if best_idx is not None and best_ratio >= 0.72:
                return buttons[best_idx]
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
        base_dir: Path | None = None,
    ) -> None:
        self.mission_mode = mission_mode
        self.target_level = target_level
        self._clock = clock
        self._base_dir = base_dir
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
        self.roi_profiles: dict[str, dict[str, float]] = {}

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
        *,
        profile_label: str | None = None,
    ) -> None:
        mode = mission_mode or self.mission_mode
        self.runs_completed += 1
        def_xp, def_gold = resolve_default_mission_rewards(mode, self._base_dir)
        xp_gain = self.xp_gains[-1] if self.xp_gains else int(def_xp)
        gold_gain = int(def_gold)
        self.total_xp_gained += max(0, int(xp_gain))
        self.total_gold_gained += gold_gain
        if duration_seconds is not None:
            self.record_run_duration(duration_seconds)

        prof = (profile_label or mode or "mission").strip()
        bucket = self.roi_profiles.setdefault(
            prof,
            {"runs": 0.0, "total_xp": 0.0, "total_gold": 0.0, "total_seconds": 0.0},
        )
        bucket["runs"] += 1.0
        bucket["total_xp"] += float(max(0, int(xp_gain)))
        bucket["total_gold"] += float(gold_gain)
        if duration_seconds is not None and duration_seconds >= 1.0:
            bucket["total_seconds"] += float(duration_seconds)

    def get_roi_summary(self) -> list[dict[str, object]]:
        """Return per-profile ROI benchmark sorted by estimated XP/hour descending."""
        rows: list[dict[str, object]] = []
        for prof, stats in self.roi_profiles.items():
            runs = int(stats.get("runs", 0.0))
            tot_sec = float(stats.get("total_seconds", 0.0))
            tot_xp = float(stats.get("total_xp", 0.0))
            tot_gold = float(stats.get("total_gold", 0.0))
            avg_sec = (tot_sec / runs) if (runs > 0 and tot_sec > 0.0) else None
            xp_hr = (tot_xp / tot_sec) * 3600.0 if tot_sec > 0.0 else 0.0
            gold_hr = (tot_gold / tot_sec) * 3600.0 if tot_sec > 0.0 else 0.0
            rows.append(
                {
                    "profile": prof,
                    "runs": runs,
                    "avg_seconds": avg_sec,
                    "xp_per_hour": xp_hr,
                    "gold_per_hour": gold_hr,
                }
            )
        rows.sort(key=lambda item: float(item["xp_per_hour"]), reverse=True)
        return rows

    def snapshot(self, now: float | None = None) -> ProgressSnapshot:
        elapsed = max(0.0, (float(self._clock()) if now is None else float(now)) - self.session_started_at)
        last_dur = self.run_durations[-1] if self.run_durations else None
        avg_dur = (sum(self.run_durations) / len(self.run_durations)) if self.run_durations else None
        def_xp, def_gold = resolve_default_mission_rewards(self.mission_mode, self._base_dir)
        avg_xp = (
            (sum(self.xp_gains) / len(self.xp_gains))
            if self.xp_gains
            else float(def_xp)
        )
        avg_gold = float(def_gold)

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
