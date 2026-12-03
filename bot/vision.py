"""Screen capture and OpenCV template matching with cooldown/restriction/color checks."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np

from bot.config import BotConfig, GameRegion, TemplateSpec


@dataclass(frozen=True)
class LoadedTemplate:
    """In-memory template representation with baseline luminance and color stats."""

    spec: TemplateSpec
    bgr: np.ndarray
    mask: np.ndarray | None
    width: int
    height: int
    mean_gray: float
    mean_sat: float
    channel_ratio: np.ndarray
    full_gray: np.ndarray | None = None
    coarse_gray: np.ndarray | None = None
    coarse_pad_x: int = 0
    coarse_pad_y: int = 0
    edge_mag: np.ndarray | None = None


def _compute_edge_mag(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude map for raster-resilient edge correlation."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.ascontiguousarray(cv2.magnitude(gx, gy), dtype=np.float32)


@dataclass(frozen=True)
class MatchResult:
    """Result of inspecting a single template against the current screen frame."""

    name: str
    matched: bool
    score: float
    box: tuple[int, int, int, int] | None = None
    center: tuple[int, int] | None = None
    reason: str = "not_found"


def _compute_image_stats(
    bgr: np.ndarray,
    mask_bool: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    gray_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    if mask_bool is not None and np.any(mask_bool):
        gray = float(gray_img[mask_bool].mean())
        sat = float(sat_img[mask_bool].mean())
        ch_mean = bgr[mask_bool].mean(axis=0).astype(np.float64)
    else:
        gray = float(gray_img.mean())
        sat = float(sat_img.mean())
        ch_mean = bgr.mean(axis=(0, 1)).astype(np.float64)

    ch_sum = float(ch_mean.sum())
    ratio = ch_mean / ch_sum if ch_sum > 1e-6 else np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    return gray, sat, ratio


def load_template_from_array(spec: TemplateSpec, image: np.ndarray) -> LoadedTemplate:
    """Construct a LoadedTemplate from an in-memory BGR or BGRA numpy array."""
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Template {spec.name} harus berupa gambar berwarna (3/4 channel)")

    bgr = np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)
    mask: np.ndarray | None = None
    mask_bool: np.ndarray | None = None
    if image.shape[2] == 4:
        alpha = image[:, :, 3]
        if np.any(alpha < 250) and np.any(alpha > 127):
            mask_bool = alpha > 127
            mask_u8 = np.where(mask_bool, 255, 0).astype(np.uint8)
            mask = np.repeat(mask_u8[:, :, None], 3, axis=2)

    height, width = bgr.shape[:2]
    mean_gray, mean_sat, channel_ratio = _compute_image_stats(bgr, mask_bool)
    full_gray = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    coarse_gray: np.ndarray | None = None
    coarse_pad_x = 0
    coarse_pad_y = 0
    if min(width, height) >= 28:
        if mask is not None:
            coarse_pad_x, coarse_pad_y = 4, 4
            src_gray = full_gray[coarse_pad_y:-coarse_pad_y, coarse_pad_x:-coarse_pad_x]
        else:
            src_gray = full_gray
        if float(src_gray.std()) >= 14.0:
            tw = max(10, src_gray.shape[1] // 2)
            th = max(10, src_gray.shape[0] // 2)
            coarse_gray = np.ascontiguousarray(cv2.resize(src_gray, (tw, th), interpolation=cv2.INTER_AREA))

    edge_mag: np.ndarray | None = None
    if min(width, height) >= 16 and float(full_gray.std()) >= 12.0:
        edge_mag = _compute_edge_mag(full_gray)

    return LoadedTemplate(
        spec=spec,
        bgr=bgr,
        mask=mask,
        width=width,
        height=height,
        mean_gray=mean_gray,
        mean_sat=mean_sat,
        channel_ratio=channel_ratio,
        full_gray=full_gray,
        coarse_gray=coarse_gray,
        coarse_pad_x=coarse_pad_x,
        coarse_pad_y=coarse_pad_y,
        edge_mag=edge_mag,
    )


def _to_bgr3(image: np.ndarray) -> np.ndarray:
    """Convert 2D grayscale or 4-channel BGRA template image to 3-channel BGR."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] >= 4:
        return image[:, :, :3]
    return image


def is_valid_local_template_override(
    local_raw: np.ndarray | None,
    orig_raw: np.ndarray | None,
    *,
    min_ncc: float = 0.78,
) -> bool:
    """Return True if a local healed template crop is non-flat and matches canonical template & color."""
    if local_raw is None or local_raw.size == 0 or float(local_raw.std()) < 16.0:
        return False
    if orig_raw is not None and orig_raw.size > 0:
        if local_raw.shape[:2] != orig_raw.shape[:2]:
            return False
        loc_bgr = _to_bgr3(local_raw)
        orig_bgr = _to_bgr3(orig_raw)
        if float(orig_bgr.std()) < 1e-4 or float(loc_bgr.std()) < 1e-4:
            return False
        res = cv2.matchTemplate(loc_bgr, orig_bgr, cv2.TM_CCOEFF_NORMED)
        val = float(res[0, 0]) if res.size > 0 else 0.0
        if not np.isfinite(val) or val < float(min_ncc):
            return False
        mean_diff = float(np.max(np.abs(loc_bgr.mean(axis=(0, 1)) - orig_bgr.mean(axis=(0, 1)))))
        if mean_diff > 22.0:
            return False
    return True


def load_templates(config: BotConfig, base_dir: Path) -> dict[str, LoadedTemplate]:
    """Load all existing template files configured in BotConfig (preferring valid templates_local/)."""
    templates_dir = config.resolve_templates_dir(base_dir)
    local_dir = Path(base_dir) / "templates_local"
    excluded_prefixes = ("npc_", "enemy_", "slot_", "char_slot_", "btn_grade_")
    loaded: dict[str, LoadedTemplate] = {}
    for name, spec in config.templates.items():
        orig_path = templates_dir / spec.filename
        raw = cv2.imread(str(orig_path), cv2.IMREAD_UNCHANGED) if orig_path.exists() else None
        if not name.startswith(excluded_prefixes):
            local_path = local_dir / spec.filename
            if not local_path.is_file():
                local_path = local_dir / f"{name}.png"
            if local_path.is_file():
                local_raw = cv2.imread(str(local_path), cv2.IMREAD_UNCHANGED)
                if is_valid_local_template_override(local_raw, raw):
                    raw = local_raw
                else:
                    logging.getLogger("ninjasaga_boss_macro").warning(
                        "Mengabaikan templates_local korup/tidak cocok untuk '%s' (%s).",
                        name,
                        local_path.name,
                    )
        if raw is None:
            if not orig_path.exists():
                continue
            raise ValueError(f"Gagal membaca gambar template: {orig_path}")
        loaded[name] = load_template_from_array(spec, raw)
    return loaded


class TemplateMatcher:
    """Matches UI templates against a BGR frame, rejecting dimmed/restricted/disabled states."""

    def __init__(self) -> None:
        self._cached_frame_ref: np.ndarray | None = None
        self._cached_half_gray: np.ndarray | None = None

    def _get_half_gray(self, screen_bgr: np.ndarray) -> np.ndarray:
        if self._cached_frame_ref is screen_bgr and self._cached_half_gray is not None:
            return self._cached_half_gray
        gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
        half = cv2.resize(
            gray,
            (screen_bgr.shape[1] // 2, screen_bgr.shape[0] // 2),
            interpolation=cv2.INTER_AREA,
        )
        self._cached_frame_ref = screen_bgr
        self._cached_half_gray = np.ascontiguousarray(half)
        return self._cached_half_gray

    def _inspect_exact(
        self,
        screen_bgr: np.ndarray,
        template: LoadedTemplate,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> MatchResult:
        """Inspect screen/ROI at full resolution and validate brightness, saturation, and color."""
        if (
            screen_bgr.shape[0] < template.height
            or screen_bgr.shape[1] < template.width
        ):
            return MatchResult(
                name=template.spec.name,
                matched=False,
                score=0.0,
                reason="frame_smaller_than_template",
            )

        if template.mask is not None:
            res = cv2.matchTemplate(
                screen_bgr, template.bgr, cv2.TM_CCOEFF_NORMED, mask=template.mask
            )
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        else:
            res = cv2.matchTemplate(screen_bgr, template.bgr, cv2.TM_CCOEFF_NORMED)

        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val) if np.isfinite(max_val) else 0.0

        raster_resilient = False
        if score < template.spec.threshold:
            if (
                template.edge_mag is not None
                and min(template.width, template.height) >= 24
                and score >= max(0.78, template.spec.threshold - 0.07)
            ):
                ex, ey = int(max_loc[0]), int(max_loc[1])
                roi_e = screen_bgr[ey : ey + template.height, ex : ex + template.width]
                roi_gray_img = cv2.cvtColor(roi_e, cv2.COLOR_BGR2GRAY)
                roi_edge = _compute_edge_mag(roi_gray_img)
                if float(roi_edge.std()) > 1e-4 and float(template.edge_mag.std()) > 1e-4:
                    eres = cv2.matchTemplate(roi_edge, template.edge_mag, cv2.TM_CCOEFF_NORMED)
                    edge_score = float(eres[0, 0]) if eres.size > 0 and np.isfinite(eres[0, 0]) else 0.0
                    if edge_score >= 0.72:
                        raster_resilient = True
            if not raster_resilient:
                return MatchResult(
                    name=template.spec.name,
                    matched=False,
                    score=score,
                    reason="below_threshold",
                )

        x, y = int(max_loc[0]), int(max_loc[1])
        w, h = template.width, template.height
        abs_box = (x + offset_x, y + offset_y, w, h)
        abs_center = (abs_box[0] + w // 2, abs_box[1] + h // 2)

        roi = screen_bgr[y : y + h, x : x + w]
        mask_bool = (template.mask[:, :, 0] > 0) if template.mask is not None else None
        roi_gray, roi_sat, roi_ratio = _compute_image_stats(roi, mask_bool)

        bright_tol = template.spec.brightness_tolerance + (0.03 if raster_resilient else 0.0)
        ratio_tol = 0.15 if raster_resilient else 0.14

        # Brightness check distinguishes active vs darkened cooldown/restricted icons.
        if template.mean_gray > 5.0:
            rel_brightness_diff = abs(roi_gray - template.mean_gray) / template.mean_gray
            if rel_brightness_diff > bright_tol:
                return MatchResult(
                    name=template.spec.name,
                    matched=False,
                    score=score,
                    box=abs_box,
                    center=abs_center,
                    reason=f"brightness_mismatch ({rel_brightness_diff:.2f})",
                )

        # Saturation and color-balance check rejects grayed-out or color-shifted buttons.
        if template.spec.check_color:
            if template.mean_sat > 25.0 and roi_sat < template.mean_sat * 0.45:
                return MatchResult(
                    name=template.spec.name,
                    matched=False,
                    score=score,
                    box=abs_box,
                    center=abs_center,
                    reason=f"desaturated ({roi_sat:.1f} vs {template.mean_sat:.1f})",
                )

            max_ratio_shift = float(np.max(np.abs(roi_ratio - template.channel_ratio)))
            if max_ratio_shift > ratio_tol:
                return MatchResult(
                    name=template.spec.name,
                    matched=False,
                    score=score,
                    box=abs_box,
                    center=abs_center,
                    reason=f"color_shift ({max_ratio_shift:.2f})",
                )

        return MatchResult(
            name=template.spec.name,
            matched=True,
            score=score,
            box=abs_box,
            center=abs_center,
            reason="ok_raster_resilient" if raster_resilient else "ok",
        )

    def inspect(
        self,
        screen_bgr: np.ndarray,
        template: LoadedTemplate,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> MatchResult:
        """Inspect screen for template using coarse-to-fine prefiltering on large frames."""
        H, W = screen_bgr.shape[:2]
        if H < template.height or W < template.width:
            return MatchResult(
                name=template.spec.name,
                matched=False,
                score=0.0,
                reason="frame_smaller_than_template",
            )

        if (
            template.coarse_gray is not None
            and H >= 360
            and W >= 360
            and H >= template.height * 2
            and W >= template.width * 2
        ):
            half_gray = self._get_half_gray(screen_bgr)
            if (
                half_gray.shape[0] >= template.coarse_gray.shape[0]
                and half_gray.shape[1] >= template.coarse_gray.shape[1]
            ):
                cres = cv2.matchTemplate(half_gray, template.coarse_gray, cv2.TM_CCOEFF_NORMED)
                coarse_thresh = max(0.30, template.spec.threshold - 0.30)
                work = cres
                sup_x = max(6, template.coarse_gray.shape[1] // 2)
                sup_y = max(6, template.coarse_gray.shape[0] // 2)
                best_res: MatchResult | None = None
                for _ in range(4):
                    _, cmax, _, cloc = cv2.minMaxLoc(work)
                    if not np.isfinite(cmax) or float(cmax) < coarse_thresh:
                        break
                    cx, cy = int(cloc[0]), int(cloc[1])
                    x0 = max(0, cx * 2 - template.coarse_pad_x - 10)
                    y0 = max(0, cy * 2 - template.coarse_pad_y - 10)
                    x1 = min(W, cx * 2 + template.width + 14)
                    y1 = min(H, cy * 2 + template.height + 14)
                    if (x1 - x0) >= template.width and (y1 - y0) >= template.height:
                        res = self._inspect_exact(
                            screen_bgr[y0:y1, x0:x1],
                            template,
                            offset_x=offset_x + x0,
                            offset_y=offset_y + y0,
                        )
                        if res.matched:
                            return res
                        if best_res is None or res.score > best_res.score:
                            best_res = res
                    sy0 = max(0, cy - sup_y)
                    sy1 = min(work.shape[0], cy + sup_y + 1)
                    sx0 = max(0, cx - sup_x)
                    sx1 = min(work.shape[1], cx + sup_x + 1)
                    work[sy0:sy1, sx0:sx1] = -1.0

                if best_res is not None:
                    return best_res
                return MatchResult(
                    name=template.spec.name,
                    matched=False,
                    score=0.0,
                    reason="below_threshold",
                )

        return self._inspect_exact(screen_bgr, template, offset_x=offset_x, offset_y=offset_y)


def capture_region_bgr(region: GameRegion | None = None) -> tuple[np.ndarray, int, int]:
    """One-shot screen capture returning (BGR array, offset_left, offset_top)."""
    import mss

    with mss.mss() as sct:
        monitor = region.to_mss_monitor() if region else sct.monitors[1]
        shot = sct.grab(monitor)
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]
        return np.ascontiguousarray(frame), int(monitor["left"]), int(monitor["top"])


def save_debug_frame(
    screen_bgr: np.ndarray,
    results: list[MatchResult],
    output_path: Path,
    offset_x: int = 0,
    offset_y: int = 0,
) -> None:
    """Save an annotated frame showing matched and rejected template boxes."""
    canvas = screen_bgr.copy()
    for item in results:
        if not item.box:
            continue
        x, y, w, h = item.box
        lx, ly = x - offset_x, y - offset_y
        color = (0, 220, 0) if item.matched else (0, 140, 255)
        cv2.rectangle(canvas, (lx, ly), (lx + w, ly + h), color, 2)
        label = f"{item.name} {item.score:.2f} [{item.reason}]"
        cv2.putText(
            canvas,
            label,
            (lx, max(16, ly - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
