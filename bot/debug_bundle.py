"""One-click privacy-safe debug bundle exporter and visual calibration overlay."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Sequence
import zipfile

import cv2
import numpy as np

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"https://(?:ptb\.|canary\.)?discord(?:app)?\.com/api/webhooks/[^\s\"']+"), "https://discord.com/api/webhooks/[REDACTED]"),
    (re.compile(r'("(?:login_password|password|discord_bot_token|discord_webhook_url|token|secret)"\s*:\s*")[^"]*(")', re.IGNORECASE), r"\1[REDACTED]\2"),
    (re.compile(r"(Authorization\s*:\s*)(?:Bot\s+)?[^\s\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(?:MT|MN|MQ|OD|OT)[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{20,}\b"), "[REDACTED_DISCORD_TOKEN]"),
)


def sanitize_debug_text(text: str) -> str:
    """Redact credentials, passwords, Discord webhooks, and tokens before exporting debug files."""
    out = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def export_debug_bundle(
    base_dir: Path,
    *,
    frames: Sequence[tuple[str, bytes]] = (),
    diagnostics: dict[str, Any] | None = None,
    scene_summary: str = "",
    log_lines: int = 600,
) -> Path:
    """Export sanitized logs, runtime calibration diagnostics, and recent frames into a small ZIP."""
    root = Path(base_dir)
    debug_dir = root / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = debug_dir / f"nshub_debug_{stamp}.zip"

    diag_payload = {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "diagnostics": dict(diagnostics or {}),
    }
    diag_txt = sanitize_debug_text(json.dumps(diag_payload, indent=2, ensure_ascii=False, default=str))

    log_path = debug_dir / "macro.log"
    tail_txt = "(debug/macro.log belum tersedia)"
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail_txt = sanitize_debug_text("\n".join(lines[-max(50, int(log_lines)) :]))

    shadow_latest = debug_dir / "shadow_teach" / "latest_session.json"

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diagnostics.json", diag_txt)
        zf.writestr("macro_log_tail.txt", tail_txt)
        if scene_summary:
            zf.writestr("scene_summary.txt", sanitize_debug_text(scene_summary))
        if shadow_latest.is_file():
            zf.writestr(
                "shadow_teach_latest.json",
                sanitize_debug_text(shadow_latest.read_text(encoding="utf-8", errors="replace")),
            )
        for idx, (fname, jpg_bytes) in enumerate(list(frames)[:5], start=1):
            if not jpg_bytes:
                continue
            safe_name = f"frame_{idx:02d}_{Path(fname).name}" if fname else f"frame_{idx:02d}.jpg"
            zf.writestr(safe_name, jpg_bytes)

    return zip_path


def render_calibration_overlay(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int] | None,
    *,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw a clear calibration check overlay onto a live game capture for instant PC verification."""
    canvas = frame_bgr.copy()
    fh, fw = canvas.shape[:2]
    rect = stage_rect if stage_rect is not None else (0, 0, fw, fh)
    rx, ry, rw, rh = (int(rect[0]), int(rect[1]), max(1, int(rect[2])), max(1, int(rect[3])))

    is_healthy = rw >= 600 and rh >= 400 and rx >= 0 and ry >= 0 and (rx + rw) <= fw + 4 and (ry + rh) <= fh + 4
    color = (40, 220, 90) if is_healthy else (40, 140, 255)
    verdict = "KALIBRASI PRESISI" if is_healthy else "PERLU KLIK FIT BROWSER"

    x2 = min(fw - 1, rx + rw - 1)
    y2 = min(fh - 1, ry + rh - 1)
    cv2.rectangle(canvas, (max(0, rx), max(0, ry)), (x2, y2), color, 3)

    for cx, cy in ((max(0, rx), max(0, ry)), (x2, max(0, ry)), (max(0, rx), y2), (x2, y2)):
        cv2.circle(canvas, (cx, cy), 8, (0, 255, 255), -1)

    diag = diagnostics or {}
    vp = diag.get("viewport")
    scroll = diag.get("crop_scroll")
    sx = diag.get("scale_x", 1.0)
    bar_txt = f"{verdict} | Frame {fw}x{fh} | Stage ({rx},{ry}) {rw}x{rh} | VP={vp} | Scroll={scroll} | Scale={sx}"
    cv2.rectangle(canvas, (0, 0), (fw, 34), (15, 23, 42), -1)
    cv2.putText(canvas, bar_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return canvas
