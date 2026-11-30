"""Non-blocking Discord Webhook notifier with optional JPEG screenshot attachment."""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
import uuid
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("ninjasaga_boss_macro")


def _encode_jpeg(frame_bgr: np.ndarray | None, max_width: int = 900) -> bytes | None:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    img = frame_bgr
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return bytes(buf) if ok else None


def _build_multipart(payload: dict[str, Any], image_bytes: bytes | None) -> tuple[bytes, str]:
    boundary = f"----AgyBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []

    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="payload_json"\r\n'
            f"Content-Type: application/json\r\n\r\n"
            f"{json.dumps(payload, ensure_ascii=False)}\r\n"
        ).encode("utf-8")
    )

    if image_bytes is not None:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="screenshot.jpg"\r\n'
                f"Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8")
            + image_bytes
            + b"\r\n"
        )

    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def send_discord_webhook(
    webhook_url: str,
    *,
    title: str,
    description: str,
    color: int = 0xF59E0B,
    frame_bgr: np.ndarray | None = None,
    timeout: float = 10.0,
) -> bool:
    """Send a Discord webhook notification (synchronously). Returns True on HTTP 2xx."""
    url = (webhook_url or "").strip()
    if not url:
        return False
    embed: dict[str, Any] = {
        "title": title,
        "description": description,
        "color": color,
    }
    img_bytes = _encode_jpeg(frame_bgr)
    if img_bytes is not None:
        embed["image"] = {"url": "attachment://screenshot.jpg"}

    payload: dict[str, Any] = {
        "username": "Ninja Saga Macro",
        "embeds": [embed],
    }

    try:
        if img_bytes is not None:
            body, content_type = _build_multipart(payload, img_bytes)
        else:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            content_type = "application/json"

        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": content_type,
                "User-Agent": "NinjaSagaSmartMacro/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except Exception as exc:
        logger.warning("Gagal kirim Discord webhook: %s", exc)
        return False


def send_discord_webhook_async(
    webhook_url: str,
    *,
    title: str,
    description: str,
    color: int = 0xF59E0B,
    frame_bgr: np.ndarray | None = None,
) -> None:
    """Fire-and-forget Discord webhook notification in a daemon thread."""
    if not (webhook_url or "").strip():
        return
    frame_copy = frame_bgr.copy() if frame_bgr is not None else None
    t = threading.Thread(
        target=send_discord_webhook,
        kwargs={
            "webhook_url": webhook_url,
            "title": title,
            "description": description,
            "color": color,
            "frame_bgr": frame_copy,
        },
        name="DiscordWebhookThread",
        daemon=True,
    )
    t.start()
