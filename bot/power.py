"""Safe Windows PC shutdown scheduling and cancellation helpers."""

from __future__ import annotations

import logging
import subprocess
import sys

logger = logging.getLogger("ninjasaga_boss_macro")


def schedule_pc_shutdown(delay_seconds: int = 60, reason: str = "") -> bool:
    """Schedule a Windows shutdown after `delay_seconds` so the user can abort if needed."""
    if sys.platform != "win32":
        logger.warning("Auto-Shutdown hanya didukung di Windows (platform=%s).", sys.platform)
        return False

    secs = max(10, int(delay_seconds))
    msg = (
        f"Ninja Saga Macro selesai ({reason}). PC akan mati dalam {secs} detik. "
        "Klik BATAL SHUTDOWN atau jalankan 'shutdown /a' untuk membatalkan."
        if reason
        else f"Ninja Saga Macro selesai. PC akan mati dalam {secs} detik."
    )
    try:
        proc = subprocess.run(
            ["shutdown", "/s", "/t", str(secs), "/c", msg],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            logger.warning("Auto-Shutdown dijadwalkan dalam %d detik (alasan: %s).", secs, reason or "target tercapai")
            return True
        logger.warning("Gagal menjadwalkan shutdown (code=%s): %s", proc.returncode, proc.stderr or proc.stdout)
        return False
    except Exception as exc:
        logger.warning("Error menjadwalkan shutdown PC: %s", exc)
        return False


def abort_pc_shutdown() -> bool:
    """Abort a pending scheduled Windows shutdown."""
    if sys.platform != "win32":
        return False
    try:
        proc = subprocess.run(
            ["shutdown", "/a"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            logger.info("Auto-Shutdown PC berhasil dibatalkan ('shutdown /a').")
            return True
        logger.warning("Gagal membatalkan shutdown (code=%s): %s", proc.returncode, proc.stderr or proc.stdout)
        return False
    except Exception as exc:
        logger.warning("Error membatalkan shutdown PC: %s", exc)
        return False
