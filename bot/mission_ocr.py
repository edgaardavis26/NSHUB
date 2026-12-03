"""Pure-Windows WinRT OCR & fuzzy mission-title matching for dynamic Mission Room selection."""

from __future__ import annotations

import atexit
import base64
from difflib import SequenceMatcher
import queue
import re
import subprocess
import sys
import threading
from typing import Sequence

import cv2
import numpy as np

_GENERIC_TITLE_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "a",
        "an",
        "and",
        "from",
        "for",
        "tp",
        "scroll",
        "potion",
        "mission",
        "training",
        "special",
        "daily",
        "grade",
        "lv",
    }
)


def extract_clean_mission_title_name(label_or_name: str) -> str:
    """Strip catalog prefixes/suffixes like `[TP] Lv 40 · Another TP Scroll (Hal 2·B1)` -> `Another TP Scroll`."""
    txt = str(label_or_name or "").strip()
    if not txt:
        return ""
    txt = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", txt)
    txt = re.sub(r"^Lv\.?\s*\d+\s*(?:[·•:\-|]+\s*)?", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*\((?:Hal|Hal\.|Page|Row)[^)]*\)\s*$", "", txt, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", txt).strip()


def normalize_mission_title(text: str) -> str:
    """Normalize OCR or canonical mission titles while preserving token boundaries and folding OCR confusions."""
    s = str(text or "").strip().lower()
    if not s:
        return ""
    s = s.replace("’", "'").replace("‘", "'").replace("`", "'")
    s = re.sub(r"^lv\.?\s*\d+[\s·•:\-|]*", "", s)
    s = re.sub(r"\s*completed\s*:?\s*\d+\s*$", "", s)
    s = s.replace("'", "")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("0", "o").replace("1", "l").replace("rn", "m")
    return s


def _split_tokens(norm_title: str) -> list[str]:
    return [tok for tok in norm_title.split() if tok]


def _distinguishing_tokens_ok(obs_tokens: list[str], tgt_tokens: list[str]) -> bool:
    dist_tokens = [t for t in tgt_tokens if len(t) >= 3 and t not in _GENERIC_TITLE_TOKENS]
    if not dist_tokens:
        return True
    if not obs_tokens:
        return False
    obs_joined = "".join(obs_tokens)
    for dt in dist_tokens:
        best = max(SequenceMatcher(None, dt, ot).ratio() for ot in obs_tokens)
        if best < 0.72 and dt not in obs_joined:
            return False
    return True


def mission_title_similarity(observed: str, target: str) -> float:
    """Compute OCR-tolerant similarity in [0.0, 1.0] with distinguishing-token guard."""
    norm_obs = normalize_mission_title(observed)
    norm_tgt = normalize_mission_title(target)
    if len(norm_obs) < 3 or len(norm_tgt) < 3:
        return 0.0
    obs_tokens = _split_tokens(norm_obs)
    tgt_tokens = _split_tokens(norm_tgt)
    if not _distinguishing_tokens_ok(obs_tokens, tgt_tokens):
        return 0.0
    obs_joined = "".join(obs_tokens)
    tgt_joined = "".join(tgt_tokens)
    seq_ratio = max(
        SequenceMatcher(None, norm_obs, norm_tgt).ratio(),
        SequenceMatcher(None, obs_joined, tgt_joined).ratio(),
    )
    tok_cov = (
        sum(max(SequenceMatcher(None, tt, ot).ratio() for ot in obs_tokens) for tt in tgt_tokens)
        / float(len(tgt_tokens))
        if (obs_tokens and tgt_tokens)
        else 0.0
    )
    return max(seq_ratio, tok_cov)


def is_mission_title_match(observed: str, target: str) -> bool:
    """Return True if an OCR mission title confidently refers to `target`."""
    norm_obs = normalize_mission_title(observed)
    norm_tgt = normalize_mission_title(target)
    if len(norm_obs) < 3 or len(norm_tgt) < 3:
        return False
    obs_tokens = _split_tokens(norm_obs)
    tgt_tokens = _split_tokens(norm_tgt)
    if not _distinguishing_tokens_ok(obs_tokens, tgt_tokens):
        return False
    obs_joined = "".join(obs_tokens)
    tgt_joined = "".join(tgt_tokens)
    seq_ratio = max(
        SequenceMatcher(None, norm_obs, norm_tgt).ratio(),
        SequenceMatcher(None, obs_joined, tgt_joined).ratio(),
    )
    if seq_ratio >= 0.78:
        return True
    if obs_tokens and tgt_tokens:
        tok_cov = sum(max(SequenceMatcher(None, tt, ot).ratio() for ot in obs_tokens) for tt in tgt_tokens) / float(
            len(tgt_tokens)
        )
        if tok_cov >= 0.80:
            return True
    return False


def match_mission_row_by_title(
    row_texts: Sequence[str],
    target_title: str,
) -> tuple[int, float, str] | None:
    """Return `(row_index, similarity, raw_ocr_text)` for the best row matching `target_title`, or None."""
    clean_target = extract_clean_mission_title_name(target_title)
    if not clean_target:
        return None
    best_idx = -1
    best_score = 0.0
    best_txt = ""
    for idx, raw in enumerate(row_texts):
        txt = str(raw or "").strip()
        if not txt or not is_mission_title_match(txt, clean_target):
            continue
        sc = mission_title_similarity(txt, clean_target)
        if sc > best_score:
            best_score = sc
            best_idx = idx
            best_txt = txt
    if best_idx >= 0:
        return (best_idx, best_score, best_txt)
    return None


def preprocess_outlined_title_crop(crop_bgr: np.ndarray | None) -> np.ndarray | None:
    """Convert white-outlined or dark-on-light Ninja Saga title crops into crisp OCR-ready grayscale PNG arrays."""
    if crop_bgr is None or crop_bgr.ndim != 3:
        return None
    ch, cw = crop_bgr.shape[:2]
    if ch < 12 or cw < 40 or float(crop_bgr.std()) < 16.0:
        return None

    hsv_small = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    white_frac = float(((hsv_small[:, :, 2] >= 185) & (hsv_small[:, :, 1] <= 65)).mean())
    if 0.004 <= white_frac <= 0.55:
        big = cv2.resize(crop_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        white_txt = (hsv[:, :, 2] >= 185) & (hsv[:, :, 1] <= 65)
        clean = np.where(white_txt, 0, 255).astype(np.uint8)
        clean = cv2.GaussianBlur(clean, (3, 3), 0)
        return cv2.copyMakeBorder(clean, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)

    dark_frac = float((hsv_small[:, :, 2] <= 115).mean())
    if white_frac > 0.55 and dark_frac >= 0.015:
        big = cv2.resize(crop_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        return cv2.copyMakeBorder(gray, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)

    return None


def preprocess_dark_banner_crop(crop_bgr: np.ndarray | None) -> np.ndarray | None:
    """Upscale dark-on-tan/cream Ninjutsu banner text into a crisp grayscale WinRT OCR crop."""
    if crop_bgr is None or crop_bgr.ndim != 3:
        return None
    ch, cw = crop_bgr.shape[:2]
    if ch < 12 or cw < 30 or float(crop_bgr.std()) < 8.0:
        return None
    gray_small = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    # Require clear dark text ink against lighter background so solid synthetic rectangles skip OCR cleanly.
    if int(gray_small.min()) > 120 or float((gray_small < 100).mean()) < 0.008:
        return None
    big = cv2.resize(gray_small, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=240)


_PS_WINRT_WORKER_SCRIPT = r"""
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation*'
})[0]
function Await($op, $t) {
    $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op))
    $task.Wait()
    $task.Result
}
$eng = $null
try { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US')) } catch {}
if ($null -eq $eng) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if ($null -eq $eng) {
    $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($langs.Count -gt 0) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0]) }
}
Write-Output ("READY|" + ($null -ne $eng))
[Console]::Out.Flush()
if ($null -eq $eng) { exit 0 }

while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ($line -eq 'QUIT') { break }
    if ($line.StartsWith('BATCH_START')) { continue }
    if ($line -eq 'BATCH_END') {
        Write-Output 'BATCH_DONE'
        [Console]::Out.Flush()
        continue
    }
    if (-not $line.Contains('|')) { continue }
    $parts = $line.Split('|', 2)
    $idx = $parts[0]
    try {
        $bytes = [Convert]::FromBase64String($parts[1])
        $ms = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
        $dw = [Windows.Storage.Streams.DataWriter]::new($ms.GetOutputStreamAt(0))
        $dw.WriteBytes($bytes)
        $null = Await ($dw.StoreAsync()) ([UInt32])
        $dw.DetachStream() | Out-Null
        $dw.Dispose()
        $ms.Seek(0)
        $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ms)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $txt = ($res.Text -replace '[\r\n]+', ' ').Trim()
        Write-Output ($idx + '|' + $txt)
        [Console]::Out.Flush()
        $ms.Dispose()
    } catch {
        Write-Output ($idx + '|')
        [Console]::Out.Flush()
    }
}
"""


class _WinRtOcrWorker:
    """Lazy persistent PowerShell WinRT OCR worker reading base64 PNGs via InMemoryRandomAccessStream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._out_q: queue.Queue[str] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._ready = False

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._ready = False
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        while not self._out_q.empty():
            try:
                self._out_q.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    def _ensure_started_locked(self) -> bool:
        if sys.platform != "win32":
            return False
        if self._proc is not None and self._proc.poll() is None and self._ready:
            return True
        self._stop_locked()
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-Command", _PS_WINRT_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creation_flags,
            )
        except OSError:
            return False

        out_q: queue.Queue[str] = queue.Queue()

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for ln in proc.stdout:
                    out_q.put(ln.rstrip("\r\n"))
            except Exception:
                pass
            finally:
                out_q.put("__EOF__")

        reader = threading.Thread(target=_read_stdout, name="WinRtOcrReader", daemon=True)
        reader.start()
        self._proc = proc
        self._out_q = out_q
        self._reader = reader

        try:
            first = out_q.get(timeout=8.0)
        except queue.Empty:
            self._stop_locked()
            return False
        if first != "READY|True":
            self._stop_locked()
            return False
        self._ready = True
        return True

    def recognize_batch(
        self,
        crops: Sequence[np.ndarray | None],
        *,
        timeout: float = 5.0,
        preprocess_fn=preprocess_outlined_title_crop,
    ) -> list[str]:
        results = [""] * len(crops)
        encoded_items: list[tuple[int, str]] = []
        for idx, crop in enumerate(crops):
            pre = preprocess_fn(crop)
            if pre is None:
                continue
            ok, buf = cv2.imencode(".png", pre)
            if ok:
                encoded_items.append((idx, base64.b64encode(buf.tobytes()).decode("ascii")))
        if not encoded_items:
            return results

        with self._lock:
            if not self._ensure_started_locked():
                return results
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(f"BATCH_START {len(encoded_items)}\n")
                for idx, b64 in encoded_items:
                    self._proc.stdin.write(f"{idx}|{b64}\n")
                self._proc.stdin.write("BATCH_END\n")
                self._proc.stdin.flush()
            except OSError:
                self._stop_locked()
                return results

            import time

            deadline = time.monotonic() + max(0.5, float(timeout))
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._stop_locked()
                    break
                try:
                    ln = self._out_q.get(timeout=rem)
                except queue.Empty:
                    self._stop_locked()
                    break
                if ln == "BATCH_DONE":
                    break
                if ln == "__EOF__":
                    self._stop_locked()
                    break
                if "|" in ln:
                    idx_s, txt = ln.split("|", 1)
                    if idx_s.strip().isdigit():
                        pos = int(idx_s.strip())
                        if 0 <= pos < len(results):
                            results[pos] = txt.strip()
        return results


_GLOBAL_OCR_WORKER = _WinRtOcrWorker()
atexit.register(_GLOBAL_OCR_WORKER.close)


def ocr_title_crops_batch(crops: Sequence[np.ndarray | None], *, timeout: float = 5.0) -> list[str]:
    """Run batch Windows WinRT OCR over preprocessed title crops and return raw stripped strings."""
    if not crops:
        return []
    return _GLOBAL_OCR_WORKER.recognize_batch(crops, timeout=timeout)


def ocr_dark_banner_crops_batch(crops: Sequence[np.ndarray | None], *, timeout: float = 5.0) -> list[str]:
    """Run batch Windows WinRT OCR over dark-text-on-tan Ninjutsu banner crops."""
    if not crops:
        return []
    return _GLOBAL_OCR_WORKER.recognize_batch(
        crops,
        timeout=timeout,
        preprocess_fn=preprocess_dark_banner_crop,
    )


def compute_mission_list_row_title_boxes(
    frame_shape: tuple[int, ...],
    *,
    next_center: tuple[int, int] | None,
    grade_anchor_box: tuple[int, int, int, int] | None,
    scale: float,
    ox: int = 0,
    oy: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Return 3 frame-local `(x0, y0, x1, y1)` crops covering mission rows 1..3 in Mission Room."""
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    sc = max(0.45, float(scale))
    boxes: list[tuple[int, int, int, int]] = []
    for row_idx in range(3):
        if next_center is not None:
            lx = float(next_center[0] - ox) - 195.0 * sc
            ly = float(next_center[1] - oy) - (251.0 - row_idx * 89.0) * sc
        elif grade_anchor_box is not None:
            abx, aby, abw, abh = grade_anchor_box
            acx = float(abx - ox) + abw * 0.5
            acy = float(aby - oy) + abh * 0.5
            lx = acx - 110.0 * sc
            ly = acy + (-115.0 + row_idx * 89.0) * sc
        else:
            break
        x0 = max(0, min(fw - 1, int(round(lx - 235.0 * sc))))
        x1 = max(x0 + 1, min(fw, int(round(lx + 165.0 * sc))))
        y0 = max(0, min(fh - 1, int(round(ly - 36.0 * sc))))
        y1 = max(y0 + 1, min(fh, int(round(ly + 24.0 * sc))))
        boxes.append((x0, y0, x1, y1))
    return boxes


def compute_confirm_modal_title_box(
    ok_box: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    scale: float,
    *,
    ox: int = 0,
    oy: int = 0,
) -> tuple[int, int, int, int]:
    """Return frame-local `(x0, y0, x1, y1)` for the confirm-modal mission title bar."""
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    sc = max(0.45, float(scale))
    bx, by, bw, bh = ok_box
    ocx = float(bx - ox) + bw * 0.5
    ocy = float(by - oy) + bh * 0.5
    x0 = max(0, min(fw - 1, int(round(ocx - 420.0 * sc))))
    x1 = max(x0 + 1, min(fw, int(round(ocx - 50.0 * sc))))
    y0 = max(0, min(fh - 1, int(round(ocy - 264.0 * sc))))
    y1 = max(y0 + 1, min(fh, int(round(ocy - 222.0 * sc))))
    return (x0, y0, x1, y1)
