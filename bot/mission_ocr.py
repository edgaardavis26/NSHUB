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
import time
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


def _trim_preprocessed_for_fast_ocr(gray: np.ndarray, *, pad: int = 12, bg_val: int = 255) -> np.ndarray | None:
    """Tightly crop around foreground ink and cap oversized dimensions so WinRT OCR stays sub-50ms."""
    ys, xs = np.where(gray < 195)
    if len(xs) == 0 or len(ys) == 0:
        return None
    y0, y1 = max(0, int(ys.min()) - 2), min(gray.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(gray.shape[1], int(xs.max()) + 3)
    tight = gray[y0:y1, x0:x1]
    if tight.shape[0] < 6 or tight.shape[1] < 8:
        return None
    if tight.shape[1] > 680:
        scale = 680.0 / float(tight.shape[1])
        tight = cv2.resize(
            tight,
            (680, max(8, int(round(tight.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.copyMakeBorder(tight, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg_val)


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
        return _trim_preprocessed_for_fast_ocr(clean, pad=14, bg_val=255)

    dark_frac = float((hsv_small[:, :, 2] <= 115).mean())
    if white_frac > 0.55 and dark_frac >= 0.015:
        big = cv2.resize(crop_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        return _trim_preprocessed_for_fast_ocr(gray, pad=14, bg_val=255)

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
    return _trim_preprocessed_for_fast_ocr(big, pad=14, bg_val=240)


def preprocess_gold_banner_crop(crop_bgr: np.ndarray | None) -> np.ndarray | None:
    """Extract orange-gold Ninja Saga banner headers (e.g. 'Mission Success!') into dark-on-light OCR grayscale."""
    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 60:
        return None
    hsv_small = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    gold_small = (hsv_small[:, :, 2] >= 160) & (hsv_small[:, :, 0] >= 12) & (hsv_small[:, :, 0] <= 38) & (hsv_small[:, :, 1] >= 90)
    if float(gold_small.mean()) < 0.012:
        return None
    up = cv2.resize(crop_bgr, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] >= 160) & (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 90)).astype(np.uint8) * 255
    gray = np.where(mask > 0, 20, 240).astype(np.uint8)
    return _trim_preprocessed_for_fast_ocr(gray, pad=14, bg_val=240)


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
            ok, buf = cv2.imencode(".png", pre, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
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


_UI_OCR_CACHE_LOCK = threading.Lock()
_UI_OCR_CACHE: dict[str, tuple[float, np.ndarray, object]] = {}


def _ui_ocr_thumb(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return cv2.resize(gray, (24, 16), interpolation=cv2.INTER_AREA)


def _get_cached_ui_ocr(key: str, roi: np.ndarray, ttl: float = 3.5) -> tuple[bool, object]:
    thumb = _ui_ocr_thumb(roi)
    now = time.monotonic()
    with _UI_OCR_CACHE_LOCK:
        entry = _UI_OCR_CACHE.get(key)
        if entry is not None:
            ts, prev_thumb, val = entry
            if (now - ts) <= ttl and prev_thumb.shape == thumb.shape:
                diff = float(np.mean(np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16))))
                if diff < 2.5:
                    return True, val
    return False, thumb


def _put_cached_ui_ocr(key: str, thumb: np.ndarray, val: object) -> None:
    with _UI_OCR_CACHE_LOCK:
        _UI_OCR_CACHE[key] = (time.monotonic(), thumb, val)


def detect_select_character_banner_ocr(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, int, int] | None:
    """Locate 'Select Character' banner box via WinRT OCR when Ruffle/PPAPI fonts differ."""
    if frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    sx0, sy0, sw, sh = (int(v) for v in stage_rect)
    if sw < 320 or sh < 240:
        return None
    sc = max(0.55, min(2.2, float(sw) / 960.0))
    rx0 = max(0, sx0 + int(round(sw * 0.08)))
    rx1 = min(fw, sx0 + int(round(sw * 0.56)))
    ry0 = max(0, sy0 + int(round(sh * 0.10)))
    ry1 = min(fh, sy0 + int(round(sh * 0.25)))
    if (rx1 - rx0) < 80 or (ry1 - ry0) < 20:
        return None

    roi = frame_bgr[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    cream_mask = (hsv[:, :, 1] >= 18) & (hsv[:, :, 1] <= 110) & (hsv[:, :, 2] >= 165)
    green_mask = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 82) & (hsv[:, :, 1] >= 75)
    if float(cream_mask.mean()) < 0.08 or float(green_mask.mean()) < 0.015:
        return None

    hit, cached = _get_cached_ui_ocr("select_char_banner", roi, ttl=1.5)
    if hit:
        box = cached
        if not isinstance(box, tuple):
            return None
        return (box[0] + offset_x, box[1] + offset_y, box[2], box[3])

    texts = ocr_title_crops_batch([roi], timeout=2.5)
    norm = re.sub(r"[^a-z]+", " ", (texts[0] if texts else "").lower()).strip()
    if "select" not in norm or ("char" not in norm and "character" not in norm):
        _put_cached_ui_ocr("select_char_banner", cached, None)
        return None

    local_box = (
        max(0, sx0 + int(round(92.0 * sc))),
        max(0, sy0 + int(round(108.0 * sc))),
        max(80, int(round(310.0 * sc))),
        max(20, int(round(52.0 * sc))),
    )
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cream_mask.astype(np.uint8) * 255)
    best_parch = None
    best_area = 0
    for idx in range(1, n_lbl):
        cx, cy, cw, ch, area = stats[idx]
        if cw >= int(round(140 * sc)) and ch >= int(round(18 * sc)) and area > best_area:
            best_area = int(area)
            best_parch = (rx0 + int(cx), ry0 + int(cy), int(cw), int(ch))
    if best_parch is not None:
        px, py, pw, ph = best_parch
        local_box = (
            max(0, px - int(round(10.0 * sc))),
            max(0, py - int(round(6.0 * sc))),
            max(80, int(round(310.0 * sc))),
            max(20, min(int(round(60.0 * sc)), ph + int(round(12.0 * sc)))),
        )
    _put_cached_ui_ocr("select_char_banner", cached, local_box)
    return (local_box[0] + offset_x, local_box[1] + offset_y, local_box[2], local_box[3])


def detect_character_play_button_ocr(
    frame_bgr: np.ndarray,
    header_box: tuple[int, int, int, int],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, int, int] | None:
    """Locate green 'Play' button below character slots via color contour + WinRT OCR."""
    if frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    hx = int(header_box[0]) - (offset_x if offset_x > 0 and header_box[0] >= offset_x else 0)
    hy = int(header_box[1]) - (offset_y if offset_y > 0 and header_box[1] >= offset_y else 0)
    sc = max(0.55, min(2.2, float(header_box[2]) / 310.0)) if header_box[2] >= 120 else 1.0

    rx0 = max(0, hx + int(round(520.0 * sc)))
    rx1 = min(fw, hx + int(round(860.0 * sc)))
    ry0 = max(0, hy + int(round(350.0 * sc)))
    ry1 = min(fh, hy + int(round(530.0 * sc)))
    if (rx1 - rx0) < 60 or (ry1 - ry0) < 24:
        return None

    roi = frame_bgr[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green_mask = ((hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 75)).astype(
        np.uint8
    ) * 255
    kernel = np.ones((3, 5), np.uint8)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(green_mask)

    cands: list[tuple[int, int, int, int]] = []
    for idx in range(1, n_lbl):
        cx, cy, cw, ch, area = stats[idx]
        if cw < int(round(75 * sc)) or ch < int(round(24 * sc)) or cw > int(round(165 * sc)):
            continue
        aspect = float(cw) / float(max(1, ch))
        if 2.0 <= aspect <= 4.5 and area >= int(cw * ch * 0.50):
            cands.append((rx0 + int(cx), ry0 + int(cy), int(cw), int(ch)))
    if not cands:
        return None

    cands.sort(key=lambda b: (b[1], b[0]), reverse=True)
    crops = [frame_bgr[b[1] : b[1] + b[3], b[0] : b[0] + b[2]] for b in cands[:3]]
    texts = ocr_title_crops_batch(crops, timeout=2.5)
    for box, txt in zip(cands[:3], texts):
        norm = re.sub(r"[^a-z]+", "", (txt or "").lower())
        if "play" in norm:
            return (box[0] + offset_x, box[1] + offset_y, box[2], box[3])
    return None


def detect_mission_room_grade_button_ocr(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int],
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, int, int] | None:
    """Locate 'Grade A Mission' scroll button in Mission Room via white-in-blue contour + WinRT OCR."""
    if frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    sx0, sy0, sw, sh = (int(v) for v in stage_rect)
    if sw < 320 or sh < 240:
        return None
    sc = max(0.55, min(2.2, float(sw) / 960.0))

    rx0 = max(0, sx0 + int(round(sw * 0.45)))
    rx1 = min(fw, sx0 + int(round(sw * 0.92)))
    ry0 = max(0, sy0 + int(round(sh * 0.24)))
    ry1 = min(fh, sy0 + int(round(sh * 0.60)))
    if (rx1 - rx0) < 120 or (ry1 - ry0) < 40:
        return None

    roi = frame_bgr[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Grade A scroll has strong blue ends/top around the white inner rectangle
    blue_px = float(((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 128) & (hsv[:, :, 1] >= 120)).mean())
    if blue_px < 0.025:
        return None

    hit, cached = _get_cached_ui_ocr("mission_grade_a", roi, ttl=1.2)
    if hit:
        box = cached
        if not isinstance(box, tuple):
            return None
        return (box[0] + offset_x, box[1] + offset_y, box[2], box[3])

    white_mask = ((hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 205)).astype(np.uint8) * 255
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(white_mask)
    cands: list[tuple[int, int, int, int]] = []
    for idx in range(1, n_lbl):
        cx, cy, cw, ch, area = stats[idx]
        if cw < int(round(130 * sc)) or ch < int(round(20 * sc)) or ch > int(round(62 * sc)):
            continue
        aspect = float(cw) / float(max(1, ch))
        if 4.0 <= aspect <= 12.0 and area >= int(cw * ch * 0.55):
            # Confirm surrounding pixels on left/right have blue scroll tint
            pad = max(6, int(round(10 * sc)))
            lx0 = max(0, int(cx) - pad)
            rx_end = min(roi.shape[1], int(cx + cw) + pad)
            strip_hsv = hsv[int(cy) : int(cy + ch), lx0:rx_end]
            has_blue = float(((strip_hsv[:, :, 0] >= 92) & (strip_hsv[:, :, 0] <= 128) & (strip_hsv[:, :, 1] >= 110)).mean())
            if has_blue >= 0.06:
                cands.append((rx0 + int(cx), ry0 + int(cy), int(cw), int(ch)))

    if not cands:
        _put_cached_ui_ocr("mission_grade_a", cached, None)
        return None

    cands.sort(key=lambda b: b[1])
    crops = [frame_bgr[b[1] : b[1] + b[3], b[0] : b[0] + b[2]] for b in cands[:3]]
    texts = ocr_dark_banner_crops_batch(crops, timeout=2.5)
    for (wx, wy, ww, wh), txt in zip(cands[:3], texts):
        norm = re.sub(r"[^a-z0-9]+", " ", (txt or "").lower()).strip()
        toks = set(norm.split())
        if "grade" in toks and "a" in toks and "b" not in toks and "c" not in toks:
            bx = max(0, wx - int(round(25.0 * sc)))
            by = max(0, wy - int(round(10.0 * sc)))
            bw = min(fw - bx, ww + int(round(50.0 * sc)))
            bh = min(fh - by, wh + int(round(20.0 * sc)))
            local_box = (bx, by, bw, bh)
            _put_cached_ui_ocr("mission_grade_a", cached, local_box)
            return (bx + offset_x, by + offset_y, bw, bh)

    _put_cached_ui_ocr("mission_grade_a", cached, None)
    return None


def detect_token_confirm_popup_ocr(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int],
) -> bool:
    """Detect 'Are you sure to use 30 Token to fill full heart?' popup via WinRT OCR."""
    if frame_bgr.ndim != 3:
        return False
    fh, fw = frame_bgr.shape[:2]
    sx0, sy0, sw, sh = (int(v) for v in stage_rect)
    if sw < 320 or sh < 240:
        return False
    rx0 = max(0, sx0 + int(round(sw * 0.18)))
    rx1 = min(fw, sx0 + int(round(sw * 0.82)))
    ry0 = max(0, sy0 + int(round(sh * 0.30)))
    ry1 = min(fh, sy0 + int(round(sh * 0.56)))
    if (rx1 - rx0) < 120 or (ry1 - ry0) < 30:
        return False
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Dark brown popup panel with bright white text
    dark_brown = float(((hsv[:, :, 2] <= 115) & (hsv[:, :, 1] >= 40)).mean())
    bright_txt = float(((hsv[:, :, 2] >= 210) & (hsv[:, :, 1] <= 45)).mean())
    if dark_brown < 0.25 or bright_txt < 0.015:
        return False
    hit, cached = _get_cached_ui_ocr("token_confirm", roi, ttl=1.2)
    if hit:
        return bool(cached)
    texts = ocr_title_crops_batch([roi], timeout=2.5)
    norm = re.sub(r"[^a-z0-9]+", " ", (texts[0] if texts else "").lower()).strip()
    ok = ("30" in norm and "token" in norm) and ("heart" in norm or "fill" in norm)
    _put_cached_ui_ocr("token_confirm", cached, ok)
    return ok


def detect_cannot_recruit_popup_ocr(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int],
) -> bool:
    """Detect 'You cannot recruit new teammate while you are in team...' modal via Smart WinRT OCR."""
    if frame_bgr.ndim != 3:
        return False
    fh, fw = frame_bgr.shape[:2]
    sx0, sy0, sw, sh = (int(v) for v in stage_rect)
    if sw < 320 or sh < 240:
        return False
    rx0 = max(0, sx0 + int(round(sw * 0.14)))
    rx1 = min(fw, sx0 + int(round(sw * 0.86)))
    ry0 = max(0, sy0 + int(round(sh * 0.16)))
    ry1 = min(fh, sy0 + int(round(sh * 0.46)))
    if (rx1 - rx0) < 140 or (ry1 - ry0) < 35:
        return False
    roi = frame_bgr[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Brown wood panel with white bold notice text
    brown_bg = float(((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] <= 155)).mean())
    bright_txt = float(((hsv[:, :, 2] >= 195) & (hsv[:, :, 1] <= 55)).mean())
    if brown_bg < 0.30 or bright_txt < 0.015:
        return False
    hit, cached = _get_cached_ui_ocr("cannot_recruit", roi, ttl=3.5)
    if hit:
        return bool(cached)
    texts = ocr_title_crops_batch([roi], timeout=2.5)
    norm = re.sub(r"[^a-z0-9]+", " ", (texts[0] if texts else "").lower()).strip()
    ok = ("cannot" in norm and "recruit" in norm) or ("in team with" in norm) or ("new teammate" in norm)
    _put_cached_ui_ocr("cannot_recruit", cached, ok)
    return ok


def detect_mission_success_ocr(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int],
) -> bool:
    """Detect 'Mission Success!' / 'Share with Teammates!' post-mission screen via Smart WinRT OCR."""
    if frame_bgr.ndim != 3:
        return False
    fh, fw = frame_bgr.shape[:2]
    sx0, sy0, sw, sh = (int(v) for v in stage_rect)
    if sw < 320 or sh < 240:
        return False

    # Fast pre-checks: top white mission-success backdrop + bottom brown Share with Teammates panel
    tx0 = max(0, sx0 + int(round(sw * 0.18)))
    tx1 = min(fw, sx0 + int(round(sw * 0.82)))
    ty0 = max(0, sy0 + int(round(sh * 0.03)))
    ty1 = min(fh, sy0 + int(round(sh * 0.24)))

    bx0 = max(0, sx0 + int(round(sw * 0.14)))
    bx1 = min(fw, sx0 + int(round(sw * 0.86)))
    by0 = max(0, sy0 + int(round(sh * 0.56)))
    by1 = min(fh, sy0 + int(round(sh * 0.90)))
    if (tx1 - tx0) < 120 or (ty1 - ty0) < 30 or (bx1 - bx0) < 120 or (by1 - by0) < 40:
        return False

    top_roi = frame_bgr[ty0:ty1, tx0:tx1]
    bot_roi = frame_bgr[by0:by1, bx0:bx1]

    top_hsv = cv2.cvtColor(top_roi, cv2.COLOR_BGR2HSV)
    top_white = float(((top_hsv[:, :, 1] <= 35) & (top_hsv[:, :, 2] >= 225)).mean())
    top_gold = float(
        ((top_hsv[:, :, 0] >= 12) & (top_hsv[:, :, 0] <= 38) & (top_hsv[:, :, 1] >= 90) & (top_hsv[:, :, 2] >= 160)).mean()
    )
    bot_hsv = cv2.cvtColor(bot_roi, cv2.COLOR_BGR2HSV)
    bot_brown = float(((bot_hsv[:, :, 0] <= 24) & (bot_hsv[:, :, 1] >= 35) & (bot_hsv[:, :, 2] <= 155)).mean())
    bot_white = float(((bot_hsv[:, :, 2] >= 195) & (bot_hsv[:, :, 1] <= 55)).mean())

    has_top_cue = top_white >= 0.30 and top_gold >= 0.015
    has_bot_cue = bot_brown >= 0.30 and bot_white >= 0.015
    if not (has_top_cue or has_bot_cue):
        return False

    cache_roi = top_roi if has_top_cue else bot_roi
    hit, cached = _get_cached_ui_ocr("mission_success", cache_roi, ttl=3.5)
    if hit:
        return bool(cached)

    ok = False
    if has_top_cue:
        top_texts = _GLOBAL_OCR_WORKER.recognize_batch(
            [top_roi],
            timeout=2.5,
            preprocess_fn=preprocess_gold_banner_crop,
        )
        t_norm = re.sub(r"[^a-z]+", " ", (top_texts[0] if top_texts else "").lower()).strip()
        if "mission" in t_norm and "success" in t_norm:
            ok = True
    if not ok and has_bot_cue:
        bot_texts = ocr_title_crops_batch([bot_roi], timeout=2.5)
        b_norm = re.sub(r"[^a-z]+", " ", (bot_texts[0] if bot_texts else "").lower()).strip()
        if (
            ("share" in b_norm and ("teammate" in b_norm or "wall" in b_norm or "friends" in b_norm))
            or ("completed" in b_norm and "mission" in b_norm)
        ):
            ok = True

    _put_cached_ui_ocr("mission_success", cached, ok)
    return ok


def detect_victory_modal_vision(
    frame_bgr: np.ndarray,
    stage_rect: tuple[int, int, int, int],
) -> bool:
    """Smart OCR + HSV detector for the centered battle 'Victory!' scroll modal (red header + taupe XP body)."""
    if frame_bgr.ndim != 3:
        return False
    fh, fw = frame_bgr.shape[:2]
    sx0, sy0, sw, sh = (int(v) for v in stage_rect)
    if sw < 320 or sh < 240:
        return False

    hx0 = max(0, sx0 + int(round(sw * 0.28)))
    hx1 = min(fw, sx0 + int(round(sw * 0.72)))
    hy0 = max(0, sy0 + int(round(sh * 0.09)))
    hy1 = min(fh, sy0 + int(round(sh * 0.31)))

    bx0 = max(0, sx0 + int(round(sw * 0.30)))
    bx1 = min(fw, sx0 + int(round(sw * 0.70)))
    by0 = max(0, sy0 + int(round(sh * 0.26)))
    by1 = min(fh, sy0 + int(round(sh * 0.85)))

    xx0 = max(0, sx0 + int(round(sw * 0.32)))
    xx1 = min(fw, sx0 + int(round(sw * 0.56)))
    xy0 = max(0, sy0 + int(round(sh * 0.24)))
    xy1 = min(fh, sy0 + int(round(sh * 0.56)))
    if (hx1 - hx0) < 100 or (hy1 - hy0) < 24 or (bx1 - bx0) < 100 or (by1 - by0) < 60:
        return False

    hdr = frame_bgr[hy0:hy1, hx0:hx1]
    hdr_hsv = cv2.cvtColor(hdr, cv2.COLOR_BGR2HSV)
    # Red scroll header + yellow-gold Victory! lettering
    red_hdr = float(
        (((hdr_hsv[:, :, 0] <= 10) | (hdr_hsv[:, :, 0] >= 170)) & (hdr_hsv[:, :, 1] >= 130) & (hdr_hsv[:, :, 2] >= 75)).mean()
    )
    gold_txt = float(
        ((hdr_hsv[:, :, 0] >= 15) & (hdr_hsv[:, :, 0] <= 38) & (hdr_hsv[:, :, 1] >= 110) & (hdr_hsv[:, :, 2] >= 140)).mean()
    )
    if red_hdr < 0.14 or gold_txt < 0.030:
        return False

    body = frame_bgr[by0:by1, bx0:bx1]
    body_hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    # Warm taupe/tan inner Victory panel (Saturation up to ~115 under JPEG/PPAPI Flash)
    taupe = float(
        (
            (body_hsv[:, :, 0] <= 24)
            & (body_hsv[:, :, 1] >= 10)
            & (body_hsv[:, :, 1] <= 120)
            & (body_hsv[:, :, 2] >= 75)
            & (body_hsv[:, :, 2] <= 190)
        ).mean()
    )
    if taupe < 0.35:
        return False

    xp_roi = frame_bgr[xy0:xy1, xx0:xx1]
    xp_hsv = cv2.cvtColor(xp_roi, cv2.COLOR_BGR2HSV)
    green_xp = float(
        ((xp_hsv[:, :, 0] >= 30) & (xp_hsv[:, :, 0] <= 85) & (xp_hsv[:, :, 1] >= 85) & (xp_hsv[:, :, 2] >= 110)).mean()
    )
    if green_xp < 0.008:
        return False

    hit, cached = _get_cached_ui_ocr("victory_modal", hdr, ttl=3.5)
    if hit:
        return bool(cached)

    texts = _GLOBAL_OCR_WORKER.recognize_batch(
        [hdr],
        timeout=2.0,
        preprocess_fn=preprocess_gold_banner_crop,
    )
    norm = re.sub(r"[^a-z]+", "", (texts[0] if texts else "").lower())
    if "victory" in norm:
        ok = True
    elif not norm and red_hdr >= 0.22 and gold_txt >= 0.05 and taupe >= 0.45 and green_xp >= 0.015:
        ok = True
    else:
        ok = False
    _put_cached_ui_ocr("victory_modal", cached, ok)
    return ok
