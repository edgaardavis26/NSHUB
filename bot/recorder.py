"""Mouse movement & click recorder that also learns pre-click UI thumbnails."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from bot.config import GameRegion
from bot.dpi import (
    VK_F8,
    VK_F9,
    VK_LBUTTON,
    get_cursor_pos,
    is_emergency_stop_triggered,
    is_key_pressed,
)
from bot.runner import InputBackend, ScreenBackend

logger = logging.getLogger("ninjasaga_boss_macro")


@dataclass
class RecordedEvent:
    """Single recorded mouse move or click with timing and optional pre-click crop."""

    kind: str  # "move" or "click"
    x: int
    y: int
    delay: float
    crop_file: str | None = None


@dataclass
class RecordedMacro:
    """Complete recorded mouse trajectory and click sequence."""

    name: str
    created_at: str
    game_region: dict[str, int] | None = None
    events: list[RecordedEvent] = field(default_factory=list)

    def save(self, path: Path) -> None:
        payload = {
            "name": self.name,
            "created_at": self.created_at,
            "game_region": self.game_region,
            "events": [asdict(ev) for ev in self.events],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RecordedMacro":
        raw = json.loads(path.read_text(encoding="utf-8"))
        events = [
            RecordedEvent(
                kind=str(item["kind"]),
                x=int(item["x"]),
                y=int(item["y"]),
                delay=float(item["delay"]),
                crop_file=item.get("crop_file"),
            )
            for item in raw.get("events", [])
        ]
        return cls(
            name=str(raw.get("name", "recorded_macro")),
            created_at=str(raw.get("created_at", "")),
            game_region=raw.get("game_region"),
            events=events,
        )

    @property
    def click_events(self) -> list[RecordedEvent]:
        return [ev for ev in self.events if ev.kind == "click"]


class MouseMacroRecorder:
    """Records mouse movements & clicks while capturing clean pre-click UI crops."""

    def __init__(
        self,
        screen: ScreenBackend,
        recordings_dir: Path,
        *,
        game_region: GameRegion | None = None,
        crop_size: int = 68,
        sample_interval: float = 0.03,
        move_sample_min_distance: int = 12,
        move_sample_min_interval: float = 0.06,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        cursor_pos_fn: Callable[[], tuple[int, int] | None] = get_cursor_pos,
        key_pressed_fn: Callable[[int], bool] = is_key_pressed,
    ) -> None:
        self.screen = screen
        self.recordings_dir = recordings_dir
        self.game_region = game_region
        self.crop_size = max(24, int(crop_size))
        self.sample_interval = sample_interval
        self.move_sample_min_distance = move_sample_min_distance
        self.move_sample_min_interval = move_sample_min_interval
        self.clock = clock
        self.sleep_fn = sleep_fn
        self.cursor_pos_fn = cursor_pos_fn
        self.key_pressed_fn = key_pressed_fn

    def _crop_around(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        cx: int,
        cy: int,
        filename: str,
    ) -> str | None:
        lx = cx - ox
        ly = cy - oy
        fh, fw = frame.shape[:2]
        if lx < 0 or ly < 0 or lx >= fw or ly >= fh:
            return None
        half = self.crop_size // 2
        x1 = max(0, lx - half)
        y1 = max(0, ly - half)
        x2 = min(fw, lx + half)
        y2 = min(fh, ly + half)
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            return None

        crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.recordings_dir / filename
        cv2.imwrite(str(out_path), crop)
        return filename

    def record(
        self,
        *,
        name: str = "turkey_boss_run",
        stop_event: threading.Event | None = None,
        max_seconds: float | None = None,
        on_click: Callable[[RecordedEvent, int], None] | None = None,
    ) -> RecordedMacro:
        """Record user mouse moves and clicks until F9/F8, stop_event, or max_seconds."""
        events: list[RecordedEvent] = []
        started_at = self.clock()
        last_event_at = started_at
        last_move_at = started_at
        last_move_pos: tuple[int, int] | None = None
        prev_lbutton = self.key_pressed_fn(VK_LBUTTON)
        click_count = 0

        # Keep one previous frame so crops come from just before the mouse-down event.
        prev_frame_bundle: tuple[np.ndarray, int, int] | None = None

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            now = self.clock()
            if max_seconds is not None and (now - started_at) >= max_seconds:
                break
            if (now - started_at) > 0.6 and (self.key_pressed_fn(VK_F9) or self.key_pressed_fn(VK_F8)):
                break

            frame, ox, oy = self.screen.grab(self.game_region)
            pos = self.cursor_pos_fn()
            lbutton = self.key_pressed_fn(VK_LBUTTON)

            if pos is not None:
                cx, cy = pos
                inside = self.game_region is None or self.game_region.contains(cx, cy)

                if lbutton and not prev_lbutton and inside:
                    click_count += 1
                    src_frame, src_ox, src_oy = prev_frame_bundle if prev_frame_bundle is not None else (frame, ox, oy)
                    crop_name = self._crop_around(
                        src_frame,
                        src_ox,
                        src_oy,
                        cx,
                        cy,
                        f"click_{click_count:02d}.png",
                    )
                    delay = round(max(0.0, now - last_event_at), 3)
                    ev = RecordedEvent(
                        kind="click",
                        x=cx,
                        y=cy,
                        delay=delay,
                        crop_file=crop_name,
                    )
                    events.append(ev)
                    last_event_at = now
                    last_move_pos = (cx, cy)
                    last_move_at = now
                    if on_click is not None:
                        on_click(ev, click_count)

                elif inside and (now - last_move_at) >= self.move_sample_min_interval:
                    if last_move_pos is None or (
                        abs(cx - last_move_pos[0]) + abs(cy - last_move_pos[1])
                    ) >= self.move_sample_min_distance:
                        delay = round(max(0.0, now - last_event_at), 3)
                        events.append(RecordedEvent(kind="move", x=cx, y=cy, delay=delay))
                        last_event_at = now
                        last_move_at = now
                        last_move_pos = (cx, cy)

            prev_lbutton = lbutton
            prev_frame_bundle = (frame, ox, oy)
            self.sleep_fn(self.sample_interval)

        return RecordedMacro(
            name=name,
            created_at=datetime.now().isoformat(timespec="seconds"),
            game_region=self.game_region.to_dict() if self.game_region else None,
            events=events,
        )


class MacroReplayer:
    """Replays a recorded mouse trajectory & click sequence with safety stops."""

    def __init__(
        self,
        inputs: InputBackend,
        *,
        emergency_stop_fn: Callable[[], bool] = is_emergency_stop_triggered,
    ) -> None:
        self.inputs = inputs
        self.emergency_stop_fn = emergency_stop_fn

    def replay(
        self,
        macro: RecordedMacro,
        *,
        runs: int = 1,
        speed: float = 1.0,
        between_runs_seconds: float = 1.5,
        stop_event: threading.Event | None = None,
    ) -> int:
        """Replay recorded macro up to `runs` times; returns completed loops."""
        speed = max(0.25, float(speed))
        completed = 0
        try:
            for run_idx in range(max(1, runs)):
                logger.info("Memutar rekaman '%s' (putaran %d/%d)...", macro.name, run_idx + 1, runs)
                for ev in macro.events:
                    if (stop_event and stop_event.is_set()) or self.emergency_stop_fn():
                        raise KeyboardInterrupt("Dihentikan oleh pengguna")
                    if ev.delay > 0:
                        self.inputs.sleep(ev.delay / speed)
                    if ev.kind == "move":
                        self.inputs.move(ev.x, ev.y, duration=0.0)
                    elif ev.kind == "click":
                        self.inputs.click(ev.x, ev.y)
                completed += 1
                if run_idx + 1 < runs and between_runs_seconds > 0:
                    self.inputs.sleep(between_runs_seconds)
        except KeyboardInterrupt:
            logger.info("Replay rekaman dihentikan oleh pengguna.")
        return completed
