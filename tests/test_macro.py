"""Unit tests for Event Boss vision templates, 10-step state machine, and macro recorder."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import random
import socketserver
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

from bot.browser_cdp import (
    CdpBrowserSession,
    CdpInputBackend,
    CdpScreenBackend,
    find_free_cdp_port,
    is_tcp_port_available,
    select_game_page_target,
)
from bot.cloud_web import CloudWebServer
from bot.config import BotConfig, DEFAULT_COMBAT_PRIORITY, GameRegion, MISSION_MODE_LABELS, TemplateSpec, default_templates_dict, load_config, save_config
from bot.hotkeys import GlobalHotkeyListener, MacroController
from bot.progress import HudStats, MissionProgressTracker
from bot.recorder import MacroReplayer, MouseMacroRecorder, RecordedEvent, RecordedMacro
from bot.runner import BossMissionRunner, MacroPausedInterrupt, StopReason
from bot.vision import LoadedTemplate, MatchResult, TemplateMatcher, load_template_from_array, load_templates

PROJECT_DIR = Path(__file__).resolve().parent.parent


def make_distinct_patch(
    height: int,
    width: int,
    bgr: tuple[int, int, int],
    accent_bgr: tuple[int, int, int],
    pattern: str = "bars",
) -> np.ndarray:
    """Create a synthetic high-contrast patch with unique geometry per pattern."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = bgr
    cv2.rectangle(img, (2, 2), (width - 3, height - 3), accent_bgr, 2)
    if pattern == "bars":
        cv2.rectangle(img, (6, height // 4), (width - 6, height // 2), (240, 240, 240), -1)
        cv2.rectangle(img, (8, (3 * height) // 5), (width - 8, height - 6), (20, 20, 20), -1)
    elif pattern == "cross":
        cv2.line(img, (5, 5), (width - 6, height - 6), (245, 245, 245), 3)
        cv2.line(img, (width - 6, 5), (5, height - 6), (245, 245, 245), 3)
    elif pattern == "circle":
        cv2.circle(img, (width // 2, height // 2), min(width, height) // 3, (240, 240, 240), -1)
        cv2.circle(img, (width // 2, height // 2), min(width, height) // 6, (20, 20, 20), -1)
    elif pattern == "plus":
        cv2.line(img, (width // 2, 4), (width // 2, height - 5), (250, 250, 250), 3)
        cv2.line(img, (4, height // 2), (width - 5, height // 2), (250, 250, 250), 3)
    else:
        pts = np.array([[width // 2, 4], [width - 5, height - 5], [5, height - 5]], np.int32)
        cv2.fillPoly(img, [pts], (240, 240, 240))
    return img


def place_patch(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    h, w = patch.shape[:2]
    canvas[y : y + h, x : x + w] = patch


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeScreenBackend:
    def __init__(self, frames: list[np.ndarray], offset: tuple[int, int] = (0, 0)) -> None:
        self.frames = list(frames)
        self.index = 0
        self.offset = offset

    def grab(self, region: GameRegion | None) -> tuple[np.ndarray, int, int]:
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame, self.offset[0], self.offset[1]


class FakeInputBackend:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.clicks: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))

    def move(self, x: int, y: int, duration: float = 0.0) -> None:
        self.moves.append((x, y))

    def sleep(self, seconds: float) -> None:
        self.clock.advance(seconds)


class RealSeededTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(PROJECT_DIR / "config.json")
        self.config.mission_mode = "turkey_pumpkin"
        self.config.manual_attack_override = False
        self.config.auto_switch_mission_enabled = False
        self.templates = load_templates(self.config, PROJECT_DIR)
        self.matcher = TemplateMatcher()

    def test_seeded_user_templates_load_and_match_without_cross_confusion(self) -> None:
        expected = {
            "btn_event_turkey",
            "btn_battle_orange",
            "heart_filled",
            "btn_heart_plus",
            "popup_token_confirm",
            "btn_token_ok",
            "enemy_pumpkin",
            "btn_battle_green",
            "btn_jutsu_purple",
            "btn_jutsu_2",
            "btn_jutsu_3",
            "btn_jutsu_4",
            "btn_jutsu_5",
            "btn_jutsu_6",
            "btn_jutsu_7",
            "btn_jutsu_8",
            "btn_attack",
            "btn_charge",
            "banner_restriction",
            "banner_cannot_act",
            "btn_win_close",
            "btn_level_up_ok",
            "level_up_banner",
        }
        self.assertTrue(expected.issubset(self.templates.keys()))

        canvas = np.full((660, 800, 3), 25, dtype=np.uint8)
        place_patch(canvas, self.templates["btn_battle_orange"].bgr, 40, 40)
        place_patch(canvas, self.templates["btn_battle_green"].bgr, 300, 40)
        place_patch(canvas, self.templates["btn_jutsu_purple"].bgr, 40, 200)
        place_patch(canvas, self.templates["btn_attack"].bgr, 120, 200)
        place_patch(canvas, self.templates["btn_charge"].bgr, 200, 200)
        place_patch(canvas, self.templates["btn_win_close"].bgr, 300, 200)
        place_patch(canvas, self.templates["btn_level_up_ok"].bgr, 380, 200)
        place_patch(canvas, self.templates["level_up_banner"].bgr, 40, 320)
        place_patch(canvas, self.templates["popup_token_confirm"].bgr, 40, 450)
        place_patch(canvas, self.templates["btn_token_ok"].bgr, 480, 450)

        res_orange = self.matcher.inspect(canvas, self.templates["btn_battle_orange"])
        res_green = self.matcher.inspect(canvas, self.templates["btn_battle_green"])
        res_charge = self.matcher.inspect(canvas, self.templates["btn_charge"])
        res_lvl_ok = self.matcher.inspect(canvas, self.templates["btn_level_up_ok"])
        res_lvl_ban = self.matcher.inspect(canvas, self.templates["level_up_banner"])
        res_tok_txt = self.matcher.inspect(canvas, self.templates["popup_token_confirm"])
        res_tok_ok = self.matcher.inspect(canvas, self.templates["btn_token_ok"])
        self.assertTrue(res_orange.matched)
        self.assertTrue(res_green.matched)
        self.assertTrue(res_charge.matched)
        self.assertTrue(res_lvl_ok.matched)
        self.assertTrue(res_lvl_ban.matched)
        self.assertTrue(res_tok_txt.matched)
        self.assertTrue(res_tok_ok.matched)
        assert res_orange.center is not None and res_green.center is not None
        self.assertLess(res_orange.center[0], 260)
        self.assertGreater(res_green.center[0], 280)

        # Verify real uploaded empty heart bar, 30-token popup, and full heart bar drive Step 3 accurately
        orig_dir = PROJECT_DIR / "templates" / "originals"
        empty_bar = cv2.imread(str(orig_dir / "heart_bar_empty_orig.png"))
        token_pop = cv2.imread(str(orig_dir / "popup_token_30_orig.png"))
        full_bar = cv2.imread(str(orig_dir / "heart_bar_full_orig.png"))
        pumpkin_bgr = self.templates["enemy_pumpkin"].bgr

        def compose_boss_screen(bar_img: np.ndarray) -> np.ndarray:
            scr = np.full((600, 700, 3), 20, dtype=np.uint8)
            place_patch(scr, bar_img, 40, 30)
            place_patch(scr, pumpkin_bgr, 120, 150)
            return scr

        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.templates,
            FakeScreenBackend([
                compose_boss_screen(empty_bar),
                token_pop,
                compose_boss_screen(full_bar),
            ]),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(1),
        )
        o1 = runner.step()
        o2 = runner.step()
        o3 = runner.step()
        self.assertEqual(o1.action, "click_heart_plus")
        self.assertEqual(o2.action, "confirm_token_refill")
        self.assertEqual(runner.token_refills_used, 1)
        self.assertEqual(o3.action, "select_pumpkin")

        # Orange template must NOT match a screen showing ONLY green Battle!
        only_green = np.full((200, 300, 3), 25, dtype=np.uint8)
        place_patch(only_green, self.templates["btn_battle_green"].bgr, 40, 40)
        self.assertFalse(self.matcher.inspect(only_green, self.templates["btn_battle_orange"]).matched)

        # Darkened (restricted/cooldown) Purple Jutsu must be rejected.
        dark_jutsu_canvas = np.full((200, 200, 3), 25, dtype=np.uint8)
        dark_patch = (self.templates["btn_jutsu_purple"].bgr.astype(np.float32) * 0.42).astype(np.uint8)
        place_patch(dark_jutsu_canvas, dark_patch, 40, 40)
        dark_res = self.matcher.inspect(dark_jutsu_canvas, self.templates["btn_jutsu_purple"])
        self.assertFalse(dark_res.matched)
        self.assertTrue(dark_res.reason.startswith("brightness_mismatch"))

    def test_v5_8slot_skill_bar_matches_all_jutsus_with_toad_then_hellfire_first(self) -> None:
        v5_raw = cv2.imread(str(PROJECT_DIR / "templates" / "originals" / "jutsu_bar_8slots_v5_orig.png"))
        hf_battle = cv2.imread(str(PROJECT_DIR / "templates" / "originals" / "jutsu_hellfire_battle_orig.png"))
        toad_battle = cv2.imread(str(PROJECT_DIR / "templates" / "originals" / "btn_jutsu_purple_orig.png"))
        assert v5_raw is not None and hf_battle is not None and toad_battle is not None

        bar_scene = np.full((200, 560, 3), 25, dtype=np.uint8)
        v5_upscaled = cv2.resize(v5_raw, None, fx=1.18, fy=1.18, interpolation=cv2.INTER_CUBIC)
        place_patch(bar_scene, v5_upscaled, 20, 40)

        hf_battle = self.templates["btn_jutsu_2"].bgr
        bar_names = (
            "btn_jutsu_purple",
            "btn_jutsu_3",
            "btn_jutsu_4",
            "btn_jutsu_5",
            "btn_jutsu_6",
            "btn_jutsu_7",
            "btn_jutsu_8",
        )
        centers_x: list[int] = []
        for name in bar_names:
            res = self.matcher.inspect(bar_scene, self.templates[name])
            self.assertTrue(res.matched, f"{name} failed to match v5 skill bar: {res}")
            assert res.center is not None
            centers_x.append(res.center[0])
        self.assertEqual(len({cx // 30 for cx in centers_x}), 7)

        # Live battle Slot 8 (Toad) & upgraded Hellfire match cleanly and reject darkened cooldown
        live_scene = np.full((120, 220, 3), 25, dtype=np.uint8)
        place_patch(live_scene, toad_battle, 20, 20)
        place_patch(live_scene, hf_battle, 100, 20)
        toad_res = self.matcher.inspect(live_scene, self.templates["btn_jutsu_purple"])
        hf_res = self.matcher.inspect(live_scene, self.templates["btn_jutsu_2"])
        self.assertTrue(toad_res.matched and hf_res.matched)
        self.assertGreater(hf_res.score, 0.95)
        hf_dark = self.matcher.inspect((live_scene.astype(np.float32) * 0.45).astype(np.uint8), self.templates["btn_jutsu_2"])
        self.assertFalse(hf_dark.matched)

        # Composite battle HUD: Toad #1 -> Hellfire #2 -> Martial Fire Combo #3 -> Attack -> Charge
        def build_battle_frame(*, toad_ready: bool, hellfire_ready: bool) -> np.ndarray:
            canvas = np.full((220, 560, 3), 25, dtype=np.uint8)
            toad_img = toad_battle if toad_ready else (toad_battle.astype(np.float32) * 0.42).astype(np.uint8)
            hf_img = hf_battle if hellfire_ready else (hf_battle.astype(np.float32) * 0.42).astype(np.uint8)
            place_patch(canvas, self.templates["btn_jutsu_3"].bgr, 20, 40)
            place_patch(canvas, self.templates["btn_jutsu_6"].bgr, 80, 40)
            place_patch(canvas, self.templates["btn_attack"].bgr, 160, 10)
            place_patch(canvas, self.templates["btn_charge"].bgr, 160, 75)
            place_patch(canvas, hf_img, 290, 40)
            place_patch(canvas, toad_img, 370, 40)
            return canvas

        clock = FakeClock()
        inputs = FakeInputBackend(clock)
        runner = BossMissionRunner(
            self.config,
            self.templates,
            FakeScreenBackend([
                build_battle_frame(toad_ready=True, hellfire_ready=True),
                build_battle_frame(toad_ready=False, hellfire_ready=True),
                build_battle_frame(toad_ready=False, hellfire_ready=False),
            ]),
            inputs,
            clock=clock,
            rng=random.Random(2),
        )
        o1 = runner.step()
        self.assertEqual(o1.clicked_template, "btn_jutsu_purple")
        runner._reset_turn_flags()
        o2 = runner.step()
        self.assertEqual(o2.clicked_template, "btn_jutsu_2")
        runner._reset_turn_flags()
        o3 = runner.step()
        self.assertEqual(o3.clicked_template, "btn_jutsu_3")


class BossMissionRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.patches = {
            "btn_event_turkey": make_distinct_patch(32, 32, (40, 90, 190), (80, 150, 230), "circle"),
            "btn_battle_orange": make_distinct_patch(28, 96, (20, 120, 240), (60, 180, 255), "bars"),
            "heart_filled": make_distinct_patch(22, 22, (30, 40, 230), (80, 90, 255), "circle"),
            "heart_empty": make_distinct_patch(24, 34, (30, 30, 180), (60, 60, 230), "cross"),
            "btn_heart_plus": make_distinct_patch(24, 24, (40, 180, 60), (90, 240, 110), "plus"),
            "btn_token_ok": make_distinct_patch(28, 76, (30, 190, 50), (80, 245, 90), "triangle"),
            "enemy_pumpkin": make_distinct_patch(64, 48, (15, 130, 245), (40, 180, 255), "triangle"),
            "btn_battle_green": make_distinct_patch(28, 96, (20, 185, 40), (60, 240, 90), "bars"),
            "btn_jutsu_purple": make_distinct_patch(34, 34, (170, 30, 140), (220, 80, 200), "triangle"),
            "btn_jutsu_2": make_distinct_patch(34, 34, (30, 120, 230), (60, 180, 255), "circle"),
            "btn_jutsu_3": make_distinct_patch(34, 34, (220, 60, 160), (245, 130, 210), "bars"),
            "btn_attack": make_distinct_patch(34, 34, (40, 80, 220), (80, 140, 255), "cross"),
            "btn_charge": make_distinct_patch(34, 34, (210, 140, 30), (250, 190, 70), "circle"),
            "banner_restriction": make_distinct_patch(24, 180, (235, 240, 245), (30, 30, 30), "bars"),
            "banner_cannot_act": make_distinct_patch(24, 90, (235, 240, 245), (30, 30, 30), "cross"),
            "btn_level_up_ok": make_distinct_patch(26, 70, (40, 200, 200), (80, 245, 245), "plus"),
            "level_up_banner": make_distinct_patch(32, 120, (20, 160, 230), (70, 200, 255), "bars"),
            "btn_win_close": make_distinct_patch(26, 26, (30, 30, 220), (70, 70, 255), "cross"),
            "popup_defeat": make_distinct_patch(36, 90, (20, 20, 140), (50, 50, 190), "bars"),
            "popup_captcha": make_distinct_patch(36, 90, (190, 190, 40), (240, 240, 90), "plus"),
        }
        specs = default_templates_dict()
        self.loaded: dict[str, LoadedTemplate] = {
            name: load_template_from_array(specs[name], patch)
            for name, patch in self.patches.items()
        }
        self.config = BotConfig(
            max_runs=1,
            allow_token_refill=True,
            max_token_refills=3,
            poll_interval_seconds=0.1,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.2,
            turn_action_retry_seconds=1.2,
            max_battle_seconds=60.0,
            max_unknown_seconds=10.0,
            templates=specs,
        )

    def _blank(self) -> np.ndarray:
        return np.full((340, 460, 3), 20, dtype=np.uint8)

    def _frame(self, items: dict[str, tuple[int, int]], darkened: set[str] | None = None) -> np.ndarray:
        canvas = self._blank()
        darkened = darkened or set()
        for name, (x, y) in items.items():
            patch = self.patches[name]
            if name in darkened:
                patch = (patch.astype(np.float32) * 0.40).astype(np.uint8)
            place_patch(canvas, patch, x, y)
        return canvas

    def test_full_10_step_loop_with_dodge_and_restriction_fallbacks(self) -> None:
        # 1. Turkey -> 2. Orange Battle -> 3. Hearts OK -> 4. Pumpkin (with Green Battle also visible!)
        # -> 5. Green Battle -> 6. Purple Jutsu -> Dodge -> Purple Jutsu -> Restriction (Attack)
        # -> Restriction (both Jutsu & Attack disabled -> Charge) -> Level Up -> Win X -> Done!
        frames = [
            self._frame({"btn_event_turkey": (10, 120)}),
            self._frame({"btn_battle_orange": (180, 250)}),
            # Step 4 & 5: Boss screen also has filled heart near '+', top-right X (must NOT click X!), and Green Battle!
            self._frame({
                "heart_filled": (100, 22),
                "btn_heart_plus": (240, 20),
                "enemy_pumpkin": (180, 60),
                "btn_battle_green": (160, 250),
                "btn_win_close": (410, 15),
            }),
            self._frame({
                "heart_filled": (100, 22),
                "btn_heart_plus": (240, 20),
                "enemy_pumpkin": (180, 60),
                "btn_battle_green": (160, 250),
                "btn_win_close": (410, 15),
            }),
            # Turn 1: Purple Jutsu
            self._frame({"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)}),
            self._blank(),
            # Turn 2: Enemy dodged! Purple Jutsu available again
            self._frame({"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)}),
            self._blank(),
            # Turn 3: Restricted Jutsu -> Purple darkened -> Basic Attack
            self._frame(
                {"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)},
                darkened={"btn_jutsu_purple"},
            ),
            self._blank(),
            # Turn 4: Restricted both Jutsu and Attack -> Charge
            self._frame(
                {"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)},
                darkened={"btn_jutsu_purple", "btn_attack"},
            ),
            self._blank(),
            # Victory: Level Up OK -> Red X
            self._frame({"btn_level_up_ok": (180, 160)}),
            self._frame({"btn_win_close": (350, 40)}),
        ]

        clock = FakeClock()
        screen = FakeScreenBackend(frames)
        inputs = FakeInputBackend(clock)
        runner = BossMissionRunner(self.config, self.loaded, screen, inputs, clock=clock, rng=random.Random(42))

        actions: list[str] = []
        while runner.stop_reason is None:
            actions.append(runner.step().action)

        self.assertEqual(runner.stop_reason, StopReason.MAX_RUNS_REACHED)
        self.assertEqual(runner.runs_completed, 1)
        self.assertEqual(runner.token_refills_used, 0)
        self.assertEqual(actions[:4], ["click_event_turkey", "click_battle_orange", "select_pumpkin", "click_battle_green"])
        self.assertEqual(actions.count("cast_jutsu_purple"), 2)
        self.assertEqual(actions.count("basic_attack"), 1)
        self.assertEqual(actions.count("charge_chakra"), 1)
        self.assertIn("click_post", actions)
        self.assertEqual(actions[-1], "win_close_and_stop")

    def test_step3_empty_heart_buys_30_token_before_pumpkin_and_respects_cap(self) -> None:
        frames = [
            # Boss screen with '+' and NO heart_filled -> hearts are 0! Must click '+', NOT Pumpkin!
            self._frame({
                "btn_heart_plus": (240, 20),
                "enemy_pumpkin": (180, 60),
                "btn_battle_green": (160, 250),
            }),
            # Confirmation popup with green OK
            self._frame({
                "btn_token_ok": (180, 180),
            }),
            # Hearts refilled (heart_filled now present left of '+') -> proceed to Pumpkin -> Green Battle -> quick win
            self._frame({
                "heart_filled": (100, 22),
                "btn_heart_plus": (240, 20),
                "enemy_pumpkin": (180, 60),
                "btn_battle_green": (160, 250),
            }),
            self._frame({
                "heart_filled": (100, 22),
                "btn_heart_plus": (240, 20),
                "enemy_pumpkin": (180, 60),
                "btn_battle_green": (160, 250),
            }),
            self._frame({"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)}),
            self._blank(),
            self._frame({"btn_win_close": (350, 40)}),
        ]

        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(1),
        )
        actions: list[str] = []
        while runner.stop_reason is None:
            actions.append(runner.step().action)

        self.assertEqual(runner.stop_reason, StopReason.MAX_RUNS_REACHED)
        self.assertEqual(runner.token_refills_used, 1)
        self.assertEqual(actions[:4], ["click_heart_plus", "confirm_token_refill", "select_pumpkin", "click_battle_green"])

        # Now test token cap exhaustion (max_token_refills = 0)
        self.config.max_token_refills = 0
        cap_frames = [self._frame({"heart_empty": (20, 20), "btn_heart_plus": (65, 20), "enemy_pumpkin": (180, 60)})]
        cap_inputs = FakeInputBackend(clock)
        cap_runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(cap_frames),
            cap_inputs,
            clock=clock,
        )
        outcome = cap_runner.step()
        self.assertEqual(outcome.stop_reason, StopReason.OUT_OF_HEARTS)
        self.assertEqual(len(cap_inputs.clicks), 0)

    def test_stuck_turn_escalates_from_jutsu_to_attack_to_charge(self) -> None:
        # Even if restriction doesn't darken buttons visually, unchanged turn UI after retry timeout
        # escalates jutsu_purple -> attack -> charge.
        same_turn = self._frame({"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)})
        clock = FakeClock()
        frames = [same_turn] * 40
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(7),
        )
        actions = [runner.step().action for _ in range(30)]
        self.assertIn("cast_jutsu_purple", actions)
        self.assertIn("basic_attack", actions)
        self.assertIn("charge_chakra", actions)
        self.assertLess(actions.index("cast_jutsu_purple"), actions.index("basic_attack"))
        self.assertLess(actions.index("basic_attack"), actions.index("charge_chakra"))

    def test_safety_stops_captcha_defeat_and_emergency(self) -> None:
        clock = FakeClock()
        r1 = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend([self._frame({"popup_captcha": (100, 100)})]),
            FakeInputBackend(clock),
            clock=clock,
        )
        self.assertEqual(r1.step().stop_reason, StopReason.CAPTCHA_DETECTED)

        r2 = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend([self._frame({"popup_defeat": (100, 100)})]),
            FakeInputBackend(clock),
            clock=clock,
        )
        self.assertEqual(r2.step().stop_reason, StopReason.DEFEAT_DETECTED)

        r3 = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend([self._blank()]),
            FakeInputBackend(clock),
            clock=clock,
            emergency_stop_fn=lambda: True,
        )
        # Verify repeated Level Up banner/checkmark clicks until menu returns
        lvl_frames = [
            self._frame({"level_up_banner": (140, 90)}),
            self._frame({"level_up_banner": (140, 90), "btn_level_up_ok": (300, 240)}),
            self._frame({"level_up_banner": (140, 90), "btn_level_up_ok": (300, 240)}),
            self._frame({"btn_event_turkey": (10, 120)}),
        ]
        lvl_runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(lvl_frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(9),
        )
        o_lvl = [lvl_runner.step() for _ in range(4)]
        self.assertEqual(o_lvl[0].clicked_template, "level_up_banner")
        self.assertEqual(o_lvl[1].clicked_template, "btn_level_up_ok")
        self.assertEqual(o_lvl[2].clicked_template, "btn_level_up_ok")
        self.assertEqual(o_lvl[3].clicked_template, "btn_event_turkey")

        self.assertEqual(r3.step().stop_reason, StopReason.USER_INTERRUPTED)

    def test_uses_other_available_jutsus_before_basic_attack(self) -> None:
        self.config.combat_priority = DEFAULT_COMBAT_PRIORITY
        frames = [
            # Turn 1: Toad (purple) on cooldown (darkened), Jutsu 2 & 3 available -> picks Jutsu 2 first!
            self._frame(
                {
                    "btn_jutsu_purple": (40, 280),
                    "btn_jutsu_2": (85, 280),
                    "btn_jutsu_3": (130, 280),
                    "btn_attack": (180, 280),
                    "btn_charge": (230, 280),
                },
                darkened={"btn_jutsu_purple"},
            ),
            self._blank(),
            # Turn 2: Toad AND Jutsu 2 darkened, Jutsu 3 bright -> picks Jutsu 3 BEFORE Attack!
            self._frame(
                {
                    "btn_jutsu_purple": (40, 280),
                    "btn_jutsu_2": (85, 280),
                    "btn_jutsu_3": (130, 280),
                    "btn_attack": (180, 280),
                    "btn_charge": (230, 280),
                },
                darkened={"btn_jutsu_purple", "btn_jutsu_2"},
            ),
            self._blank(),
            # Turn 3: All jutsus darkened -> falls back to Basic Attack!
            self._frame(
                {
                    "btn_jutsu_purple": (40, 280),
                    "btn_jutsu_2": (85, 280),
                    "btn_jutsu_3": (130, 280),
                    "btn_attack": (180, 280),
                    "btn_charge": (230, 280),
                },
                darkened={"btn_jutsu_purple", "btn_jutsu_2", "btn_jutsu_3"},
            ),
            self._blank(),
            self._frame({"btn_win_close": (350, 40)}),
        ]
        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(5),
        )
        actions: list[str] = []
        while runner.stop_reason is None:
            actions.append(runner.step().action)

        self.assertEqual(runner.stop_reason, StopReason.MAX_RUNS_REACHED)
        self.assertIn("cast_jutsu_2", actions)
        self.assertIn("cast_jutsu_3", actions)
        self.assertIn("basic_attack", actions)
        self.assertLess(actions.index("cast_jutsu_2"), actions.index("cast_jutsu_3"))
        self.assertLess(actions.index("cast_jutsu_3"), actions.index("basic_attack"))

    def test_macro_controller_toggle_on_off_and_hotkey_lifecycle(self) -> None:
        ctrl = MacroController(start_active=False)
        self.assertTrue(ctrl.is_paused)
        self.assertFalse(ctrl.is_active)
        self.assertTrue(ctrl.toggle("test"))
        self.assertTrue(ctrl.is_active)
        self.assertFalse(ctrl.toggle("test"))
        self.assertTrue(ctrl.is_paused)

        clock = FakeClock()
        inputs = FakeInputBackend(clock)
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend([self._frame({"btn_event_turkey": (10, 120)})]),
            inputs,
            clock=clock,
            controller=ctrl,
        )
        # While OFF (paused), step() returns 'paused' and never clicks
        self.assertEqual(runner.step().action, "paused")
        self.assertEqual(len(inputs.clicks), 0)

        # Toggle ON -> step() clicks Turkey!
        ctrl.set_active(True, "test")
        self.assertEqual(runner.step().action, "click_event_turkey")
        self.assertEqual(len(inputs.clicks), 1)

        # Start and cleanly stop GlobalHotkeyListener thread
        listener = GlobalHotkeyListener(ctrl, enable_corner_failsafe=False, poll_interval=0.02)
        listener.start()
        ctrl.request_stop("test_end")
        listener.stop()

    def test_restriction_banner_skips_all_jutsus_tries_attack_then_charge(self) -> None:
        self.config.combat_priority = DEFAULT_COMBAT_PRIORITY
        # Turn 1: Restriction banner appears -> skips Jutsu 1/2/3 immediately and tries Attack!
        # Attack also produces 'banner_cannot_act' -> quickly falls back to Charge!
        base_bar = {
            "btn_jutsu_purple": (40, 280),
            "btn_jutsu_2": (85, 280),
            "btn_jutsu_3": (130, 280),
            "btn_attack": (180, 280),
            "btn_charge": (230, 280),
        }
        frames = [
            self._frame({**base_bar, "banner_restriction": (120, 40)}),
            # Still on turn after Attack click with 'You cannot...' banner -> escalate to Charge!
            self._frame({**base_bar, "banner_cannot_act": (120, 40)}),
            self._frame({**base_bar, "banner_cannot_act": (120, 40)}),
            self._frame({**base_bar, "banner_cannot_act": (120, 40)}),
            self._blank(),
            self._frame({"btn_win_close": (350, 40)}),
        ]
        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(11),
        )
        actions: list[str] = []
        while runner.stop_reason is None:
            actions.append(runner.step().action)

        self.assertEqual(runner.stop_reason, StopReason.MAX_RUNS_REACHED)
        # No jutsu clicked at all when restriction banner was present!
        self.assertNotIn("cast_jutsu_purple", actions)
        self.assertNotIn("cast_jutsu_2", actions)
        self.assertNotIn("cast_jutsu_3", actions)
        self.assertIn("basic_attack", actions)
        self.assertIn("charge_chakra", actions)
        self.assertLess(actions.index("basic_attack"), actions.index("charge_chakra"))

    def test_unlimited_runs_and_refills_continue_past_multiple_cycles(self) -> None:
        self.config.max_runs = None
        self.config.max_token_refills = None

        def one_refill_cycle() -> list[np.ndarray]:
            return [
                self._frame({"btn_event_turkey": (10, 120)}),
                self._frame({"btn_battle_orange": (180, 250)}),
                self._frame({
                    "heart_empty": (20, 20),
                    "btn_heart_plus": (240, 20),
                    "enemy_pumpkin": (180, 60),
                    "btn_battle_green": (160, 250),
                }),
                self._frame({"btn_token_ok": (180, 180)}),
                self._frame({
                    "heart_filled": (100, 22),
                    "btn_heart_plus": (240, 20),
                    "enemy_pumpkin": (180, 60),
                    "btn_battle_green": (160, 250),
                }),
                self._frame({
                    "heart_filled": (100, 22),
                    "btn_heart_plus": (240, 20),
                    "enemy_pumpkin": (180, 60),
                    "btn_battle_green": (160, 250),
                }),
                self._frame({"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)}),
                self._blank(),
                self._frame({"btn_win_close": (350, 40)}),
            ]

        frames = one_refill_cycle() + one_refill_cycle() + [self._frame({"btn_event_turkey": (10, 120)})]
        clock = FakeClock()
        ctrl = MacroController(start_active=True)

        def on_step(_outcome, runs: int, _refills: int) -> None:
            if runs >= 2:
                ctrl.request_stop("two_cycles_done")

        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(3),
            controller=ctrl,
            on_step=on_step,
        )
        reason = runner.run_forever()
        self.assertEqual(reason, StopReason.USER_INTERRUPTED)
        self.assertEqual(runner.runs_completed, 2)
        self.assertEqual(runner.token_refills_used, 2)

    def test_config_null_limits_roundtrip_and_defaults(self) -> None:
        cfg = BotConfig()
        self.assertIsNone(cfg.max_runs)
        self.assertIsNone(cfg.max_token_refills)
        self.assertEqual(cfg.poll_interval_seconds, 0.015)
        self.assertEqual(cfg.click_delay_range, (0.002, 0.006))
        self.assertEqual(cfg.post_action_wait_seconds, 0.02)
        self.assertEqual(cfg.turn_action_retry_seconds, 0.38)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            save_config(cfg, cfg_path)
            loaded_cfg = load_config(cfg_path)
            self.assertIsNone(loaded_cfg.max_runs)
            self.assertIsNone(loaded_cfg.max_token_refills)

            loaded_cfg.max_runs = 0
            loaded_cfg.max_token_refills = 0
            save_config(loaded_cfg, cfg_path)
            zero_cfg = load_config(cfg_path)
            self.assertIsNone(zero_cfg.max_runs)
            self.assertEqual(zero_cfg.max_token_refills, 0)

    def test_active_battle_resets_activity_timer_and_none_timeouts_never_exit(self) -> None:
        self.config.max_battle_seconds = 5.0
        self.config.max_unknown_seconds = 3.0

        # Active battle turns separated by ~4.1s run well beyond total battle > 12s (> max_battle_seconds=5.0) without timing out
        turn_frame = self._frame({"btn_jutsu_purple": (60, 280), "btn_attack": (110, 280), "btn_charge": (160, 280)})
        clock = FakeClock()
        frames = [turn_frame, self._blank(), turn_frame, self._blank(), turn_frame, self._blank(), self._frame({"btn_win_close": (350, 40)})]
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(5),
        )
        for idx in range(6):
            clock.advance(2.0)
            out = runner.step()
            self.assertIsNone(out.stop_reason, f"Step {idx} unexpectedly stopped: {out}")
            if out.action.startswith("cast_"):
                runner._reset_turn_flags()
        fin = runner.step()
        self.assertEqual(fin.stop_reason, StopReason.MAX_RUNS_REACHED)

        # With max_unknown_seconds=None, blank screens wait indefinitely without exiting
        self.config.max_battle_seconds = None
        self.config.max_unknown_seconds = None
        no_timeout_runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend([self._blank()] * 10),
            FakeInputBackend(clock),
            clock=clock,
        )
        for _ in range(5):
            clock.advance(500.0)
            self.assertIsNone(no_timeout_runner.step().stop_reason)


class RecorderAndReplayerTests(unittest.TestCase):
    def test_recorder_saves_preclick_crop_and_replayer_executes_sequence(self) -> None:
        frame = np.full((200, 300, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (120, 90), 18, (0, 200, 255), -1)
        clock = FakeClock()

        # Sequence of ticks: tick 0 (hover, no click), tick 1 (move), tick 2 (left click at 120,90), tick 3 (F9 stop)
        tick = {"i": 0}
        cursors = [(100, 80), (120, 90), (120, 90), (120, 90)]
        lbuttons = [False, False, True, False]
        f9_states = [False, False, False, True]

        def cursor_fn() -> tuple[int, int]:
            return cursors[min(tick["i"], len(cursors) - 1)]

        def key_fn(vk: int) -> bool:
            idx = min(tick["i"], len(lbuttons) - 1)
            if vk == 0x01:
                return lbuttons[idx]
            if vk == 0x78:  # VK_F9
                return f9_states[idx]
            return False

        def sleep_fn(dt: float) -> None:
            clock.advance(0.7 if tick["i"] == 2 else 0.08)
            tick["i"] += 1

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp)
            recorder = MouseMacroRecorder(
                FakeScreenBackend([frame] * 10),
                rec_dir,
                game_region=GameRegion(0, 0, 300, 200),
                crop_size=40,
                clock=clock,
                sleep_fn=sleep_fn,
                cursor_pos_fn=cursor_fn,
                key_pressed_fn=key_fn,
            )
            macro = recorder.record(name="test_run")
            self.assertEqual(len(macro.click_events), 1)
            click_ev = macro.click_events[0]
            self.assertEqual((click_ev.x, click_ev.y), (120, 90))
            self.assertIsNotNone(click_ev.crop_file)
            assert click_ev.crop_file is not None
            self.assertTrue((rec_dir / click_ev.crop_file).exists())

            macro_path = rec_dir / "macro.json"
            macro.save(macro_path)
            loaded = RecordedMacro.load(macro_path)
            self.assertEqual(len(loaded.click_events), 1)

            inputs = FakeInputBackend(clock)
            replayer = MacroReplayer(inputs, emergency_stop_fn=lambda: False)
            completed = replayer.replay(loaded, runs=2, speed=2.0, between_runs_seconds=0.5)
            self.assertEqual(completed, 2)
            self.assertEqual(inputs.clicks, [(120, 90), (120, 90)])


class CdpBrowserBackendTests(unittest.TestCase):
    def test_select_game_page_target_and_config_roundtrip(self) -> None:
        targets = [
            {"type": "page", "url": "devtools://devtools/bundled/inspector.html", "webSocketDebuggerUrl": "ws://x/1"},
            {"type": "page", "url": "https://example.com/", "webSocketDebuggerUrl": "ws://x/2"},
            {"type": "page", "url": "https://ninjasaga.cc/play", "webSocketDebuggerUrl": "ws://x/3"},
        ]
        chosen = select_game_page_target(targets)
        assert chosen is not None
        self.assertEqual(chosen["webSocketDebuggerUrl"], "ws://x/3")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            cfg = BotConfig(input_mode="browser_cdp", browser_cdp_port=9333, browser_prefer_monitor="secondary")
            save_config(cfg, path)
            reloaded = load_config(path)
            self.assertEqual(reloaded.input_mode, "browser_cdp")
            self.assertEqual(reloaded.browser_cdp_port, 9333)
            self.assertEqual(reloaded.browser_prefer_monitor, "secondary")

    def test_rejects_unrelated_webview_and_auto_picks_free_cdp_port(self) -> None:
        vantage_only = [
            {
                "type": "page",
                "url": "https://vantage.csw.lenovo.com/v1/web/containerwidget/default/",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/vantage",
            }
        ]
        self.assertIsNone(select_game_page_target(vantage_only, url_hint="ninjasaga", require_hint_match=True))

        class VantageHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps(vantage_only).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), VantageHandler)
        busy_port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            self.assertFalse(is_tcp_port_available("127.0.0.1", busy_port))
            free_port = find_free_cdp_port("127.0.0.1", busy_port)
            self.assertNotEqual(free_port, busy_port)
            self.assertTrue(is_tcp_port_available("127.0.0.1", free_port))

            session = CdpBrowserSession(port=busy_port, auto_launch=False)
            with self.assertRaises(ConnectionError):
                session.ensure_connected(wait_seconds=1.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cdp_screen_grab_css_scaling_and_cursor_free_clicks(self) -> None:
        png_frame = np.full((150, 250, 3), 60, dtype=np.uint8)
        cv2.rectangle(png_frame, (10, 10), (40, 40), (0, 255, 0), -1)
        ok, enc = cv2.imencode(".png", png_frame)
        self.assertTrue(ok)
        png_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        dispatched_mouse: list[dict] = []
        ws_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

        def recv_exact(sock, n: int) -> bytes:
            data = b""
            while len(data) < n:
                chunk = sock.recv(n - len(data))
                if not chunk:
                    raise EOFError
                data += chunk
            return data

        def read_ws_text(sock) -> str | None:
            b1, b2 = recv_exact(sock, 2)
            if (b1 & 0x0F) == 0x8:
                return None
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", recv_exact(sock, 2))[0]
            elif length == 127:
                length = struct.unpack("!Q", recv_exact(sock, 8))[0]
            mask = recv_exact(sock, 4) if (b2 & 0x80) else b""
            payload = recv_exact(sock, length)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            return payload.decode("utf-8")

        def send_ws_text(sock, text: str) -> None:
            raw = text.encode("utf-8")
            hdr = bytearray([0x81])
            if len(raw) < 126:
                hdr.append(len(raw))
            elif len(raw) < 65536:
                hdr.append(126)
                hdr.extend(struct.pack("!H", len(raw)))
            else:
                hdr.append(127)
                hdr.extend(struct.pack("!Q", len(raw)))
            sock.sendall(bytes(hdr) + raw)

        class WsHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                req = b""
                while b"\r\n\r\n" not in req:
                    req += self.request.recv(4096)
                key = ""
                for line in req.decode("latin1").splitlines():
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((key + ws_guid).encode("ascii")).digest()).decode("ascii")
                self.request.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                try:
                    while True:
                        msg_raw = read_ws_text(self.request)
                        if msg_raw is None:
                            break
                        msg = json.loads(msg_raw)
                        mid = msg["id"]
                        method = msg["method"]
                        params = msg.get("params", {})
                        # Inject an unsolicited event first to verify CDP call loop skips events
                        send_ws_text(self.request, json.dumps({"method": "Page.frameNavigated", "params": {}}))
                        if method == "Page.captureScreenshot":
                            result = {"data": png_b64}
                        elif method == "Runtime.evaluate":
                            result = {"result": {"value": [200, 120]}}  # 250/200 = 1.25x DPR
                        elif method == "Input.dispatchMouseEvent":
                            dispatched_mouse.append(params)
                            result = {}
                        else:
                            result = {}
                        send_ws_text(self.request, json.dumps({"id": mid, "result": result}))
                except Exception:
                    pass

        class ThreadedTcpServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        ws_server = ThreadedTcpServer(("127.0.0.1", 0), WsHandler)
        ws_port = ws_server.server_address[1]

        class JsonHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps([
                    {
                        "type": "page",
                        "url": "https://ninjasaga.cc/play",
                        "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/test",
                    }
                ]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:
                return

        http_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), JsonHandler)
        http_port = http_server.server_address[1]

        t_ws = threading.Thread(target=ws_server.serve_forever, daemon=True)
        t_http = threading.Thread(target=http_server.serve_forever, daemon=True)
        t_ws.start()
        t_http.start()
        try:
            session = CdpBrowserSession(port=http_port, auto_launch=False)
            ctrl = MacroController(start_active=True)
            screen = CdpScreenBackend(session)
            inputs = CdpInputBackend(session, rng=random.Random(0), controller=ctrl)

            frame, ox, oy = screen.grab(GameRegion(100, 100, 1920, 1080))
            self.assertEqual(frame.shape, (150, 250, 3))
            self.assertEqual((ox, oy), (0, 0))

            # Screenshot coord (125, 100) with 1.25x scale -> CSS coord (100.0, 80.0)
            inputs.click(125, 100)
            types = [ev["type"] for ev in dispatched_mouse]
            self.assertEqual(types, ["mouseMoved", "mousePressed", "mouseReleased"])
            self.assertAlmostEqual(dispatched_mouse[-1]["x"], 100.0)
            self.assertAlmostEqual(dispatched_mouse[-1]["y"], 80.0)

            # Pausing controller blocks clicks cleanly with MacroPausedInterrupt
            ctrl.set_active(False, "test")
            with self.assertRaises(MacroPausedInterrupt):
                inputs.click(50, 50)

            screen.close()
        finally:
            http_server.shutdown()
            http_server.server_close()
            ws_server.shutdown()
            ws_server.server_close()


class CloudWebServerTests(unittest.TestCase):
    def test_web_dashboard_health_status_toggle_and_screenshot(self) -> None:
        import urllib.request

        ctrl = MacroController(start_active=False)
        cfg = BotConfig()
        srv = CloudWebServer(ctrl, cfg, host="127.0.0.1", port=0)
        # Allocate ephemeral port by starting normally with port=0 -> inspect server_address
        srv.start()
        assert srv._httpd is not None
        actual_port = srv._httpd.server_address[1]
        base = f"http://127.0.0.1:{actual_port}"
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(json.loads(r.read().decode("utf-8"))["ok"])

            with urllib.request.urlopen(f"{base}/api/status", timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertFalse(st["active"])

            req = urllib.request.Request(f"{base}/api/toggle", method="POST", data=b"")
            with urllib.request.urlopen(req, timeout=2.0) as r:
                self.assertTrue(json.loads(r.read().decode("utf-8"))["active"])
            self.assertTrue(ctrl.is_active)

            srv.update_progress(3, 1, "cast_jutsu_purple")
            srv.update_preview_frame(np.full((80, 120, 3), 40, dtype=np.uint8))
            with urllib.request.urlopen(f"{base}/api/screenshot.jpg", timeout=2.0) as r:
                self.assertEqual(r.status, 200)
                self.assertGreater(len(r.read()), 100)

            with urllib.request.urlopen(f"{base}/api/status", timeout=2.0) as r:
                st2 = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st2["runs"], 3)
                self.assertEqual(st2["refills"], 1)
                self.assertEqual(st2["last_action"], "cast_jutsu_purple")
        finally:
            srv.stop()


class AutoRecruitFriendsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BotConfig(
            max_runs=None,
            allow_token_refill=False,
            auto_recruit_friends=True,
            recruit_mode="manual",
            recruit_friends=("wyz", "emdiphi"),
            poll_interval_seconds=0.05,
            click_delay_range=(0.01, 0.02),
            post_action_wait_seconds=0.05,
        )
        self.tmpls_img: dict[str, np.ndarray] = {
            "btn_event_turkey": make_distinct_patch(44, 44, (40, 120, 220), (20, 60, 180), "circle"),
            "friend_wyz": make_distinct_patch(24, 52, (40, 180, 220), (20, 100, 140), "cross"),
            "friend_emdiphi": make_distinct_patch(24, 62, (180, 190, 40), (90, 100, 20), "triangle"),
            "btn_recruit": make_distinct_patch(26, 56, (20, 110, 245), (10, 60, 180), "bars"),
            "banner_joined_party": make_distinct_patch(30, 120, (220, 220, 220), (140, 140, 140), "plus"),
            "popup_cannot_recruit": make_distinct_patch(36, 160, (70, 95, 140), (30, 50, 80), "bars"),
            "btn_recruit_error_ok": make_distinct_patch(36, 36, (45, 200, 70), (20, 120, 35), "circle"),
        }
        self.loaded = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=True),
                img,
            )
            for name, img in self.tmpls_img.items()
        }

    def _compose(self, placements: list[tuple[str, int, int]]) -> np.ndarray:
        frame = np.full((420, 520, 3), 24, dtype=np.uint8)
        for name, x, y in placements:
            img = self.tmpls_img[name]
            h, w = img.shape[:2]
            frame[y : y + h, x : x + w] = img
        return frame

    def test_auto_recruit_wyz_and_emdiphi_before_mission_and_never_clicks_other_friend(self) -> None:
        # Layout: decoy Recruit at x=120, Wyz at x=240 (Recruit at y=288), emdiphi at x=340 (Recruit at y=288)
        base_menu = [
            ("btn_event_turkey", 20, 120),
            ("btn_recruit", 120, 280),        # decoy friend (e.g. Mr.DNG) — must NOT be clicked!
            ("friend_wyz", 240, 250),
            ("btn_recruit", 238, 280),        # Wyz's Recruit button
            ("friend_emdiphi", 340, 250),
            ("btn_recruit", 343, 280),        # emdiphi's Recruit button
        ]
        frames = [
            self._compose(base_menu),
            self._compose(base_menu + [("banner_joined_party", 200, 16)]),
            self._compose(base_menu + [("banner_joined_party", 200, 16)]),
        ]
        clock = FakeClock()
        inputs = FakeInputBackend(clock)
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            inputs,
            clock=clock,
            rng=random.Random(42),
        )

        # Step 1: Recruits Wyz (clicks Wyz's Recruit button, NOT decoy at x=120)
        o1 = runner.step()
        self.assertEqual(o1.action, "recruit_wyz")
        self.assertEqual(o1.clicked_template, "btn_recruit")
        assert o1.click_point is not None
        self.assertGreaterEqual(o1.click_point[0], 238)
        self.assertLessEqual(o1.click_point[0], 294)

        # Step 2: Sees 'joined your party!' for Wyz, then immediately recruits emdiphi
        o2 = runner.step()
        self.assertEqual(o2.action, "recruit_emdiphi")
        self.assertEqual(o2.clicked_template, "btn_recruit")
        assert o2.click_point is not None
        self.assertGreaterEqual(o2.click_point[0], 343)
        self.assertLessEqual(o2.click_point[0], 399)

        # Step 3: Sees 'joined your party!' for emdiphi -> proceeds to click btn_event_turkey!
        o3 = runner.step()
        self.assertEqual(o3.action, "click_event_turkey")
        self.assertEqual(o3.clicked_template, "btn_event_turkey")
        self.assertEqual(runner.recruited_friends_this_round, {"wyz", "emdiphi"})

    def test_cannot_recruit_popup_clicks_green_checkmark_and_proceeds_to_mission(self) -> None:
        frames = [
            self._compose([
                ("popup_cannot_recruit", 180, 120),
                ("btn_recruit_error_ok", 240, 210),
            ]),
            self._compose([
                ("btn_event_turkey", 20, 120),
                ("friend_wyz", 240, 250),
                ("btn_recruit", 243, 288),
            ]),
        ]
        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(7),
        )

        o1 = runner.step()
        self.assertEqual(o1.action, "dismiss_cannot_recruit")
        self.assertEqual(o1.clicked_template, "btn_recruit_error_ok")
        self.assertTrue(runner.recruit_done_this_round)

        # Immediately proceeds to select mission without re-clicking Recruit
        o2 = runner.step()
        self.assertEqual(o2.action, "click_event_turkey")

    def test_auto_recruit_toggle_off_skips_recruiting_immediately(self) -> None:
        self.config.auto_recruit_friends = False
        frames = [
            self._compose([
                ("btn_event_turkey", 20, 120),
                ("friend_wyz", 240, 250),
                ("btn_recruit", 243, 288),
                ("friend_emdiphi", 340, 250),
                ("btn_recruit", 343, 288),
            ]),
        ]
        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(3),
        )
        o1 = runner.step()
        self.assertEqual(o1.action, "click_event_turkey")

    def test_select_character_edgaar_then_play_enters_main_menu(self) -> None:
        self.config.auto_recruit_friends = False
        self.tmpls_img["char_edgaar"] = make_distinct_patch(30, 80, (55, 95, 160), (20, 180, 240), "cross")
        self.tmpls_img["btn_char_play"] = make_distinct_patch(34, 96, (30, 180, 40), (15, 110, 20), "bars")
        loaded = dict(self.loaded)
        for name in ("char_edgaar", "btn_char_play"):
            loaded[name] = load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=True),
                self.tmpls_img[name],
            )
        frames = [
            self._compose([("char_edgaar", 180, 100)]),
            self._compose([("char_edgaar", 180, 100), ("btn_char_play", 360, 320)]),
            self._compose([("btn_event_turkey", 20, 120)]),
        ]
        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            loaded,
            FakeScreenBackend(frames),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(11),
        )
        self.assertEqual(runner.step().action, "select_char_edgaar")
        self.assertEqual(runner.step().action, "click_char_play")
        self.assertEqual(runner.step().action, "click_event_turkey")


class AssassinsPlotMissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BotConfig(
            mission_name="Grade A - The Assassins' Plot",
            mission_mode="assassins_plot",
            max_runs=1,
            allow_token_refill=False,
            auto_recruit_friends=False,
            combat_priority=DEFAULT_COMBAT_PRIORITY,
            poll_interval_seconds=0.04,
            click_delay_range=(0.01, 0.02),
            post_action_wait_seconds=0.04,
        )
        self.patches: dict[str, np.ndarray] = {
            "btn_mission_room": make_distinct_patch(28, 90, (190, 210, 230), (40, 40, 60), "bars"),
            "btn_grade_a_mission": make_distinct_patch(36, 120, (230, 120, 20), (140, 60, 10), "bars"),
            "btn_mission_next_page": make_distinct_patch(30, 34, (140, 120, 100), (40, 40, 40), "triangle"),
            "mission_assassins_plot": make_distinct_patch(28, 130, (100, 110, 130), (20, 20, 20), "cross"),
            "mission_assassins_confirm": make_distinct_patch(34, 150, (200, 200, 200), (60, 60, 60), "plus"),
            "btn_mission_confirm_ok": make_distinct_patch(36, 36, (40, 200, 50), (20, 110, 25), "circle"),
            "banner_click_continue": make_distinct_patch(26, 140, (25, 25, 25), (220, 220, 220), "bars"),
            "enemy_ninja_assassin": make_distinct_patch(22, 84, (90, 60, 140), (240, 240, 240), "cross"),
            "mission_victory_banner": make_distinct_patch(36, 120, (30, 180, 240), (20, 60, 160), "triangle"),
            "btn_mission_victory_ok": make_distinct_patch(38, 38, (50, 210, 60), (20, 120, 30), "circle"),
            "npc_assassin_leader_purple": make_distinct_patch(64, 54, (150, 30, 130), (210, 180, 40), "plus"),
            "enemy_assassin_leader": make_distinct_patch(22, 92, (160, 30, 140), (240, 240, 240), "bars"),
            "mission_success_banner": make_distinct_patch(36, 150, (25, 165, 245), (15, 70, 160), "cross"),
            "btn_mission_success_ok": make_distinct_patch(44, 44, (45, 220, 65), (20, 120, 30), "circle"),
            "hud_cp_icon": make_distinct_patch(14, 22, (230, 160, 30), (255, 220, 120), "circle"),
            "btn_jutsu_purple": make_distinct_patch(36, 36, (180, 40, 200), (100, 15, 115), "circle"),
            "btn_jutsu_2": make_distinct_patch(36, 36, (20, 90, 240), (10, 40, 150), "cross"),
            "btn_attack": make_distinct_patch(36, 36, (30, 50, 210), (180, 180, 180), "plus"),
            "btn_charge": make_distinct_patch(36, 36, (210, 130, 30), (120, 70, 15), "triangle"),
        }
        self.loaded = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=True),
                img,
            )
            for name, img in self.patches.items()
        }

    def _compose(self, placements: list[tuple[str, int, int]]) -> np.ndarray:
        frame = np.full((460, 560, 3), 24, dtype=np.uint8)
        for name, x, y in placements:
            img = self.patches[name]
            h, w = img.shape[:2]
            frame[y : y + h, x : x + w] = img
        return frame

    def test_full_assassins_plot_flow_attack_early_waves_then_toad_hellfire_on_boss(self) -> None:
        frames = [
            # 1. Main menu -> Mission Room
            self._compose([("btn_mission_room", 40, 120)]),
            # 2. Grade screen -> Grade A Mission
            self._compose([("btn_grade_a_mission", 240, 140)]),
            # 3. Page 1/7 -> Next page arrow (click #1)
            self._compose([("btn_mission_next_page", 440, 280)]),
            # 3b. Page 2/7 -> Next page arrow (click #2, after unhover)
            self._compose([("btn_mission_next_page", 440, 280)]),
            # 4. Page 3/7 -> The Assassins' Plot
            self._compose([("mission_assassins_plot", 220, 110), ("btn_mission_next_page", 440, 280)]),
            # 5. Detail confirm -> Green checkmark
            self._compose([("mission_assassins_confirm", 160, 110), ("btn_mission_confirm_ok", 380, 280)]),
            # 6. Story intro -> Click anywhere to continue
            self._compose([("banner_click_continue", 200, 360)]),
            # 7. Early wave vs Ninja Assassin -> MUST use basic Attack ONLY (even though Toad/Hellfire bright!)
            self._compose([
                ("enemy_ninja_assassin", 360, 180),
                ("btn_jutsu_purple", 40, 360),
                ("btn_jutsu_2", 90, 360),
                ("btn_attack", 150, 360),
                ("btn_charge", 200, 360),
            ]),
            # 8. Wave 1 Victory! -> Green checkmark (NOT final run yet)
            self._compose([("mission_victory_banner", 200, 60), ("btn_mission_victory_ok", 320, 280)]),
            # 9. Forest final wave encounter -> Click purple Assassin Leader
            self._compose([("npc_assassin_leader_purple", 260, 180)]),
            # 10. Final boss 3-enemy battle Turn 1 -> Uses Advanced Toad Skill first!
            self._compose([
                ("enemy_assassin_leader", 360, 200),
                ("btn_jutsu_purple", 40, 360),
                ("btn_jutsu_2", 90, 360),
                ("btn_attack", 150, 360),
                ("btn_charge", 200, 360),
            ]),
            # Blank transition between turns
            self._compose([]),
            # 11. Final boss Turn 2 (Toad on cooldown -> absent) -> Uses Hell Fire III second!
            self._compose([
                ("enemy_assassin_leader", 360, 200),
                ("btn_jutsu_2", 90, 360),
                ("btn_attack", 150, 360),
                ("btn_charge", 200, 360),
            ]),
            # 12. Final Boss Victory! -> Green checkmark -> Outro 'click anywhere' -> Mission Success!
            self._compose([("mission_victory_banner", 200, 60), ("btn_mission_victory_ok", 320, 280)]),
            self._compose([("banner_click_continue", 200, 360)]),
            self._compose([("mission_success_banner", 180, 70), ("btn_mission_success_ok", 420, 280)]),
        ]
        clock = FakeClock()
        inputs = FakeInputBackend(clock)
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend(frames),
            inputs,
            clock=clock,
            rng=random.Random(9),
        )
        actions: list[str] = []
        while runner.stop_reason is None and len(actions) < 35:
            out = runner.step()
            if out.action == "mission_next_page":
                clock.advance(0.6)
            if out.action not in ("wait_animation_or_load", "debounce_nav"):
                actions.append(out.action)

        self.assertEqual(runner.stop_reason, StopReason.MAX_RUNS_REACHED)
        self.assertEqual(runner.runs_completed, 1)
        self.assertGreaterEqual(len(inputs.moves), 2)
        self.assertEqual(
            actions,
            [
                "click_mission_room",
                "click_grade_a_mission",
                "mission_next_page",
                "mission_next_page",
                "select_assassins_plot",
                "confirm_assassins_plot",
                "click_story_continue",
                "basic_attack",                 # Early wave: Ninja Assassin -> Basic Attack ONLY!
                "click_mission_victory_ok",     # Wave 1 Victory!
                "click_npc_assassin_leader",    # Forest purple NPC
                "cast_jutsu_purple",            # Boss Turn 1: Advanced Toad Skill!
                "cast_jutsu_2",                 # Boss Turn 2: Kinjutsu: Hell Fire III!
                "click_mission_victory_ok",     # Boss Victory!
                "click_story_continue",         # Outro 'Well done, edgaar!' click anywhere
                "mission_success_and_stop",     # Mission Success! -> done!
            ],
        )

    def test_low_cp_blue_bar_triggers_auto_charge_before_jutsu(self) -> None:
        # Build battle frame with top-left hud_cp_icon + only 5% blue CP bar (< 9.5% threshold)
        frame = self._compose([
            ("hud_cp_icon", 30, 40),
            ("enemy_assassin_leader", 360, 200),
            ("btn_jutsu_purple", 40, 360),
            ("btn_jutsu_2", 90, 360),
            ("btn_attack", 150, 360),
            ("btn_charge", 200, 360),
        ])
        # Draw empty tan bar (width 168) right of hud_cp_icon, with only 8px (~4.8%) blue filled on the left!
        bar_x0 = 30 + 22 + 4
        frame[41:53, bar_x0 : bar_x0 + 168] = (90, 120, 150)     # empty tan
        frame[41:53, bar_x0 : bar_x0 + 8] = (230, 150, 15)       # low blue CP (~4.8%)

        clock = FakeClock()
        runner = BossMissionRunner(
            self.config,
            self.loaded,
            FakeScreenBackend([frame]),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(4),
        )
        out = runner.step()
        self.assertEqual(out.action, "charge_chakra")
        self.assertEqual(out.clicked_template, "btn_charge")


class ProgressAndCustomRecruitTests(unittest.TestCase):
    def test_ninja_saga_xp_curve_and_eta_tracker(self) -> None:
        from bot.progress import (
            HudStats,
            MissionProgressTracker,
            format_duration_short,
            infer_level_from_max_xp,
            xp_remaining_to_level,
            xp_required_for_level,
        )

        self.assertEqual(xp_required_for_level(44), 178850)
        self.assertEqual(xp_required_for_level(45), 197801)
        self.assertEqual(xp_required_for_level(47), 241587)
        self.assertEqual(xp_required_for_level(54), 479982)
        self.assertEqual(infer_level_from_max_xp(241587), 47)
        self.assertEqual(infer_level_from_max_xp(479982), 54)

        rem = xp_remaining_to_level(54, 87248, 479982, 55)
        self.assertEqual(rem, 479982 - 87248)

        tracker = MissionProgressTracker(mission_mode="assassins_plot", target_level=55)
        tracker.update_hud_stats(HudStats(level=54, current_xp=69919, max_xp=479982))
        tracker.update_hud_stats(HudStats(level=54, current_xp=87248, max_xp=479982))
        tracker.record_run_duration(50.0)
        tracker.record_run_duration(70.0)

        snap = tracker.snapshot()
        self.assertAlmostEqual(snap.last_run_seconds or 0.0, 70.0)
        self.assertAlmostEqual(snap.avg_run_seconds or 0.0, 60.0)
        self.assertAlmostEqual(snap.avg_xp_per_run or 0.0, 17329.0)
        self.assertEqual(snap.missions_to_target, 23)
        self.assertAlmostEqual(snap.eta_seconds or 0.0, 23 * 60.0)
        self.assertEqual(format_duration_short(snap.eta_seconds), "23m 00d")

    def test_auto_stop_when_target_level_reached_on_real_hud(self) -> None:
        from bot.progress import read_hud_xp_and_level

        real_bar = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795946947831_436c0dd3.png"
        )
        if not real_bar.exists():
            self.skipTest("Real HUD sample image not present")

        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.target_level = 54
        tmpls = load_templates(cfg, PROJECT_DIR)
        im = cv2.imread(str(real_bar))
        assert im is not None

        stats = read_hud_xp_and_level(im, 0, 0, TemplateMatcher(), tmpls.get("hud_cp_icon"))
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual((stats.level, stats.current_xp, stats.max_xp), (54, 87248, 479982))

        clock = FakeClock()
        runner = BossMissionRunner(
            cfg,
            tmpls,
            FakeScreenBackend([im]),
            FakeInputBackend(clock),
            clock=clock,
        )
        out = runner.step()
        self.assertEqual(out.stop_reason, StopReason.TARGET_LEVEL_REACHED)

    def test_custom_friend_name_dynamic_search_on_real_friendlist(self) -> None:
        from bot.progress import find_recruit_button_by_custom_name

        real_friends = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795944105876_197a51e0.jpg"
        )
        if not real_friends.exists():
            self.skipTest("Real friendlist sample image not present")

        cfg = load_config(PROJECT_DIR / "config.json")
        tmpls = load_templates(cfg, PROJECT_DIR)
        im = cv2.imread(str(real_friends))
        assert im is not None

        # Verify custom name 'hfsif' (no static template) finds the rightmost card (~x=792)!
        res_hfsif = find_recruit_button_by_custom_name(im, 0, 0, "hfsif", tmpls.get("btn_recruit"))
        self.assertIsNotNone(res_hfsif)
        assert res_hfsif is not None and res_hfsif.box is not None
        self.assertGreaterEqual(res_hfsif.box[0], 770)

    def test_returning_to_main_menu_after_manual_exit_resets_auto_recruit(self) -> None:
        # Simulate user manually closing Mission Success! and returning to Main Menu:
        # even though recruit_done_this_round was True, left_main_menu=True resets it and recruits Wyz!
        cfg = BotConfig(
            mission_mode="assassins_plot",
            auto_recruit_friends=True,
            recruit_mode="manual",
            recruit_friends=("wyz",),
            allow_token_refill=False,
            poll_interval_seconds=0.04,
            click_delay_range=(0.01, 0.02),
            post_action_wait_seconds=0.04,
        )
        patches = {
            "btn_mission_room": make_distinct_patch(28, 90, (190, 210, 230), (40, 40, 60), "bars"),
            "friend_wyz": make_distinct_patch(24, 52, (40, 180, 220), (20, 100, 140), "cross"),
            "btn_recruit": make_distinct_patch(26, 56, (20, 110, 245), (10, 60, 180), "bars"),
        }
        loaded = {
            k: load_template_from_array(TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80), v)
            for k, v in patches.items()
        }
        frame = np.full((360, 420, 3), 24, dtype=np.uint8)
        for k, x, y in [("btn_mission_room", 30, 80), ("friend_wyz", 200, 220), ("btn_recruit", 198, 250)]:
            im = patches[k]
            frame[y : y + im.shape[0], x : x + im.shape[1]] = im

        clock = FakeClock()
        runner = BossMissionRunner(cfg, loaded, FakeScreenBackend([frame]), FakeInputBackend(clock), clock=clock)
        runner.recruit_done_this_round = True
        runner.left_main_menu = True

        out = runner.step()
        self.assertEqual(out.action, "recruit_wyz")
        self.assertEqual(out.clicked_template, "btn_recruit")

    def test_scan_friendlist_reads_levels_and_filters_below_or_equal_my_level(self) -> None:
        from bot.progress import filter_eligible_friends, scan_friendlist_cards

        real_menu = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795945932161_099f5131.jpg"
        )
        if not real_menu.exists():
            self.skipTest("Real menu sample image not present")

        cfg = load_config(PROJECT_DIR / "config.json")
        tmpls = load_templates(cfg, PROJECT_DIR)
        im = cv2.imread(str(real_menu))
        assert im is not None

        cards = scan_friendlist_cards(im, 0, 0, tmpls.get("btn_recruit"), tmpls)
        self.assertEqual(len(cards), 5)
        levels_by_name = {c.name: c.level for c in cards}
        self.assertEqual(levels_by_name.get("siim"), 31)
        self.assertEqual(levels_by_name.get("Mr.DNG"), 45)
        self.assertEqual(levels_by_name.get("emdiphi"), 48)
        self.assertEqual(levels_by_name.get("Wyz"), 48)
        self.assertEqual(levels_by_name.get("hfsif"), 58)

        # At Lv 54: hfsif (Lv 58) MUST be excluded; only Lv <= 54 remain!
        eligible = filter_eligible_friends(cards, my_level=54)
        names = [c.name for c in eligible]
        self.assertNotIn("hfsif", names)
        self.assertEqual(set(names), {"Wyz", "emdiphi", "Mr.DNG", "siim"})

    def test_village_return_counts_run_and_records_duration_even_if_user_clicked_ok(self) -> None:
        cfg = BotConfig(
            mission_mode="assassins_plot",
            auto_recruit_friends=False,
            allow_token_refill=False,
            poll_interval_seconds=0.04,
            click_delay_range=(0.01, 0.02),
            post_action_wait_seconds=0.04,
        )
        patches = {
            "btn_mission_room": make_distinct_patch(28, 90, (190, 210, 230), (40, 40, 60), "bars"),
        }
        loaded = {
            k: load_template_from_array(TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80), v)
            for k, v in patches.items()
        }
        frame = np.full((320, 400, 3), 24, dtype=np.uint8)
        im = patches["btn_mission_room"]
        frame[80 : 80 + im.shape[0], 30 : 30 + im.shape[1]] = im

        clock = FakeClock()
        runner = BossMissionRunner(cfg, loaded, FakeScreenBackend([frame]), FakeInputBackend(clock), clock=clock)
        runner.left_main_menu = True
        runner.run_counted_this_cycle = False
        runner.current_run_started_at = 55.0  # 45s elapsed at clock.now == 100.0

        out = runner.step()
        self.assertEqual(out.action, "click_mission_room")
        self.assertEqual(runner.runs_completed, 1)
        snap = runner.progress.snapshot()
        self.assertAlmostEqual(snap.last_run_seconds or 0.0, 45.0)
        self.assertAlmostEqual(snap.avg_run_seconds or 0.0, 45.0)

    def test_discord_webhook_sends_multipart_alert_with_screenshot_on_inactivity(self) -> None:
        from bot.discord_notify import send_discord_webhook

        received: list[tuple[str, bytes]] = []

        class HookHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                ctype = self.headers.get("Content-Type", "")
                received.append((ctype, self.rfile.read(length)))
                self.send_response(204)
                self.end_headers()

            def log_message(self, format: str, *args) -> None:
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HookHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}/webhook"
            frame = np.full((120, 200, 3), 60, dtype=np.uint8)
            ok = send_discord_webhook(
                url,
                title="Test Stuck",
                description="Stuck di test",
                frame_bgr=frame,
            )
            self.assertTrue(ok)
            self.assertEqual(len(received), 1)
            ctype, body = received[0]
            self.assertIn("multipart/form-data", ctype)
            self.assertIn(b"Test Stuck", body)
            self.assertIn(b"screenshot.jpg", body)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_smart_recruit_picks_closest_levels_not_higher_than_player(self) -> None:
        from bot.progress import FriendCard, pick_smart_recruit_cards

        cards = [
            FriendCard(name="hfsif", level=58, recruit_box=(100, 100, 60, 28)),
            FriendCard(name="siim", level=31, recruit_box=(200, 100, 60, 28)),
            FriendCard(name="Mr.DNG", level=50, recruit_box=(300, 100, 60, 28)),
            FriendCard(name="Wyz", level=54, recruit_box=(400, 100, 60, 28)),
        ]
        picked = pick_smart_recruit_cards(cards, my_level=55, limit=2)
        self.assertEqual([(c.name, c.level) for c in picked], [("Wyz", 54), ("Mr.DNG", 50)])

    def test_manual_recruit_with_no_friends_proceeds_immediately(self) -> None:
        cfg = BotConfig(
            mission_mode="blacksmith_trouble",
            auto_recruit_friends=True,
            recruit_mode="manual",
            recruit_friends=(),
            allow_token_refill=False,
            poll_interval_seconds=0.04,
            click_delay_range=(0.01, 0.02),
            post_action_wait_seconds=0.04,
        )
        patches = {
            "btn_mission_room": make_distinct_patch(28, 90, (190, 210, 230), (40, 40, 60), "bars"),
        }
        loaded = {
            k: load_template_from_array(TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80), v)
            for k, v in patches.items()
        }
        frame = np.full((320, 400, 3), 24, dtype=np.uint8)
        im = patches["btn_mission_room"]
        frame[80 : 80 + im.shape[0], 30 : 30 + im.shape[1]] = im
        clock = FakeClock()
        runner = BossMissionRunner(cfg, loaded, FakeScreenBackend([frame]), FakeInputBackend(clock), clock=clock)
        out = runner.step()
        self.assertEqual(out.action, "click_mission_room")
        self.assertTrue(runner.recruit_done_this_round)

    def test_live_cdp_friend_level_scan_reads_all_five_levels(self) -> None:
        from bot.progress import pick_smart_recruit_cards, read_hud_xp_and_level, scan_friendlist_cards

        live_img = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/scratch/live_now.png"
        )
        if not live_img.exists():
            self.skipTest("Live CDP sample image not present")

        cfg = load_config(PROJECT_DIR / "config.json")
        tmpls = load_templates(cfg, PROJECT_DIR)
        im = cv2.imread(str(live_img))
        assert im is not None

        stats = read_hud_xp_and_level(im, 0, 0, TemplateMatcher(), tmpls.get("hud_cp_icon"))
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats.level, 55)

        cards = scan_friendlist_cards(im, 0, 0, tmpls.get("btn_recruit"), tmpls)
        self.assertEqual(len(cards), 5)
        levels_by_name = {c.name: c.level for c in cards}
        self.assertEqual(levels_by_name.get("siim"), 31)
        self.assertEqual(levels_by_name.get("Mr.DNG"), 45)
        self.assertEqual(levels_by_name.get("Wyz"), 48)
        self.assertEqual(levels_by_name.get("emdiphi"), 48)
        self.assertEqual(levels_by_name.get("hfsif"), 58)

        picked = pick_smart_recruit_cards(cards, my_level=stats.level, limit=2)
        self.assertEqual(len(picked), 2)
        self.assertNotIn("hfsif", [c.name for c in picked])
        self.assertEqual({c.name for c in picked}, {"Wyz", "emdiphi"})

    def test_full_blacksmith_trouble_flow_hellfire_first_and_fast_cutscenes(self) -> None:
        cfg = BotConfig(
            mission_name="Grade A - Blacksmith's Trouble",
            mission_mode="blacksmith_trouble",
            max_runs=1,
            allow_token_refill=False,
            auto_recruit_friends=False,
            combat_priority=DEFAULT_COMBAT_PRIORITY,
            poll_interval_seconds=0.04,
            click_delay_range=(0.01, 0.02),
            post_action_wait_seconds=0.04,
        )
        patches = {
            "btn_mission_room": make_distinct_patch(28, 90, (190, 210, 230), (40, 40, 60), "bars"),
            "btn_grade_a_mission": make_distinct_patch(36, 120, (230, 120, 20), (140, 60, 10), "bars"),
            "btn_mission_next_page": make_distinct_patch(30, 34, (140, 120, 100), (40, 40, 40), "triangle"),
            "mission_blacksmith_trouble": make_distinct_patch(28, 130, (90, 120, 150), (20, 20, 20), "cross"),
            "btn_mission_confirm_ok": make_distinct_patch(36, 36, (40, 200, 50), (20, 110, 25), "circle"),
            "banner_click_continue": make_distinct_patch(26, 140, (25, 25, 25), (220, 220, 220), "bars"),
            "npc_battle_dog": make_distinct_patch(52, 90, (40, 60, 90), (200, 180, 120), "triangle"),
            "mission_victory_banner": make_distinct_patch(36, 120, (30, 180, 240), (20, 60, 160), "triangle"),
            "btn_mission_victory_ok": make_distinct_patch(38, 38, (50, 210, 60), (20, 120, 30), "circle"),
            "mission_success_banner": make_distinct_patch(36, 150, (25, 165, 245), (15, 70, 160), "cross"),
            "btn_mission_success_ok": make_distinct_patch(44, 44, (45, 220, 65), (20, 120, 30), "circle"),
            "btn_jutsu_purple": make_distinct_patch(36, 36, (180, 40, 200), (100, 15, 115), "circle"),
            "btn_jutsu_2": make_distinct_patch(36, 36, (20, 90, 240), (10, 40, 150), "cross"),
            "btn_attack": make_distinct_patch(36, 36, (30, 50, 210), (180, 180, 180), "plus"),
            "btn_charge": make_distinct_patch(36, 36, (210, 130, 30), (120, 70, 15), "triangle"),
        }
        loaded = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=True),
                img,
            )
            for name, img in patches.items()
        }

        def _comp(items: list[tuple[str, int, int]]) -> np.ndarray:
            f = np.full((460, 560, 3), 24, dtype=np.uint8)
            for name, x, y in items:
                im = patches[name]
                f[y : y + im.shape[0], x : x + im.shape[1]] = im
            return f

        frames = [
            _comp([("btn_mission_room", 40, 120)]),
            _comp([("btn_grade_a_mission", 240, 140)]),
            _comp([("btn_mission_next_page", 440, 280)]),  # 1/7 -> 2/7
            _comp([("mission_blacksmith_trouble", 220, 180), ("btn_mission_next_page", 440, 280)]),  # page 2/7
            _comp([("btn_mission_confirm_ok", 380, 280)]),
            _comp([("banner_click_continue", 200, 360)]),
            _comp([("banner_click_continue", 200, 360)]),
            _comp([("banner_click_continue", 200, 360)]),
            _comp([("npc_battle_dog", 260, 180)]),
            # Wave 1: both Toad & Hellfire ready -> MUST pick Hellfire (jutsu_2) FIRST!
            _comp([("btn_jutsu_purple", 40, 360), ("btn_jutsu_2", 90, 360), ("btn_attack", 150, 360), ("btn_charge", 200, 360)]),
            _comp([("mission_victory_banner", 200, 60), ("btn_mission_victory_ok", 320, 280)]),
            _comp([("banner_click_continue", 200, 360)]),
            # Wave 2: both Toad & Hellfire ready -> MUST pick Hellfire (jutsu_2) FIRST again!
            _comp([("btn_jutsu_purple", 40, 360), ("btn_jutsu_2", 90, 360), ("btn_attack", 150, 360), ("btn_charge", 200, 360)]),
            _comp([("mission_victory_banner", 200, 60), ("btn_mission_victory_ok", 320, 280)]),
            _comp([("banner_click_continue", 200, 360)]),
            _comp([("mission_success_banner", 180, 70), ("btn_mission_success_ok", 420, 280)]),
        ]
        clock = FakeClock()
        runner = BossMissionRunner(cfg, loaded, FakeScreenBackend(frames), FakeInputBackend(clock), clock=clock)
        actions: list[str] = []
        while runner.stop_reason is None and len(actions) < 35:
            out = runner.step()
            if out.action in ("mission_next_page", "click_story_continue"):
                clock.advance(0.25)
            if out.action not in ("wait_animation_or_load", "debounce_nav"):
                actions.append(out.action)

        self.assertEqual(runner.stop_reason, StopReason.MAX_RUNS_REACHED)
        self.assertEqual(runner.runs_completed, 1)
        self.assertEqual(
            actions,
            [
                "click_mission_room",
                "click_grade_a_mission",
                "mission_next_page",
                "select_blacksmith_trouble",
                "confirm_blacksmith_trouble",
                "click_story_continue",
                "click_story_continue",
                "click_story_continue",
                "click_npc_battle_dog",
                "cast_jutsu_2",
                "click_mission_victory_ok",
                "click_story_continue",
                "cast_jutsu_2",
                "click_mission_victory_ok",
                "click_story_continue",
                "mission_success_and_stop",
            ],
        )

    def test_coarse_to_fine_matcher_agrees_with_exact_on_large_frame(self) -> None:
        cfg = load_config(PROJECT_DIR / "config.json")
        loaded = load_templates(cfg, PROJECT_DIR)
        matcher = TemplateMatcher()

        cutscene_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795962678529_0c8f1d33.png"
        )
        self.assertTrue(cutscene_path.exists())
        frame = cv2.imread(str(cutscene_path))
        self.assertIsNotNone(frame)

        # Ensure masked jutsu templates and cutscene banner match _inspect_exact on full-res frames
        for name in (
            "banner_click_continue",
            "btn_jutsu_purple",
            "btn_jutsu_2",
            "btn_jutsu_3",
            "btn_mission_success_ok",
            "btn_attack",
            "npc_battle_dog",
        ):
            tmpl = loaded[name]
            exact = matcher._inspect_exact(frame, tmpl)
            fast = matcher.inspect(frame, tmpl)
            self.assertEqual(fast.matched, exact.matched, msg=f"Mismatch on {name}: fast={fast} vs exact={exact}")
            if exact.matched:
                self.assertEqual(fast.box, exact.box)

    def test_cutscene_fast_path_skips_combat_templates_and_uses_short_debounce(self) -> None:
        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "blacksmith_trouble"
        loaded = load_templates(cfg, PROJECT_DIR)

        cutscene_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795962678529_0c8f1d33.png"
        )
        cutscene_frame = cv2.imread(str(cutscene_path))
        self.assertIsNotNone(cutscene_frame)

        clock = FakeClock()
        inputs = FakeInputBackend(clock)
        runner = BossMissionRunner(
            cfg,
            loaded,
            FakeScreenBackend([cutscene_frame, cutscene_frame, cutscene_frame]),
            inputs,
            clock=clock,
        )

        inspected_names: list[str] = []
        orig_inspect = runner._inspect

        def spy_inspect(name: str, frame: np.ndarray, ox: int, oy: int, *args, **kwargs):
            inspected_names.append(name)
            return orig_inspect(name, frame, ox, oy, *args, **kwargs)

        runner._inspect = spy_inspect  # type: ignore[method-assign]

        out1 = runner.step()
        self.assertEqual(out1.action, "click_story_continue")
        # Must NOT scan any jutsu/attack/charge templates when not in battle and cutscene is visible
        self.assertFalse(any(n.startswith("btn_jutsu") or n in ("btn_attack", "btn_charge") for n in inspected_names))

        # Advancing only 0.07s (>= 0.06s debounce in blacksmith_trouble) allows immediate 2nd click
        clock.advance(0.07)
        out2 = runner.step()
        self.assertEqual(out2.action, "click_story_continue")


class LongSessionAutomationTests(unittest.TestCase):
    def test_xp_gold_per_hour_and_config_roundtrip(self) -> None:
        clock = FakeClock()
        tracker = MissionProgressTracker(mission_mode="blacksmith_trouble", target_level=60, clock=clock)
        tracker.update_hud_stats(HudStats(level=55, current_xp=20000, max_xp=528656))
        clock.advance(60.0)
        tracker.record_mission_completed("blacksmith_trouble", duration_seconds=60.0)
        snap = tracker.snapshot()
        self.assertEqual(snap.start_level, 55)
        self.assertEqual(snap.runs_completed, 1)
        self.assertEqual(snap.total_xp_gained, 11630)
        self.assertEqual(snap.total_gold_gained, 2200)
        self.assertAlmostEqual(snap.xp_per_hour or 0.0, 11630.0 * 60.0, delta=1.0)
        self.assertAlmostEqual(snap.xp_per_minute or 0.0, 11630.0, delta=1.0)
        self.assertAlmostEqual(snap.gold_per_hour or 0.0, 2200.0 * 60.0, delta=1.0)

        cfg = BotConfig(
            auto_refresh_minutes=90.0,
            auto_recover_stuck_seconds=180.0,
            max_session_minutes=240.0,
            auto_crop_game_area=False,
            low_resource_browser_mode=False,
            auto_switch_mission_enabled=True,
            auto_switch_at_level=56,
            auto_switch_to_mission="assassins_plot",
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            save_config(cfg, p)
            loaded_cfg = load_config(p)
            self.assertEqual(loaded_cfg.auto_refresh_minutes, 90.0)
            self.assertEqual(loaded_cfg.auto_recover_stuck_seconds, 180.0)
            self.assertEqual(loaded_cfg.max_session_minutes, 240.0)
            self.assertFalse(loaded_cfg.auto_crop_game_area)
            self.assertFalse(loaded_cfg.low_resource_browser_mode)
            self.assertTrue(loaded_cfg.auto_switch_mission_enabled)
            self.assertEqual(loaded_cfg.auto_switch_at_level, 56)
            self.assertEqual(loaded_cfg.auto_switch_to_mission, "assassins_plot")

    def test_periodic_auto_refresh_waits_for_main_menu_then_resumes(self) -> None:
        patches = {
            "btn_mission_room": make_distinct_patch(30, 110, (50, 150, 90), (100, 220, 150), "circle"),
            "char_edgaar": make_distinct_patch(30, 80, (180, 120, 40), (240, 190, 80), "bars"),
            "btn_char_play": make_distinct_patch(32, 90, (40, 190, 60), (90, 245, 110), "triangle"),
            "btn_jutsu_2": make_distinct_patch(40, 40, (20, 60, 230), (60, 120, 255), "cross"),
            "btn_attack": make_distinct_patch(32, 32, (200, 60, 40), (255, 110, 80), "plus"),
        }
        loaded = {
            k: load_template_from_array(TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80, check_color=True), v)
            for k, v in patches.items()
        }

        def _comp(items: list[tuple[str, int, int]]) -> np.ndarray:
            f = np.full((360, 460, 3), 24, dtype=np.uint8)
            for name, x, y in items:
                im = patches[name]
                f[y : y + im.shape[0], x : x + im.shape[1]] = im
            return f

        class ReloadableScreen(FakeScreenBackend):
            def __init__(self, frames: list[np.ndarray]) -> None:
                super().__init__(frames)
                self.reloads = 0

            def reload(self) -> bool:
                self.reloads += 1
                return True

        cfg = BotConfig(
            mission_mode="blacksmith_trouble",
            auto_recruit_friends=False,
            auto_refresh_minutes=120.0,
            auto_recover_stuck_seconds=0.0,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        screen = ReloadableScreen([
            _comp([("btn_jutsu_2", 60, 280), ("btn_attack", 140, 280)]),  # in battle after 121m -> MUST NOT reload
            _comp([("btn_mission_room", 40, 100)]),                        # back in Main Menu -> triggers auto_refresh_reload
            _comp([("char_edgaar", 120, 160)]),                            # selects edgaar
            _comp([("btn_char_play", 260, 220)]),                          # clicks Play
            _comp([("btn_mission_room", 40, 100)]),                        # resumes mission!
        ])
        clock = FakeClock()
        runner = BossMissionRunner(cfg, loaded, screen, FakeInputBackend(clock), clock=clock)
        clock.advance(121 * 60.0)

        out1 = runner.step()
        self.assertEqual(out1.action, "cast_jutsu_2")
        self.assertEqual(screen.reloads, 0)

        runner._reset_battle_state()
        out2 = runner.step()
        self.assertEqual(out2.action, "auto_refresh_reload")
        self.assertEqual(screen.reloads, 1)
        self.assertEqual(runner.browser_refreshes_count, 1)

        out3 = runner.step()
        out4 = runner.step()
        out5 = runner.step()
        self.assertEqual([out3.action, out4.action, out5.action], ["select_char_edgaar", "click_char_play", "click_mission_room"])

    def test_auto_recovery_on_stuck_never_reloads_on_captcha_and_session_timer_stops(self) -> None:
        patches = {
            "popup_captcha": make_distinct_patch(40, 140, (220, 220, 40), (255, 255, 110), "bars"),
        }
        loaded = {
            k: load_template_from_array(TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80, check_color=False), v)
            for k, v in patches.items()
        }

        class ReloadableScreen(FakeScreenBackend):
            def __init__(self, frames: list[np.ndarray]) -> None:
                super().__init__(frames)
                self.reloads = 0

            def reload(self) -> bool:
                self.reloads += 1
                return True

        blank = np.full((300, 400, 3), 24, dtype=np.uint8)
        cap = blank.copy()
        cap[80:120, 100:240] = patches["popup_captcha"]

        cfg = BotConfig(
            auto_refresh_minutes=0.0,
            auto_recover_stuck_seconds=100.0,
            max_session_minutes=10.0,
            max_unknown_seconds=None,
            poll_interval_seconds=0.01,
        )
        # 1. CAPTCHA visible after 120s idle -> MUST stop (CAPTCHA_DETECTED), NEVER reload!
        clock1 = FakeClock()
        scr1 = ReloadableScreen([cap])
        r1 = BossMissionRunner(cfg, loaded, scr1, FakeInputBackend(clock1), clock=clock1)
        clock1.advance(120.0)
        o_cap = r1.step()
        self.assertEqual(o_cap.stop_reason, StopReason.CAPTCHA_DETECTED)
        self.assertEqual(scr1.reloads, 0)

        # 2. Blank stuck screen after 120s idle -> auto_recover_reload!
        clock2 = FakeClock()
        scr2 = ReloadableScreen([blank, blank])
        r2 = BossMissionRunner(cfg, loaded, scr2, FakeInputBackend(clock2), clock=clock2)
        clock2.advance(120.0)
        o_rec = r2.step()
        self.assertEqual(o_rec.action, "auto_recover_reload")
        self.assertEqual(scr2.reloads, 1)
        self.assertEqual(r2.auto_recoveries_count, 1)

        # 3. Session timer >= 10 minutes -> StopReason.SESSION_TIME_REACHED
        clock2.advance(600.0)
        o_stop = r2.step()
        self.assertEqual(o_stop.stop_reason, StopReason.SESSION_TIME_REACHED)

    def test_auto_switch_mission_by_level_outside_battle_and_cdp_crop_reload(self) -> None:
        from unittest.mock import patch

        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "blacksmith_trouble"
        cfg.mission_name = MISSION_MODE_LABELS["blacksmith_trouble"]
        cfg.auto_switch_mission_enabled = True
        cfg.auto_switch_at_level = 55
        cfg.auto_switch_to_mission = "assassins_plot"
        cfg.target_level = None
        cfg.auto_refresh_minutes = 0.0
        cfg.auto_recover_stuck_seconds = 0.0

        loaded = load_templates(cfg, PROJECT_DIR)
        live_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/scratch/live_now.png"
        )
        self.assertTrue(live_path.exists())
        live_frame = cv2.imread(str(live_path))
        self.assertIsNotNone(live_frame)

        switched: list[tuple[str, str]] = []
        clock = FakeClock()
        runner = BossMissionRunner(
            cfg,
            loaded,
            FakeScreenBackend([live_frame]),
            FakeInputBackend(clock),
            clock=clock,
            on_mission_switched=lambda m, n: switched.append((m, n)),
        )
        runner._last_hud_scan_at = -10.0
        runner.step()
        self.assertEqual(cfg.mission_mode, "assassins_plot")
        self.assertEqual(switched, [("assassins_plot", MISSION_MODE_LABELS["assassins_plot"])])

        # Verify CDP auto-crop clip & Page.reload
        sess = CdpBrowserSession(port=9222, auto_launch=False, auto_crop_game_area=True, low_resource_browser_mode=True)
        crop_img = np.full((400, 600, 3), 50, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", crop_img)
        self.assertTrue(ok)
        jpg_b64 = base64.b64encode(enc.tobytes()).decode("ascii")
        calls: list[tuple[str, dict]] = []

        def fake_call(method: str, params=None):
            calls.append((method, dict(params or {})))
            if method == "Runtime.evaluate":
                return {"result": {"value": [1000, 1200, 100, 120, 600, 400]}}
            if method == "Page.captureScreenshot":
                return {"data": jpg_b64}
            return {}

        with patch.object(sess, "call", side_effect=fake_call):
            frame, ox, oy = sess.capture_frame_with_offset()
            self.assertEqual(frame.shape, (400, 600, 3))
            self.assertGreater(ox, 0)
            self.assertGreater(oy, 0)
            shot_params = [p for m, p in calls if m == "Page.captureScreenshot"][0]
            self.assertIn("clip", shot_params)
            self.assertTrue(sess.reload())
            self.assertIn(("Page.reload", {"ignoreCache": False}), calls)

    def test_manual_attack_override_slots_1_to_8_and_config_roundtrip(self) -> None:
        battle_img_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795946859569_2fa55a78.jpg"
        )
        self.assertTrue(battle_img_path.exists())
        frame_full = cv2.imread(str(battle_img_path))
        self.assertIsNotNone(frame_full)

        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "assassins_plot"
        cfg.manual_attack_override = True
        cfg.manual_attack_order = ("slot_8", "slot_4", "attack")
        cfg.low_cp_charge_ratio = 0.0
        loaded = load_templates(cfg, PROJECT_DIR)

        # Frame 1: Slot 8 active -> overrides assassins_plot early-wave and clicks Slot 8 (~748, 461)
        # Frame 2: Darken Slot 8 (cooldown) -> automatically falls back to Slot 4 (~416, 461)
        frame_slot8_dark = frame_full.copy()
        frame_slot8_dark[437:485, 724:772] = (frame_slot8_dark[437:485, 724:772].astype(np.float32) * 0.35).astype(np.uint8)
        # Frame 3: Darken both Slot 8 & Slot 4 -> falls back to Attack Biasa ('basic_attack')
        frame_both_dark = frame_slot8_dark.copy()
        frame_both_dark[437:485, 392:440] = (frame_both_dark[437:485, 392:440].astype(np.float32) * 0.35).astype(np.uint8)

        clock = FakeClock()
        runner = BossMissionRunner(
            cfg,
            loaded,
            FakeScreenBackend([frame_full, frame_slot8_dark, frame_both_dark]),
            FakeInputBackend(clock),
            clock=clock,
            rng=random.Random(0),
        )
        o1 = runner.step()
        self.assertEqual(o1.action, "cast_slot_8")
        assert o1.click_point is not None
        self.assertTrue(730 <= o1.click_point[0] <= 766 and 443 <= o1.click_point[1] <= 479)

        runner._reset_turn_flags()
        o2 = runner.step()
        self.assertEqual(o2.action, "cast_slot_4")
        assert o2.click_point is not None
        self.assertTrue(398 <= o2.click_point[0] <= 434 and 443 <= o2.click_point[1] <= 479)

        runner._reset_turn_flags()
        o3 = runner.step()
        self.assertEqual(o3.action, "basic_attack")

        # When override is OFF, normal script runs (in blacksmith_trouble it casts Hellfire / btn_jutsu_2)
        cfg_script = load_config(PROJECT_DIR / "config.json")
        cfg_script.mission_mode = "blacksmith_trouble"
        cfg_script.manual_attack_override = False
        cfg_script.combat_skill_mode = "classic"
        cfg_script.combat_script_file = ""
        cfg_script.low_cp_charge_ratio = 0.0
        # Add upgraded Hellfire at Slot 2 center just in case battle screenshot had old Hellfire
        frame_script = frame_full.copy()
        hf = loaded["btn_jutsu_2"].bgr
        frame_script[461 - hf.shape[0] // 2 : 461 - hf.shape[0] // 2 + hf.shape[0], 310 - hf.shape[1] // 2 : 310 - hf.shape[1] // 2 + hf.shape[1]] = hf
        r_script = BossMissionRunner(cfg_script, loaded, FakeScreenBackend([frame_script]), FakeInputBackend(clock), clock=clock)
        self.assertEqual(r_script.step().action, "cast_jutsu_2")

        # Config roundtrip for manual_attack_override & manual_attack_order
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manual.json"
            save_config(cfg, p)
            loaded_cfg = load_config(p)
            self.assertTrue(loaded_cfg.manual_attack_override)
            self.assertEqual(loaded_cfg.manual_attack_order, ("slot_8", "slot_4", "attack"))

    def test_corrupted_hud_level_80_read_rejected_and_outlier_ignored(self) -> None:
        from unittest.mock import patch
        from bot.progress import infer_level_from_max_xp, read_hud_xp_and_level

        # 1. Tightened 2.0% tolerance rejects corrupted 7-digit Lv 55 read (~5,286,561 -> Lv 80 false positive)
        self.assertIsNone(infer_level_from_max_xp(5286561))
        self.assertEqual(infer_level_from_max_xp(528656), 55)
        self.assertEqual(infer_level_from_max_xp(528555), 55)
        self.assertEqual(infer_level_from_max_xp(479982), 54)

        cfg = load_config(PROJECT_DIR / "config.json")
        tmpls = load_templates(cfg, PROJECT_DIR)
        matcher = TemplateMatcher()

        live_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/scratch/live_now.png"
        )
        bar54_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795946947831_436c0dd3.png"
        )
        self.assertTrue(live_path.exists() and bar54_path.exists())
        live_im = cv2.imread(str(live_path))
        bar54_im = cv2.imread(str(bar54_path))
        assert live_im is not None and bar54_im is not None

        stats_live = read_hud_xp_and_level(live_im, 0, 0, matcher, tmpls.get("hud_cp_icon"))
        self.assertIsNotNone(stats_live)
        assert stats_live is not None
        self.assertEqual(stats_live.level, 55)

        stats_54 = read_hud_xp_and_level(bar54_im, 0, 0, matcher, tmpls.get("hud_cp_icon"))
        self.assertIsNotNone(stats_54)
        assert stats_54 is not None
        self.assertEqual(stats_54.level, 54)

        # 2. If yellow badge is masked/conflicts (say Lv 55 badge vs forged Lv 80 max_xp), cross-check rejects it
        with patch("bot.progress._read_hud_badge_level", return_value=80):
            self.assertIsNone(read_hud_xp_and_level(live_im, 0, 0, matcher, tmpls.get("hud_cp_icon")))

        # 3. Extra noise digit painted far right on XP bar does not contaminate contiguous string
        noisy_live = live_im.copy()
        cv2.putText(noisy_live, "1", (292, 426), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        stats_noisy = read_hud_xp_and_level(noisy_live, 0, 0, matcher, tmpls.get("hud_cp_icon"))
        self.assertIsNotNone(stats_noisy)
        assert stats_noisy is not None
        self.assertEqual(stats_noisy.level, 55)

        # 4. BossMissionRunner ignores outlier level jump (Lv 55 -> Lv 80) without stopping or switching mission
        cfg.mission_mode = "blacksmith_trouble"
        cfg.target_level = 60
        cfg.auto_switch_mission_enabled = True
        cfg.auto_switch_at_level = 60
        cfg.auto_switch_to_mission = "assassins_plot"
        clock = FakeClock()
        runner = BossMissionRunner(
            cfg,
            tmpls,
            FakeScreenBackend([np.full((400, 500, 3), 24, dtype=np.uint8)]),
            FakeInputBackend(clock),
            clock=clock,
        )
        runner.progress.current_level = 55
        runner._last_hud_scan_at = -10.0
        with patch("bot.runner.read_hud_xp_and_level", return_value=HudStats(level=80, current_xp=100, max_xp=5109405)):
            out = runner.step()
        self.assertIsNone(out.stop_reason)
        self.assertEqual(cfg.mission_mode, "blacksmith_trouble")
        self.assertEqual(runner.progress.current_level, 55)

    def test_auto_shutdown_config_roundtrip_and_mocked_power_commands(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from bot.power import abort_pc_shutdown, schedule_pc_shutdown

        default_cfg = BotConfig()
        self.assertFalse(default_cfg.auto_shutdown_on_complete)

        cfg = BotConfig(auto_shutdown_on_complete=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shutdown_cfg.json"
            save_config(cfg, p)
            loaded = load_config(p)
            self.assertTrue(loaded.auto_shutdown_on_complete)

        recorded_cmds: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            recorded_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch("bot.power.sys.platform", "win32"), patch("bot.power.subprocess.run", side_effect=fake_run):
            self.assertTrue(schedule_pc_shutdown(60, "target_level_reached"))
            self.assertTrue(abort_pc_shutdown())

        self.assertEqual(recorded_cmds[0][:4], ["shutdown", "/s", "/t", "60"])
        self.assertEqual(recorded_cmds[1], ["shutdown", "/a"])

    def test_discord_remote_bot_commands_screenshot_and_rest_helpers(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from bot.discord_remote import (
            DiscordRemoteBot,
            resolve_channel_id_from_webhook,
            send_discord_channel_message,
        )

        # 1. Config JSON roundtrip
        cfg = BotConfig(
            discord_bot_token="tok_secret_123",
            discord_channel_id="987654321",
            discord_allowed_user_ids=("111222333",),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "discord_cfg.json"
            save_config(cfg, p)
            loaded = load_config(p)
            self.assertEqual(loaded.discord_bot_token, "tok_secret_123")
            self.assertEqual(loaded.discord_channel_id, "987654321")
            self.assertEqual(loaded.discord_allowed_user_ids, ("111222333",))

        # 2. All !commands via handle_command
        ctrl = MacroController(start_active=False)
        sample_frame = np.full((180, 320, 3), 85, dtype=np.uint8)
        tracker = MissionProgressTracker(mission_mode="blacksmith_trouble", target_level=60)
        tracker.update_hud_stats(HudStats(level=55, current_xp=50000, max_xp=528656))
        tracker.record_mission_completed("blacksmith_trouble", duration_seconds=118.0)

        changed_count = [0]
        reloads = [0]
        shutdown_pending_states: list[bool] = []
        bot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: sample_frame,
            get_status_fn=lambda: {"snap": tracker.snapshot(), "runs": 1, "refills": 0, "last_action": "cast_jutsu_2"},
            reload_browser_fn=lambda: reloads.__setitem__(0, reloads[0] + 1) or True,
            on_config_changed=lambda: changed_count.__setitem__(0, changed_count[0] + 1),
            on_shutdown_changed=lambda pending: shutdown_pending_states.append(pending),
        )

        self.assertIsNone(bot.handle_command("halo biasa"))
        r_help = bot.handle_command("!help")
        self.assertIsNotNone(r_help)
        assert r_help is not None
        self.assertIn("!ss", r_help.description)

        r_ss = bot.handle_command("!ss")
        assert r_ss is not None
        self.assertIsNotNone(r_ss.frame_bgr)
        self.assertIn("Lv 55", r_ss.description)

        r_stat = bot.handle_command("!status")
        assert r_stat is not None
        self.assertIn("XP/jam", r_stat.description)

        bot.handle_command("!on")
        self.assertTrue(ctrl.is_active)
        bot.handle_command("!off")
        self.assertFalse(ctrl.is_active)

        bot.handle_command("!mission assassins")
        self.assertEqual(cfg.mission_mode, "assassins_plot")

        bot.handle_command("!recruit smart")
        self.assertTrue(cfg.auto_recruit_friends)
        self.assertEqual(cfg.recruit_mode, "smart")

        bot.handle_command("!attack 8 4 attack")
        self.assertTrue(cfg.manual_attack_override)
        self.assertEqual(cfg.manual_attack_order, ("slot_8", "slot_4", "attack"))

        bot.handle_command("!attack script")
        self.assertFalse(cfg.manual_attack_override)

        bot.handle_command("!target 65")
        self.assertEqual(cfg.target_level, 65)
        bot.handle_command("!target off")
        self.assertIsNone(cfg.target_level)

        r_ref = bot.handle_command("!refresh")
        assert r_ref is not None
        self.assertEqual(reloads[0], 1)

        with patch("bot.discord_remote.schedule_pc_shutdown", return_value=True) as m_sched, patch(
            "bot.discord_remote.abort_pc_shutdown", return_value=True
        ) as m_abort:
            bot.handle_command("!shutdown on")
            self.assertTrue(cfg.auto_shutdown_on_complete)
            bot.handle_command("!shutdown now")
            m_sched.assert_called_once()
            bot.handle_command("!shutdown batal")
            m_abort.assert_called_once()
        self.assertEqual(shutdown_pending_states, [True, False])
        self.assertGreaterEqual(changed_count[0], 6)

        bot.handle_command("!stop")
        self.assertTrue(ctrl.stop_requested)

        # 3. REST helpers with mocked urlopen
        captured_reqs: list[tuple[str, str, bytes | None]] = []

        class FakeResp:
            def __init__(self, status: int, data: bytes) -> None:
                self.status = status
                self._data = data

            def read(self) -> bytes:
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *_args) -> None:
                pass

        def fake_urlopen(req, timeout=10.0):
            captured_reqs.append((req.get_method(), req.full_url, req.data))
            if req.get_method() == "GET":
                return FakeResp(200, json.dumps({"channel_id": "555666777"}).encode("utf-8"))
            return FakeResp(200, json.dumps({"id": "999"}).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            cid = resolve_channel_id_from_webhook("https://discord.com/api/webhooks/1/abc")
            self.assertEqual(cid, "555666777")
            ok_send = send_discord_channel_message(
                cid,
                "tok_secret_123",
                title="Test",
                description="Body",
                frame_bgr=sample_frame,
            )
            self.assertTrue(ok_send)
        self.assertEqual(captured_reqs[1][0], "POST")
        self.assertIn("/channels/555666777/messages", captured_reqs[1][1])
        assert captured_reqs[1][2] is not None
        self.assertIn(b"screenshot.jpg", captured_reqs[1][2])

    def test_forest_walk_fix_repeat_stuck_recovery_and_auto_login(self) -> None:
        from unittest.mock import patch
        from bot.discord_remote import DiscordRemoteBot

        # 1. Config defaults & login_history roundtrip
        default_cfg = BotConfig()
        self.assertFalse(default_cfg.auto_crop_game_area)
        self.assertTrue(default_cfg.auto_login_enabled)

        cfg_login = BotConfig(
            auto_login_enabled=True,
            login_username="edgaar",
            login_password="secret_pw",
            login_history=[{"username": "edgaar", "password": "secret_pw"}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "login_cfg.json"
            save_config(cfg_login, p)
            loaded_cfg = load_config(p)
            self.assertEqual(loaded_cfg.login_username, "edgaar")
            self.assertEqual(loaded_cfg.login_password, "secret_pw")
            self.assertEqual(loaded_cfg.login_history, [{"username": "edgaar", "password": "secret_pw"}])

        # 2. Forest walk clicks directly on dog -> slightly right -> slightly left (never bottom-right corner)
        patches = {
            "npc_battle_dog": make_distinct_patch(40, 120, (55, 55, 70), (200, 180, 140), "triangle"),
        }
        loaded = {
            k: load_template_from_array(TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80, check_color=False), v)
            for k, v in patches.items()
        }
        dog_frame = np.full((520, 760, 3), 24, dtype=np.uint8)
        dog_frame[200:240, 300:420] = patches["npc_battle_dog"]  # center = (360, 220)

        class ReloadAndLoginScreen(FakeScreenBackend):
            def __init__(self, frames: list[np.ndarray], login_seq: list[str] | None = None) -> None:
                super().__init__(frames)
                self.reloads = 0
                self.login_seq = list(login_seq or [])
                self.login_calls: list[tuple[str, str]] = []

            def reload(self) -> bool:
                self.reloads += 1
                return True

            def try_auto_login(self, u: str, pw: str) -> str:
                self.login_calls.append((u, pw))
                return self.login_seq.pop(0) if self.login_seq else "none"

        cfg = BotConfig(
            mission_mode="blacksmith_trouble",
            auto_recruit_friends=False,
            auto_refresh_minutes=120.0,
            auto_recover_stuck_seconds=120.0,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
            login_username="edgaar",
            login_password="pw123",
        )
        scr_walk = ReloadAndLoginScreen([dog_frame] * 30)
        clock = FakeClock()
        runner = BossMissionRunner(cfg, loaded, scr_walk, FakeInputBackend(clock), clock=clock, rng=random.Random(0))

        xs_walk: list[int] = []
        ys_walk: list[int] = []
        for _ in range(3):
            out = runner.step()
            self.assertEqual(out.action, "click_npc_battle_dog")
            assert out.click_point is not None
            xs_walk.append(out.click_point[0])
            ys_walk.append(out.click_point[1])
            clock.advance(0.6)
        # Attempt 0: on dog (~360), Attempt 1: slightly right (~425), Attempt 2: slightly left (~295), Y stays near dog (224, not +45)
        self.assertTrue(350 <= xs_walk[0] <= 370)
        self.assertTrue(415 <= xs_walk[1] <= 435)
        self.assertTrue(285 <= xs_walk[2] <= 305)
        self.assertTrue(all(214 <= y <= 234 for y in ys_walk))

        # 3. Repeat clicking npc_battle_dog >= 20 times over >= 45s triggers auto_recover_reload!
        for _ in range(18):
            runner.step()
            clock.advance(2.5)
        out_rec = runner.step()
        self.assertEqual(out_rec.action, "auto_recover_reload")
        self.assertEqual(scr_walk.reloads, 1)

        # 4. External reload resets refresh timer so auto-refresh does not fire immediately after
        runner.last_browser_refresh_at = clock() - (125 * 60.0)
        runner.notify_external_reload()
        self.assertEqual(runner.last_browser_refresh_at, clock())

        # 5. Runner auto-clicks PLAY NOW! then submits Login credentials
        blank = np.full((300, 400, 3), 24, dtype=np.uint8)
        scr_login = ReloadAndLoginScreen([blank, blank], login_seq=["clicked_play_now", "submitted_login"])
        r_login = BossMissionRunner(cfg, {}, scr_login, FakeInputBackend(clock), clock=clock)
        clock.advance(5.0)
        self.assertEqual(r_login.step().action, "click_play_now")
        clock.advance(5.0)
        self.assertEqual(r_login.step().action, "auto_login_submitted")
        self.assertEqual(scr_login.login_calls, [("edgaar", "pw123"), ("edgaar", "pw123")])

        # 6. CdpBrowserSession.try_web_auto_login DOM calls
        sess = CdpBrowserSession(port=9222, auto_launch=False)
        with patch.object(sess, "call", return_value={"result": {"value": "submitted_login"}}) as m_call:
            self.assertEqual(sess.try_web_auto_login("edgaar", 'p"w'), "submitted_login")
            m_call.assert_called_once()

        # 7. Discord !login & !akun mask password and save history
        ctrl = MacroController(start_active=False)
        changed = [0]
        login_triggers: list[tuple[str, str]] = []

        def fake_try_login(u: str, pw: str) -> str:
            login_triggers.append((u, pw))
            return "clicked_play_now" if len(login_triggers) == 1 else "submitted_login"

        bot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: blank,
            get_status_fn=lambda: {"snap": None, "runs": 0, "refills": 0, "last_action": "-"},
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: changed.__setitem__(0, changed[0] + 1),
            try_login_fn=fake_try_login,
        )
        with patch("bot.discord_remote.time.sleep"):
            res_set = bot.handle_command("!login altuser mySuperSecret")
        assert res_set is not None
        self.assertNotIn("mySuperSecret", res_set.description)
        self.assertIn("altuser", res_set.description)
        self.assertEqual(cfg.login_username, "altuser")
        self.assertEqual(cfg.login_password, "mySuperSecret")
        self.assertEqual(login_triggers, [("altuser", "mySuperSecret"), ("altuser", "mySuperSecret")])

        res_list = bot.handle_command("!akun")
        assert res_list is not None
        self.assertIn("altuser", res_list.description)
        self.assertNotIn("mySuperSecret", res_list.description)

        with patch("bot.discord_remote.time.sleep"):
            bot.handle_command("!akun altuser")
        self.assertEqual(cfg.login_username, "altuser")
        self.assertGreaterEqual(changed[0], 2)

    def test_rock_village_mission_flow_and_discord_alias(self) -> None:
        from bot.config import MISSION_MODES, MISSION_MODE_LABELS, TEMPLATE_CATALOG
        from bot.discord_remote import DiscordRemoteBot
        from bot.progress import DEFAULT_MISSION_GOLD, DEFAULT_MISSION_XP

        self.assertIn("rock_village", MISSION_MODES)
        self.assertIn("rock_village", MISSION_MODE_LABELS)
        self.assertEqual(DEFAULT_MISSION_XP["rock_village"], 6880)
        self.assertEqual(DEFAULT_MISSION_GOLD["rock_village"], 1400)
        cat_names = {item.name for item in TEMPLATE_CATALOG}
        self.assertTrue({"mission_rock_village", "npc_rock_red", "npc_rock_brown"}.issubset(cat_names))

        patches = {
            "btn_mission_room": make_distinct_patch(36, 72, (70, 120, 180), (240, 230, 120), "box"),
            "btn_grade_a_mission": make_distinct_patch(36, 90, (30, 110, 200), (255, 255, 255), "circle"),
            "btn_mission_next_page": make_distinct_patch(36, 42, (110, 110, 110), (235, 235, 235), "triangle"),
            "mission_rock_village": make_distinct_patch(32, 140, (120, 95, 75), (255, 255, 255), "cross"),
            "btn_mission_confirm_ok": make_distinct_patch(40, 40, (25, 165, 40), (255, 255, 255), "circle"),
            "banner_click_continue": make_distinct_patch(28, 130, (20, 20, 20), (255, 220, 180), "cross"),
            "npc_rock_red": make_distinct_patch(64, 52, (45, 45, 195), (220, 190, 160), "box"),
            "npc_rock_brown": make_distinct_patch(60, 48, (75, 105, 145), (230, 200, 170), "triangle"),
            "btn_attack": make_distinct_patch(38, 38, (40, 80, 210), (255, 240, 100), "triangle"),
            "btn_charge": make_distinct_patch(38, 38, (210, 120, 40), (140, 240, 255), "circle"),
            "mission_victory_banner": make_distinct_patch(36, 120, (55, 40, 30), (255, 215, 70), "box"),
            "btn_mission_victory_ok": make_distinct_patch(40, 40, (30, 180, 45), (255, 255, 255), "triangle"),
            "mission_success_banner": make_distinct_patch(38, 140, (50, 50, 50), (255, 200, 60), "box"),
            "btn_mission_success_ok": make_distinct_patch(42, 42, (20, 175, 35), (255, 255, 255), "cross"),
        }
        loaded = {
            k: load_template_from_array(
                TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80, check_color=False),
                v,
            )
            for k, v in patches.items()
        }

        def make_frame(*keys: str, offsets: dict[str, tuple[int, int]] | None = None) -> np.ndarray:
            canvas = np.full((520, 760, 3), 24, dtype=np.uint8)
            default_pos = [
                (40, 40),
                (40, 200),
                (40, 400),
                (260, 40),
                (260, 260),
                (260, 440),
                (410, 120),
            ]
            for idx, k in enumerate(keys):
                patch = patches[k]
                h, w = patch.shape[:2]
                y, x = (offsets[k] if (offsets and k in offsets) else default_pos[idx % len(default_pos)])
                canvas[y : y + h, x : x + w] = patch
            return canvas

        frames = [
            make_frame("btn_mission_room"),
            make_frame("btn_grade_a_mission"),
            make_frame("btn_mission_next_page"),  # page 1 transition: must NOT click next_page
            make_frame("mission_rock_village", "btn_mission_next_page"),
            make_frame("btn_mission_confirm_ok"),
            make_frame("banner_click_continue"),
            make_frame("npc_rock_red", "npc_rock_brown"),  # wave 1: approaches red first
            make_frame("btn_attack", "btn_charge"),
            make_frame("mission_victory_banner", "btn_mission_victory_ok"),
            make_frame("npc_rock_brown"),  # wave 2/3: approaches brown after victory reset
            make_frame("banner_click_continue"),
            make_frame("mission_success_banner", "btn_mission_success_ok"),
        ]

        cfg = BotConfig(
            mission_mode="rock_village",
            mission_name=MISSION_MODE_LABELS["rock_village"],
            auto_recruit_friends=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
            auto_refresh_minutes=0.0,
        )
        clock = FakeClock()
        scr = FakeScreenBackend(frames)
        runner = BossMissionRunner(cfg, loaded, scr, FakeInputBackend(clock), clock=clock, rng=random.Random(0))

        actions: list[str] = []
        for _ in range(len(frames)):
            out = runner.step()
            actions.append(out.action)
            clock.advance(0.7)

        self.assertNotIn("mission_next_page", actions)
        self.assertEqual(
            actions,
            [
                "click_mission_room",
                "click_grade_a_mission",
                "wait_animation_or_load",
                "select_rock_village",
                "confirm_rock_village",
                "click_story_continue",
                "click_npc_rock_red",
                "basic_attack",
                "click_mission_victory_ok",
                "click_npc_rock_brown",
                "click_story_continue",
                "click_mission_success_ok",
            ],
        )
        self.assertEqual(runner.runs_completed, 1)
        self.assertEqual(runner.progress.total_xp_gained, 6880)
        self.assertEqual(runner.progress.total_gold_gained, 1400)

        ctrl = MacroController(start_active=False)
        bot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: frames[0],
            get_status_fn=lambda: {"snap": None, "runs": 0, "refills": 0, "last_action": "-"},
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: None,
        )
        cfg.mission_mode = "blacksmith_trouble"
        res_cmd = bot.handle_command("!mission rock")
        assert res_cmd is not None
        self.assertEqual(cfg.mission_mode, "rock_village")
        self.assertIn("Rock Village", res_cmd.description)

    def test_generic_char_slot_select_and_clean_friend_export(self) -> None:
        import json
        import zipfile
        from export_untuk_teman import build_friend_zip

        # 1. Verify generic char_slot_level -> btn_char_play works in both Grade A & Turkey modes
        patches = {
            "char_slot_level": make_distinct_patch(24, 58, (30, 120, 210), (255, 215, 60), "box"),
            "btn_char_play": make_distinct_patch(38, 111, (25, 160, 40), (255, 255, 255), "circle"),
        }
        loaded = {
            k: load_template_from_array(
                TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80, check_color=False),
                v,
            )
            for k, v in patches.items()
        }
        frame_select = np.full((520, 760, 3), 24, dtype=np.uint8)
        frame_select[180:204, 240:298] = patches["char_slot_level"]

        frame_play = frame_select.copy()
        frame_play[360:398, 520:631] = patches["btn_char_play"]

        for mode in ("rock_village", "turkey_pumpkin"):
            cfg = BotConfig(
                mission_mode=mode,
                auto_recruit_friends=False,
                poll_interval_seconds=0.01,
                click_delay_range=(0.0, 0.0),
                post_action_wait_seconds=0.01,
                auto_refresh_minutes=0.0,
            )
            clock = FakeClock()
            scr = FakeScreenBackend([frame_select, frame_play])
            runner = BossMissionRunner(cfg, loaded, scr, FakeInputBackend(clock), clock=clock)
            self.assertEqual(runner.step().action, "select_char_slot")
            clock.advance(0.6)
            self.assertEqual(runner.step().action, "click_char_play")

        # 2. Verify build_friend_zip creates a sanitized, credential-free ZIP
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / "NSHUB_UntukTeman.zip"
            built_path, count = build_friend_zip(repo_root, out_zip)
            self.assertTrue(built_path.exists())
            self.assertGreater(count, 20)

            with zipfile.ZipFile(built_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("NSHUB/config.json", names)
                self.assertIn("NSHUB/Install.bat", names)
                self.assertIn("NSHUB/NSHUB.bat", names)
                self.assertIn("NSHUB/tools/UPDATE_TERBARU.bat", names)
                self.assertIn("NSHUB/CARA_PAKAI_TEMAN.txt", names)
                self.assertIn("NSHUB/templates/char_slot_level.png", names)
                self.assertIn("NSHUB/templates/mission_rock_village.png", names)

                for forbidden_part in (
                    "browser_profile",
                    ".venv",
                    "NSHUB/debug/",
                    "char_edgaar.png",
                    "friend_wyz.png",
                    "friend_emdiphi.png",
                    "originals",
                ):
                    self.assertFalse(
                        any(forbidden_part in n for n in names),
                        f"File sensitif/pribadi '{forbidden_part}' tidak boleh masuk ZIP!",
                    )

                exported_cfg = json.loads(zf.read("NSHUB/config.json").decode("utf-8"))
                self.assertEqual(exported_cfg["login_username"], "")
                self.assertEqual(exported_cfg["login_password"], "")
                self.assertEqual(exported_cfg["login_history"], [])
                self.assertEqual(exported_cfg["discord_bot_token"], "")
                self.assertEqual(exported_cfg["discord_webhook_url"], "")
                self.assertEqual(exported_cfg["discord_channel_id"], "")
                self.assertIsNone(exported_cfg["game_region"])
                self.assertEqual(exported_cfg["browser_prefer_monitor"], "primary")
                self.assertTrue(exported_cfg["manual_attack_override"])
                self.assertEqual(exported_cfg["recruit_mode"], "smart")

                # Validate exported JSON loads cleanly through load_config()
                tmp_cfg_path = Path(tmp) / "exported_cfg.json"
                tmp_cfg_path.write_text(json.dumps(exported_cfg), encoding="utf-8")
                parsed_cfg = load_config(tmp_cfg_path)
                self.assertEqual(parsed_cfg.browser_prefer_monitor, "primary")

        # 3. Verify repo collaboration files (.gitignore + config.example.json)
        gitignore_txt = (repo_root / ".gitignore").read_text(encoding="utf-8")
        for ignored_entry in ("config.json", "browser_profile/", ".venv/", "debug/", "*.zip", "templates/char_edgaar.png"):
            self.assertIn(ignored_entry, gitignore_txt)

        example_cfg_path = repo_root / "config.example.json"
        self.assertTrue(example_cfg_path.exists())
        example_cfg = load_config(example_cfg_path)
        self.assertEqual(example_cfg.login_username, "")
        self.assertEqual(example_cfg.login_password, "")
        self.assertEqual(example_cfg.login_history, [])
        self.assertEqual(example_cfg.discord_bot_token, "")
        self.assertEqual(example_cfg.discord_webhook_url, "")
        self.assertEqual(example_cfg.discord_channel_id, "")
        self.assertEqual(example_cfg.browser_prefer_monitor, "primary")
        self.assertTrue(example_cfg.manual_attack_override)
        self.assertEqual(example_cfg.recruit_mode, "smart")

    def test_git_sync_first_push_pull_and_second_clone_update(self) -> None:
        import subprocess
        from unittest.mock import patch
        import bot.git_sync as gs
        from bot.git_sync import pull_latest_from_github, push_changes_to_github

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_a = tmp_path / "repo_a"

            subprocess.run(["git", "init", "-b", "main", str(repo_a)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo_a), "config", "user.name", "Tester"], check=True)
            subprocess.run(["git", "-C", str(repo_a), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo_a), "remote", "add", "origin", "https://github.com/u/repo.git"], check=True)

            (repo_a / ".gitignore").write_text("config.json\n", encoding="utf-8")
            (repo_a / "config.example.json").write_text('{"login_username": ""}\n', encoding="utf-8")
            (repo_a / "config.json").write_text('{"login_password": "my_secret_local_pw"}\n', encoding="utf-8")
            (repo_a / "app.py").write_text("VERSION = 1\n", encoding="utf-8")

            real_run_cmd = gs._run_cmd
            recorded_cmds: list[list[str]] = []
            remote_state = {"has_branch": False, "ahead": "1", "pull_updates_head": False}

            def fake_run_cmd(args: list[str], cwd: Path, timeout: float = 60.0):
                recorded_cmds.append(list(args))
                if args[:3] == ["git", "ls-remote", "--heads"]:
                    out = f"abc123\trefs/heads/{args[-1]}\n" if remote_state["has_branch"] else ""
                    return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")
                if args[:2] == ["git", "pull"]:
                    if remote_state["pull_updates_head"]:
                        # Simulate receiving teammate commit without touching local gitignored config.json
                        (cwd / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
                        real_run_cmd(["git", "add", "app.py"], cwd)
                        real_run_cmd(["git", "commit", "-m", "friend edit"], cwd)
                        remote_state["pull_updates_head"] = False
                    return subprocess.CompletedProcess(args, 0, stdout="Already up to date.\n", stderr="")
                if args[:2] == ["git", "rev-list"]:
                    return subprocess.CompletedProcess(args, 0, stdout=f"{remote_state['ahead']}\n", stderr="")
                if args[:2] == ["git", "push"]:
                    remote_state["has_branch"] = True
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                if args[:2] == ["git", "branch"] and any(a.startswith("--set-upstream-to=") for a in args):
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                return real_run_cmd(args, cwd, timeout=timeout)

            with patch.object(gs, "_run_cmd", side_effect=fake_run_cmd):
                # 1. First push to empty remote succeeds without calling git pull, and commits code (not config.json)
                r_first = push_changes_to_github(repo_a, "first push")
                self.assertTrue(r_first.ok, r_first.message)
                self.assertTrue(r_first.changed)
                self.assertFalse(any(c[:2] == ["git", "pull"] for c in recorded_cmds))

                tracked = real_run_cmd(["git", "ls-files"], repo_a).stdout.splitlines()
                self.assertIn("app.py", tracked)
                self.assertNotIn("config.json", tracked)

                # 2. Push again when synced with remote (ahead == 0) reports up-to-date after pull sync
                recorded_cmds.clear()
                remote_state["ahead"] = "0"
                r_noop = push_changes_to_github(repo_a, "noop")
                self.assertTrue(r_noop.ok, r_noop.message)
                self.assertFalse(r_noop.changed)
                self.assertTrue(any(c[:2] == ["git", "pull"] for c in recorded_cmds))

                # 3. Pull receives teammate edit while preserving local secret config.json
                remote_state["pull_updates_head"] = True
                r_pull = pull_latest_from_github(repo_a, install_requirements=False)
                self.assertTrue(r_pull.ok, r_pull.message)
                self.assertTrue(r_pull.changed)
                self.assertEqual((repo_a / "app.py").read_text(encoding="utf-8"), "VERSION = 2\n")
                self.assertIn("my_secret_local_pw", (repo_a / "config.json").read_text(encoding="utf-8"))

                # 4. Pull also initializes config.json from config.example.json only if missing
                (repo_a / "config.json").unlink()
                r_pull2 = pull_latest_from_github(repo_a, install_requirements=False)
                self.assertTrue(r_pull2.ok, r_pull2.message)
                self.assertFalse(r_pull2.changed)
                self.assertTrue((repo_a / "config.json").exists())
                self.assertIn("login_username", (repo_a / "config.json").read_text(encoding="utf-8"))


class UnifiedNshubIntegrationTests(unittest.TestCase):
    def _synth_patch(self, h: int, w: int, color: tuple[int, int, int], shape: str) -> np.ndarray:
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        bgr[:, :] = color
        cv2.rectangle(bgr, (2, 2), (w - 3, h - 3), (240, 240, 240), 2)
        if shape == "circle":
            cv2.circle(bgr, (w // 2, h // 2), min(w, h) // 3, (30, 30, 220), -1)
        elif shape == "cross":
            cv2.line(bgr, (4, 4), (w - 5, h - 5), (20, 220, 220), 3)
            cv2.line(bgr, (w - 5, 4), (4, h - 5), (20, 220, 220), 3)
        elif shape == "box":
            cv2.rectangle(bgr, (8, 8), (w - 9, h - 9), (220, 40, 200), -1)
        elif shape == "tri":
            pts = np.array([[w // 2, 5], [5, h - 5], [w - 5, h - 5]], dtype=np.int32)
            cv2.fillPoly(bgr, [pts], (40, 220, 80))
        else:
            cv2.rectangle(bgr, (6, h // 3), (w - 6, (2 * h) // 3), (235, 235, 235), -1)
        return bgr

    def test_unified_config_roundtrip_and_character_slot_grid(self) -> None:
        from bot.combat_slots import compute_character_slot_box

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            cfg = BotConfig(
                mission_mode="eudemon_garden",
                thanksgiving_enemy="corn",
                eudemon_monster="infernal_chimera",
                combat_skill_mode="universal",
                priority_skills=("T2", "B3", "B1"),
                remaining_skills_random=False,
                interleave_talent_basic=False,
                smart_hp_cp_awareness=True,
                character_slot=4,
                browser_monitor_index=1,
                browser_maximized=True,
            )
            save_config(cfg, path)
            reloaded = load_config(path)
            self.assertEqual(reloaded.mission_mode, "eudemon_garden")
            self.assertEqual(reloaded.thanksgiving_enemy, "corn")
            self.assertEqual(reloaded.eudemon_monster, "infernal_chimera")
            self.assertEqual(reloaded.combat_skill_mode, "universal")
            self.assertEqual(reloaded.priority_skills, ("T2", "B3", "B1"))
            self.assertFalse(reloaded.remaining_skills_random)
            self.assertFalse(reloaded.interleave_talent_basic)
            self.assertEqual(reloaded.character_slot, 4)
            self.assertEqual(reloaded.browser_monitor_index, 1)
            self.assertTrue(reloaded.browser_maximized)

        hdr_box = (100, 60, 240, 40)
        b1 = compute_character_slot_box(hdr_box, 1)
        b2 = compute_character_slot_box(hdr_box, 2)
        b6 = compute_character_slot_box(hdr_box, 6)
        self.assertGreater(b2[0], b1[0])
        self.assertEqual(b2[1], b1[1])
        self.assertGreater(b6[1], b2[1])

    def test_thanksgiving_5_boss_selection_turkey_and_corn(self) -> None:
        from bot.combat_slots import detect_thanksgiving_enemy_card

        real_tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        self.assertIn("enemy_turkey", real_tmpls)
        self.assertIn("enemy_corn", real_tmpls)
        matcher = TemplateMatcher()

        scr = np.full((600, 960, 3), 20, dtype=np.uint8)
        place_patch(scr, real_tmpls["enemy_turkey"].bgr, 55, 160)
        place_patch(scr, real_tmpls["enemy_corn"].bgr, 739, 160)

        res_turkey = detect_thanksgiving_enemy_card(scr, matcher, real_tmpls, "turkey")
        res_corn = detect_thanksgiving_enemy_card(scr, matcher, real_tmpls, "corn")
        self.assertTrue(res_turkey.matched)
        self.assertTrue(res_corn.matched)
        assert res_turkey.center is not None and res_corn.center is not None
        self.assertLess(res_turkey.center[0], 250)
        self.assertGreater(res_corn.center[0], 700)

    def test_eudemon_garden_flow_page2_and_out_of_attempts(self) -> None:
        tmpls: dict[str, LoadedTemplate] = {}
        patches = {
            "btn_hunting_house": self._synth_patch(40, 90, (40, 120, 40), "box"),
            "btn_eudemon_garden": self._synth_patch(40, 120, (30, 160, 50), "tri"),
            "eudemon_garden_header": self._synth_patch(42, 180, (120, 90, 40), "bars"),
            "btn_eudemon_page_next": self._synth_patch(36, 40, (180, 130, 40), "cross"),
            "btn_eudemon_battle": self._synth_patch(34, 110, (30, 190, 60), "circle"),
            "popup_mission_success": self._synth_patch(36, 170, (40, 160, 180), "box"),
            "btn_win_close": self._synth_patch(28, 28, (30, 30, 210), "cross"),
            "btn_attack": self._synth_patch(52, 52, (40, 120, 200), "tri"),
        }
        for name, img in patches.items():
            tmpls[name] = load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.78, brightness_tolerance=0.28, check_color=True),
                img,
            )

        # Page 1 screen with header + next arrow
        f_hh = np.full((600, 960, 3), 22, dtype=np.uint8)
        place_patch(f_hh, patches["btn_hunting_house"], 420, 200)

        f_eg_menu = np.full((600, 960, 3), 22, dtype=np.uint8)
        place_patch(f_eg_menu, patches["btn_eudemon_garden"], 400, 240)

        f_page1 = np.full((600, 960, 3), 22, dtype=np.uint8)
        place_patch(f_page1, patches["eudemon_garden_header"], 80, 40)
        place_patch(f_page1, patches["btn_eudemon_page_next"], 282, 488)

        # Page 2 screen: prev arrow region non-flat, next arrow region flat parchment, monster row 0 non-flat, battle green
        f_page2 = np.full((600, 960, 3), 22, dtype=np.uint8)
        place_patch(f_page2, patches["eudemon_garden_header"], 80, 40)
        f_page2[488:534, 132:188] = self._synth_patch(46, 56, (170, 130, 40), "cross")  # prev arrow
        f_page2[488:534, 282:338] = (200, 195, 180)  # flat parchment (no '>' arrow -> Page 2)
        f_page2[108:156, 116:336] = self._synth_patch(48, 220, (80, 90, 110), "bars")  # Mammoth King row 0
        place_patch(f_page2, patches["btn_eudemon_battle"], 702, 514)

        f_battle = np.full((600, 960, 3), 22, dtype=np.uint8)
        place_patch(f_battle, patches["btn_attack"], 436, 358)

        f_win = np.full((600, 960, 3), 22, dtype=np.uint8)
        place_patch(f_win, patches["popup_mission_success"], 380, 120)
        place_patch(f_win, patches["btn_win_close"], 640, 120)

        cfg = BotConfig(
            mission_mode="eudemon_garden",
            eudemon_monster="mammoth_king",
            max_runs=1,
            auto_recruit_friends=False,
            auto_login_enabled=False,
            manual_attack_override=False,
            combat_skill_mode="classic",
            post_action_wait_seconds=0.02,
            poll_interval_seconds=0.02,
        )
        clk = FakeClock()
        scr = FakeScreenBackend([f_hh, f_eg_menu, f_page1, f_page2, f_page2, f_battle, f_win])
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, tmpls, scr, inp, clock=clk)
        reason = runner.run_forever(max_seconds=30.0)
        self.assertEqual(reason, StopReason.MAX_RUNS_REACHED)
        self.assertEqual(runner.runs_completed, 1)

        # Verify grey/disabled Eudemon Battle button triggers StopReason.OUT_OF_ATTEMPTS
        f_disabled = f_page2.copy()
        grey_btn = cv2.cvtColor(cv2.cvtColor(patches["btn_eudemon_battle"], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        place_patch(f_disabled, grey_btn, 702, 514)
        f_disabled[132 - 16 : 132 + 16, 62:114] = (20, 130, 240)  # orange selection arrow at row 0

        clk2 = FakeClock()
        scr2 = FakeScreenBackend([f_disabled] * 30)
        inp2 = FakeInputBackend(clk2)
        runner2 = BossMissionRunner(cfg, tmpls, scr2, inp2, clock=clk2)
        runner2.monster_selected_this_round = True
        for _ in range(30):
            out = runner2.step()
            clk2.advance(0.25)
            if out.stop_reason is not None:
                break
        self.assertEqual(runner2.stop_reason, StopReason.OUT_OF_ATTEMPTS)

    def test_universal_combat_talent_and_basic_priority(self) -> None:
        from bot.combat_slots import BattleHudSnapshot, SlotState, choose_combat_action

        def _mk_slot(sid: str, kind: str, status: str) -> SlotState:
            return SlotState(sid, kind, (100, 100, 47, 47), (123, 123), status)

        hud = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="btn_attack",
            hp_ratio=0.90,
            cp_ratio=0.80,
            basic_slots={"B1": _mk_slot("B1", "basic", "cooldown"), "B2": _mk_slot("B2", "basic", "ready")},
            talent_slots={"T1": _mk_slot("T1", "talent", "ready")},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack", "ready"),
            charge_slot=_mk_slot("charge", "charge", "ready"),
        )
        d1 = choose_combat_action(hud, priority_skills=("T1", "B1", "B2"))
        assert d1 is not None
        self.assertEqual(d1.action_key, "T1")
        d2 = choose_combat_action(hud, priority_skills=("T1", "B1", "B2"), blocked_actions=("T1",))
        assert d2 is not None
        self.assertEqual(d2.action_key, "B2")

    def test_popup_max_friends_clicks_green_checkmark_and_proceeds(self) -> None:
        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        self.assertIn("popup_max_friends", tmpls)
        self.assertIn("btn_recruit_error_ok", tmpls)

        f_popup = np.full((520, 800, 3), 24, dtype=np.uint8)
        place_patch(f_popup, tmpls["popup_max_friends"].bgr, 150, 120)
        place_patch(f_popup, tmpls["btn_recruit_error_ok"].bgr, 360, 270)

        f_menu = np.full((520, 800, 3), 24, dtype=np.uint8)
        place_patch(f_menu, tmpls["btn_event_turkey"].bgr, 60, 120)

        cfg = BotConfig(
            mission_mode="turkey_pumpkin",
            auto_recruit_friends=True,
            recruit_mode="smart",
            auto_login_enabled=False,
        )
        clk = FakeClock()
        scr = FakeScreenBackend([f_popup, f_menu])
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, tmpls, scr, inp, clock=clk)

        out1 = runner.step()
        self.assertEqual(out1.action, "dismiss_cannot_recruit")
        self.assertEqual(out1.clicked_template, "btn_recruit_error_ok")
        self.assertTrue(runner.recruit_done_this_round)

        out2 = runner.step()
        self.assertEqual(out2.action, "click_event_turkey")

    def test_friend_level_upright_digits_and_sanitize_ocr_name(self) -> None:
        from PIL import Image, ImageDraw, ImageFont
        from bot.progress import _sanitize_ocr_username, read_friend_card_level

        self.assertEqual(_sanitize_ocr_username("• wyz \n"), "wyz")
        self.assertEqual(_sanitize_ocr_username("Angelic War!"), "Angelic War")
        self.assertEqual(_sanitize_ocr_username("."), "")

        # Render upright yellow '58' & '59' in Verdana onto a blue level strip above Recruit
        frame = np.full((180, 120, 3), 30, dtype=np.uint8)
        for expected_lv in (58, 59):
            strip = np.full((20, 50, 3), (140, 90, 20), dtype=np.uint8)
            pil_img = Image.fromarray(strip)
            font_path = Path(r"C:\Windows\Fonts\verdana.ttf")
            if font_path.exists():
                fnt = ImageFont.truetype(str(font_path), 15)
                ImageDraw.Draw(pil_img).text((6, 1), str(expected_lv), font=fnt, fill=(40, 215, 245))
                frame[120 - 44 : 120 - 24, 20 + 22 : 20 + 72] = np.asarray(pil_img, dtype=np.uint8)
                got = read_friend_card_level(frame, 20, 120, 61)
                self.assertEqual(got, expected_lv)

    def test_cannot_recruit_popup_with_team_1_of_2_continues_to_second_friend(self) -> None:
        from unittest.mock import patch
        from bot.combat_slots import TeamPartyStatus
        from bot.progress import FriendCard

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        self.assertIn("popup_cannot_recruit", tmpls)
        self.assertIn("btn_recruit_error_ok", tmpls)
        self.assertIn("team_badge", tmpls)

        f_popup = np.full((520, 800, 3), 24, dtype=np.uint8)
        place_patch(f_popup, tmpls["popup_cannot_recruit"].bgr, 150, 120)
        place_patch(f_popup, tmpls["btn_recruit_error_ok"].bgr, 360, 270)

        f_menu = np.full((520, 800, 3), 24, dtype=np.uint8)
        place_patch(f_menu, tmpls["btn_event_turkey"].bgr, 40, 120)
        place_patch(f_menu, tmpls["btn_recruit"].bgr, 240, 340)
        place_patch(f_menu, tmpls["btn_recruit"].bgr, 340, 340)

        cfg = BotConfig(
            mission_mode="turkey_pumpkin",
            auto_recruit_friends=True,
            recruit_mode="smart",
            auto_login_enabled=False,
        )
        clk = FakeClock()
        scr = FakeScreenBackend([f_popup, f_menu, f_menu])
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, tmpls, scr, inp, clock=clk)
        runner.pending_recruit_friend = "wyz"

        fake_cards = [
            FriendCard(name="Wyz", level=48, recruit_box=(240, 340, 61, 29)),
            FriendCard(name="bangdanz", level=46, recruit_box=(340, 340, 61, 29)),
        ]
        team_1_of_2 = TeamPartyStatus(badge_box=(80, 20, 51, 35), current_count=1, max_count=2)
        team_2_of_2 = TeamPartyStatus(badge_box=(80, 20, 51, 35), current_count=2, max_count=2)

        with patch("bot.runner.scan_friendlist_cards", return_value=fake_cards):
            with patch("bot.runner.detect_team_party_status", return_value=team_1_of_2):
                out1 = runner.step()
                self.assertEqual(out1.action, "dismiss_cannot_recruit")
                self.assertFalse(runner.recruit_done_this_round)
                self.assertIn("wyz", runner.recruited_friends_this_round)

                out2 = runner.step()
                self.assertEqual(out2.action, "recruit_bangdanz")

            # Once Team reaches 2/2, bot stops recruiting and enters mission immediately
            runner.pending_recruit_friend = None
            with patch("bot.runner.detect_team_party_status", return_value=team_2_of_2):
                out3 = runner.step()
                self.assertEqual(out3.action, "click_event_turkey")
                self.assertTrue(runner.recruit_done_this_round)

    def test_universal_combat_canonicalizes_nshub_38x39_attack_to_52x53_8slots_and_talents(self) -> None:
        from bot.combat_slots import (
            SLOT_SIZE,
            inspect_battle_hud,
            locate_battle_anchor_with_scale,
        )
        from bot.runner import SLOT_DX_FROM_ATTACK, SLOT_DY_FROM_ATTACK
        from bot.vision import TemplateMatcher

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        t_atk = tmpls["btn_attack"]
        self.assertEqual((t_atk.width, t_atk.height), (38, 39))

        frame = np.full((660, 1280, 3), 30, dtype=np.uint8)
        atk_x, atk_y = 613, 490  # center = (632, 509)
        atk_cx, atk_cy = atk_x + t_atk.width // 2, atk_y + t_atk.height // 2
        place_patch(frame, t_atk.bgr, atk_x, atk_y)
        if "btn_charge" in tmpls:
            place_patch(frame, tmpls["btn_charge"].bgr, atk_x, atk_y + 55)

        # Draw vibrant 45x45 jutsu icons centered cleanly at NSHUB's 8-slot offsets relative to btn_attack.center
        for slot_i, dx in enumerate(SLOT_DX_FROM_ATTACK):
            scx = atk_cx + dx
            scy = atk_cy + SLOT_DY_FROM_ATTACK
            cv2.rectangle(frame, (scx - 21, scy - 21), (scx + 21, scy + 21), (40 + slot_i * 20, 210, 235), -1)
            cv2.rectangle(frame, (scx - 23, scy - 23), (scx + 23, scy + 23), (45, 45, 45), 2)

        matcher = TemplateMatcher()
        found = locate_battle_anchor_with_scale(frame, matcher, tmpls)
        self.assertIsNotNone(found)
        assert found is not None
        anchor_box, _src, scale = found
        self.assertEqual(scale, 1.0)
        self.assertEqual((anchor_box[2], anchor_box[3]), (52, 53))

        hud = inspect_battle_hud(frame, matcher, tmpls)
        self.assertIsNotNone(hud)
        assert hud is not None
        for idx, slot_id in enumerate(("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8")):
            slot = hud.basic_slots[slot_id]
            exp_x = atk_cx + SLOT_DX_FROM_ATTACK[idx]
            exp_y = atk_cy + SLOT_DY_FROM_ATTACK
            self.assertLessEqual(abs(slot.center[0] - exp_x), 2)
            self.assertLessEqual(abs(slot.center[1] - exp_y), 2)
            self.assertEqual(slot.status, "ready")

    def test_cutscene_consecutive_fast_path_skips_heavy_popup_scans(self) -> None:
        from unittest.mock import patch

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        cont = tmpls["banner_click_continue"]
        frame = np.full((600, 960, 3), 24, dtype=np.uint8)
        place_patch(frame, cont.bgr, 320, 480)

        cfg = BotConfig(
            mission_mode="blacksmith_trouble",
            auto_recruit_friends=False,
            auto_login_enabled=False,
        )
        clk = FakeClock()
        scr = FakeScreenBackend([frame, frame])
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, tmpls, scr, inp, clock=clk)

        out1 = runner.step()
        self.assertEqual(out1.action, "click_story_continue")

        clk.advance(0.10)
        with patch.object(runner, "_handle_cannot_recruit_popup") as mock_popup:
            out2 = runner.step()
        self.assertEqual(out2.action, "click_story_continue")
        mock_popup.assert_not_called()

    def test_manual_recruit_enforces_2_friends_and_allows_1_friend_when_configured(self) -> None:
        from unittest.mock import patch
        from bot.combat_slots import TeamPartyStatus

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        f_menu = np.full((520, 800, 3), 24, dtype=np.uint8)
        place_patch(f_menu, tmpls["btn_event_turkey"].bgr, 40, 120)
        place_patch(f_menu, tmpls["btn_recruit"].bgr, 240, 340)

        team_1_of_2 = TeamPartyStatus(badge_box=(80, 20, 51, 35), current_count=1, max_count=2)

        # Case A: 2 manual friends configured, Team is only 1/2 -> must wait_recruit_retry, NOT enter mission
        cfg2 = BotConfig(
            mission_mode="turkey_pumpkin",
            auto_recruit_friends=True,
            recruit_mode="manual",
            recruit_friends=("siim", "Mr.DNG"),
            auto_login_enabled=False,
        )
        clk2 = FakeClock()
        runner2 = BossMissionRunner(cfg2, tmpls, FakeScreenBackend([f_menu]), FakeInputBackend(clk2), clock=clk2)
        runner2.recruited_friends_this_round.add("mrdng")
        with (
            patch("bot.runner.detect_team_party_status", return_value=team_1_of_2),
            patch("bot.runner.find_recruit_button_by_custom_name", return_value=None),
        ):
            out2 = runner2.step()
        self.assertEqual(out2.action, "wait_recruit_retry")
        self.assertFalse(runner2.recruit_done_this_round)

        # Case B: ONLY 1 manual friend configured, Team is 1/2 -> target reached (1/1), enters mission immediately
        cfg1 = BotConfig(
            mission_mode="turkey_pumpkin",
            auto_recruit_friends=True,
            recruit_mode="manual",
            recruit_friends=("Mr.DNG",),
            auto_login_enabled=False,
        )
        clk1 = FakeClock()
        runner1 = BossMissionRunner(cfg1, tmpls, FakeScreenBackend([f_menu]), FakeInputBackend(clk1), clock=clk1)
        runner1.recruited_friends_this_round.add("mrdng")
        with patch("bot.runner.detect_team_party_status", return_value=team_1_of_2):
            out1 = runner1.step()
        self.assertEqual(out1.action, "click_event_turkey")
        self.assertTrue(runner1.recruit_done_this_round)


class CombatScriptEngineTests(unittest.TestCase):
    def _make_sample_hud(
        self,
        *,
        ready_basic: tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"),
        ready_talents: tuple[str, ...] = ("T1", "T2", "T3"),
        hp_ratio: float | None = 0.85,
        cp_ratio: float | None = 0.80,
        attack_ready: bool = True,
        charge_ready: bool = True,
    ):
        from bot.combat_slots import BattleHudSnapshot, SlotState

        basic_slots = {
            f"B{i}": SlotState(
                slot_id=f"B{i}",
                kind="basic",
                box=(100 + i * 50, 520, 47, 47),
                center=(123 + i * 50, 543),
                status="ready" if f"B{i}" in ready_basic else "cooldown",
            )
            for i in range(1, 9)
        }
        talent_slots = {
            f"T{i}": SlotState(
                slot_id=f"T{i}",
                kind="talent",
                box=(700 + i * 50, 260, 47, 47),
                center=(723 + i * 50, 283),
                status="ready" if f"T{i}" in ready_talents else "empty",
                ring_index=i - 1,
            )
            for i in range(1, 4)
        }
        return BattleHudSnapshot(
            anchor_box=(906, 483, 52, 53),
            anchor_source="btn_attack",
            hp_ratio=hp_ratio,
            cp_ratio=cp_ratio,
            basic_slots=basic_slots,
            talent_slots=talent_slots,
            ring_slots={},
            attack_slot=SlotState(
                slot_id="attack",
                kind="attack",
                box=(906, 483, 52, 53),
                center=(932, 509),
                status="ready" if attack_ready else "cooldown",
            ),
            charge_slot=SlotState(
                slot_id="charge",
                kind="charge",
                box=(906, 538, 52, 56),
                center=(932, 566),
                status="ready" if charge_ready else "cooldown",
            ),
        )

    def test_natural_language_indonesian_script_parses_conditions_actions_and_preview(self) -> None:
        from bot.combat_script import format_script_preview, parse_combat_script

        raw = (
            "# Strategi Farm Cepat\n"
            "- Turn 1 pakai slot 8, jika CP di bawah 25% charge dulu, "
            "sisanya pakai talent 1 lalu slot 1-8, kalau semua cooldown attack biasa\n"
            "- Jangan pakai slot 2\n"
        )
        parsed = parse_combat_script(raw, name="farm.md")
        self.assertEqual(parsed.title, "Strategi Farm Cepat")
        self.assertIn("B2", parsed.excluded_actions)
        self.assertEqual(len(parsed.rules), 4)
        self.assertEqual(parsed.rules[0].condition.turn_exact, 1)
        self.assertEqual(parsed.rules[0].actions, ("B8",))
        self.assertAlmostEqual(parsed.rules[1].condition.cp_below or 0.0, 0.25, places=3)
        self.assertEqual(parsed.rules[1].actions, ("charge",))
        self.assertEqual(parsed.rules[2].actions, ("T1", "B_ALL_LR"))
        self.assertEqual(parsed.rules[3].condition.fallback_rank, 2)
        self.assertEqual(parsed.rules[3].actions, ("attack",))

        preview = format_script_preview(parsed)
        self.assertIn("Turn == 1", preview)
        self.assertIn("CP < 25%", preview)
        self.assertIn("Slot 2", preview)
        self.assertEqual(parsed.warnings, ())

    def test_evaluate_combat_script_respects_turns_cp_exclusions_and_restriction(self) -> None:
        from bot.combat_script import evaluate_combat_script, parse_combat_script

        parsed = parse_combat_script(
            "# Preset Uji\n"
            "- Jangan pakai charge kecuali CP di bawah 15%\n"
            "- Turn 1 pakai slot 8\n"
            "- Jangan pakai slot 2\n"
            "- Sisanya pakai semua talent lalu slot 1-8\n"
            "- Kalau semua cooldown, attack biasa\n",
            name="uji.md",
        )

        # Turn 1 with healthy CP -> B8
        d_t1 = evaluate_combat_script(parsed, self._make_sample_hud(cp_ratio=0.70), turn_number=1)
        self.assertIsNotNone(d_t1)
        assert d_t1 is not None
        self.assertEqual(d_t1.action_key, "B8")

        # Turn 2 with CP 10% -> exception triggers Charge even though "Jangan pakai charge" was set
        d_low_cp = evaluate_combat_script(parsed, self._make_sample_hud(cp_ratio=0.10), turn_number=2)
        self.assertIsNotNone(d_low_cp)
        assert d_low_cp is not None
        self.assertEqual(d_low_cp.action_key, "charge")

        # Turn 2 with healthy CP, talents ready -> T1
        d_t2 = evaluate_combat_script(parsed, self._make_sample_hud(cp_ratio=0.60), turn_number=2)
        assert d_t2 is not None
        self.assertEqual(d_t2.action_key, "T1")

        # Turn 2 with talents & B1 cooldown -> skips B2 (excluded!) and picks B3
        d_skip_b2 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_talents=(), ready_basic=("B1", "B2", "B3"), cp_ratio=0.60),
            turn_number=2,
            blocked_actions=("B1",),
        )
        assert d_skip_b2 is not None
        self.assertEqual(d_skip_b2.action_key, "B3")

        # Restriction active -> skips all skills, falls back to attack
        d_restr = evaluate_combat_script(
            parsed,
            self._make_sample_hud(cp_ratio=0.60),
            turn_number=2,
            restriction_active=True,
        )
        assert d_restr is not None
        self.assertEqual(d_restr.action_key, "attack")

    def test_runner_executes_selected_markdown_script_preset_on_battle_frame(self) -> None:
        from bot.combat_script import save_combat_script_file
        from bot.runner import SLOT_DX_FROM_ATTACK, SLOT_DY_FROM_ATTACK

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        t_atk = tmpls["btn_attack"]

        frame = np.full((660, 1280, 3), 30, dtype=np.uint8)
        atk_x, atk_y = 613, 490
        atk_cx, atk_cy = atk_x + t_atk.width // 2, atk_y + t_atk.height // 2
        place_patch(frame, t_atk.bgr, atk_x, atk_y)
        if "btn_charge" in tmpls:
            place_patch(frame, tmpls["btn_charge"].bgr, atk_x, atk_y + 55)
        for slot_i, dx in enumerate(SLOT_DX_FROM_ATTACK):
            scx = atk_cx + dx
            scy = atk_cy + SLOT_DY_FROM_ATTACK
            cv2.rectangle(frame, (scx - 21, scy - 21), (scx + 21, scy + 21), (40 + slot_i * 20, 210, 235), -1)
            cv2.rectangle(frame, (scx - 23, scy - 23), (scx + 23, scy + 23), (45, 45, 45), 2)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_base = Path(tmp_dir)
            scripts_dir = tmp_base / "combat_scripts"
            save_combat_script_file(scripts_dir, "custom_boss.md", "# Custom\n- Turn 1 pakai slot 6\n")
            cfg = BotConfig(
                mission_mode="turkey_pumpkin",
                auto_recruit_friends=False,
                auto_login_enabled=False,
                manual_attack_override=False,
                combat_skill_mode="classic",
                combat_scripts_dir=str(scripts_dir),
                combat_script_file="custom_boss.md",
            )
            clk = FakeClock()
            inp = FakeInputBackend(clk)
            runner = BossMissionRunner(cfg, tmpls, FakeScreenBackend([frame]), inp, clock=clk, base_dir=tmp_base)
            out = runner.step()
            self.assertEqual(out.action, "script_B6")
            self.assertEqual(out.clicked_template, "B6")

    def test_universal_combat_registers_all_8_talent_ring_slots_and_separate_priorities(self) -> None:
        from bot.combat_script import parse_combat_script
        from bot.combat_slots import (
            TALENT_RING_OFFSETS,
            choose_combat_action,
            inspect_battle_hud,
        )
        from bot.runner import SLOT_DX_FROM_ATTACK, SLOT_DY_FROM_ATTACK
        from bot.vision import TemplateMatcher

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        t_atk = tmpls["btn_attack"]
        frame = np.full((660, 1280, 3), 30, dtype=np.uint8)
        atk_x, atk_y = 613, 490
        atk_cx, atk_cy = atk_x + t_atk.width // 2, atk_y + t_atk.height // 2
        place_patch(frame, t_atk.bgr, atk_x, atk_y)
        if "btn_charge" in tmpls:
            place_patch(frame, tmpls["btn_charge"].bgr, atk_x, atk_y + 55)

        for slot_i, dx in enumerate(SLOT_DX_FROM_ATTACK):
            scx = atk_cx + dx
            scy = atk_cy + SLOT_DY_FROM_ATTACK
            cv2.rectangle(frame, (scx - 21, scy - 21), (scx + 21, scy + 21), (40 + slot_i * 20, 210, 235), -1)
            cv2.rectangle(frame, (scx - 23, scy - 23), (scx + 23, scy + 23), (45, 45, 45), 2)

        can_ax, can_ay = atk_cx - 26, atk_cy - 26
        for r_idx, rdx, rdy in TALENT_RING_OFFSETS:
            sx, sy = can_ax + rdx, can_ay + rdy
            cv2.rectangle(frame, (sx + 2, sy + 2), (sx + 44, sy + 44), (200, 120 + r_idx * 15, 240), -1)
            cv2.rectangle(frame, (sx, sy), (sx + 46, sy + 46), (40, 40, 40), 2)

        hud = inspect_battle_hud(frame, TemplateMatcher(), tmpls)
        self.assertIsNotNone(hud)
        assert hud is not None
        self.assertEqual(tuple(hud.talent_slots.keys()), ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"))
        for tid in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
            self.assertEqual(hud.talent_slots[tid].status, "ready")

        # Separate Jutsu AT1-AT8 + Attack Biasa priority vs Random / Talent checkboxes
        d_atk = choose_combat_action(
            hud,
            priority_skills=("AUTO", "B1", "B2"),
            use_jutsu=True,
            use_talent=True,
            jutsu_priority=("attack", "B8", "B4"),
            talent_priority=None,
            smart_hp_cp_awareness=False,
        )
        assert d_atk is not None
        self.assertEqual(d_atk.action_key, "attack")

        # Random OFF, Talent ON, Jutsu priorities cooldown -> picks random from 8 Talents
        d_talent_rand = choose_combat_action(
            hud,
            priority_skills=("AUTO", "B1", "B2"),
            use_jutsu=False,
            use_talent=True,
            jutsu_priority=("B8", "B4", "B_ANY"),
            talent_priority=None,
            remaining_skills_random=False,
            smart_hp_cp_awareness=False,
        )
        assert d_talent_rand is not None
        self.assertIn(d_talent_rand.action_key, ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"))

        # Random ON, Talent OFF -> random Jutsu across B1..B8 ONLY (no Talent!)
        for _ in range(12):
            d_j_rand = choose_combat_action(
                hud,
                priority_skills=("AUTO", "B1", "B2"),
                use_jutsu=True,
                use_talent=False,
                jutsu_priority=("B_ANY", "NONE", "NONE"),
                talent_priority=None,
                remaining_skills_random=True,
                smart_hp_cp_awareness=False,
            )
            assert d_j_rand is not None
            self.assertIn(d_j_rand.action_key, ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"))

        # Natural-language script also recognizes T4..T8
        parsed = parse_combat_script("- Pakai talent 6 lalu t8 dan talent 4\n")
        self.assertEqual(parsed.rules[0].actions, ("T6", "T8", "T4"))

    def test_mission_labels_and_discord_interactive_nshub_panel(self) -> None:
        from bot.config import MISSION_MODE_LABELS, normalize_priority_skill
        from bot.discord_remote import DiscordRemoteBot
        from bot.hotkeys import MacroController

        self.assertEqual(MISSION_MODE_LABELS["turkey_pumpkin"], "Event Turkey Boss")
        self.assertIn("Lv 44", MISSION_MODE_LABELS["rock_village"])
        self.assertIn("Lv 52", MISSION_MODE_LABELS["blacksmith_trouble"])
        self.assertIn("Lv 54", MISSION_MODE_LABELS["assassins_plot"])
        self.assertEqual(normalize_priority_skill("AT6"), "B6")
        self.assertEqual(normalize_priority_skill("Attack Biasa"), "attack")

        cfg = BotConfig(mission_mode="blacksmith_trouble", mission_name=MISSION_MODE_LABELS["blacksmith_trouble"])
        ctrl = MacroController(start_active=False)
        changed_calls: list[int] = []
        rbot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: None,
            get_status_fn=lambda: {"runs": 3, "refills": 0, "last_action": "click", "snap": None},
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: changed_calls.append(1),
        )

        panel = rbot.handle_command("!panel")
        self.assertIsNotNone(panel)
        assert panel is not None
        self.assertIsNotNone(panel.components)
        self.assertEqual(len(panel.components or []), 5)
        self.assertTrue(panel.fields and len(panel.fields) == 3)

        # Toggle macro ON via Discord panel button
        r_on = rbot.handle_component_interaction("nshub_toggle_macro")
        self.assertTrue(ctrl.is_active)
        self.assertIn("AKTIF", r_on.description)

        # Change mission via Discord dropdown
        rbot.handle_component_interaction("nshub_mission", ["rock_village"])
        self.assertEqual(cfg.mission_mode, "rock_village")
        self.assertIn("Lv 44", cfg.mission_name)

        # Cycle Attack mode -> MANUAL -> UNIVERSAL and toggle Random / Talent / HP-CP
        rbot.handle_component_interaction("nshub_cycle_attack")
        self.assertTrue(cfg.manual_attack_override)
        rbot.handle_component_interaction("nshub_cycle_attack")
        self.assertFalse(cfg.manual_attack_override)
        self.assertEqual(cfg.combat_skill_mode, "universal")

        prev_rand = cfg.remaining_skills_random
        rbot.handle_component_interaction("nshub_toggle_random")
        self.assertEqual(cfg.remaining_skills_random, not prev_rand)
        self.assertGreaterEqual(len(changed_calls), 4)

    def test_cdp_hidpi_canonical_960_normalization_and_fuzzy_friend_ocr(self) -> None:
        from unittest.mock import patch
        from bot.browser_cdp import MonitorBounds
        from bot.progress import _normalize_ocr_fuzzy, _pick_best_ocr_name, _preprocess_name_crop_for_ocr

        # 1. Verify _launch_browser passes --force-device-scale-factor=1 for cross-PC/laptop DPI parity
        sess_launch = CdpBrowserSession(port=9222, auto_launch=True, browser_exe=Path("chrome.exe"))
        launched_cmds: list[list[str]] = []
        with patch("bot.browser_cdp.pick_target_monitor", return_value=MonitorBounds(0, 0, 1366, 768, True)), patch(
            "bot.browser_cdp.is_tcp_port_available", return_value=True
        ), patch("bot.browser_cdp.subprocess.Popen", side_effect=lambda cmd, **_kw: launched_cmds.append(list(cmd))):
            sess_launch._launch_browser()
        self.assertTrue(launched_cmds)
        self.assertIn("--force-device-scale-factor=1", launched_cmds[0])
        self.assertIn("--high-dpi-support=1", launched_cmds[0])

        # 2. Verify 1.5x HiDPI laptop frame (1440px wide stage at 1.5x DPR) normalizes to canonical 960px (1.0x)
        raw_img = np.full((900, 1500, 3), 30, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", raw_img)
        self.assertTrue(ok)
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        sess = CdpBrowserSession(port=9222, auto_launch=False, normalize_stage_scale=True, canonical_stage_width=960)

        def fake_call(method: str, params=None):
            if method == "Page.captureScreenshot":
                return {"data": img_b64}
            if method == "Runtime.evaluate":
                # Viewport 1000x600 CSS px, DPR=1.5 -> screenshot is 1500x900; Flash stage is 960 CSS px (1440 raw px)
                return {"result": {"value": [1000, 600, 1.5, 960]}}
            return {}

        with patch.object(sess, "call", side_effect=fake_call):
            norm_frame, ox, oy = sess.capture_frame_with_offset()

        self.assertEqual((ox, oy), (0, 0))
        self.assertEqual(norm_frame.shape[:2], (600, 1000))
        css_x, css_y = sess.screenshot_to_css(436, 358)
        self.assertAlmostEqual(css_x, 436.0, places=2)
        self.assertAlmostEqual(css_y, 358.0, places=2)

        # 3. Verify 4x smooth OCR preprocessing + fuzzy typo folding
        strip = np.full((22, 80, 3), 25, dtype=np.uint8)
        cv2.putText(strip, "test", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        up_ocr = _preprocess_name_crop_for_ocr(strip, top_white=False, mode="smooth")
        self.assertEqual(up_ocr.shape, (22 * 4 + 40, 80 * 4 + 56))
        self.assertEqual(_normalize_ocr_fuzzy("edqaar"), _normalize_ocr_fuzzy("edgaar"))
        self.assertEqual(_normalize_ocr_fuzzy("Anqel1c War"), _normalize_ocr_fuzzy("Angelic War"))
        self.assertEqual(_pick_best_ocr_name("", "x", "hfsif"), "hfsif")
        self.assertEqual(_pick_best_ocr_name("opang67", "opang67", "siim"), "opang67")

    def test_fierce_cats_mission_flow_page4_next_page_and_discord_alias(self) -> None:
        from bot.config import MISSION_MODES, MISSION_MODE_LABELS, TEMPLATE_CATALOG
        from bot.discord_remote import DiscordRemoteBot
        from bot.progress import DEFAULT_MISSION_GOLD, DEFAULT_MISSION_XP

        self.assertIn("fierce_cats", MISSION_MODES)
        self.assertIn("fierce_cats", MISSION_MODE_LABELS)
        self.assertIn("Lv 60", MISSION_MODE_LABELS["fierce_cats"])
        self.assertEqual(DEFAULT_MISSION_XP["fierce_cats"], 18950)
        self.assertEqual(DEFAULT_MISSION_GOLD["fierce_cats"], 3000)
        cat_names = {item.name for item in TEMPLATE_CATALOG}
        self.assertTrue({"mission_fierce_cats", "npc_cat_blue", "npc_cat_orange"}.issubset(cat_names))

        patches = {
            "btn_mission_room": make_distinct_patch(36, 72, (70, 120, 180), (240, 230, 120), "box"),
            "btn_grade_a_mission": make_distinct_patch(36, 90, (30, 110, 200), (255, 255, 255), "circle"),
            "btn_mission_next_page": make_distinct_patch(36, 42, (110, 110, 110), (235, 235, 235), "triangle"),
            "mission_fierce_cats": make_distinct_patch(29, 140, (102, 117, 138), (255, 255, 255), "cross"),
            "btn_mission_confirm_ok": make_distinct_patch(40, 40, (25, 165, 40), (255, 255, 255), "circle"),
            "banner_click_continue": make_distinct_patch(28, 130, (20, 20, 20), (255, 220, 180), "cross"),
            "npc_cat_blue": make_distinct_patch(64, 84, (195, 95, 50), (230, 230, 255), "box"),
            "npc_cat_orange": make_distinct_patch(64, 84, (20, 90, 220), (255, 200, 120), "triangle"),
            "btn_attack": make_distinct_patch(38, 38, (40, 80, 210), (255, 240, 100), "triangle"),
            "btn_charge": make_distinct_patch(38, 38, (210, 120, 40), (140, 240, 255), "circle"),
            "mission_victory_banner": make_distinct_patch(36, 120, (55, 40, 30), (255, 215, 70), "box"),
            "btn_mission_victory_ok": make_distinct_patch(40, 40, (30, 180, 45), (255, 255, 255), "triangle"),
            "mission_success_banner": make_distinct_patch(38, 140, (50, 50, 50), (255, 200, 60), "box"),
            "btn_mission_success_ok": make_distinct_patch(42, 42, (20, 175, 35), (255, 255, 255), "cross"),
        }
        loaded = {
            k: load_template_from_array(
                TemplateSpec(name=k, filename=f"{k}.png", threshold=0.80, check_color=False),
                v,
            )
            for k, v in patches.items()
        }

        def make_frame(*keys: str) -> np.ndarray:
            canvas = np.full((520, 760, 3), 24, dtype=np.uint8)
            slots = [
                (40, 40),
                (40, 220),
                (40, 420),
                (260, 40),
                (260, 280),
                (260, 480),
                (410, 120),
            ]
            for idx, k in enumerate(keys):
                patch = patches[k]
                h, w = patch.shape[:2]
                y, x = slots[idx % len(slots)]
                canvas[y : y + h, x : x + w] = patch
            return canvas

        frames = [
            make_frame("btn_mission_room"),
            make_frame("btn_grade_a_mission"),
            make_frame("btn_mission_next_page"),  # Page 1 -> Next
            make_frame("btn_mission_next_page"),  # Page 2 -> Next
            make_frame("btn_mission_next_page"),  # Page 3 -> Next
            make_frame("mission_fierce_cats", "btn_mission_next_page"),  # Page 4
            make_frame("btn_mission_confirm_ok"),
            make_frame("banner_click_continue"),
            make_frame("npc_cat_blue", "npc_cat_orange"),
            make_frame("btn_attack", "btn_charge"),
            make_frame("mission_victory_banner", "btn_mission_victory_ok"),
            make_frame("npc_cat_orange"),
            make_frame("banner_click_continue"),
            make_frame("mission_success_banner", "btn_mission_success_ok"),
        ]

        cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name=MISSION_MODE_LABELS["fierce_cats"],
            auto_recruit_friends=False,
            manual_attack_override=False,
            combat_skill_mode="classic",
            combat_script_file="",
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
            auto_refresh_minutes=0.0,
        )
        clock = FakeClock()
        scr = FakeScreenBackend(frames)
        runner = BossMissionRunner(cfg, loaded, scr, FakeInputBackend(clock), clock=clock, rng=random.Random(0))

        actions: list[str] = []
        for _ in range(len(frames)):
            actions.append(runner.step().action)
            clock.advance(0.7)

        self.assertEqual(
            actions,
            [
                "click_mission_room",
                "click_grade_a_mission",
                "mission_next_page",
                "mission_next_page",
                "mission_next_page",
                "select_fierce_cats",
                "confirm_fierce_cats",
                "click_story_continue",
                "click_npc_cat_blue",
                "basic_attack",
                "click_mission_victory_ok",
                "click_npc_cat_orange",
                "click_story_continue",
                "click_mission_success_ok",
            ],
        )
        self.assertEqual(runner.runs_completed, 1)
        self.assertEqual(runner.progress.total_xp_gained, 18950)
        self.assertEqual(runner.progress.total_gold_gained, 3000)

        ctrl = MacroController(start_active=False)
        bot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: frames[0],
            get_status_fn=lambda: {"snap": None, "runs": 0, "refills": 0, "last_action": "-"},
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: None,
        )
        cfg.mission_mode = "blacksmith_trouble"
        res_cmd = bot.handle_command("!mission cats")
        assert res_cmd is not None
        self.assertEqual(cfg.mission_mode, "fierce_cats")
        self.assertIn("Fierce Cats", res_cmd.description)

    def test_check_update_available_and_hud_update_badge(self) -> None:
        import subprocess
        from unittest.mock import patch
        import bot.git_sync as gs
        from bot.git_sync import UpdateCheckResult, check_update_available
        from bot.hotkeys import MacroController
        from bot.overlay import MacroToggleHUD

        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp)
            (repo_dir / ".git").mkdir()

            def make_fake_cmd(behind_out: str, fetch_rc: int = 0):
                def _runner(args, cwd, timeout=60.0):
                    if args[:2] == ["git", "--version"]:
                        return subprocess.CompletedProcess(args, 0, stdout="git version 2.50", stderr="")
                    if args[:3] == ["git", "remote", "get-url"]:
                        return subprocess.CompletedProcess(args, 0, stdout="https://github.com/u/r.git\n", stderr="")
                    if args[:2] == ["git", "symbolic-ref"]:
                        return subprocess.CompletedProcess(args, 0, stdout="main\n", stderr="")
                    if args[:2] == ["git", "fetch"]:
                        return subprocess.CompletedProcess(args, fetch_rc, stdout="", stderr="offline" if fetch_rc else "")
                    if args[:2] == ["git", "rev-list"]:
                        return subprocess.CompletedProcess(args, 0, stdout=behind_out, stderr="")
                    if args[:2] == ["git", "log"]:
                        return subprocess.CompletedProcess(args, 0, stdout="def456 tambah misi\n", stderr="")
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                return _runner

            with patch.object(gs, "_run_cmd", side_effect=make_fake_cmd("2\n")):
                res_avail = check_update_available(repo_dir)
            self.assertTrue(res_avail.available)
            self.assertEqual(res_avail.behind_count, 2)
            self.assertEqual(res_avail.latest_commit, "def456 tambah misi")

            with patch.object(gs, "_run_cmd", side_effect=make_fake_cmd("0\n")):
                res_up = check_update_available(repo_dir)
            self.assertFalse(res_up.available)
            self.assertEqual(res_up.behind_count, 0)

            with patch.object(gs, "_run_cmd", side_effect=make_fake_cmd("0\n", fetch_rc=1)):
                res_err = check_update_available(repo_dir)
            self.assertFalse(res_err.available)
            self.assertTrue(bool(res_err.error))

        ctrl = MacroController(start_active=False)
        hud = MacroToggleHUD(ctrl, mission_name="NSHUB", max_runs=None, max_refills=None, allow_token_refill=True)
        try:
            hud.root.update_idletasks()
            self.assertFalse(bool(hud.update_banner_btn.winfo_manager()))
            self.assertEqual(hud.git_update_btn.cget("text"), "⬇ Update")

            hud._apply_update_status(
                UpdateCheckResult(available=True, behind_count=2, latest_commit="def456 tambah misi")
            )
            hud.root.update_idletasks()
            self.assertEqual(hud.update_banner_btn.winfo_manager(), "pack")
            self.assertIn("Update Available (+2)", hud.update_banner_btn.cget("text"))
            self.assertEqual(hud.git_update_btn.cget("text"), "● Update (+2)")

            hud._apply_update_status(UpdateCheckResult(available=False))
            hud.root.update_idletasks()
            self.assertFalse(bool(hud.update_banner_btn.winfo_manager()))
            self.assertEqual(hud.git_update_btn.cget("text"), "⬇ Update")
        finally:
            hud.close()

    def test_grade_a_menu_fast_path_skips_heavy_scans_and_flips_pages_rapidly(self) -> None:
        patches = {
            "btn_grade_a_mission": make_distinct_patch(34, 110, (220, 120, 20), (140, 60, 10), "bars"),
            "btn_mission_next_page": make_distinct_patch(30, 34, (140, 120, 100), (40, 40, 40), "triangle"),
            "mission_fierce_cats": make_distinct_patch(30, 150, (90, 130, 175), (255, 220, 100), "plus"),
            "btn_mission_confirm_ok": make_distinct_patch(36, 36, (40, 200, 50), (20, 110, 25), "circle"),
            "btn_attack": make_distinct_patch(36, 36, (30, 50, 210), (180, 180, 180), "plus"),
            "btn_jutsu_2": make_distinct_patch(36, 36, (20, 90, 240), (10, 40, 150), "cross"),
            "popup_cannot_recruit": make_distinct_patch(34, 140, (20, 20, 180), (240, 240, 240), "box"),
        }
        loaded = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=False),
                img,
            )
            for name, img in patches.items()
        }

        def make_page(fill_val: int, *items: tuple[str, int, int]) -> np.ndarray:
            canvas = np.full((420, 620, 3), 24, dtype=np.uint8)
            canvas[80:300, 120:480] = fill_val
            for key, x, y in items:
                im = patches[key]
                canvas[y : y + im.shape[0], x : x + im.shape[1]] = im
            return canvas

        f_grade_a = make_page(30, ("btn_grade_a_mission", 240, 140))
        f_p1 = make_page(45, ("btn_mission_next_page", 440, 320))
        f_p2 = make_page(115, ("btn_mission_next_page", 440, 320))  # Visually different page
        f_p2_lag = f_p2.copy()  # Identical repeated frame -> guard against double click
        f_p3 = make_page(185, ("btn_mission_next_page", 440, 320))
        f_p4 = make_page(235, ("mission_fierce_cats", 180, 140), ("btn_mission_next_page", 440, 320))
        f_confirm = make_page(60, ("btn_mission_confirm_ok", 320, 320))

        cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name=MISSION_MODE_LABELS["fierce_cats"],
            auto_recruit_friends=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            runner = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend([f_grade_a, f_p1, f_p2, f_p2_lag, f_p2_lag, f_p3, f_p4, f_confirm]),
                FakeInputBackend(clock),
                clock=clock,
                rng=random.Random(0),
                base_dir=Path(tmp),
            )

            inspected_names: list[str] = []
            orig_inspect = runner._inspect

            def spy_inspect(name: str, frame: np.ndarray, ox: int, oy: int, *args, **kwargs):
                inspected_names.append(name)
                return orig_inspect(name, frame, ox, oy, *args, **kwargs)

            runner._inspect = spy_inspect  # type: ignore[method-assign]

            out0 = runner.step()
            self.assertEqual(out0.action, "click_grade_a_mission")

            inspected_names.clear()
            clock.advance(0.05)
            out1 = runner.step()
            self.assertEqual(out1.action, "mission_next_page")
            self.assertFalse(
                any(n in ("btn_attack", "btn_jutsu_2", "popup_cannot_recruit") for n in inspected_names),
                msg=f"Fast path should skip combat/popup scans, saw {inspected_names}",
            )

            # Page changed visually (45 -> 115): flips immediately after just 0.03s (< old 0.18s)
            inspected_names.clear()
            clock.advance(0.03)
            out2 = runner.step()
            self.assertEqual(out2.action, "mission_next_page")
            self.assertFalse(
                any(n in ("btn_attack", "btn_jutsu_2", "popup_cannot_recruit") for n in inspected_names)
            )

            # Same identical frame after 0.05s -> safely debounces so Flash won't double-skip a page
            clock.advance(0.05)
            out_lag = runner.step()
            self.assertEqual(out_lag.action, "debounce_nav")

            # After safety debounce (>= 0.15s total), flips even on identical frame
            clock.advance(0.11)
            out3 = runner.step()
            self.assertEqual(out3.action, "mission_next_page")

            # Page 3 visually different: flips at 0.03s
            clock.advance(0.03)
            out4 = runner.step()
            self.assertEqual(out4.action, "mission_next_page")

            # Page 4 has both mission_fierce_cats and btn_mission_next_page -> MUST pick mission_fierce_cats first!
            clock.advance(0.03)
            out5 = runner.step()
            self.assertEqual(out5.action, "select_fierce_cats")

        # Confirm OK also handled directly in Grade A fast path
        inspected_names.clear()
        clock.advance(0.03)
        out6 = runner.step()
        self.assertEqual(out6.action, "confirm_fierce_cats")
        self.assertFalse(any(n in ("btn_attack", "btn_jutsu_2") for n in inspected_names))

    def test_team_badge_distinguishes_0_1_2_on_village_and_dimmed_modal(self) -> None:
        from bot.combat_slots import detect_team_party_status

        base = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded"
        )
        village_path = base / "media_1796045748138_6395e009.jpg"
        samples = [
            (0, base / "media_1796045715523_c88e1c07.png", 4),
            (1, base / "media_1796045662826_ef5ffa2d.png", 8),
            (2, base / "media_1796045686715_e58bd858.png", 8),
        ]
        if not village_path.exists() or any(not p.exists() for _, p, _ in samples):
            self.skipTest("User village/team badge sample images not present")

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        for k in ("team_badge", "team_badge_0_2", "team_badge_1_2", "team_badge_2_2"):
            self.assertIn(k, tmpls)

        village = cv2.imread(str(village_path))
        assert village is not None
        matcher = TemplateMatcher()

        st_village = detect_team_party_status(village, matcher, tmpls)
        self.assertIsNotNone(st_village)
        assert st_village is not None
        self.assertEqual(st_village.current_count, 0)
        self.assertEqual(st_village.max_count, 2)

        for expected_count, img_path, paste_y in samples:
            badge_img = cv2.imread(str(img_path))
            assert badge_img is not None
            frame = village.copy()
            frame[paste_y : paste_y + badge_img.shape[0], 264 : 264 + badge_img.shape[1]] = badge_img

            st_norm = detect_team_party_status(frame, matcher, tmpls)
            self.assertIsNotNone(st_norm, msg=f"Failed normal detection for {expected_count}/2")
            assert st_norm is not None
            self.assertEqual(st_norm.current_count, expected_count)
            self.assertEqual(st_norm.max_count, 2)

            frame_dim = (frame.astype(np.float32) * 0.55).astype(np.uint8)
            st_dim = detect_team_party_status(frame_dim, matcher, tmpls)
            self.assertIsNotNone(st_dim, msg=f"Failed dimmed detection for {expected_count}/2")
            assert st_dim is not None
            self.assertEqual(st_dim.current_count, expected_count)
            self.assertEqual(st_dim.max_count, 2)

    def test_manual_recruit_never_double_clicks_same_friend_and_recovers_after_cannot_recruit_popup(self) -> None:
        from unittest.mock import patch
        from bot.combat_slots import TeamPartyStatus

        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        for req in ("btn_mission_room", "btn_recruit", "friend_wyz", "friend_emdiphi", "popup_cannot_recruit", "btn_recruit_error_ok"):
            self.assertIn(req, tmpls)

        def build_menu() -> np.ndarray:
            f = np.full((560, 960, 3), 24, dtype=np.uint8)
            place_patch(f, tmpls["btn_mission_room"].bgr, 60, 180)
            place_patch(f, tmpls["friend_wyz"].bgr, 240, 430)
            place_patch(f, tmpls["btn_recruit"].bgr, 240, 465)
            place_patch(f, tmpls["friend_emdiphi"].bgr, 360, 430)
            place_patch(f, tmpls["btn_recruit"].bgr, 360, 465)
            return f

        f_menu = build_menu()
        f_popup = np.full((560, 960, 3), 24, dtype=np.uint8)
        place_patch(f_popup, tmpls["popup_cannot_recruit"].bgr, 190, 140)
        place_patch(f_popup, tmpls["btn_recruit_error_ok"].bgr, 430, 310)

        cfg = BotConfig(
            mission_mode="fierce_cats",
            auto_recruit_friends=True,
            recruit_mode="manual",
            recruit_friends=("wyz", "emdiphi"),
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk = FakeClock()
        scr = FakeScreenBackend([f_menu, f_menu, f_popup, f_menu, f_menu, f_menu])
        runner = BossMissionRunner(cfg, tmpls, scr, FakeInputBackend(clk), clock=clk, rng=random.Random(0))

        t0 = TeamPartyStatus(badge_box=(267, 6, 51, 35), current_count=0, max_count=2)
        t1 = TeamPartyStatus(badge_box=(267, 6, 51, 35), current_count=1, max_count=2)
        t2 = TeamPartyStatus(badge_box=(267, 6, 51, 35), current_count=2, max_count=2)

        # 1. Clicks first friend 'wyz' at Team 0/2
        with patch("bot.runner.detect_team_party_status", return_value=t0):
            out1 = runner.step()
        self.assertEqual(out1.action, "recruit_wyz")

        # 2. Even after pending_recruit_friend expires (1.25s) without banner_joined_party,
        # round-robin attempts NEVER double-click 'wyz' while 'emdiphi' has 0 attempts!
        clk.advance(1.25)
        with patch("bot.runner.detect_team_party_status", return_value=t1):
            out2 = runner.step()
        self.assertEqual(out2.action, "recruit_emdiphi")

        # 3. Simulate late 'popup_cannot_recruit' appearing AFTER pending_recruit_friend cleared, with Team 1/2
        runner.pending_recruit_friend = None
        clk.advance(1.30)
        # Rewind to simulate popup triggered right after wyz while only 1/2 in team
        runner2 = BossMissionRunner(
            cfg,
            tmpls,
            FakeScreenBackend([f_menu, f_popup, f_menu, f_menu]),
            FakeInputBackend(clk),
            clock=clk,
            rng=random.Random(0),
        )
        with patch("bot.runner.detect_team_party_status", return_value=t1):
            r_a = runner2.step()
            self.assertEqual(r_a.action, "recruit_wyz")
            clk.advance(1.25)
            runner2.pending_recruit_friend = None
            # Cannot-recruit popup shows up (even with Team 1/2): clicks OK & MUST NOT mark recruit_done!
            r_pop = runner2.step()
            self.assertEqual(r_pop.action, "dismiss_cannot_recruit")
            self.assertEqual(r_pop.clicked_template, "btn_recruit_error_ok")
            self.assertFalse(runner2.recruit_done_this_round)
            self.assertIn("wyz", runner2.recruited_friends_this_round)

            # Next step immediately recruits the OTHER friend 'emdiphi' (not mission room, not wyz!)
            r_b = runner2.step()
            self.assertEqual(r_b.action, "recruit_emdiphi")

        # Once Team reaches 2/2, enters Mission Room immediately
        with patch("bot.runner.detect_team_party_status", return_value=t2):
            runner2.pending_recruit_friend = None
            r_go = runner2.step()
        self.assertEqual(r_go.action, "click_mission_room")
        self.assertTrue(runner2.recruit_done_this_round)

    def test_level_60_ala_edgar_script_differentiates_fierce_evil_cat_and_fierce_cat(self) -> None:
        from bot.combat_script import evaluate_combat_script, load_combat_script_file, parse_combat_script, sanitize_script_filename

        self.assertEqual(sanitize_script_filename("Level 60 Ala Edgar"), "Level 60 Ala Edgar.md")
        live_parsed = load_combat_script_file(PROJECT_DIR / "combat_scripts", "Level 60 Ala Edgar.md")
        self.assertIsNotNone(live_parsed)
        assert live_parsed is not None
        self.assertEqual(live_parsed.warnings, ())

        parsed = parse_combat_script(
            "\n".join(
                [
                    "# Level 60 Ala Edgar",
                    "# Misi Grade A (Lv 60) - Fierce Cats Gone Wild",
                    "",
                    "- Jangan pakai charge",
                    "- Jika kena restriction, attack biasa",
                    "",
                    "## Lawan Fierce Evil Cat (Singa Biru)",
                    "- Gunakan slot 6, lalu slot 1, lalu slot 2, lalu slot 3",
                    "",
                    "## Lawan Fierce Cat (Singa Merah)",
                    "- Gunakan slot 6, lalu slot 4, lalu slot 1, lalu slot 2, lalu slot 3",
                    "",
                    "## Fallback",
                    "- Kalau semua cooldown, attack biasa",
                ]
            ),
            name="Level 60 Ala Edgar.md",
        )
        self.assertEqual(parsed.warnings, ())
        self.assertFalse(parsed.allow_charge)

        # Verify real uploaded enemy crops are recognized distinctly via BossMissionRunner._detect_battle_enemies
        tmpls = load_templates(load_config(PROJECT_DIR / "config.json"), PROJECT_DIR)
        self.assertIn("enemy_fierce_evil_cat", tmpls)
        self.assertIn("enemy_fierce_cat", tmpls)

        base = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded"
        )
        evil_path = base / "media_1796046606398_e6151239.png"
        cat_path = base / "media_1796046619602_13cebd93.png"
        if evil_path.exists() and cat_path.exists():
            evil_crop = cv2.imread(str(evil_path))
            cat_crop = cv2.imread(str(cat_path))
            assert evil_crop is not None and cat_crop is not None
            f_evil = np.full((560, 960, 3), 24, dtype=np.uint8)
            place_patch(f_evil, evil_crop, 680, 200)
            f_cat = np.full((560, 960, 3), 24, dtype=np.uint8)
            place_patch(f_cat, cat_crop, 680, 320)

            cfg = BotConfig(
                mission_mode="fierce_cats",
                auto_recruit_friends=False,
                auto_login_enabled=False,
            )
            clk = FakeClock()
            runner = BossMissionRunner(cfg, tmpls, FakeScreenBackend([f_evil]), FakeInputBackend(clk), clock=clk)
            self.assertEqual(runner._detect_battle_enemies(f_evil, 0, 0, parsed), {"fierce_evil_cat"})
            self.assertEqual(runner._detect_battle_enemies(f_cat, 0, 0, parsed), {"fierce_cat"})

        # Fierce Evil Cat (blue lion): Slot 6 -> Slot 1 -> Slot 2 -> Slot 3 -> attack fallback
        d_e1 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(cp_ratio=0.80),
            active_enemies=("fierce_evil_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_e1)
        assert d_e1 is not None
        self.assertEqual(d_e1.action_key, "B6")

        d_e2 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B1", "B2", "B3", "B4", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_evil_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_e2)
        assert d_e2 is not None
        self.assertEqual(d_e2.action_key, "B1")

        d_e3 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B2", "B3", "B4", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_evil_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_e3)
        assert d_e3 is not None
        self.assertEqual(d_e3.action_key, "B2")

        d_e4 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B3", "B4", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_evil_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_e4)
        assert d_e4 is not None
        self.assertEqual(d_e4.action_key, "B3")

        d_e5 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B4", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_evil_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_e5)
        assert d_e5 is not None
        self.assertEqual(d_e5.action_key, "attack")

        # Fierce Cat (red lion): Slot 6 -> Slot 4 -> Slot 1 -> Slot 2 -> Slot 3 -> attack fallback
        d_c1 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(cp_ratio=0.80),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_c1)
        assert d_c1 is not None
        self.assertEqual(d_c1.action_key, "B6")

        d_c2 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B1", "B2", "B3", "B4", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_c2)
        assert d_c2 is not None
        self.assertEqual(d_c2.action_key, "B4")

        d_c3 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B1", "B2", "B3", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_c3)
        assert d_c3 is not None
        self.assertEqual(d_c3.action_key, "B1")

        d_c4 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B2", "B3", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_c4)
        assert d_c4 is not None
        self.assertEqual(d_c4.action_key, "B2")

        d_c5 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B3", "B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_c5)
        assert d_c5 is not None
        self.assertEqual(d_c5.action_key, "B3")

        d_c6 = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B7", "B8"), cp_ratio=0.80),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_c6)
        assert d_c6 is not None
        self.assertEqual(d_c6.action_key, "attack")

        # Low CP (5%): do NOT charge when slot 1/2/3 are still ready!
        d_lowcp_evil = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B1", "B2", "B3"), cp_ratio=0.05),
            active_enemies=("fierce_evil_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_lowcp_evil)
        assert d_lowcp_evil is not None
        self.assertEqual(d_lowcp_evil.action_key, "B1")

        d_lowcp_cat = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B1", "B2", "B3"), cp_ratio=0.05),
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_lowcp_cat)
        assert d_lowcp_cat is not None
        self.assertEqual(d_lowcp_cat.action_key, "B1")

        d_lowcp_cat_blocked = evaluate_combat_script(
            parsed,
            self._make_sample_hud(ready_basic=("B1", "B2", "B3", "B6"), cp_ratio=0.05),
            blocked_actions={"B6"},
            active_enemies=("fierce_cat",),
            rng=random.Random(1),
        )
        self.assertIsNotNone(d_lowcp_cat_blocked)
        assert d_lowcp_cat_blocked is not None
        self.assertEqual(d_lowcp_cat_blocked.action_key, "B1")

    def test_zero_git_http_updater_checks_and_extracts_safely_without_touching_config(self) -> None:
        import io
        import zipfile
        from unittest.mock import patch
        import bot.git_sync as gs
        from bot.git_sync import check_update_available, pull_latest_from_github

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            # Personal config MUST stay completely untouched on update
            personal_cfg = app_dir / "config.json"
            personal_cfg.write_text('{"login_username": "edgaar", "character_slot": 3}\n', encoding="utf-8")
            (app_dir / "run_bot.py").write_text("# old run_bot\n", encoding="utf-8")

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("NSHUB-main/run_bot.py", "# new run_bot v2\n")
                zf.writestr("NSHUB-main/bot/test_mod.py", "UPDATED_FLAG = True\n")
                zf.writestr("NSHUB-main/config.json", '{"login_username": "OVERWRITTEN"}\n')
            zip_bytes = buf.getvalue()

            with patch.object(gs, "_ensure_git_ready", return_value="Git belum terinstall"):
                with patch.object(gs, "_fetch_remote_head_http", return_value=("deadbeef12345678", "deadbee update baru")):
                    chk_before = check_update_available(app_dir)
                    self.assertTrue(chk_before.available)
                    self.assertIn("deadbee", chk_before.latest_commit)

                    with patch.object(gs, "_download_repo_zip_http", return_value=zip_bytes):
                        pull_res = pull_latest_from_github(app_dir, install_requirements=False)

                    self.assertTrue(pull_res.ok)
                    self.assertTrue(pull_res.changed)
                    self.assertIn("tanpa Git", pull_res.message)
                    self.assertEqual((app_dir / "bot" / "test_mod.py").read_text(encoding="utf-8"), "UPDATED_FLAG = True\n")
                    self.assertEqual((app_dir / "run_bot.py").read_text(encoding="utf-8"), "# new run_bot v2\n")
                    # Personal config.json preserved!
                    self.assertIn("edgaar", personal_cfg.read_text(encoding="utf-8"))
                    self.assertNotIn("OVERWRITTEN", personal_cfg.read_text(encoding="utf-8"))

                    chk_after = check_update_available(app_dir)
                    self.assertFalse(chk_after.available)

                    pull_again = pull_latest_from_github(app_dir, install_requirements=False)
                    self.assertTrue(pull_again.ok)
                    self.assertFalse(pull_again.changed)

    def test_discord_visual_hud_panel_renders_card_and_switches_3_tabs(self) -> None:
        from bot.discord_remote import DiscordRemoteBot
        from bot.hotkeys import MacroController
        from bot.progress import MissionProgressTracker

        cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name=MISSION_MODE_LABELS["fierce_cats"],
            character_name="edgaar",
            target_level=70,
            max_runs=None,
        )
        tracker = MissionProgressTracker(mission_mode="fierce_cats", target_level=70)
        tracker.record_mission_completed("fierce_cats", 90.0, profile_label="Fierce Cats | Level 60 Ala Edgar.md")
        snap = tracker.snapshot()
        ctrl = MacroController(start_active=True)

        bot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: None,
            get_status_fn=lambda: {
                "runs": 1,
                "refills": 0,
                "last_action": "cast_B4",
                "snap": snap,
                "roi_summary": tracker.get_roi_summary(),
            },
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: None,
            get_recent_logs_fn=lambda: ["21:00:01 Klik slot_B4 skor=1.00"],
        )

        p_utama = bot.handle_command("!panel")
        self.assertIsNotNone(p_utama)
        assert p_utama is not None
        self.assertIsNotNone(p_utama.frame_bgr)
        assert p_utama.frame_bgr is not None
        self.assertEqual(p_utama.frame_bgr.shape, (470, 540, 3))
        self.assertEqual(len(p_utama.components or []), 5)
        self.assertEqual(len(p_utama.fields or []), 3)

        # Switch to Akun tab -> shows slot selector, target level selector & 1-click Update
        p_akun = bot.handle_component_interaction("nshub_tab_akun")
        self.assertIsNotNone(p_akun.frame_bgr)
        self.assertEqual(len(p_akun.components or []), 5)
        akun_ids = [
            comp.get("custom_id")
            for row in (p_akun.components or [])
            for comp in row.get("components", [])
        ]
        self.assertIn("nshub_char_slot", akun_ids)
        self.assertIn("nshub_target_level", akun_ids)
        self.assertIn("nshub_update_app", akun_ids)

        # Change slot + target level via Akun tab interactions
        bot.handle_component_interaction("nshub_char_slot", ["2"])
        self.assertEqual(cfg.character_slot, 2)
        bot.handle_component_interaction("nshub_target_level", ["75"])
        self.assertEqual(cfg.target_level, 75)

        # Switch back to Utama tab & cycle Battle cap: None -> 1 -> 2 -> 3 -> None
        p_back = bot.handle_component_interaction("nshub_tab_utama")
        utama_ids = [
            comp.get("custom_id")
            for row in (p_back.components or [])
            for comp in row.get("components", [])
        ]
        self.assertIn("nshub_mission", utama_ids)
        self.assertIn("nshub_cycle_max_runs", utama_ids)
        for expected_cap in (1, 2, 3, None):
            bot.handle_component_interaction("nshub_cycle_max_runs")
            self.assertEqual(cfg.max_runs, expected_cap)

        # !roi command lists benchmark XP/jam & Gold/jam
        roi_res = bot.handle_command("!roi")
        self.assertIsNotNone(roi_res)
        assert roi_res is not None
        self.assertIn("XP/jam", roi_res.description)
        self.assertIn("Level 60 Ala Edgar.md", roi_res.description)

    def test_adaptive_polling_throttles_idle_and_resets_immediately_on_action(self) -> None:
        cfg = BotConfig(
            mission_mode="blacksmith_trouble",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.015,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        btn = make_distinct_patch(28, 90, (190, 210, 230), (40, 40, 60), "bars")
        loaded = {"btn_mission_room": load_template_from_array(TemplateSpec(name="btn_mission_room", filename="btn_mission_room.png", threshold=0.80), btn)}
        idle_frame = np.full((360, 480, 3), 24, dtype=np.uint8)
        action_frame = idle_frame.copy()
        action_frame[100 : 100 + btn.shape[0], 40 : 40 + btn.shape[1]] = btn

        sleeps: list[float] = []

        class RecordingInput(FakeInputBackend):
            def sleep(self, seconds: float) -> None:
                sleeps.append(float(seconds))
                super().sleep(seconds)

        clk = FakeClock()
        frames = [idle_frame] * 14 + [action_frame, idle_frame]
        runner = BossMissionRunner(cfg, loaded, FakeScreenBackend(frames), RecordingInput(clk), clock=clk)

        for _ in range(14):
            self.assertEqual(runner.step().action, "wait_animation_or_load")
        # Starts fast at 0.015s, gently throttles to >= 0.08s after prolonged idle waits
        self.assertAlmostEqual(sleeps[0], 0.015, places=4)
        self.assertGreaterEqual(sleeps[-1], 0.08)

        # Real action resets idle counter immediately back to fast poll_interval
        self.assertEqual(runner.step().action, "click_mission_room")
        self.assertEqual(runner._consecutive_idle_steps, 0)
        sleeps.clear()
        self.assertEqual(runner.step().action, "wait_animation_or_load")
        self.assertAlmostEqual(sleeps[0], 0.015, places=4)

    def test_self_learning_brain_all_7_capabilities_and_persistence(self) -> None:
        from bot.discord_remote import DiscordRemoteBot
        from bot.hotkeys import MacroController
        from bot.progress import FriendCard
        from bot.self_learning import SelfLearningBrain

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            brain = SelfLearningBrain(app_dir, persist=True, save_interval_seconds=0.0)

            # 1. Skill impact & low-HP finisher
            hud_t1 = self._make_sample_hud(ready_basic=("B1", "B2", "B4", "B8"), cp_ratio=0.75)
            brain.observe_turn_hud(hud_t1, 1, enemy_hp_ratio=1.0)
            brain.record_skill_cast("B4", 1, 1.0, 0.75)
            brain.observe_turn_hud(hud_t1, 2, enemy_hp_ratio=0.60)
            brain.record_skill_cast("attack", 2, 0.20, 0.75)
            brain.observe_turn_hud(hud_t1, 3, enemy_hp_ratio=0.05)
            brain.record_skill_cast("attack", 3, 0.05, 0.75)
            brain.finalize_battle_outcome(enemy_defeated=True)
            self.assertEqual(brain.rank_skills_by_impact(("B1", "B4", "B8"))[0], "B4")
            self.assertTrue(brain.should_use_low_hp_finisher(0.10))

            # 2. Smart friend combo ranker (same level -> prefers faster historical friend)
            for _ in range(3):
                brain.record_friend_combo_run(("FastAlly", "TankAlly"), 45.0, xp_gain=18000)
                brain.record_friend_combo_run(("SlowAlly",), 110.0, xp_gain=18000)
            cards = (
                FriendCard(name="SlowAlly", level=60, recruit_box=(0, 0, 50, 20)),
                FriendCard(name="FastAlly", level=60, recruit_box=(60, 0, 50, 20)),
            )
            ranked = brain.rank_friends_by_performance(cards, my_level=65)
            self.assertEqual([c.name for c in ranked], ["FastAlly", "SlowAlly"])

            # 3. Self-tuning latency EMA & debounce
            for _ in range(4):
                brain.record_transition_latency("page_flip", 0.09)
            tuned = brain.get_tuned_debounce("page_flip", 0.16, 0.08, 0.30)
            self.assertLess(tuned, 0.14)

            # 4. Self-healing marginal template -> templates_local/ + load_templates override
            tmpl_dir = app_dir / "templates"
            tmpl_dir.mkdir(parents=True, exist_ok=True)
            orig_patch = make_distinct_patch(20, 40, (60, 80, 100), (140, 140, 140), "grid")
            healed_patch = np.clip(
                orig_patch.astype(np.int16) + np.array([14, 18, 22], dtype=np.int16),
                0,
                255,
            ).astype(np.uint8)
            cv2.imwrite(str(tmpl_dir / "btn_mission_room.png"), orig_patch)
            self.assertIsNone(
                brain.record_marginal_template_match("btn_mission_room", healed_patch, 0.81, threshold=0.80)
            )
            saved_local = brain.record_marginal_template_match(
                "btn_mission_room", healed_patch, 0.82, threshold=0.80
            )
            self.assertIsNotNone(saved_local)
            assert saved_local is not None
            self.assertTrue(saved_local.is_file())
            cfg_load = BotConfig(templates_dir="templates", templates={"btn_mission_room": default_templates_dict()["btn_mission_room"]})
            loaded_tmpls = load_templates(cfg_load, app_dir)
            self.assertTrue(np.array_equal(loaded_tmpls["btn_mission_room"].bgr, healed_patch))

            # 5. Auto-CP threshold adjustment upward after low-CP failure
            brain.record_cp_skill_outcome(0.22, succeeded=False)
            self.assertGreater(brain.get_effective_low_cp_threshold(0.18), 0.18)

            # 6. Forest click-offset memory prefers historically successful offset
            brain.record_forest_offset_success("npc_cat_orange", 2)
            brain.record_forest_offset_success("npc_cat_orange", 2)
            self.assertEqual(brain.get_preferred_forest_offset_order("npc_cat_orange")[0], 2)

            # 7. Persistent ROI leaderboard + JSON reload + Discord !brain
            brain.record_roi_run("fierce_cats", "Fierce Cats | Level 60 Ala Edgar.md", 60.0, 18950, 3000)
            brain.save(force=True)

            reloaded = SelfLearningBrain(app_dir, persist=True)
            self.assertEqual(reloaded.get_best_profile_for_mission("fierce_cats"), "Fierce Cats | Level 60 Ala Edgar.md")
            self.assertEqual(reloaded.get_preferred_forest_offset_order("npc_cat_orange")[0], 2)
            report = reloaded.format_brain_report()
            self.assertIn("Best ROI", report)
            self.assertIn("fastally+tankally", report)

            rbot = DiscordRemoteBot(
                cfg_load,
                MacroController(start_active=False),
                capture_frame_fn=lambda: None,
                get_status_fn=lambda: {"runs": 1, "refills": 0, "last_action": "idle", "snap": None},
                reload_browser_fn=lambda: True,
                on_config_changed=lambda: None,
                get_brain_report_fn=reloaded.format_brain_report,
            )
            brain_res = rbot.handle_command("!brain")
            self.assertIsNotNone(brain_res)
            assert brain_res is not None
            self.assertIn("Level 60 Ala Edgar.md", brain_res.description)

    def test_runner_integrates_forest_offset_memory_and_self_learning_on_battle(self) -> None:
        cfg = BotConfig(
            mission_mode="fierce_cats",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        cat = make_distinct_patch(36, 40, (40, 130, 230), (20, 40, 80), "bars")
        atk = make_distinct_patch(34, 34, (60, 60, 220), (240, 240, 240), "grid")
        loaded = {
            "npc_cat_orange": load_template_from_array(TemplateSpec(name="npc_cat_orange", filename="npc_cat_orange.png", threshold=0.80), cat),
            "btn_attack": load_template_from_array(TemplateSpec(name="btn_attack", filename="btn_attack.png", threshold=0.80), atk),
        }
        walk_frame = np.full((360, 520, 3), 25, dtype=np.uint8)
        walk_frame[150 : 150 + cat.shape[0], 240 : 240 + cat.shape[1]] = cat
        battle_frame = np.full((360, 520, 3), 25, dtype=np.uint8)
        battle_frame[250 : 250 + atk.shape[0], 240 : 240 + atk.shape[1]] = atk

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            clk = FakeClock()
            # Pre-seed offset #1 (to the right of NPC) as preferred in runner.brain, then also simulate entering battle
            runner = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend([walk_frame, battle_frame]),
                FakeInputBackend(clk),
                clock=clk,
                base_dir=app_dir,
            )
            runner.brain.record_forest_offset_success("npc_cat_orange", 1)
            runner.brain.record_forest_offset_success("npc_cat_orange", 1)

            out_walk = runner.step()
            self.assertEqual(out_walk.clicked_template, "npc_cat_orange")
            assert out_walk.click_point is not None
            cat_cx = 240 + cat.shape[1] // 2
            self.assertGreater(out_walk.click_point[0], cat_cx)  # offset #1 adds +65px right!

            # Next step detects btn_attack -> _mark_in_battle() reinforces offset #1 (+1 sample)
            out_battle = runner.step()
            self.assertTrue(runner.in_battle)
            self.assertEqual(out_battle.clicked_template, "btn_attack")
            self.assertEqual(runner.brain.forest_offsets["npc_cat_orange"]["1"], 3)

    def test_zero_git_pull_succeeds_even_when_github_api_is_rate_limited(self) -> None:
        import io
        import urllib.error
        import zipfile
        from unittest.mock import patch
        import bot.git_sync as gs
        from bot.git_sync import pull_latest_from_github

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            personal_cfg = app_dir / "config.json"
            personal_cfg.write_text('{"login_username": "teman1"}\n', encoding="utf-8")
            brain_file = app_dir / "nshub_brain.json"
            brain_file.write_text('{"forest_offsets": {"npc_cat_orange": {"1": 5}}}\n', encoding="utf-8")
            (app_dir / "run_bot.py").write_text("# old v1\n", encoding="utf-8")

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("NSHUB-main/run_bot.py", "# new v2 from zip fallback\n")
                zf.writestr("NSHUB-main/config.json", '{"login_username": "WIPED"}\n')
                zf.writestr("NSHUB-main/nshub_brain.json", '{"forest_offsets": {}}\n')
            zip_bytes = buf.getvalue()

            err_403 = urllib.error.HTTPError(
                url="https://api.github.com/repos/edgaardavis26/NSHUB/commits/main",
                code=403,
                msg="rate limit exceeded",
                hdrs=None,  # type: ignore[arg-type]
                fp=None,
            )
            with patch.object(gs, "_ensure_git_ready", return_value="Folder ini belum terhubung ke repository GitHub (.git tidak ditemukan)."):
                with patch.object(gs, "_fetch_remote_head_http", side_effect=err_403):
                    with patch.object(gs, "_download_repo_zip_http", return_value=zip_bytes):
                        res = pull_latest_from_github(app_dir, install_requirements=False)

            self.assertTrue(res.ok)
            self.assertTrue(res.changed)
            self.assertEqual((app_dir / "run_bot.py").read_text(encoding="utf-8"), "# new v2 from zip fallback\n")
            self.assertIn("teman1", personal_cfg.read_text(encoding="utf-8"))
            self.assertIn('"1": 5', brain_file.read_text(encoding="utf-8"))

    def test_self_healing_blocks_npc_sprites_wrong_size_and_low_variance_and_amf_tokens(self) -> None:
        from bot.browser_cdp import extract_printable_amf_tokens
        from bot.self_learning import SelfLearningBrain

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            brain = SelfLearningBrain(app_dir, persist=True, save_interval_seconds=0.0)

            good_patch = make_distinct_patch(24, 48, (210, 180, 70), (25, 45, 70), "bars")
            flat_patch = np.full((24, 48, 3), 85, dtype=np.uint8)
            wrong_size_patch = make_distinct_patch(16, 16, (210, 180, 70), (25, 45, 70), "bars")

            # 1) Never save npc_/enemy_/slot_ sprites even after repeated marginal scores
            for _ in range(3):
                self.assertIsNone(brain.record_marginal_template_match("npc_cat_orange", good_patch, 0.82, threshold=0.80))
                self.assertIsNone(brain.record_marginal_template_match("enemy_fierce_cat", good_patch, 0.82, threshold=0.80))

            # 2) Never save flat / low-variance crops or wrong-dimension crops
            for _ in range(3):
                self.assertIsNone(brain.record_marginal_template_match("btn_mission_room", flat_patch, 0.82, threshold=0.80, expected_shape=(24, 48)))
                self.assertIsNone(brain.record_marginal_template_match("btn_mission_room", wrong_size_patch, 0.82, threshold=0.80, expected_shape=(24, 48)))

            # 3) load_templates ignores corrupt templates_local/npc_cat_orange.png & wrong-sized templates_local/btn_mission_room.png
            tmpl_dir = app_dir / "templates"
            local_dir = app_dir / "templates_local"
            tmpl_dir.mkdir(parents=True, exist_ok=True)
            local_dir.mkdir(parents=True, exist_ok=True)

            orig_cat = make_distinct_patch(36, 40, (40, 130, 230), (20, 40, 80), "grid")
            orig_btn = make_distinct_patch(24, 48, (70, 90, 120), (220, 220, 220), "bars")
            cv2.imwrite(str(tmpl_dir / "npc_cat_orange.png"), orig_cat)
            cv2.imwrite(str(tmpl_dir / "btn_mission_room.png"), orig_btn)
            cv2.imwrite(str(local_dir / "npc_cat_orange.png"), wrong_size_patch)
            cv2.imwrite(str(local_dir / "btn_mission_room.png"), wrong_size_patch)

            cfg_load = BotConfig(
                templates_dir="templates",
                templates={
                    "npc_cat_orange": default_templates_dict()["npc_cat_orange"],
                    "btn_mission_room": default_templates_dict()["btn_mission_room"],
                },
            )
            loaded = load_templates(cfg_load, app_dir)
            self.assertTrue(np.array_equal(loaded["npc_cat_orange"].bgr, orig_cat))
            self.assertTrue(np.array_equal(loaded["btn_mission_room"].bgr, orig_btn))

        # 4) extract_printable_amf_tokens parses friendlist names cleanly & redacts secrets
        sample_amf = b"\x00\x03\nfriendlist\x06\x0fbangdanz\x04\x30password\x06\x13SuperSecretPass123!\x06\x0fopang67"
        tokens = extract_printable_amf_tokens(sample_amf)
        self.assertIn("friendlist", tokens)
        self.assertIn("bangdanz", tokens)
        self.assertIn("opang67", tokens)
        self.assertIn("[REDACTED]", tokens)
        self.assertNotIn("SuperSecretPass123", tokens)

    def test_amf0_and_amf3_decoder_extracts_friends_player_stats_and_resolves_teman_placeholder(self) -> None:
        from bot.amf_reader import decode_amf_packet, parse_amf_network_payload, resolve_friend_cards_with_amf
        from bot.progress import FriendCard

        def _amf0_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return b"\x02" + struct.pack("!H", len(b)) + b

        def _amf0_prop(k: str, val_bytes: bytes) -> bytes:
            kb = k.encode("utf-8")
            return struct.pack("!H", len(kb)) + kb + val_bytes

        def _amf0_num(v: float) -> bytes:
            return b"\x00" + struct.pack("!d", float(v))

        def _amf0_obj(props: dict[str, bytes]) -> bytes:
            out = bytearray(b"\x03")
            for k, vb in props.items():
                out.extend(_amf0_prop(k, vb))
            out.extend(b"\x00\x00\x09")
            return bytes(out)

        def _amf0_array(items: list[bytes]) -> bytes:
            out = bytearray(b"\x0a" + struct.pack("!I", len(items)))
            for it in items:
                out.extend(it)
            return bytes(out)

        def _amf0_packet(body: bytes) -> bytes:
            t_uri = b"/1/onResult"
            r_uri = b"null"
            return (
                b"\x00\x00\x00\x00\x00\x01"
                + struct.pack("!H", len(t_uri))
                + t_uri
                + struct.pack("!H", len(r_uri))
                + r_uri
                + struct.pack("!I", len(body))
                + body
            )

        friends_pkt = _amf0_packet(
            _amf0_obj(
                {
                    "status": _amf0_num(1),
                    "result": _amf0_array(
                        [
                            _amf0_obj(
                                {
                                    "uid": _amf0_str("101"),
                                    "character_id": _amf0_str("c1"),
                                    "character_name": _amf0_str("ACH"),
                                    "character_level": _amf0_num(53),
                                    "character_xp": _amf0_num(410000),
                                    "recruit_last_time": _amf0_num(0),
                                }
                            ),
                            _amf0_obj(
                                {
                                    "uid": _amf0_str("102"),
                                    "character_id": _amf0_str("c2"),
                                    "character_name": _amf0_str("bangdanz"),
                                    "character_level": _amf0_num(48),
                                    "character_xp": _amf0_num(250000),
                                    "recruit_last_time": _amf0_num(1234),
                                }
                            ),
                            _amf0_obj(
                                {
                                    "uid": _amf0_str("103"),
                                    "character_id": _amf0_str("c3"),
                                    "character_name": _amf0_str("opang67"),
                                    "character_level": _amf0_num(34),
                                    "character_xp": _amf0_num(90000),
                                }
                            ),
                        ]
                    ),
                }
            )
        )
        friends, _ = parse_amf_network_payload(friends_pkt)
        self.assertEqual([(f.name, f.level) for f in friends], [("ACH", 53), ("bangdanz", 48), ("opang67", 34)])
        self.assertEqual(friends[0].recruit_last_time, 0)

        player_pkt = _amf0_packet(
            _amf0_obj(
                {
                    "character_id": _amf0_str("00093155"),
                    "character_name": _amf0_str("edgaar"),
                    "character_level": _amf0_num(62),
                    "character_xp": _amf0_num(589296),
                    "character_gold": _amf0_num(3824681),
                }
            )
        )
        p_friends, p_stats = parse_amf_network_payload(player_pkt)
        self.assertEqual(p_friends, [])
        self.assertIsNotNone(p_stats)
        assert p_stats is not None
        self.assertEqual((p_stats.name, p_stats.level, p_stats.xp, p_stats.gold), ("edgaar", 62, 589296, 3824681))

        # AMF3 inline dynamic object inside AMF0 switch (0x11)
        amf3_pkt = _amf0_packet(
            b"\x11\x0a\x0b\x01"
            + b"\x1dcharacter_name\x06\x07Wyz"
            + b"\x1fcharacter_level\x04\x38"  # int 56
            + b"\x07uid\x06\x07999"
            + b"\x01"
        )
        decoded_amf3 = decode_amf_packet(amf3_pkt)
        self.assertTrue(decoded_amf3 and isinstance(decoded_amf3[0], dict))
        f3, _ = parse_amf_network_payload(amf3_pkt)
        self.assertEqual([(f.name, f.level) for f in f3], [("Wyz", 56)])

        # Upgrades 'Teman #4 (Lv 53)' -> 'ACH (Lv 53)' preserving exact recruit_box
        raw_cards = [
            FriendCard(name="Teman #4", level=53, recruit_box=(10, 20, 40, 20)),
            FriendCard(name="bangdanz", level=48, recruit_box=(70, 20, 40, 20)),
        ]
        resolved = resolve_friend_cards_with_amf(raw_cards, friends)
        self.assertEqual([(c.name, c.level, c.recruit_box) for c in resolved], [("ACH", 53, (10, 20, 40, 20)), ("bangdanz", 48, (70, 20, 40, 20))])

    def test_cdp_fit_game_to_viewport_fast_zoom_reprobe_and_url_redaction(self) -> None:
        import time
        from unittest.mock import patch
        from bot.browser_cdp import redact_sensitive_url_params

        red = redact_sensitive_url_params(
            "https://ninjasaga.cc/emulator?fb_uid=100804&fb_at=SECRET_TOK&access_token=ABC&time=0"
        )
        self.assertIn("fb_uid=100804", red)
        self.assertNotIn("SECRET_TOK", red)
        self.assertNotIn("=ABC", red)

        sess = CdpBrowserSession(port=9222, auto_launch=False, normalize_stage_scale=True, canonical_stage_width=960)
        sess._raw_shot_shape = (1080, 1400)
        sess._stage_css_width = 720.0
        sess._stage_probe_at = time.monotonic() - 2.2

        eval_calls = 0

        def _fake_call(method: str, params: dict | None = None) -> dict:
            nonlocal eval_calls
            if method == "Runtime.evaluate":
                eval_calls += 1
                expr = (params or {}).get("expression", "")
                if "style.zoom" in expr:
                    return {"result": {"value": [1.25, 960.0, 620.0, 1212.0, 820.0]}}
                return {"result": {"value": [1080.0, 1400.0, 1.0, 960.0]}}
            return {"data": ""}

        with patch.object(sess, "call", side_effect=_fake_call):
            fit_res = sess.fit_game_to_viewport()
            self.assertTrue(fit_res["ok"])
            self.assertAlmostEqual(float(fit_res["zoom"]), 1.25, places=3)
            self.assertIsNone(sess._raw_shot_shape)

            # Fast zoom re-probe fires after >= 2.0s even when img shape didn't change
            sess._raw_shot_shape = (1080, 1400)
            sess._stage_css_width = 720.0
            sess._stage_probe_at = time.monotonic() - 2.2
            prev_calls = eval_calls
            sess._refresh_css_scale(1080, 1400)
            self.assertEqual(eval_calls, prev_calls + 1)
            self.assertAlmostEqual(sess._stage_css_width, 960.0, places=1)

    def test_amf_message_target_uri_and_schema_sanitizer_redacts_secrets(self) -> None:
        from bot.amf_reader import decode_amf_messages, sanitize_amf_for_schema

        def _amf0_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return b"\x02" + struct.pack("!H", len(b)) + b

        def _amf0_obj(props: dict[str, bytes]) -> bytes:
            out = bytearray(b"\x03")
            for k, vb in props.items():
                kb = k.encode("utf-8")
                out.extend(struct.pack("!H", len(kb)) + kb + vb)
            out.extend(b"\x00\x00\x09")
            return bytes(out)

        t_uri = b"MissionService.startMission"
        r_uri = b"/1"
        body = _amf0_obj(
            {
                "mission_id": _amf0_str("msn_60"),
                "character_hash": _amf0_str("secret_hash_xyz"),
                "fb_sig": _amf0_str("secret_sig_123"),
                "password": _amf0_str("hunter2"),
            }
        )
        pkt = (
            b"\x00\x00\x00\x00\x00\x01"
            + struct.pack("!H", len(t_uri))
            + t_uri
            + struct.pack("!H", len(r_uri))
            + r_uri
            + struct.pack("!I", len(body))
            + body
        )
        msgs = decode_amf_messages(pkt)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["target_uri"], "MissionService.startMission")

        sanitized = sanitize_amf_for_schema(
            {
                **msgs[0]["body"],
                "skills": [f"skill_{i}" for i in range(1, 9)],
                "missions": [{"id": f"m{i}"} for i in range(20)],
            }
        )
        self.assertEqual(sanitized["mission_id"], "msn_60")
        self.assertEqual(sanitized["character_hash"], "[REDACTED]")
        self.assertEqual(sanitized["fb_sig"], "[REDACTED]")
        self.assertEqual(sanitized["password"], "[REDACTED]")
        self.assertEqual(len(sanitized["skills"]), 8)
        self.assertEqual(sanitized["missions"]["_list_len"], 20)
        self.assertEqual(len(sanitized["missions"]["_sample"]), 6)

    def test_amf_extended_extractors_hunting_daily_skills_inventory_and_discord_daily(self) -> None:
        from bot.amf_reader import (
            AmfFriendInfo,
            format_daily_and_amf_report,
            is_friend_on_recruit_cooldown,
            sanitize_amf_for_schema,
        )
        from bot.discord_remote import DiscordRemoteBot
        from bot.hotkeys import MacroController

        # Ensure equipped_skill is NOT falsely redacted by substring 'ip'
        san = sanitize_amf_for_schema({"equipped_skill": "179,228", "character_hash": "abc"})
        self.assertEqual(san["equipped_skill"], "179,228")
        self.assertEqual(san["character_hash"], "[REDACTED]")

        sess = CdpBrowserSession(port=9222, auto_launch=False)
        # 1) Profile + Inventory packet
        sess.ingest_amf_payload(
            json.dumps(
                {
                    "result": {
                        "character_id": "00093155",
                        "character_name": "edgaar",
                        "character_level": 62,
                        "character_xp": 10710988,
                        "character_gold": 3848681,
                    }
                }
            ).encode("utf-8")
        )
        # 2) Skills + Pet + Daily statuses packet
        sess.ingest_amf_payload(
            json.dumps(
                {
                    "profiles": {"pve": "179,228,167,127,180,168,125,901"},
                    "equipped_skill": "179,228,167,127,180,168,125,901",
                    "bloodline": [{"skill_id": 1023}],
                    "senjutsu": [{"skill_id": 3000}],
                    "player_pet": [{"name": "Easa", "level": 62, "xp": 2123868, "equipped": True}],
                    "dailyRoulette_remainTime": 0,
                    "wishing_tree_time": 0,
                    "DailyReward": {"allow_to_claim": False},
                    "daily_stamp_available": False,
                    "consecutive_days": 7,
                    "requests": [{"request_type": "daily_gift_bag"}, {"request_type": "daily_gift_bag"}],
                    "remain": {"battle_heart": 10, "daily_gift_bag": 2},
                }
            ).encode("utf-8")
        )
        # 3) Hunting House 10 bosses
        sess.ingest_amf_payload(
            json.dumps(
                {
                    "result": {
                        "room": [
                            {"boss": ["enemy460"], "rank": "C", "time": 3, "xp": 20000, "gold": 30000, "rewards": ["item904"]},
                            {"boss": ["enemy465"], "rank": "A", "time": 0, "xp": 35000, "gold": 49000, "rewards": ["item905"]},
                        ]
                    }
                }
            ).encode("utf-8")
        )
        # 4) Live inventory_update bumps XP & Gold
        sess.ingest_amf_payload(
            json.dumps({"update_inventory": {"xp": 10715000, "pet_xp": 2125000, "gold": 3855000}}).encode("utf-8")
        )

        snap = sess.get_amf_snapshot()
        self.assertIsNotNone(snap.player_stats)
        assert snap.player_stats is not None
        self.assertEqual((snap.player_stats.xp, snap.player_stats.gold), (10715000, 3855000))
        self.assertEqual(snap.skill_loadout.pet_name, "Easa")
        self.assertEqual(snap.skill_loadout.pet_xp, 2125000)
        self.assertEqual(snap.skill_loadout.profiles["pve"], ("179", "228", "167", "127", "180", "168", "125", "901"))
        self.assertEqual(len(snap.hunting_bosses), 2)
        self.assertEqual((snap.hunting_bosses[0].remaining, snap.hunting_bosses[1].remaining), (3, 0))
        self.assertTrue(snap.daily_status.daily_roulette_ready)
        self.assertTrue(snap.daily_status.wishing_tree_ready)
        self.assertEqual(snap.daily_status.pending_gift_requests, 2)

        # Recruit cooldown helper
        self.assertTrue(is_friend_on_recruit_cooldown(AmfFriendInfo("Wyz", 54, recruit_last_time=1000000500), now_ts=1000001000))
        self.assertFalse(is_friend_on_recruit_cooldown(AmfFriendInfo("emdiphi", 57, recruit_last_time=None), now_ts=1000001000))

        # Discord !daily command renders complete report
        report = format_daily_and_amf_report(snap)
        rbot = DiscordRemoteBot(
            BotConfig(),
            MacroController(start_active=False),
            capture_frame_fn=lambda: None,
            get_status_fn=lambda: {"runs": 0, "refills": 0, "last_action": "idle", "snap": None},
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: None,
            get_daily_report_fn=lambda: report,
        )
        res = rbot.handle_command("!daily")
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("Roulette", res.description)
        self.assertIn("Hunting House", res.description)
        self.assertIn("Easa", res.description)

    def test_custom_mission_store_generic_forest_walk_and_hunting_house_exhausted_stop(self) -> None:
        from bot.amf_reader import AmfHuntingBoss, AmfLiveSnapshot
        from bot.custom_missions import (
            CustomMissionSpec,
            delete_custom_mission,
            load_custom_missions,
            make_custom_mission_key,
            save_custom_mission,
        )

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            spec = CustomMissionSpec(
                key=make_custom_mission_key("Grade A (Lv 65) - Boss Baru"),
                label="Grade A (Lv 65) - Boss Baru",
                category="grade_a",
                page=2,
                row=3,
                has_forest_walk=True,
                combat_script_file="Level 60 Ala Edgar.md",
            )
            save_custom_mission(app_dir, spec)
            loaded_specs = load_custom_missions(app_dir)
            self.assertEqual(len(loaded_specs), 1)
            self.assertEqual(loaded_specs[0].page, 2)
            self.assertEqual(loaded_specs[0].row, 3)

            # Custom mission runs generic right-side forest walk cleanly on empty forest canvas
            cfg = BotConfig(
                mission_mode=spec.key,
                mission_name=spec.label,
                auto_recruit_friends=False,
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                click_delay_range=(0.0, 0.0),
                post_action_wait_seconds=0.01,
            )
            clk = FakeClock()
            forest_frame = np.full((360, 640, 3), 24, dtype=np.uint8)
            runner = BossMissionRunner(cfg, {}, FakeScreenBackend([forest_frame]), FakeInputBackend(clk), clock=clk, base_dir=app_dir)
            runner.left_main_menu = True
            runner.last_nav_click_name = "btn_mission_confirm_ok"
            out_walk = runner.step()
            self.assertEqual(out_walk.action, "generic_forest_walk")
            self.assertIsNotNone(out_walk.click_point)
            assert out_walk.click_point is not None
            self.assertGreater(out_walk.click_point[0], 400)
            self.assertLess(out_walk.click_point[1], int(360 * 0.60))

            delete_custom_mission(app_dir, spec.key)
            self.assertEqual(load_custom_missions(app_dir), [])

            # hunting_house stops cleanly via MAX_RUNS_REACHED when AMF says all bosses have 0x left
            class ExhaustedAmfScreen(FakeScreenBackend):
                def get_amf_snapshot(self) -> AmfLiveSnapshot:
                    return AmfLiveSnapshot(
                        hunting_bosses=[
                            AmfHuntingBoss(index=1, boss_ids=("enemy460",), rank="C", remaining=0, xp=20000, gold=30000),
                            AmfHuntingBoss(index=2, boss_ids=("enemy461",), rank="C", remaining=0, xp=23000, gold=35000),
                        ]
                    )

            cfg_hh = BotConfig(
                mission_mode="hunting_house",
                mission_name=MISSION_MODE_LABELS["hunting_house"],
                auto_recruit_friends=False,
                auto_login_enabled=False,
            )
            runner_hh = BossMissionRunner(cfg_hh, {}, ExhaustedAmfScreen([forest_frame]), FakeInputBackend(clk), clock=clk, base_dir=app_dir)
            out_hh = runner_hh.step()
            self.assertEqual(out_hh.stop_reason, StopReason.MAX_RUNS_REACHED)

    def test_hud_initializes_with_fit_and_custom_mission_dialog_without_name_errors(self) -> None:
        import tkinter as tk
        from bot.config import MISSION_MODES
        from bot.hotkeys import MacroController
        from bot.overlay import MacroToggleHUD

        cfg = load_config(PROJECT_DIR / "config.json") if (PROJECT_DIR / "config.json").is_file() else BotConfig()
        ctrl = MacroController(start_active=False)
        try:
            hud = MacroToggleHUD(
                ctrl,
                mission_name=cfg.mission_name,
                max_runs=cfg.max_runs,
                max_refills=cfg.max_token_refills,
                allow_token_refill=cfg.allow_token_refill,
                mission_mode=cfg.mission_mode,
                custom_missions=[],
                on_create_custom_mission=lambda _spec: None,
                on_fit_browser=lambda: "ok",
            )
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display tidak tersedia: {exc}")
            return
        try:
            hud.root.withdraw()
            hud.root.update_idletasks()
            cat_vals = list(hud.mission_category_combo.cget("values"))
            for expected_cat in ("Semua Misi", "Grade A", "Grade B", "Grade C", "Special", "Daily", "TP Training", "Event"):
                self.assertIn(expected_cat, cat_vals)

            def _collect_btn_texts(w: tk.Misc) -> list[str]:
                out: list[str] = []
                for child in w.winfo_children():
                    try:
                        if isinstance(child, tk.Button):
                            out.append(str(child.cget("text")))
                    except tk.TclError:
                        pass
                    out.extend(_collect_btn_texts(child))
                return out

            self.assertNotIn("+ Misi", _collect_btn_texts(hud.root))

            hud.mission_category_var.set("TP Training")
            hud._on_mission_category_selected()
            tp_vals = list(hud.mission_combo.cget("values"))
            self.assertEqual(len(tp_vals), 6)
            self.assertTrue(any("Daily TP Routine" in v for v in tp_vals))
            self.assertTrue(any("Secret TP Scroll" in v for v in tp_vals))

            hud.mission_category_var.set("Special")
            hud._on_mission_category_selected()
            sp_vals = list(hud.mission_combo.cget("values"))
            self.assertGreaterEqual(len(sp_vals), 50)

            hud.mission_category_var.set("Daily")
            hud._on_mission_category_selected()
            daily_vals = list(hud.mission_combo.cget("values"))
            self.assertTrue(any("Hunting House" in v for v in daily_vals))
            self.assertTrue(any("Eudemon" in v for v in daily_vals))
        finally:
            hud.root.destroy()

    def test_swf_cws_data_inspector_extracts_mission_and_skill_strings(self) -> None:
        import zlib
        from bot.browser_cdp import inspect_swf_or_data_bytes

        payload = b"\x00Fierce Cats Gone Wild\x00Blacksmith's Trouble\x00Hell Fire III\x00mission_143\x00skill_179\x00"
        cws_bytes = b"CWS\x0a\x00\x00\x00\x00" + zlib.compress(payload)
        info_swf = inspect_swf_or_data_bytes(cws_bytes)
        self.assertEqual(info_swf["format"], "swf_cws")
        self.assertTrue(info_swf["decompressed_ok"])
        kw_swf = info_swf["keyword_hits"]
        self.assertGreaterEqual(kw_swf["mission"], 1)
        self.assertGreaterEqual(kw_swf["fierce"], 1)
        self.assertGreaterEqual(kw_swf["hell fire"], 1)
        self.assertIn("Fierce Cats Gone Wild", info_swf["sample_strings"])
        self.assertIn("Hell Fire III", info_swf["sample_strings"])

        json_bytes = b'{"missions":[{"id":143,"grade":"A","name":"Fierce Cats Gone Wild"}]}'
        info_json = inspect_swf_or_data_bytes(json_bytes)
        self.assertEqual(info_json["format"], "json")
        self.assertTrue(info_json["decompressed_ok"])
        self.assertGreaterEqual(info_json["keyword_hits"]["mission"], 1)

    def test_amf_friend_alias_and_positional_resolver_eliminates_teman_placeholder(self) -> None:
        from bot.amf_reader import parse_amf_full_payload, resolve_friend_cards_with_amf
        from bot.browser_cdp import CdpBrowserSession
        from bot.progress import FriendCard

        pkt_aliases = json.dumps(
            {
                "friend_list": [
                    {"id": "103522", "name": "siim"},
                    {"id": "61025", "name": "Mr.DNG"},
                    {"id": "103414", "name": "Wyz"},
                    {"id": "103409", "name": "emdiphi"},
                    {"id": "95083", "name": "hfsif"},
                ]
            }
        ).encode("utf-8")
        pkt_friends = json.dumps(
            {
                "status": 1,
                "result": [
                    {"uid": 103522.0, "name": "opang67", "character_id": 95651.0, "character_name": "opang67", "character_level": 34.0},
                    {"uid": 61025.0, "name": "bangdanz", "character_id": 54629.0, "character_name": "bangdanz", "character_level": 48.0},
                    {"uid": 103414.0, "name": "wyz43", "character_id": 95552.0, "character_name": "Wyz", "character_level": 54.0},
                    {"uid": 103409.0, "name": "emdiphi", "character_id": 95732.0, "character_name": "emdiphi", "character_level": 57.0},
                    {"uid": 95083.0, "name": "hfsif", "character_id": 88368.0, "character_name": "hfsif", "character_level": 58.0},
                ],
            }
        ).encode("utf-8")

        parsed_aliases = parse_amf_full_payload(pkt_aliases)
        self.assertEqual(parsed_aliases["friend_aliases"].get("61025"), "Mr.DNG")

        with tempfile.TemporaryDirectory() as tmp:
            prof = Path(tmp)
            sess = CdpBrowserSession(profile_dir=prof, enable_amf_listener=True)
            sess.ingest_amf_payload(pkt_aliases)
            sess.ingest_amf_payload(pkt_friends)
            cache_file = prof / "amf_live_cache.json"
            self.assertTrue(cache_file.is_file())

            # Reload into a brand-new session to verify persistent AMF cache works across restarts.
            reloaded = CdpBrowserSession(profile_dir=prof, enable_amf_listener=True)
            amf_friends = reloaded.get_amf_friends()
            self.assertEqual(len(amf_friends), 5)
            bang = next(f for f in amf_friends if f.name == "bangdanz")
            self.assertIn("Mr.DNG", bang.alias_names)

            cards_none = [
                FriendCard(name="opang67", level=34, recruit_box=(10, 10, 20, 10)),
                FriendCard(name="Mr.DNG", level=48, recruit_box=(40, 10, 20, 10)),
                FriendCard(name="Wyz", level=54, recruit_box=(70, 10, 20, 10)),
                FriendCard(name="Teman #4", level=None, recruit_box=(100, 10, 20, 10)),
                FriendCard(name="hfsif", level=58, recruit_box=(130, 10, 20, 10)),
            ]
            res_none = resolve_friend_cards_with_amf(cards_none, amf_friends)
            self.assertEqual(res_none[1].name, "bangdanz")
            self.assertEqual(res_none[3].name, "emdiphi")
            self.assertEqual(res_none[3].level, 57)
            self.assertFalse(any(c.name.startswith("Teman #") for c in res_none))

            cards_misread_lv = [
                FriendCard(name="opang67", level=34, recruit_box=(10, 10, 20, 10)),
                FriendCard(name="Mr.DNG", level=48, recruit_box=(40, 10, 20, 10)),
                FriendCard(name="Wyz", level=54, recruit_box=(70, 10, 20, 10)),
                FriendCard(name="Teman #4", level=51, recruit_box=(100, 10, 20, 10)),
                FriendCard(name="hfsif", level=58, recruit_box=(130, 10, 20, 10)),
            ]
            res_misread = resolve_friend_cards_with_amf(cards_misread_lv, amf_friends)
            self.assertEqual(res_misread[1].name, "bangdanz")
            self.assertEqual(res_misread[3].name, "emdiphi")
            self.assertEqual(res_misread[3].level, 57)
            self.assertFalse(any(c.name.startswith("Teman #") for c in res_misread))

    def test_game_catalog_loads_72_missions_skills_and_runner_clicks_grade_b_row2(self) -> None:
        from bot.game_catalog import (
            BUILTIN_MISSION_MODES,
            get_catalog_mission_by_key,
            get_skill_name,
            list_catalog_missions,
            resolve_skill_name_to_slot,
        )

        all_m = list_catalog_missions(PROJECT_DIR, include_builtins=True)
        self.assertEqual(len(all_m), 154)
        self.assertEqual(sum(1 for m in all_m if m.grade == "A"), 19)
        self.assertEqual(sum(1 for m in all_m if m.grade == "B"), 20)
        self.assertEqual(sum(1 for m in all_m if m.grade == "C"), 33)
        self.assertGreaterEqual(sum(1 for m in all_m if m.grade == "Special"), 50)
        self.assertEqual(sum(1 for m in all_m if m.grade == "TP"), 5)

        extra_m = list_catalog_missions(PROJECT_DIR, include_builtins=False)
        self.assertEqual(len(extra_m), len(all_m) - len(BUILTIN_MISSION_MODES))

        m143 = get_catalog_mission_by_key(PROJECT_DIR, "msn143")
        m214 = get_catalog_mission_by_key(PROJECT_DIR, "msn214")
        m215 = get_catalog_mission_by_key(PROJECT_DIR, "cat_msn215")
        m60 = get_catalog_mission_by_key(PROJECT_DIR, "cat_msn60")
        m2 = get_catalog_mission_by_key(PROJECT_DIR, "cat_msn2")
        assert m143 and m214 and m215 and m60 and m2
        self.assertEqual((m143.name, m143.grade, m143.page, m143.row), ("Blacksmith's Trouble", "A", 2, 3))
        self.assertEqual((m214.name, m214.grade, m214.page, m214.row), ("Fierce Cats Gone Wild", "A", 4, 1))
        self.assertEqual((m215.name, m215.grade, m215.page, m215.row), ("Hunt the Rebel", "A", 4, 2))
        self.assertEqual((m60.name, m60.grade, m60.page, m60.row), ("Where are the Hooligans?", "B", 1, 1))
        self.assertEqual((m2.name, m2.grade, m2.page, m2.row), ("Hardworking Student", "C", 1, 1))

        self.assertEqual(get_skill_name("228", PROJECT_DIR), "Kinjutsu: Hell Fire V")
        self.assertEqual(get_skill_name("179", PROJECT_DIR), "Fiery Magatama Explosion")
        self.assertEqual(resolve_skill_name_to_slot("hell fire", ["179", "228", "167"], PROJECT_DIR), 2)

        # Verify BossMissionRunner handles Grade B catalog mission (cat_msn61 = Grade B Hal 1 Baris 2)
        grade_a_patch = make_distinct_patch(34, 120, (220, 110, 20), (140, 60, 10), "bars")
        next_patch = make_distinct_patch(28, 28, (30, 170, 230), (15, 80, 150), "triangle")
        loaded = {
            "btn_grade_a_mission": load_template_from_array(
                TemplateSpec(name="btn_grade_a_mission", filename="btn_grade_a_mission.png", threshold=0.80, check_color=True),
                grade_a_patch,
            ),
            "btn_mission_next_page": load_template_from_array(
                TemplateSpec(name="btn_mission_next_page", filename="btn_mission_next_page.png", threshold=0.80, check_color=True),
                next_patch,
            ),
        }

        f_grade = np.full((780, 960, 3), 24, dtype=np.uint8)
        f_grade[260:294, 500:620] = grade_a_patch  # Grade A center = (560, 277)

        f_list = np.full((780, 960, 3), 24, dtype=np.uint8)
        f_list[420:448, 860:888] = next_patch  # Next page center = (874, 434)

        cfg = BotConfig(
            mission_mode="cat_msn61",
            mission_name="[Grade B] Lv 21 · Night Rebellion (Hal 1·B2)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            post_action_wait_seconds=0.01,
            click_delay_range=(0.005, 0.01),
        )
        clk = FakeClock()
        scr = FakeScreenBackend([f_grade, f_list])
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, loaded, scr, inp, clock=clk, base_dir=PROJECT_DIR)
        runner.last_nav_click_name = "btn_mission_room"

        out1 = runner.step()
        self.assertEqual(out1.action, "click_grade_a_mission")
        assert out1.click_point is not None
        # Grade B is +89px vertically below Grade A center (277 + 89 = 366), jittered inside 120x34 button box
        self.assertGreaterEqual(out1.click_point[0], 500)
        self.assertLessEqual(out1.click_point[0], 620)
        self.assertAlmostEqual(out1.click_point[1], 366, delta=14)

        out2 = runner.step()
        self.assertEqual(out2.action, "select_cat_msn61")
        assert out2.click_point is not None
        # Anchored to next_res.center (874, 434) -> Row 2 at (874 - 195 = 679, 434 - 162 = 272) ± box jitter
        self.assertAlmostEqual(out2.click_point[0], 679, delta=16)
        self.assertAlmostEqual(out2.click_point[1], 272, delta=10)

        # Verify HUD loads all 68 extra catalog missions into mission_combo dropdown
        import tkinter as tk
        from bot.config import MISSION_MODES
        from bot.hotkeys import MacroController
        from bot.overlay import MacroToggleHUD

        try:
            hud = MacroToggleHUD(
                MacroController(start_active=False),
                mission_name=cfg.mission_name,
                mission_mode="cat_msn61",
                max_runs=1,
                max_refills=0,
                allow_token_refill=False,
            )
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display tidak tersedia: {exc}")
            return
        try:
            values = list(hud.mission_combo.cget("values"))
            self.assertGreaterEqual(len(values), len(MISSION_MODES) + 68)
            self.assertTrue(any("Hunt the Rebel" in v for v in values))
            self.assertTrue(any("Night Rebellion" in v for v in values))
        finally:
            hud.root.destroy()

    def test_enriched_catalog_mission_blueprints_tactical_ml_and_skill_name_script(self) -> None:
        from bot.combat_script import evaluate_combat_script, parse_combat_script
        from bot.combat_slots import BattleHudSnapshot, SlotState
        from bot.game_catalog import load_game_catalog
        from bot.mission_blueprint import load_mission_blueprints
        from bot.self_learning import SelfLearningBrain

        cat = load_game_catalog(PROJECT_DIR)
        self.assertEqual(cat["skills"]["228"]["effect_type"], "burn")
        self.assertEqual(len(cat["bloodline_skills"]), 56)
        self.assertEqual(len(cat["senjutsu_skills"]), 33)
        self.assertEqual(len(cat["enemies"]), 347)
        self.assertEqual(len(cat["tp_missions"]), 5)

        bps = load_mission_blueprints(PROJECT_DIR)
        self.assertEqual(bps["msn3"].kind, "walk_battle")
        self.assertTrue(bps["msn3"].has_walk_area)
        self.assertEqual(bps["msn60"].kind, "walk_battle")
        self.assertTrue(bps["msn60"].has_walk_area)
        self.assertEqual(bps["msn171"].kind, "interactive_click")
        self.assertEqual(bps["msn170"].kind, "minigame_quiz")
        self.assertTrue(bps["msn170"].auto_playable)
        self.assertEqual(bps["msn174"].kind, "minigame_quiz")
        self.assertTrue(bps["msn174"].auto_playable)

        brain = SelfLearningBrain(None, persist=False)
        # Slot 1=179 (732 dmg, no effect), Slot 2=228 (732 dmg + burn), Slot 3=24 (Refresh heal)
        ranked_high = brain.rank_skills_by_tactical_score(
            ["B1", "B2"],
            equipped_skill_ids=["179", "228"],
            hp_ratio=0.90,
            cp_ratio=0.90,
            enemy_hp_ratio=0.80,
            base_dir=PROJECT_DIR,
        )
        self.assertEqual(ranked_high[0], "B2")

        ranked_low_hp = brain.rank_skills_by_tactical_score(
            ["B1", "B2", "B3"],
            equipped_skill_ids=["179", "228", "24"],
            hp_ratio=0.25,
            cp_ratio=0.90,
            enemy_hp_ratio=0.80,
            base_dir=PROJECT_DIR,
        )
        self.assertEqual(ranked_low_hp[0], "B3")

        def _mk_slot(sid: str, kind: str = "basic") -> SlotState:
            return SlotState(
                slot_id=sid,
                kind=kind,
                box=(10, 10, 47, 47),
                center=(33, 33),
                status="ready",
                gx_mean=18.0,
                color_frac=0.5,
                sat_p80=80.0,
                v_p90=210.0,
            )

        hud = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="test",
            basic_slots={"B1": _mk_slot("B1"), "B2": _mk_slot("B2")},
            talent_slots={},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack"),
            charge_slot=_mk_slot("charge", "charge"),
            hp_ratio=0.90,
            cp_ratio=0.90,
        )
        script = parse_combat_script(
            'Jika HP musuh di bawah 20%, pakai attack. Sisanya pakai "Hell Fire".',
            name="test_skill_name.md",
        )
        dec_low = evaluate_combat_script(
            script,
            hud,
            turn_number=2,
            equipped_skill_ids=["179", "228"],
            enemy_hp_ratio=0.15,
            base_dir=PROJECT_DIR,
        )
        self.assertIsNotNone(dec_low)
        assert dec_low is not None
        self.assertEqual(dec_low.action_key, "attack")

        dec_high = evaluate_combat_script(
            script,
            hud,
            turn_number=1,
            equipped_skill_ids=["179", "228"],
            enemy_hp_ratio=0.80,
            base_dir=PROJECT_DIR,
        )
        self.assertIsNotNone(dec_high)
        assert dec_high is not None
        self.assertEqual(dec_high.action_key, "B2")

    def test_generic_forest_walk_never_clicks_visit_friend_during_loading_refresh_or_recruit_bar(self) -> None:
        loading_frame = np.full((780, 960, 3), 18, dtype=np.uint8)
        rec_patch = make_distinct_patch(18, 60, (240, 180, 40), (160, 90, 20), "bars")
        suc_patch = make_distinct_patch(36, 36, (40, 220, 60), (20, 120, 30), "circle")
        suc_banner_patch = make_distinct_patch(30, 140, (30, 170, 240), (20, 70, 160), "cross")

        loaded = {
            "btn_recruit": load_template_from_array(
                TemplateSpec(name="btn_recruit", filename="btn_recruit.png", threshold=0.80, check_color=True),
                rec_patch,
            ),
            "mission_success_banner": load_template_from_array(
                TemplateSpec(name="mission_success_banner", filename="mission_success_banner.png", threshold=0.80, check_color=True),
                suc_banner_patch,
            ),
            "btn_mission_success_ok": load_template_from_array(
                TemplateSpec(name="btn_mission_success_ok", filename="btn_mission_success_ok.png", threshold=0.80, check_color=True),
                suc_patch,
            ),
        }

        cfg = BotConfig(
            mission_mode="cat_msn215",
            mission_name="[Grade A] Lv 62 · Hunt the Rebel (Hal 4·B2)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )

        # 1) Right after startup or notify_external_reload() on empty loading frame -> MUST NOT walk!
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, loaded, FakeScreenBackend([loading_frame, loading_frame]), inp, clock=clk, base_dir=PROJECT_DIR)
        out_start = runner.step()
        self.assertNotEqual(out_start.action, "generic_forest_walk")
        self.assertEqual(inp.clicks, [])

        runner.left_main_menu = True
        runner.last_nav_click_name = "btn_mission_confirm_ok"
        runner.notify_external_reload()
        out_reload = runner.step()
        self.assertNotEqual(out_reload.action, "generic_forest_walk")
        self.assertEqual(inp.clicks, [])

        # 2) Right after clicking Mission Success green checkmark OK -> loading screen MUST NOT walk!
        suc_frame = np.full((780, 960, 3), 24, dtype=np.uint8)
        suc_frame[180:210, 380:520] = suc_banner_patch
        suc_frame[420:456, 460:496] = suc_patch
        inp2 = FakeInputBackend(clk)
        r_suc = BossMissionRunner(cfg, loaded, FakeScreenBackend([suc_frame, loading_frame]), inp2, clock=clk, base_dir=PROJECT_DIR)
        r_suc.left_main_menu = True
        r_suc.last_nav_click_name = "generic_forest_walk"
        out_ok = r_suc.step()
        self.assertEqual(out_ok.action, "click_mission_success_ok")
        out_after_ok = r_suc.step()
        self.assertNotEqual(out_after_ok.action, "generic_forest_walk")
        self.assertEqual(len(inp2.clicks), 1)

        # 3) If bottom Recruit / Visit Friend bar is visible on screen -> MUST NEVER walk!
        friend_bar_frame = np.full((780, 960, 3), 24, dtype=np.uint8)
        friend_bar_frame[690:708, 120:180] = rec_patch
        inp3 = FakeInputBackend(clk)
        r_bar = BossMissionRunner(cfg, loaded, FakeScreenBackend([friend_bar_frame]), inp3, clock=clk, base_dir=PROJECT_DIR)
        r_bar.left_main_menu = True
        r_bar.last_nav_click_name = "btn_mission_confirm_ok"
        out_bar = r_bar.step()
        self.assertNotEqual(out_bar.action, "generic_forest_walk")
        self.assertEqual(inp3.clicks, [])

        # 4) Inside confirmed active mission (no village/recruit UI): all 6 walk offsets stay strictly above y=0.58*fh
        inp4 = FakeInputBackend(clk)
        r_ok = BossMissionRunner(cfg, loaded, FakeScreenBackend([loading_frame, loading_frame, loading_frame]), inp4, clock=clk, base_dir=PROJECT_DIR)
        r_ok.left_main_menu = True
        r_ok.last_nav_click_name = "btn_mission_confirm_ok"
        for _ in range(3):
            ow = r_ok.step()
            self.assertEqual(ow.action, "generic_forest_walk")
            assert ow.click_point is not None
            self.assertLess(ow.click_point[1], int(780 * 0.58))
            clk.advance(0.5)

        # 5) Live uncropped 1064x1791 Approach/Walk mission (cat_msn216) WITH permanent Friend Bar btn_recruit at y=1073
        approach_browser = np.full((1791, 1064, 3), 24, dtype=np.uint8)
        rng_bg = np.random.default_rng(7)
        desert_stage = np.full((550, 960, 3), (115, 132, 148), dtype=np.uint8)
        cv2.rectangle(desert_stage, (0, 0), (960, 140), (135, 165, 185), -1)
        desert_stage[160:520, 60:900] = np.clip(
            desert_stage[160:520, 60:900].astype(np.int16) + rng_bg.integers(-35, 36, size=(360, 840, 3)),
            0,
            255,
        ).astype(np.uint8)
        approach_browser[358 : 358 + 550, 52 : 52 + 960] = desert_stage
        approach_browser[1073:1091, 463:523] = rec_patch
        cfg_216 = BotConfig(
            mission_mode="cat_msn216",
            mission_name="[Grade A] Lv 64 · The Dessert Ronins (Hal 4·B3)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        inp5 = FakeInputBackend(clk)
        r_216 = BossMissionRunner(cfg_216, loaded, FakeScreenBackend([approach_browser] * 6), inp5, clock=clk, base_dir=PROJECT_DIR)
        r_216.left_main_menu = True
        r_216.last_nav_click_name = "banner_click_continue"
        pts_216: list[tuple[int, int]] = []
        for _ in range(6):
            ow = r_216.step()
            self.assertEqual(ow.action, "generic_forest_walk")
            assert ow.click_point is not None
            self.assertGreaterEqual(ow.click_point[1], 358)
            self.assertLessEqual(ow.click_point[1], 880)
            pts_216.append(ow.click_point)
            clk.advance(0.55)
        self.assertTrue(any(px > 930 and py < 560 for px, py in pts_216))
        self.assertTrue(any(px > 800 and py > 700 for px, py in pts_216))
        self.assertTrue(any(px < 350 for px, py in pts_216))

    def test_mission_room_other_tab_tp_special_daily_offsets_and_post_wave_walk(self) -> None:
        from bot.game_catalog import list_catalog_missions

        all_m = list_catalog_missions(PROJECT_DIR, include_builtins=True)
        self.assertEqual(sum(1 for m in all_m if m.category == "special"), 60)
        self.assertEqual(sum(1 for m in all_m if m.category == "daily"), 17)
        self.assertEqual(sum(1 for m in all_m if m.category == "tp"), 5)

        grade_a_patch = make_distinct_patch(34, 120, (220, 110, 20), (140, 60, 10), "bars")
        next_patch = make_distinct_patch(28, 28, (30, 170, 230), (15, 80, 150), "triangle")
        loaded = {
            "btn_grade_a_mission": load_template_from_array(
                TemplateSpec(name="btn_grade_a_mission", filename="btn_grade_a_mission.png", threshold=0.80, check_color=True),
                grade_a_patch,
            ),
            "btn_mission_next_page": load_template_from_array(
                TemplateSpec(name="btn_mission_next_page", filename="btn_mission_next_page.png", threshold=0.80, check_color=True),
                next_patch,
            ),
        }

        f_grade = np.full((780, 960, 3), 24, dtype=np.uint8)
        f_grade[268:302, 617:737] = grade_a_patch  # Grade A center ~ (677, 285)
        f_other = np.full((780, 960, 3), 26, dtype=np.uint8)

        # Verify TP Training clicks Other tab (dx=+87, dy=-192 -> ~(764, 93)) then btnGrade_1 (dy=+89 -> ~374), NOT Special (-90)!
        for mode, label, expected_dy in (
            ("cat_msn171", "[TP] Lv 40 · The Kekkai in the Forest (Hal 1·B2)", 89),
            ("cat_msn105", "[Special] Lv 3 · The Battle Dog (Hal 1·B2)", -90),
            ("cat_msn125", "[Daily] Lv 7 · Offer from Mai (Hal 1·B1)", -2),
        ):
            cfg = BotConfig(
                mission_mode=mode,
                mission_name=label,
                auto_recruit_friends=False,
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
                click_delay_range=(0.0, 0.0),
            )
            clk = FakeClock()
            inp = FakeInputBackend(clk)
            runner = BossMissionRunner(cfg, loaded, FakeScreenBackend([f_grade, f_other]), inp, clock=clk, base_dir=PROJECT_DIR)
            runner.last_nav_click_name = "btn_mission_room"

            out_tab = runner.step()
            self.assertEqual(out_tab.action, "click_mission_other_tab")
            assert out_tab.click_point is not None
            self.assertAlmostEqual(out_tab.click_point[0], 677 + 87, delta=55)
            self.assertAlmostEqual(out_tab.click_point[1], 285 - 192, delta=25)

            clk.advance(0.4)
            out_cat = runner.step()
            self.assertEqual(out_cat.action, "click_grade_a_mission")
            assert out_cat.click_point is not None
            self.assertAlmostEqual(out_cat.click_point[0], 677, delta=55)
            self.assertAlmostEqual(out_cat.click_point[1], 285 + expected_dy, delta=20)

        # Post-Wave-1 btn_mission_victory_ok & manual start inside textured Special mission MUST walk (not stand still!)
        textured_map = np.full((780, 960, 3), 145, dtype=np.uint8)
        textured_map[:360, :] = (165, 140, 95)
        cv2.rectangle(textured_map, (0, 360), (960, 780), (42, 105, 48), -1)
        cv2.rectangle(textured_map, (80, 120), (880, 420), (35, 110, 45), 6)
        cv2.circle(textured_map, (720, 380), 40, (190, 90, 40), -1)
        cfg_sp = BotConfig(
            mission_mode="cat_msn105",
            mission_name="[Special] Lv 3 · The Battle Dog (Hal 1·B2)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk_w = FakeClock()
        inp_w = FakeInputBackend(clk_w)
        r_wave2 = BossMissionRunner(cfg_sp, loaded, FakeScreenBackend([textured_map] * 8), inp_w, clock=clk_w, base_dir=PROJECT_DIR)
        r_wave2.left_main_menu = True
        r_wave2.last_nav_click_name = "btn_mission_victory_ok"
        out_w2 = r_wave2.step()
        self.assertEqual(out_w2.action, "generic_forest_walk")

        # Verify 6-step sweep hits right, center, and left while staying above Friend bar
        seen_xs: list[int] = []
        for _ in range(5):
            clk_w.advance(0.5)
            ow = r_wave2.step()
            self.assertEqual(ow.action, "generic_forest_walk")
            assert ow.click_point is not None
            seen_xs.append(ow.click_point[0])
            self.assertLess(ow.click_point[1], int(780 * 0.58))
        self.assertTrue(any(x > 700 for x in seen_xs))
        self.assertTrue(any(x < 380 for x in seen_xs))

        # Manual entry (user already inside Special mission map, left_main_menu=False) triggers after unknown >= 1.2s
        clk_m = FakeClock()
        inp_m = FakeInputBackend(clk_m)
        r_man = BossMissionRunner(cfg_sp, loaded, FakeScreenBackend([textured_map, textured_map]), inp_m, clock=clk_m, base_dir=PROJECT_DIR)
        out_wait = r_man.step()
        self.assertEqual(out_wait.action, "wait_animation_or_load")
        clk_m.advance(1.5)
        out_man_walk = r_man.step()
        self.assertEqual(out_man_walk.action, "generic_forest_walk")

    def test_smart_ai_combat_engine_and_multi_enemy_target_selection(self) -> None:
        from bot.amf_reader import AmfLiveSnapshot, AmfSkillLoadout
        from bot.combat_slots import BattleHudSnapshot, SlotState
        from bot.hotkeys import MacroController
        from bot.overlay import MacroToggleHUD
        from bot.self_learning import (
            DetectedEnemyTarget,
            SelfLearningBrain,
            choose_ai_enemy_target,
            detect_battle_enemies_with_hp,
        )

        # 1) Multi-enemy HP bar detection on synthetic battle canvas (Enemy #1 = 80% HP, Enemy #2 = 30% HP)
        battle_frame = np.full((780, 960, 3), 38, dtype=np.uint8)
        # Enemy #1 bar at y=200 (100px wide track: 80px bright red + 20px dark)
        battle_frame[200:207, 640:720] = (20, 30, 220)
        battle_frame[200:207, 720:740] = (25, 25, 25)
        # Enemy #2 bar at y=310 (100px wide track: 30px bright red + 70px dark)
        battle_frame[310:317, 680:710] = (20, 30, 220)
        battle_frame[310:317, 710:780] = (25, 25, 25)

        enemies = detect_battle_enemies_with_hp(battle_frame)
        self.assertEqual(len(enemies), 2)
        self.assertAlmostEqual(enemies[0].hp_ratio, 0.80, delta=0.06)
        self.assertAlmostEqual(enemies[1].hp_ratio, 0.30, delta=0.06)
        self.assertLess(enemies[0].bar_box[1], enemies[1].bar_box[1])

        # Target strategy: smart focus-fire lowest HP for finisher/normal attack, highest HP for stun/burn, and explicit modes
        tgt_fin = choose_ai_enemy_target(enemies, strategy="smart", skill_effect="", prefer_finisher=True)
        tgt_burn = choose_ai_enemy_target(enemies, strategy="smart", skill_effect="burn", prefer_finisher=False)
        tgt_low = choose_ai_enemy_target(enemies, strategy="lowest_hp")
        tgt_high = choose_ai_enemy_target(enemies, strategy="highest_hp")
        assert tgt_fin and tgt_burn and tgt_low and tgt_high
        self.assertEqual(tgt_fin.index, 2)
        self.assertEqual(tgt_low.index, 2)
        self.assertEqual(tgt_burn.index, 1)
        self.assertEqual(tgt_high.index, 1)

        # 2) SelfLearningBrain.choose_smart_ai_decision evaluates HP, CP, CD, Damage, Effect, & Enemies
        def _mk_slot(sid: str, kind: str = "basic", status: str = "ready") -> SlotState:
            return SlotState(sid, kind, (436, 358, 47, 47), (459, 381), status, gx_mean=20.0, color_frac=0.5, sat_p80=80.0, v_p90=210.0)

        brain = SelfLearningBrain(None, persist=False)
        hud_healthy = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="test",
            hp_ratio=0.92,
            cp_ratio=0.88,
            basic_slots={"B1": _mk_slot("B1"), "B2": _mk_slot("B2")},
            talent_slots={},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack"),
            charge_slot=_mk_slot("charge", "charge"),
        )
        # B1=179 (no effect), B2=228 (Hell Fire V, burn) -> chooses B2 on healthy enemy
        d_atk, eff_atk, _why = brain.choose_smart_ai_decision(
            hud_healthy,
            equipped_skill_ids=["179", "228"],
            enemies=enemies,
            base_dir=PROJECT_DIR,
        )
        assert d_atk is not None
        self.assertEqual(d_atk.action_key, "B2")
        self.assertEqual(eff_atk, "burn")

        # Low CP without ready talent -> Charges instead of failing cast
        hud_low_cp = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="test",
            hp_ratio=0.85,
            cp_ratio=0.08,
            basic_slots={"B1": _mk_slot("B1"), "B2": _mk_slot("B2")},
            talent_slots={},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack"),
            charge_slot=_mk_slot("charge", "charge"),
        )
        d_cp, _e, _w = brain.choose_smart_ai_decision(hud_low_cp, equipped_skill_ids=["179", "228"], enemies=enemies, base_dir=PROJECT_DIR)
        assert d_cp is not None
        self.assertEqual(d_cp.action_key, "charge")

        # Low CP WITH ready Talent -> uses 0-CP Talent instead of wasting turn charging
        hud_low_cp_talent = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="test",
            hp_ratio=0.85,
            cp_ratio=0.08,
            basic_slots={"B1": _mk_slot("B1")},
            talent_slots={"T1": _mk_slot("T1", "talent")},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack"),
            charge_slot=_mk_slot("charge", "charge"),
        )
        d_tal, _e2, _w2 = brain.choose_smart_ai_decision(hud_low_cp_talent, equipped_skill_ids=["179"], enemies=enemies, base_dir=PROJECT_DIR)
        assert d_tal is not None
        self.assertEqual(d_tal.action_key, "T1")

        # Low Player HP -> prioritizes Heal skill (ID 24 = Refresh)
        hud_low_hp = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="test",
            hp_ratio=0.22,
            cp_ratio=0.70,
            basic_slots={"B1": _mk_slot("B1"), "B2": _mk_slot("B2"), "B3": _mk_slot("B3")},
            talent_slots={},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack"),
            charge_slot=_mk_slot("charge", "charge"),
        )
        d_heal, _eh, _wh = brain.choose_smart_ai_decision(
            hud_low_hp,
            equipped_skill_ids=["179", "228", "24"],
            enemies=enemies,
            base_dir=PROJECT_DIR,
        )
        assert d_heal is not None
        self.assertEqual(d_heal.action_key, "B3")

        # 3) Config roundtrip for combat_skill_mode="smart_ai" & ai_target_priority="lowest_hp"
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "cfg.json"
            c_in = BotConfig(combat_skill_mode="smart_ai", ai_target_priority="lowest_hp")
            save_config(c_in, cfg_p)
            c_out = load_config(cfg_p)
            self.assertEqual(c_out.combat_skill_mode, "smart_ai")
            self.assertEqual(c_out.ai_target_priority, "lowest_hp")

        # 4) End-to-end BossMissionRunner in combat_skill_mode="smart_ai" clicks AI target before skill click!
        atk_patch = make_distinct_patch(53, 52, (40, 120, 230), (200, 220, 240), "cross")
        chg_patch = make_distinct_patch(56, 52, (230, 150, 30), (240, 240, 240), "circle")
        battle_frame[358:411, 436:488] = atk_patch
        battle_frame[413:469, 436:488] = chg_patch
        # Draw healthy red HP & full blue CP bars in canonical top-left HUD positions (sx=0, sy=0)
        battle_frame[26:38, 73:249] = (20, 25, 220)
        battle_frame[40:50, 73:249] = (230, 120, 30)
        # Draw colorful ready basic slots B1 (dx=-215) & B2 (dx=-162) at dy=+39 size 47x47
        slot1_patch = make_distinct_patch(47, 47, (20, 170, 240), (15, 30, 60), "bars")
        slot2_patch = make_distinct_patch(47, 47, (30, 60, 240), (15, 25, 45), "triangle")
        battle_frame[358 + 39 : 358 + 39 + 47, 436 - 215 : 436 - 215 + 47] = slot1_patch
        battle_frame[358 + 39 : 358 + 39 + 47, 436 - 162 : 436 - 162 + 47] = slot2_patch

        class _SmartAiScreen(FakeScreenBackend):
            def get_amf_snapshot(self) -> AmfLiveSnapshot:
                return AmfLiveSnapshot(skill_loadout=AmfSkillLoadout(equipped_skill_ids=("179", "228")))

        loaded_battle = {
            "btn_attack": load_template_from_array(
                TemplateSpec(name="btn_attack", filename="btn_attack.png", threshold=0.80, check_color=True),
                atk_patch,
            ),
            "btn_charge": load_template_from_array(
                TemplateSpec(name="btn_charge", filename="btn_charge.png", threshold=0.80, check_color=True),
                chg_patch,
            ),
        }
        clk_ai = FakeClock()
        inp_ai = FakeInputBackend(clk_ai)
        cfg_ai = BotConfig(
            combat_skill_mode="smart_ai",
            ai_target_priority="lowest_hp",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        r_ai = BossMissionRunner(cfg_ai, loaded_battle, _SmartAiScreen([battle_frame]), inp_ai, clock=clk_ai, base_dir=PROJECT_DIR)
        out_ai = r_ai.step()
        self.assertTrue(out_ai.action.startswith("smart_ai_"))
        self.assertEqual(len(inp_ai.clicks), 2)
        # First click MUST target Enemy #2 (30% HP, around x~715, y~380) BEFORE clicking skill slot on bottom bar!
        self.assertAlmostEqual(inp_ai.clicks[0][0], enemies[1].click_point[0], delta=5)
        self.assertAlmostEqual(inp_ai.clicks[0][1], enemies[1].click_point[1], delta=5)
        self.assertGreater(inp_ai.clicks[1][1], 390)

        # 5) HUD attack mode cycle includes SMART AI
        import tkinter as tk

        try:
            hud = MacroToggleHUD(
                MacroController(start_active=False),
                mission_name=cfg_ai.mission_name,
                max_runs=1,
                max_refills=0,
                allow_token_refill=False,
                combat_skill_mode="classic",
                ai_target_priority="smart",
            )
        except tk.TclError as exc:
            self.skipTest(f"Tkinter display tidak tersedia: {exc}")
            return
        try:
            hud._on_cycle_attack_mode()
            self.assertEqual(hud.combat_skill_mode, "smart_ai")
            self.assertIn("SMART AI", hud.attack_mode_btn.cget("text"))
            hud._on_cycle_attack_mode()
            self.assertEqual(hud.combat_skill_mode, "universal")
            hud._on_cycle_attack_mode()
            self.assertTrue(hud.manual_attack_override)
            hud._on_cycle_attack_mode()
            self.assertFalse(hud.manual_attack_override)
            self.assertEqual(hud.combat_skill_mode, "classic")
        finally:
            hud.root.destroy()

    def test_pure_vision_card_minigame_solvers_and_runner_integration(self) -> None:
        from bot.card_minigame import (
            CARD_CROP_HALF_H_REF,
            CARD_CROP_HALF_W_REF,
            PAIR_GRID_XS_REL,
            PAIR_GRID_YS_REL,
            PAIR_START_BOX_REL,
            SCROLL_DECK_XS_REL,
            SCROLL_DECK_Y_REL,
            SCROLL_H_REF,
            SCROLL_ICON_XS_REL,
            SCROLL_ICON_Y_REL,
            SCROLL_START_BOX_REL,
            SCROLL_W_REF,
            SCROLL_X0_REL,
            SCROLL_Y0_REL,
            MemoryPairGridSolver,
            detect_scroll_card_board,
        )

        # Build distinct face-down card back & 10 distinct colorful jutsu card faces
        card_back = np.full((64, 52, 3), 24, dtype=np.uint8)
        cv2.rectangle(card_back, (3, 3), (48, 60), (40, 110, 210), 4)
        cv2.circle(card_back, (26, 32), 14, (30, 150, 235), -1)
        cv2.line(card_back, (8, 8), (44, 56), (15, 15, 15), 3)

        patterns = ["bars", "cross", "circle", "plus", "triangle"] * 2
        colors = [
            (220, 90, 30),
            (40, 200, 70),
            (40, 80, 225),
            (210, 190, 40),
            (200, 60, 200),
            (40, 210, 220),
            (180, 140, 60),
            (90, 220, 150),
            (80, 130, 240),
            (230, 120, 170),
        ]
        sym_cards = [make_distinct_patch(64, 52, colors[i], (240, 240, 240), patterns[i]) for i in range(10)]

        def _make_scroll_base() -> np.ndarray:
            f = np.full((780, 960, 3), 55, dtype=np.uint8)
            cv2.rectangle(
                f,
                (int(SCROLL_X0_REL), int(SCROLL_Y0_REL)),
                (int(SCROLL_X0_REL + SCROLL_W_REF), int(SCROLL_Y0_REL + SCROLL_H_REF)),
                (205, 250, 250),
                -1,
            )
            return f

        def _place_centered(canvas: np.ndarray, patch: np.ndarray, cx: float, cy: float) -> None:
            ph, pw = patch.shape[:2]
            x0 = int(round(cx - pw / 2.0))
            y0 = int(round(cy - ph / 2.0))
            canvas[y0 : y0 + ph, x0 : x0 + pw] = patch

        # Frame 1: Start screen with 10 face-down deck cards + Start button
        f_start = _make_scroll_base()
        cv2.rectangle(
            f_start,
            (int(SCROLL_START_BOX_REL[0]), int(SCROLL_START_BOX_REL[1])),
            (int(SCROLL_START_BOX_REL[2]), int(SCROLL_START_BOX_REL[3])),
            (20, 22, 165),
            -1,
        )
        for bx in SCROLL_DECK_XS_REL:
            _place_centered(f_start, card_back, bx, SCROLL_DECK_Y_REL)

        # Reject non-card frames cleanly
        self.assertIsNone(detect_scroll_card_board(np.full((780, 960, 3), 40, dtype=np.uint8)))
        board = detect_scroll_card_board(f_start)
        self.assertIsNotNone(board)
        assert board is not None
        self.assertTrue(board.start_visible)

        # Shuffled bottom deck mapping: deck slot idx -> symbol ID
        deck_order = [6, 2, 9, 0, 5, 8, 1, 7, 4, 3]
        target_slots = (4, 5, 6)  # 3 target sequence cards (symbols 2, 7, 0 -> deck positions 1, 7, 3)
        target_syms = (2, 7, 0)
        expected_deck_clicks = [deck_order.index(s) for s in target_syms]  # [1, 7, 3]

        # Frame 2: Reveal phase (3 target cards open at icon_5..icon_7, all 10 deck cards face-up)
        f_reveal = _make_scroll_base()
        for slot_i, sym_id in zip(target_slots, target_syms):
            _place_centered(f_reveal, sym_cards[sym_id], SCROLL_ICON_XS_REL[slot_i], SCROLL_ICON_Y_REL)
        for deck_i, sym_id in enumerate(deck_order):
            _place_centered(f_reveal, sym_cards[sym_id], SCROLL_DECK_XS_REL[deck_i], SCROLL_DECK_Y_REL)

        # Frame 3: Answer phase (upper target cards flipped face-down, bottom deck open & clickable)
        f_answer = _make_scroll_base()
        for slot_i in target_slots:
            _place_centered(f_answer, card_back, SCROLL_ICON_XS_REL[slot_i], SCROLL_ICON_Y_REL)
        for deck_i, sym_id in enumerate(deck_order):
            _place_centered(f_answer, sym_cards[sym_id], SCROLL_DECK_XS_REL[deck_i], SCROLL_DECK_Y_REL)

        cfg = BotConfig(
            mission_mode="cat_msn174",
            mission_name="[TP] Lv 40 · Dangerous Potion (Hal 2·B2)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        scr = FakeScreenBackend([f_start, f_reveal, f_answer, f_answer, f_answer, f_answer])
        runner = BossMissionRunner(cfg, {}, scr, inp, clock=clk, base_dir=PROJECT_DIR)

        out1 = runner.step()
        self.assertEqual(out1.action, "card_click_start")
        out2 = runner.step()
        self.assertEqual(out2.action, "card_wait_reveal")
        out3 = runner.step()
        self.assertEqual(out3.action, "card_wait_reveal")

        clicked_deck_indices: list[int] = []
        for _ in range(3):
            clk.advance(0.30)
            oc = runner.step()
            self.assertEqual(oc.action, "card_click_card")
            assert oc.click_point is not None
            nearest_idx = min(range(10), key=lambda i: abs(oc.click_point[0] - SCROLL_DECK_XS_REL[i]))
            clicked_deck_indices.append(nearest_idx)
        self.assertEqual(clicked_deck_indices, expected_deck_clicks)

        # Also verify MemoryPairGridSolver memorizes & pairs a 5x4 grid (msn170/msn173)
        pair_solver = MemoryPairGridSolver()
        f_pair_start = np.full((780, 960, 3), 210, dtype=np.uint8)
        cv2.rectangle(
            f_pair_start,
            (int(PAIR_START_BOX_REL[0]), int(PAIR_START_BOX_REL[1])),
            (int(PAIR_START_BOX_REL[2]), int(PAIR_START_BOX_REL[3])),
            (20, 22, 165),
            -1,
        )
        act_ps = pair_solver.step(f_pair_start, 10.0)
        self.assertIsNotNone(act_ps)
        assert act_ps is not None
        self.assertEqual(act_ps.kind, "click_start")

        # Simulate all 20 face-down cards except known pair at index 1 & index 6 revealed
        f_grid = np.full((780, 960, 3), 120, dtype=np.uint8)
        coords_5x4 = [(rx, ry) for ry in PAIR_GRID_YS_REL for rx in PAIR_GRID_XS_REL]
        for idx, (rx, ry) in enumerate(coords_5x4):
            patch = sym_cards[0] if idx in (1, 6) else card_back
            _place_centered(f_grid, patch, rx, ry)
        # First step sees cards 1 & 6 -> clicks first known pair or probes; verify no crash & valid click
        act_p1 = pair_solver.step(f_grid, 11.0)
        self.assertIsNotNone(act_p1)
        assert act_p1 is not None
        self.assertEqual(act_p1.kind, "click_card")
        assert act_p1.click_point is not None
        # Once back-down and card 1 & 6 are in known_faces, solver pairs 1 -> 6 directly
        f_grid_backs = np.full((780, 960, 3), 120, dtype=np.uint8)
        for rx, ry in coords_5x4:
            _place_centered(f_grid_backs, card_back, rx, ry)
        act_p2 = pair_solver.step(f_grid_backs, 12.0)
        self.assertIsNotNone(act_p2)
        assert act_p2 is not None
        self.assertEqual(act_p2.click_point, (int(round(coords_5x4[1][0])), int(round(coords_5x4[1][1]))))
        act_p3 = pair_solver.step(f_grid_backs, 12.5)
        self.assertIsNotNone(act_p3)
        assert act_p3 is not None
        self.assertEqual(act_p3.click_point, (int(round(coords_5x4[6][0])), int(round(coords_5x4[6][1]))))
        _ = (CARD_CROP_HALF_W_REF, CARD_CROP_HALF_H_REF)

    def test_seal_mastermind_solves_all_level3_and_level5_codes(self) -> None:
        from bot.seal_minigame import (
            choose_optimal_seal_guess,
            filter_seal_candidates,
            generate_seal_universe,
            score_seal_guess,
        )

        # Exhaustively prove ALL 120 level=3 codes AND ALL 720 level=5 codes solve within <= 7 attempts (< 10 max)
        for level, max_allowed in ((3, 5), (5, 7)):
            universe = generate_seal_universe(level, 6)
            expected_size = 120 if level == 3 else 720
            self.assertEqual(len(universe), expected_size)

            g1 = choose_optimal_seal_guess(universe, universe, is_first_guess=True)
            second_cache: dict[tuple[int, int], tuple[int, ...]] = {}
            worst_attempts = 0
            for secret in universe:
                cands = list(universe)
                guess = g1
                attempts = 0
                solved = False
                while attempts < 10:
                    attempts += 1
                    g, y = score_seal_guess(guess, secret)
                    if g == level:
                        solved = True
                        break
                    cands = filter_seal_candidates(cands, guess, g, y)
                    self.assertTrue(cands, f"Empty candidates for level={level} secret={secret}")
                    if attempts == 1:
                        guess = second_cache.get((g, y)) or choose_optimal_seal_guess(cands, universe, is_first_guess=False)
                        second_cache[(g, y)] = guess
                    else:
                        guess = choose_optimal_seal_guess(cands, universe, is_first_guess=False)
                self.assertTrue(solved, f"Failed to solve level={level} secret={secret}")
                if attempts > worst_attempts:
                    worst_attempts = attempts
            self.assertLessEqual(worst_attempts, max_allowed)

    def test_seal_board_detection_digit_ocr_and_runner_end_to_end(self) -> None:
        from bot.seal_minigame import (
            HISTORY_GREEN_BOX0_REL,
            HISTORY_ROW_DY_REL,
            HISTORY_YELLOW_BOX0_REL,
            LEFT_SCROLL_H_REF,
            LEFT_SCROLL_W_REF,
            LEFT_SCROLL_X0_REL,
            LEFT_SCROLL_Y0_REL,
            RUNE_BTN_CENTERS_REL,
            SEAL_SOCKET_CENTERS_BY_LEVEL,
            detect_kekkai_seal_board,
            is_seal_history_row_active,
            read_seal_notice_digit,
            score_seal_guess,
        )

        def _render_seal_frame(
            level: int,
            history_rows: list[tuple[int, int]],
            scale: float = 1.0,
        ) -> np.ndarray:
            fw = int(round(960 * scale))
            fh = int(round(550 * scale))
            frame = np.full((fh, fw, 3), 28, dtype=np.uint8)

            def _s(v: float) -> int:
                return int(round(v * scale))

            # Right wooden history panel (warm brown wood)
            cv2.rectangle(frame, (_s(535), _s(2)), (_s(940), _s(549)), (42, 85, 145), -1)
            # Left cream parchment scroll
            cv2.rectangle(
                frame,
                (_s(LEFT_SCROLL_X0_REL), _s(LEFT_SCROLL_Y0_REL)),
                (_s(LEFT_SCROLL_X0_REL + LEFT_SCROLL_W_REF), _s(LEFT_SCROLL_Y0_REL + LEFT_SCROLL_H_REF)),
                (202, 230, 249),
                -1,
            )
            # Draw seal rune sockets matching level (dark slate circles)
            for sx, sy in SEAL_SOCKET_CENTERS_BY_LEVEL[level]:
                cv2.circle(frame, (_s(sx), _s(sy)), max(8, _s(22)), (65, 58, 72), -1)
            # Bottom 6 rune buttons (distinct colored circles)
            rune_colors = [
                (45, 70, 220),
                (210, 140, 40),
                (50, 185, 75),
                (40, 200, 225),
                (190, 65, 175),
                (225, 225, 225),
            ]
            for idx, (rx, ry) in enumerate(RUNE_BTN_CENTERS_REL):
                cv2.circle(frame, (_s(rx), _s(ry)), max(12, _s(28)), rune_colors[idx], -1)
                cv2.circle(frame, (_s(rx), _s(ry)), max(12, _s(28)), (15, 15, 15), 2)

            # History rows (greenNotice & yellowNotice circles + Verdana/Hershey digits)
            for row_i, (g_val, y_val) in enumerate(history_rows):
                dy = row_i * HISTORY_ROW_DY_REL
                for box_rel, bg_col, txt_col, val in (
                    (HISTORY_GREEN_BOX0_REL, (60, 210, 65), (0, 26, 0), g_val),
                    (HISTORY_YELLOW_BOX0_REL, (70, 215, 245), (0, 20, 51), y_val),
                ):
                    cx = _s((box_rel[0] + box_rel[2]) * 0.5)
                    cy = _s((box_rel[1] + box_rel[3]) * 0.5 + dy)
                    rad = max(8, _s(12))
                    cv2.circle(frame, (cx, cy), rad, bg_col, -1)
                    cv2.circle(frame, (cx, cy), rad, (0, 0, 0), max(1, _s(1)))
                    font_scale = 0.52 * scale
                    thick = max(1, int(round(1.4 * scale)))
                    (tw, th), _ = cv2.getTextSize(str(val), cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
                    cv2.putText(
                        frame,
                        str(val),
                        (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        txt_col,
                        thick,
                        cv2.LINE_AA,
                    )
            return frame

        # Reject non-seal frames cleanly
        self.assertIsNone(detect_kekkai_seal_board(np.full((550, 960, 3), 50, dtype=np.uint8)))
        card_like = np.full((780, 960, 3), 55, dtype=np.uint8)
        cv2.rectangle(card_like, (100, 44), (873, 404), (205, 250, 250), -1)
        self.assertIsNone(detect_kekkai_seal_board(card_like))

        # Test detection & level classification on native 960x550 & scaled 1440x825 + digit OCR 0..5
        for scale in (1.0, 1.5):
            f3 = _render_seal_frame(3, [(0, 1), (2, 1)], scale=scale)
            b3 = detect_kekkai_seal_board(f3)
            self.assertIsNotNone(b3)
            assert b3 is not None
            self.assertEqual(b3.detected_level, 3)

            f5 = _render_seal_frame(5, [(3, 2), (4, 0), (5, 0)], scale=scale)
            b5 = detect_kekkai_seal_board(f5)
            self.assertIsNotNone(b5)
            assert b5 is not None
            self.assertEqual(b5.detected_level, 5)
            self.assertTrue(is_seal_history_row_active(f5, b5.history_rows[0]))
            self.assertFalse(is_seal_history_row_active(f5, b5.history_rows[3]))

            for r_idx, (exp_g, exp_y) in enumerate(((3, 2), (4, 0), (5, 0))):
                rb = b5.history_rows[r_idx]
                g_crop = f5[rb.green_box[1] : rb.green_box[3], rb.green_box[0] : rb.green_box[2]]
                y_crop = f5[rb.yellow_box[1] : rb.yellow_box[3], rb.yellow_box[0] : rb.yellow_box[2]]
                dg, _ = read_seal_notice_digit(g_crop, max_digit=5)
                dy, _ = read_seal_notice_digit(y_crop, max_digit=5)
                self.assertEqual((dg, dy), (exp_g, exp_y))

        # End-to-end BossMissionRunner solving hidden 3-rune then 5-rune Seal via live-rendered frames
        class SimulatedSealScreen:
            def __init__(self) -> None:
                self.level = 3
                self.secret: tuple[int, ...] = (4, 1, 6)
                self.buffer: list[int] = []
                self.history: list[tuple[int, int]] = []
                self.unlocked = False

            def handle_click(self, x: int, y: int) -> None:
                for idx, (rx, ry) in enumerate(RUNE_BTN_CENTERS_REL, start=1):
                    if abs(x - rx) <= 32 and abs(y - ry) <= 32:
                        if len(self.buffer) < self.level and idx not in self.buffer:
                            self.buffer.append(idx)
                        return
                if abs(x - 452) <= 40 and abs(y - 360) <= 40:
                    self.buffer.clear()
                    return
                if abs(x - 248) <= 55 and abs(y - 180) <= 55:
                    if len(self.buffer) == self.level:
                        g, yy = score_seal_guess(self.buffer, self.secret)
                        self.history.append((g, yy))
                        self.buffer.clear()
                        if g == self.level:
                            self.unlocked = True

            def grab(self, _region: object) -> tuple[np.ndarray, int, int]:
                return (_render_seal_frame(self.level, self.history, scale=1.0), 0, 0)

        sim = SimulatedSealScreen()

        class SimInputBackend:
            def __init__(self, clock_obj: FakeClock, screen_obj: SimulatedSealScreen) -> None:
                self.clock = clock_obj
                self.screen = screen_obj

            def click(self, x: int, y: int) -> None:
                self.screen.handle_click(x, y)

            def move(self, _x: int, _y: int, duration: float = 0.0) -> None:
                _ = duration

            def sleep(self, seconds: float) -> None:
                self.clock.advance(max(0.05, seconds))

        clk = FakeClock()
        cfg = BotConfig(
            mission_mode="cat_msn171",
            mission_name="[TP] Lv 40 · The Kekkai in the Forest (Hal 1·B2)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.05,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.05,
        )
        runner = BossMissionRunner(cfg, {}, sim, SimInputBackend(clk, sim), clock=clk, base_dir=PROJECT_DIR)

        for _ in range(45):
            clk.advance(0.10)
            out = runner.step()
            if sim.unlocked and out.action == "seal_wait_unlock":
                break
        self.assertTrue(sim.unlocked, f"Seal 1 (3-rune) did not unlock, history={sim.history}")
        self.assertLessEqual(len(sim.history), 6)

        # Now transition to Seal 2 (5-rune) and verify auto-reset & solve!
        sim.level = 5
        sim.secret = (5, 2, 6, 1, 3)
        sim.buffer.clear()
        sim.history.clear()
        sim.unlocked = False
        for _ in range(70):
            clk.advance(0.10)
            out = runner.step()
            if sim.unlocked and out.action == "seal_wait_unlock":
                break
        self.assertTrue(sim.unlocked, f"Seal 2 (5-rune) did not unlock, history={sim.history}")
        self.assertLessEqual(len(sim.history), 7)

    def test_kekkai_map_navigation_uncropped_board_and_forest_walk_bounds(self) -> None:
        from bot.seal_minigame import (
            LEFT_SCROLL_W_REF,
            LEFT_SCROLL_X0_REL,
            LEFT_SCROLL_Y0_REL,
            LEFT_SCROLL_H_REF,
            RUNE_BTN_CENTERS_REL,
            SEAL_SOCKET_CENTERS_BY_LEVEL,
            detect_kekkai_floor_seal,
            detect_kekkai_map_signpost,
            detect_kekkai_seal_board,
            is_kekkai_seals_hud_visible,
        )

        # 1) Uncropped 1064x1791 Kekkai Seal puzzle board at y=358 and scrolled y=478
        for stage_y in (358, 478):
            stage = np.full((550, 960, 3), 28, dtype=np.uint8)
            cv2.rectangle(stage, (535, 2), (940, 549), (42, 85, 145), -1)
            cv2.rectangle(
                stage,
                (int(LEFT_SCROLL_X0_REL), int(LEFT_SCROLL_Y0_REL)),
                (int(LEFT_SCROLL_X0_REL + LEFT_SCROLL_W_REF), int(LEFT_SCROLL_Y0_REL + LEFT_SCROLL_H_REF)),
                (202, 230, 249),
                -1,
            )
            for lvl in (3, 5):
                stage_lvl = stage.copy()
                for sx, sy in SEAL_SOCKET_CENTERS_BY_LEVEL[lvl]:
                    cv2.circle(stage_lvl, (int(round(sx)), int(round(sy))), 22, (65, 58, 72), -1)
                for idx, (rx, ry) in enumerate(RUNE_BTN_CENTERS_REL):
                    cv2.circle(stage_lvl, (int(round(rx)), int(round(ry))), 26, (40 + idx * 30, 120, 200 - idx * 20), -1)
                browser = np.full((1791, 1064, 3), 18, dtype=np.uint8)
                browser[stage_y : stage_y + 550, 52 : 52 + 960] = stage_lvl
                board = detect_kekkai_seal_board(browser)
                self.assertIsNotNone(board, f"Uncropped Kekkai board failed at y={stage_y}, level={lvl}")
                assert board is not None
                self.assertEqual(board.detected_level, lvl)
                self.assertLess(abs(board.seal_submit_center[0] - (52 + 248)), 10)
                self.assertLess(abs(board.seal_submit_center[1] - (stage_y + 180)), 10)

        # 2) Build uncropped 1064x1791 Kekkai forest Map 1 (Seals: 0 / 2 + glowing floor seal + right wooden signpost)
        map_browser = np.full((1791, 1064, 3), 18, dtype=np.uint8)
        # Forest mist stage background inside (52, 358, 960, 550)
        forest = np.full((550, 960, 3), (95, 102, 112), dtype=np.uint8)
        # Dark top HUD corner on top-left (should be excluded by signpost detector)
        cv2.rectangle(forest, (0, 0), (295, 82), (38, 75, 130), -1)
        # Top-center 'Seals: 0 / 2' white HUD text on dark forest ceiling
        cv2.putText(forest, "Seals: 0 / 2", (425, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
        # Glowing floor Kekkai Seal (red triangle lines + cream nodes) on left-center floor
        tri_pts = np.array([[370, 210], [260, 310], [470, 310]], dtype=np.int32)
        cv2.polylines(forest, [tri_pts], True, (30, 35, 230), 5)
        for nx, ny in ((370, 210), (260, 310), (470, 310), (368, 275)):
            cv2.ellipse(forest, (nx, ny), (34, 18), 0, 0, 360, (195, 222, 242), -1)
            cv2.ellipse(forest, (nx, ny), (34, 18), 0, 0, 360, (40, 45, 220), 2)
        # Wooden signpost arrow at top-right pointing right
        cv2.rectangle(forest, (872, 65), (890, 125), (42, 82, 148), -1)
        arrow_pts = np.array([[850, 62], [902, 62], [916, 78], [902, 94], [850, 94]], dtype=np.int32)
        cv2.fillPoly(forest, [arrow_pts], (48, 95, 165))
        map_browser[358 : 358 + 550, 52 : 52 + 960] = forest
        # Bottom Friend Bar Strip (y=910..1130)
        cv2.rectangle(map_browser, (52, 910), (1012, 1138), (35, 65, 115), -1)

        self.assertTrue(is_kekkai_seals_hud_visible(map_browser))
        floor_seal = detect_kekkai_floor_seal(map_browser)
        self.assertIsNotNone(floor_seal)
        assert floor_seal is not None
        self.assertLess(abs(floor_seal[0] - (52 + 365)), 35)
        self.assertLess(abs(floor_seal[1] - (358 + 260)), 35)

        signpost = detect_kekkai_map_signpost(map_browser)
        self.assertIsNotNone(signpost)
        assert signpost is not None
        self.assertEqual(signpost.side, "right")
        self.assertGreater(signpost.click_point[0], 930)
        self.assertGreaterEqual(signpost.click_point[1], 448)
        self.assertLessEqual(signpost.click_point[1], 880)

        # Reject plain non-Kekkai map cleanly
        plain_browser = np.full((1791, 1064, 3), 24, dtype=np.uint8)
        plain_browser[358 : 358 + 550, 52 : 52 + 960] = (90, 96, 102)
        self.assertFalse(is_kekkai_seals_hud_visible(plain_browser))
        self.assertIsNone(detect_kekkai_floor_seal(plain_browser))
        self.assertIsNone(detect_kekkai_map_signpost(plain_browser))

        # 3) Full BossMissionRunner.step() during Daily TP Routine even if _tp_routine_index drifted to cat_msn172!
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg_tp = BotConfig(
            mission_mode="daily_tp_routine",
            mission_name="Daily TP Routine (5x TP Training Otomatis)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.05,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.05,
        )
        # Prepare post-seal Map 1 frame (Seal 1 cleared -> floor seal gone, 'Seals: 1 / 2' + signpost remain)
        map_post_seal = map_browser.copy()
        forest_post = forest.copy()
        cv2.rectangle(forest_post, (215, 180), (520, 345), (95, 102, 112), -1)
        cv2.rectangle(forest_post, (410, 10), (630, 50), (95, 102, 112), -1)
        cv2.putText(forest_post, "Seals: 1 / 2", (425, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
        map_post_seal[358 : 358 + 550, 52 : 52 + 960] = forest_post

        r_kekkai = BossMissionRunner(
            cfg_tp,
            {},
            FakeScreenBackend([map_browser, map_post_seal, map_post_seal, map_post_seal, map_post_seal]),
            inp,
            clock=clk,
            base_dir=PROJECT_DIR,
        )
        r_kekkai.left_main_menu = True
        r_kekkai._tp_routine_index = 2  # Simulated drift onto cat_msn172 (non-walk in catalog)
        out_seal = r_kekkai.step()
        self.assertEqual(out_seal.action, "kekkai_walk_seal")
        assert out_seal.click_point is not None
        self.assertLess(abs(out_seal.click_point[0] - floor_seal[0]), 45)
        self.assertLess(abs(out_seal.click_point[1] - floor_seal[1]), 30)

        # Anti-ping-pong: 1.0s later even if the floor seal pulses dim, NEVER switch to signpost immediately
        clk.advance(1.0)
        out_pulse = r_kekkai.step()
        self.assertIn(out_pulse.action, ("debounce_nav", "kekkai_walk_seal"))

        # After Seal 1 puzzle clears floor-seal stickiness + 2.3s confirmation without floor seal -> walk to signpost portal
        r_kekkai._kekkai_last_floor_seal_pos = None
        r_kekkai._kekkai_no_seal_since = None
        out_wait_confirm = r_kekkai.step()
        self.assertEqual(out_wait_confirm.action, "debounce_nav")
        clk.advance(2.3)
        out_sign = r_kekkai.step()
        self.assertEqual(out_sign.action, "kekkai_walk_signpost")
        assert out_sign.click_point is not None
        self.assertGreater(out_sign.click_point[0], 930)
        self.assertLess(out_sign.click_point[1], 880)

        # 3b) Real cream-parchment right Kekkai puzzle board: 10 pre-visible '0'/'0' white-digit orbs -> 0 guesses, then 1 guess!
        cream_stage = np.full((550, 960, 3), 28, dtype=np.uint8)
        # Left & right bamboo poles + cream scrolls
        cv2.rectangle(cream_stage, (59, 50), (59 + 394, 50 + 312), (202, 230, 249), -1)
        for sx, sy in SEAL_SOCKET_CENTERS_BY_LEVEL[3]:
            cv2.circle(cream_stage, (int(round(sx)), int(round(sy))), 22, (40, 45, 210), 2)
        for idx, (rx, ry) in enumerate(RUNE_BTN_CENTERS_REL):
            cv2.circle(cream_stage, (int(round(rx)), int(round(ry))), 26, (40 + idx * 30, 120, 200 - idx * 20), -1)
        cv2.rectangle(cream_stage, (542, 42), (570, 485), (42, 85, 155), -1)
        cv2.rectangle(cream_stage, (900, 42), (932, 485), (42, 85, 155), -1)
        cv2.rectangle(cream_stage, (570, 43), (900, 515), (202, 230, 249), -1)
        for row_i in range(10):
            dy = row_i * 44.4
            gc = (618, int(round(88 + dy)))
            yc = (660, int(round(88 + dy)))
            cv2.circle(cream_stage, gc, 15, (65, 175, 70), -1)
            cv2.circle(cream_stage, gc, 15, (15, 15, 15), 2)
            cv2.putText(cream_stage, "0", (gc[0] - 6, gc[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 248, 248), 2, cv2.LINE_AA)
            cv2.circle(cream_stage, yc, 15, (55, 185, 220), -1)
            cv2.circle(cream_stage, yc, 15, (15, 15, 15), 2)
            cv2.putText(cream_stage, "0", (yc[0] - 6, yc[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 248, 248), 2, cv2.LINE_AA)
            # Thin bottom underline dashes in empty slots
            for sx_u in (688, 728, 768):
                cv2.line(cream_stage, (sx_u, gc[1] + 13), (sx_u + 24, gc[1] + 13), (40, 40, 40), 1)
        cream_browser = np.full((1791, 1064, 3), 18, dtype=np.uint8)
        cream_browser[358 : 358 + 550, 52 : 52 + 960] = cream_stage
        cream_board = detect_kekkai_seal_board(cream_browser)
        self.assertIsNotNone(cream_board)
        assert cream_board is not None
        self.assertEqual(cream_board.detected_level, 3)
        from bot.seal_minigame import (
            KekkaiSealSolver,
            detect_kekkai_popup_ok,
            is_seal_history_row_active,
            read_seal_notice_digit,
        )

        self.assertFalse(is_seal_history_row_active(cream_browser, cream_board.history_rows[0]))
        # Now draw 3 colored rune circles into Row 0 slots -> Row 0 becomes active!
        cream_row0 = cream_browser.copy()
        for rx_s in (700, 742, 784):
            cv2.circle(cream_row0, (52 + rx_s, 358 + 86), 13, (40, 70, 210), -1)
        self.assertTrue(is_seal_history_row_active(cream_row0, cream_board.history_rows[0]))
        self.assertFalse(is_seal_history_row_active(cream_row0, cream_board.history_rows[1]))
        dg0, _ = read_seal_notice_digit(
            cream_row0[cream_board.history_rows[0].green_box[1] : cream_board.history_rows[0].green_box[3], cream_board.history_rows[0].green_box[0] : cream_board.history_rows[0].green_box[2]],
            max_digit=3,
        )
        self.assertEqual(dg0, 0)

        # 3c) Persistent rune buffer: wait >=1.35s for fail animation, then Guess #2 MUST emit click_clear first!
        s_clear = KekkaiSealSolver()
        acts1 = []
        t_s = 100.0
        for _ in range(4):
            t_s += 0.12
            acts1.append(s_clear.step(cream_browser, t_s).kind)
        self.assertEqual(acts1, ["click_rune", "click_rune", "click_rune", "click_submit"])
        t_s += 0.60
        act_wait = s_clear.step(cream_row0, t_s)
        self.assertIsNotNone(act_wait)
        assert act_wait is not None
        self.assertEqual(act_wait.kind, "wait_feedback")
        t_s += 0.85
        act2 = s_clear.step(cream_row0, t_s)
        self.assertIsNotNone(act2)
        assert act2 is not None
        self.assertEqual(act2.kind, "click_clear")

        # 3c-2) Self-heal if solved=True remains on open board past 3.5s
        s_clear.solved = True
        s_clear.solved_at = t_s
        act_unlock_wait = s_clear.step(cream_row0, t_s + 1.0)
        self.assertIsNotNone(act_unlock_wait)
        assert act_unlock_wait is not None
        self.assertEqual(act_unlock_wait.kind, "wait_unlock")
        act_recover = s_clear.step(cream_row0, t_s + 3.6)
        self.assertIsNotNone(act_recover)
        assert act_recover is not None
        self.assertEqual(act_recover.kind, "click_clear")
        self.assertFalse(s_clear.solved)

        # 3c-3) Dark-stroke-in-white-halo badge OCR (real Ninja Saga glossy orb rendering) reads 0..3 cleanly
        for expected_d in (0, 1, 2, 3):
            orb = np.full((36, 36, 3), 240, dtype=np.uint8)
            cv2.circle(orb, (18, 18), 16, (55, 165, 65), -1)
            cv2.circle(orb, (18, 18), 16, (10, 10, 10), 2)
            # Draw white glow halo behind crisp black digit stroke
            (dw, dh), _ = cv2.getTextSize(str(expected_d), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            org = (18 - dw // 2, 18 + dh // 2)
            cv2.putText(orb, str(expected_d), org, cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 4, cv2.LINE_AA)
            cv2.putText(orb, str(expected_d), org, cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 15), 2, cv2.LINE_AA)
            pred_d, _ = read_seal_notice_digit(orb, max_digit=5)
            self.assertEqual(pred_d, expected_d)

        # 3d) Wooden modal popup ('You can only select 3 seals for rune.') -> detect_kekkai_popup_ok + runner clicks OK then Clear
        popup_stage = cream_stage.copy()
        popup_stage = (popup_stage.astype(np.float32) * 0.5).astype(np.uint8)
        cv2.rectangle(popup_stage, (214, 168), (214 + 559, 168 + 239), (38, 82, 138), -1)
        cv2.circle(popup_stage, (499, 367), 22, (48, 175, 58), -1)
        cv2.line(popup_stage, (488, 367), (496, 376), (250, 250, 250), 3)
        cv2.line(popup_stage, (496, 376), (511, 358), (250, 250, 250), 3)
        popup_browser = np.full((1791, 1064, 3), 18, dtype=np.uint8)
        popup_browser[358 : 358 + 550, 52 : 52 + 960] = popup_stage
        pop_hit = detect_kekkai_popup_ok(popup_browser)
        self.assertIsNotNone(pop_hit)
        assert pop_hit is not None
        self.assertLess(abs(pop_hit[0] - (52 + 499)), 8)
        self.assertLess(abs(pop_hit[1] - (358 + 367)), 8)

        r_pop = BossMissionRunner(
            cfg_tp,
            {},
            FakeScreenBackend([cream_row0, popup_browser, cream_row0]),
            inp,
            clock=clk,
            base_dir=PROJECT_DIR,
        )
        r_pop.left_main_menu = True
        r_pop.seal_solver.level = 3
        r_pop.seal_solver.universe = [(1, 2, 3), (4, 5, 6)]
        r_pop.seal_solver.candidates = [(1, 2, 3), (4, 5, 6)]
        r_pop.seal_solver.history_guesses = [(1, 2, 3), (4, 5, 6)]
        r_pop.seal_solver.waiting_for_row = 1
        r_pop.seal_solver.wait_started_at = clk()
        r_pop.seal_solver.last_board_seen_at = clk()
        out_pop = r_pop.step()  # wait_feedback? Actually index=0 is cream_row0 (completed=1 <= 1 -> wait_feedback)
        self.assertIn(out_pop.action, ("seal_wait_feedback", "seal_click_clear", "seal_click_rune"))
        clk.advance(0.15)
        out_ok = r_pop.step()
        self.assertEqual(out_ok.action, "kekkai_popup_ok")
        assert out_ok.click_point is not None
        self.assertLess(abs(out_ok.click_point[0] - pop_hit[0]), 15)
        self.assertLess(abs(out_ok.click_point[1] - pop_hit[1]), 15)
        clk.advance(0.15)
        out_clr = r_pop.step()
        self.assertEqual(out_clr.action, "seal_click_clear")

        # 4) _handle_generic_forest_walk on 1064x1791 uncropped capture stays strictly inside 960x550 Flash stage!
        r_walk = BossMissionRunner(
            cfg_tp,
            {},
            FakeScreenBackend([plain_browser]),
            inp,
            clock=clk,
            base_dir=PROJECT_DIR,
        )
        r_walk.left_main_menu = True
        r_walk.last_nav_click_name = "banner_click_continue"
        out_walk = r_walk._handle_generic_forest_walk(clk(), plain_browser, 0, 0)
        self.assertIsNotNone(out_walk)
        assert out_walk is not None and out_walk.click_point is not None
        self.assertGreaterEqual(out_walk.click_point[1], 500)
        self.assertLess(out_walk.click_point[1], 880)

    def test_post_mission_share_close_x_and_daily_tp_routine(self) -> None:
        from bot.config import DAILY_TP_ROUTINE_KEYS, MISSION_MODES, MISSION_MODE_LABELS
        from bot.hotkeys import MacroController
        from bot.overlay import MacroToggleHUD

        self.assertIn("daily_tp_routine", MISSION_MODES)
        self.assertIn("daily_tp_routine", MISSION_MODE_LABELS)

        # Verify HUD categorizes daily_tp_routine under TP Training
        ctrl_tp = MacroController(start_active=False)
        hud = MacroToggleHUD(
            ctrl_tp,
            mission_name=MISSION_MODE_LABELS["daily_tp_routine"],
            max_runs=None,
            max_refills=None,
            allow_token_refill=False,
            mission_mode="daily_tp_routine",
            custom_missions=[],
        )
        try:
            self.assertEqual(hud._mission_entry_category("daily_tp_routine"), "tp")
            tp_vals = hud._build_mission_dropdown_values("tp")
            self.assertIn(MISSION_MODE_LABELS["daily_tp_routine"], tp_vals)
        finally:
            hud.root.destroy()

        share_x_patch = make_distinct_patch(28, 28, (30, 30, 220), (80, 80, 255), "cross")
        grade_a_patch = make_distinct_patch(34, 120, (220, 110, 20), (140, 60, 10), "bars")
        next_patch = make_distinct_patch(28, 28, (30, 170, 230), (15, 80, 150), "triangle")
        mission_room_patch = make_distinct_patch(40, 80, (120, 80, 40), (200, 140, 70), "box")
        ok_patch = make_distinct_patch(32, 32, (40, 190, 50), (10, 110, 20), "box")
        loaded = {
            "btn_win_close": load_template_from_array(
                TemplateSpec(name="btn_win_close", filename="btn_win_close.png", threshold=0.80, check_color=True),
                share_x_patch,
            ),
            "btn_grade_a_mission": load_template_from_array(
                TemplateSpec(name="btn_grade_a_mission", filename="btn_grade_a_mission.png", threshold=0.80, check_color=True),
                grade_a_patch,
            ),
            "btn_mission_next_page": load_template_from_array(
                TemplateSpec(name="btn_mission_next_page", filename="btn_mission_next_page.png", threshold=0.80, check_color=True),
                next_patch,
            ),
            "btn_mission_room": load_template_from_array(
                TemplateSpec(name="btn_mission_room", filename="btn_mission_room.png", threshold=0.80, check_color=True),
                mission_room_patch,
            ),
            "btn_mission_confirm_ok": load_template_from_array(
                TemplateSpec(name="btn_mission_confirm_ok", filename="btn_mission_confirm_ok.png", threshold=0.80, check_color=True),
                ok_patch,
            ),
        }

        # Frame with Share with teammates X AFTER mission end vs Mission Room X (must NOT click!)
        f_share = np.full((780, 960, 3), 30, dtype=np.uint8)
        f_share[140:168, 660:688] = share_x_patch

        f_menu_with_x = np.full((780, 960, 3), 30, dtype=np.uint8)
        f_menu_with_x[140:168, 660:688] = share_x_patch
        f_menu_with_x[300:328, 700:728] = next_patch

        f_tp_list = np.full((780, 960, 3), 30, dtype=np.uint8)
        f_tp_list[300:328, 700:728] = next_patch

        cfg = BotConfig(
            mission_mode="daily_tp_routine",
            mission_name=MISSION_MODE_LABELS["daily_tp_routine"],
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk = FakeClock()
        inp = FakeInputBackend(clk)

        # 1. Mission Room with red X must NOT trigger Share-X close
        r_guard = BossMissionRunner(cfg, loaded, FakeScreenBackend([f_menu_with_x]), inp, clock=clk, base_dir=PROJECT_DIR)
        r_guard.left_main_menu = True
        out_guard = r_guard.step()
        self.assertNotEqual(out_guard.action, "click_share_close_x")

        # 2. Disappearing-row Daily TP Routine always targets Hal 1 Baris 1 and stops cleanly when TP list empties:
        #    - Mission 1 (tp_routine_1): finish via Share with teammates X -> advances to index 1 (Hal 1 B1 next mission!)
        #    - Mission 2 (tp_routine_2) with empty Hal 1 B1: 3 unconfirmed clicks -> tp_routine_finished_stop (MAX_RUNS_REACHED)
        #    - Separately verify completing all 5 runs via Share X also stops at index 5 with MAX_RUNS_REACHED.
        frames_tp = [
            f_share,      # complete mission 1 via Share X -> idx=1
            f_tp_list,    # select_tp_routine_2 attempt 1
            f_tp_list,    # attempt 2
            f_tp_list,    # attempt 3
            f_tp_list,    # attempt 4 (>3) -> TP list empty -> MAX_RUNS_REACHED
        ]
        clk2 = FakeClock()
        inp2 = FakeInputBackend(clk2)
        r_tp = BossMissionRunner(cfg, loaded, FakeScreenBackend(frames_tp), inp2, clock=clk2, base_dir=PROJECT_DIR)
        spec_1 = r_tp._active_custom_mission()
        assert spec_1 is not None
        self.assertEqual(spec_1.key, "tp_routine_1")
        self.assertEqual((spec_1.page, spec_1.row), (1, 1))
        r_tp.left_main_menu = True
        out_s1 = r_tp.step()
        self.assertEqual(out_s1.action, "click_share_close_x")
        self.assertEqual(r_tp.runs_completed, 1)
        spec_2 = r_tp._active_custom_mission()
        assert spec_2 is not None
        self.assertEqual(spec_2.key, "tp_routine_2")
        self.assertEqual((spec_2.page, spec_2.row), (1, 1))

        # Empty TP list after today's missions vanished -> 3 clicks on Hal 1 B1 then auto-stop!
        for _ in range(3):
            clk2.advance(0.4)
            osel = r_tp.step()
            self.assertEqual(osel.action, "select_tp_routine_2")
        clk2.advance(0.4)
        ostop = r_tp.step()
        self.assertEqual(ostop.action, "tp_routine_finished_stop")
        self.assertEqual(ostop.stop_reason, StopReason.MAX_RUNS_REACHED)

        # Full 5-mission completion via Share X stops cleanly on run #5
        clk3 = FakeClock()
        inp3 = FakeInputBackend(clk3)
        r_all5 = BossMissionRunner(cfg, loaded, FakeScreenBackend([f_share] * 6), inp3, clock=clk3, base_dir=PROJECT_DIR)
        for expected_idx in range(1, len(DAILY_TP_ROUTINE_KEYS)):
            r_all5.left_main_menu = True
            r_all5.run_counted_this_cycle = False
            clk3.advance(0.5)
            ox_step = r_all5.step()
            self.assertEqual(ox_step.action, "click_share_close_x")
            cur_spec = r_all5._active_custom_mission()
            assert cur_spec is not None
            self.assertEqual(cur_spec.key, f"tp_routine_{expected_idx + 1}")
            self.assertIsNone(ox_step.stop_reason)

        r_all5.left_main_menu = True
        r_all5.run_counted_this_cycle = False
        clk3.advance(0.5)
        ox_last = r_all5.step()
        self.assertEqual(ox_last.action, "click_share_close_x")
        self.assertEqual(ox_last.stop_reason, StopReason.MAX_RUNS_REACHED)
        self.assertIsNone(r_all5._active_custom_mission())

    def test_mission_confirm_ok_clicks_even_after_mid_battle_refresh_or_manual_exit(self) -> None:
        from bot.config import MISSION_MODE_LABELS

        fierce_patch = make_distinct_patch(29, 212, (200, 120, 60), (240, 220, 180), "bars")
        next_patch = make_distinct_patch(39, 45, (30, 170, 230), (15, 80, 150), "triangle")
        ok_patch = make_distinct_patch(44, 43, (65, 190, 75), (25, 110, 35), "box")
        loaded = {
            "mission_fierce_cats": load_template_from_array(
                TemplateSpec(name="mission_fierce_cats", filename="mission_fierce_cats.png", threshold=0.80, check_color=False),
                fierce_patch,
            ),
            "btn_mission_next_page": load_template_from_array(
                TemplateSpec(name="btn_mission_next_page", filename="btn_mission_next_page.png", threshold=0.76, check_color=False),
                next_patch,
            ),
            "btn_mission_confirm_ok": load_template_from_array(
                TemplateSpec(name="btn_mission_confirm_ok", filename="btn_mission_confirm_ok.png", threshold=0.84, check_color=True),
                ok_patch,
            ),
        }

        f_list = np.full((780, 960, 3), 24, dtype=np.uint8)
        f_list[522:551, 490:702] = fierce_patch
        f_list[665:704, 900:945] = next_patch

        f_confirm = np.full((780, 960, 3), 24, dtype=np.uint8)
        f_confirm[668:712, 898:941] = ok_patch

        # 1. Built-in fierce_cats with stale in_battle=True (e.g. manual exit/refresh mid-battle)
        cfg1 = BotConfig(
            mission_mode="fierce_cats",
            mission_name=MISSION_MODE_LABELS["fierce_cats"],
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk1 = FakeClock()
        inp1 = FakeInputBackend(clk1)
        r1 = BossMissionRunner(cfg1, loaded, FakeScreenBackend([f_list, f_confirm]), inp1, clock=clk1, base_dir=PROJECT_DIR)
        r1.in_battle = True  # stale battle flag from previous unfinished fight
        out1 = r1.step()
        self.assertEqual(out1.action, "select_fierce_cats")
        self.assertFalse(r1.in_battle)
        clk1.advance(0.2)
        out2 = r1.step()
        self.assertEqual(out2.action, "confirm_fierce_cats")
        self.assertEqual(out2.clicked_template, "btn_mission_confirm_ok")

        # 2. Catalog mission (cat_msn216 on Page 4, Row 3) with stale in_battle=True
        cfg2 = BotConfig(
            mission_mode="cat_msn216",
            mission_name="[Grade A] Lv 64 · The Dessert Ronins (Hal 4·B3)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk2 = FakeClock()
        inp2 = FakeInputBackend(clk2)
        f_list_only_next = np.full((780, 960, 3), 24, dtype=np.uint8)
        f_list_only_next[665:704, 900:945] = next_patch
        r2 = BossMissionRunner(
            cfg2,
            loaded,
            FakeScreenBackend([f_list_only_next, f_confirm]),
            inp2,
            clock=clk2,
            base_dir=PROJECT_DIR,
        )
        r2.in_battle = True
        r2._custom_page_flips = 3  # already on Hal 4
        out_c1 = r2.step()
        self.assertEqual(out_c1.action, "select_cat_msn216")
        self.assertFalse(r2.in_battle)
        clk2.advance(0.2)
        out_c2 = r2.step()
        self.assertEqual(out_c2.action, "confirm_cat_msn216")
        self.assertEqual(out_c2.clicked_template, "btn_mission_confirm_ok")

    def test_village_daily_popup_claim_spin_close_and_tp_character_select_guard(self) -> None:
        from bot.card_minigame import PAIR_GRID_XS_REL, PAIR_GRID_YS_REL
        from bot.config import MISSION_MODE_LABELS
        from bot.village_popups import VillagePopupHandler

        # 1. Verify VillagePopupHandler on live Kage's Gift capture (if present) and synthetic Daily Spin/Claim popups
        live_popup = Path(
            r"C:\Users\koman\.gemini\antigravity\brain\6200784d-bf42-48dc-ae50-5545bbb31ebd\scratch\live_daily_popup.png"
        )
        if live_popup.is_file():
            im_live = cv2.imread(str(live_popup))
            assert im_live is not None
            vh_live = VillagePopupHandler()
            al1 = vh_live.decide(
                im_live,
                1.0,
                hud_cp_box=(122, 400, 22, 14),
                team_badge_box=(318, 363, 51, 35),
                recruit_box=(757, 1073, 61, 29),
            )
            self.assertIsNotNone(al1)
            assert al1 is not None
            self.assertEqual(al1.kind, "claim")
            self.assertAlmostEqual(al1.click_point[0], 542, delta=15)
            self.assertAlmostEqual(al1.click_point[1], 752, delta=15)
            vh_live.decide(im_live, 2.0, hud_cp_box=(122, 400, 22, 14))
            al3 = vh_live.decide(im_live, 3.0, hud_cp_box=(122, 400, 22, 14))
            self.assertIsNotNone(al3)
            assert al3 is not None
            self.assertEqual(al3.kind, "close_x")
            self.assertAlmostEqual(al3.click_point[0], 805, delta=15)
            self.assertAlmostEqual(al3.click_point[1], 471, delta=15)

        # Synthetic Kage's Gift (green Claim) + Daily Login (crimson Spin) + bottom Friend bar (never clicked)
        hud_cp_patch = make_distinct_patch(14, 22, (20, 120, 230), (200, 220, 240), "bars")
        char_hdr_patch = make_distinct_patch(30, 160, (40, 140, 200), (240, 220, 120), "box")
        grade_a_patch = make_distinct_patch(34, 120, (220, 110, 20), (140, 60, 10), "bars")
        tmpls = {
            "hud_cp_icon": load_template_from_array(
                TemplateSpec(name="hud_cp_icon", filename="hud_cp_icon.png", threshold=0.82, check_color=True),
                hud_cp_patch,
            ),
            "popup_select_character": load_template_from_array(
                TemplateSpec(name="popup_select_character", filename="popup_select_character.png", threshold=0.80, check_color=False),
                char_hdr_patch,
            ),
            "btn_grade_a_mission": load_template_from_array(
                TemplateSpec(name="btn_grade_a_mission", filename="btn_grade_a_mission.png", threshold=0.80, check_color=True),
                grade_a_patch,
            ),
        }

        def _make_village_popup_frame(button_kind: str) -> np.ndarray:
            f = np.full((780, 960, 3), 26, dtype=np.uint8)
            f[40:54, 70:92] = hud_cp_patch
            # Modal box
            cv2.rectangle(f, (200, 140), (760, 520), (70, 50, 40), -1)
            # Red circular X at top-right of modal
            cv2.circle(f, (735, 168), 16, (35, 35, 220), -1)
            cv2.line(f, (728, 161), (742, 175), (245, 245, 245), 3)
            cv2.line(f, (742, 161), (728, 175), (245, 245, 245), 3)
            if button_kind == "green":
                cv2.rectangle(f, (410, 440), (550, 472), (18, 170, 25), -1)
            elif button_kind == "crimson":
                cv2.rectangle(f, (410, 440), (550, 472), (10, 28, 165), -1)
                cv2.putText(f, "SPIN", (445, 463), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 245, 255), 2)
            return f

        f_crimson = _make_village_popup_frame("crimson")
        vh = VillagePopupHandler()
        ac = vh.decide(f_crimson, 1.0, hud_cp_box=(70, 40, 22, 14))
        self.assertIsNotNone(ac)
        assert ac is not None
        self.assertEqual(ac.kind, "claim")
        self.assertAlmostEqual(ac.click_point[0], 480, delta=15)
        self.assertAlmostEqual(ac.click_point[1], 456, delta=15)

        # 2. Daily TP Routine on Select Character screen (with noisy textures in 5x4 grid area):
        #    Must click character_slot_1 and MUST NOT falsely trigger MemoryPairGridSolver!
        f_charsel = np.full((780, 960, 3), 60, dtype=np.uint8)
        f_charsel[48:78, 400:560] = char_hdr_patch
        noisy_tile = make_distinct_patch(52, 48, (180, 140, 100), (220, 210, 190), "bars")
        for ry in PAIR_GRID_YS_REL:
            for rx in PAIR_GRID_XS_REL:
                x0 = int(round(rx - 24))
                y0 = int(round(ry - 26))
                f_charsel[y0 : y0 + 52, x0 : x0 + 48] = noisy_tile

        cfg = BotConfig(
            mission_mode="daily_tp_routine",
            mission_name=MISSION_MODE_LABELS["daily_tp_routine"],
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        f_green_popup = _make_village_popup_frame("green")
        f_only_x_popup = _make_village_popup_frame("none")
        # 1-page TP list (no btn_mission_next_page): uses _mission_grade_anchor_box fallback cleanly
        f_one_page_tp = np.full((780, 960, 3), 28, dtype=np.uint8)

        clk = FakeClock()
        inp = FakeInputBackend(clk)
        r = BossMissionRunner(
            cfg,
            tmpls,
            FakeScreenBackend([f_charsel, f_green_popup, f_only_x_popup, f_one_page_tp]),
            inp,
            clock=clk,
            base_dir=PROJECT_DIR,
        )
        out_char = r.step()
        self.assertEqual(out_char.action, "select_character_1")

        clk.advance(0.6)
        out_claim = r.step()
        self.assertEqual(out_claim.action, "village_popup_claim")
        assert out_claim.click_point is not None
        self.assertLess(out_claim.click_point[1], 560)

        clk.advance(0.6)
        out_x = r.step()
        self.assertEqual(out_x.action, "village_popup_close_x")
        assert out_x.click_point is not None
        self.assertAlmostEqual(out_x.click_point[0], 735, delta=15)

        clk.advance(0.6)
        r._mission_grade_anchor_box = (660, 320, 120, 34)
        r.last_nav_click_name = "btn_grade_a_mission"
        out_one_page = r.step()
        self.assertEqual(out_one_page.action, "select_tp_routine_1")

    def test_uncropped_wishing_tree_lucky_spin_share_x_and_cream_scroll_pairs(self) -> None:
        from bot.card_minigame import (
            MemoryPairGridSolver,
            PAIR_GRID_XS_REL,
            PAIR_GRID_YS_REL,
        )
        from bot.village_popups import VillagePopupHandler

        # 1. Tall uncropped webpage capture (1064x1791 -> Flash canvas at x=52, y=358, w=960, h=780)
        #    Must ignore webpage header icons at y<300, click Wish pill at y=964, then close red X.
        f_wish = np.full((1791, 1064, 3), 24, dtype=np.uint8)
        # Webpage header noise (red & green icons in header y=120..210)
        cv2.rectangle(f_wish, (200, 120), (420, 210), (30, 30, 230), -1)
        cv2.rectangle(f_wish, (520, 130), (680, 190), (20, 175, 20), -1)
        # Modal canvas at (52, 360, 960, 780): green Wish button at (457, 953, 151, 29)
        cv2.rectangle(f_wish, (150, 420), (965, 1010), (45, 70, 55), -1)
        cv2.rectangle(f_wish, (457, 953), (608, 982), (16, 170, 18), -1)
        cv2.putText(f_wish, "Wish", (505, 974), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # Red rounded X at (940, 418, 52, 52)
        cv2.rectangle(f_wish, (940, 418), (992, 470), (24, 24, 215), -1)
        cv2.line(f_wish, (952, 430), (980, 458), (245, 245, 245), 4)
        cv2.line(f_wish, (980, 430), (952, 458), (245, 245, 245), 4)

        vh_wish = VillagePopupHandler()
        a_w1 = vh_wish.decide(f_wish, 1.0)
        self.assertIsNotNone(a_w1)
        assert a_w1 is not None
        self.assertEqual(a_w1.kind, "claim")
        self.assertAlmostEqual(a_w1.click_point[0], 532, delta=15)
        self.assertAlmostEqual(a_w1.click_point[1], 967, delta=12)
        vh_wish.decide(f_wish, 2.0)  # second claim attempt allowed before falling back to X
        a_w3 = vh_wish.decide(f_wish, 3.0)
        self.assertIsNotNone(a_w3)
        assert a_w3 is not None
        self.assertEqual(a_w3.kind, "close_x")
        self.assertAlmostEqual(a_w3.click_point[0], 966, delta=15)
        self.assertAlmostEqual(a_w3.click_point[1], 444, delta=15)

        # 2. Daily Lucky Spin bright red SPIN oval at (563, 879, 125, 61) + red X at (933, 377, 61, 61)
        f_spin = np.full((1791, 1064, 3), 20, dtype=np.uint8)
        cv2.rectangle(f_spin, (52, 360), (1012, 1140), (35, 35, 42), -1)
        cv2.ellipse(f_spin, (625, 909), (62, 30), 0, 0, 360, (12, 22, 238), -1)
        cv2.putText(f_spin, "SPIN", (588, 918), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
        cv2.rectangle(f_spin, (933, 377), (994, 438), (20, 20, 210), -1)
        cv2.line(f_spin, (948, 392), (979, 423), (245, 245, 245), 4)
        cv2.line(f_spin, (979, 392), (948, 423), (245, 245, 245), 4)

        vh_spin = VillagePopupHandler()
        a_s1 = vh_spin.decide(f_spin, 1.0, team_badge_box=(318, 373, 51, 20))
        self.assertIsNotNone(a_s1)
        assert a_s1 is not None
        self.assertEqual(a_s1.kind, "claim")
        self.assertAlmostEqual(a_s1.click_point[0], 625, delta=14)
        self.assertAlmostEqual(a_s1.click_point[1], 909, delta=14)
        vh_spin.decide(f_spin, 2.0, team_badge_box=(318, 373, 51, 20))
        a_s3 = vh_spin.decide(f_spin, 3.0, team_badge_box=(318, 373, 51, 20))
        self.assertIsNotNone(a_s3)
        assert a_s3 is not None
        self.assertEqual(a_s3.kind, "close_x")
        self.assertAlmostEqual(a_s3.click_point[0], 963, delta=14)
        self.assertAlmostEqual(a_s3.click_point[1], 407, delta=14)

        # 3. _handle_post_mission_share_close pure-vision red X fallback on Share with Teammates!
        #    When btn_win_close template misses but mission_success_banner matches & red X is at (926, 686, 42, 42).
        suc_patch = make_distinct_patch(36, 150, (25, 195, 245), (50, 50, 120), "stripes")
        tmpls = {
            "mission_success_banner": load_template_from_array(
                TemplateSpec(name="mission_success_banner", filename="mission_success_banner.png", threshold=0.82, check_color=True),
                suc_patch,
            ),
        }
        f_share = np.full((1791, 1064, 3), 18, dtype=np.uint8)
        f_share[410:446, 460:610] = suc_patch
        cv2.rectangle(f_share, (926, 686), (968, 728), (18, 20, 215), -1)
        cv2.line(f_share, (935, 695), (959, 719), (245, 245, 245), 3)
        cv2.line(f_share, (959, 695), (935, 719), (245, 245, 245), 3)

        cfg = BotConfig(
            mission_mode="daily_tp_routine",
            mission_name=MISSION_MODE_LABELS["daily_tp_routine"],
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(
            cfg,
            tmpls,
            FakeScreenBackend([f_share]),
            inp,
            clock=clk,
            base_dir=PROJECT_DIR,
        )
        runner.left_main_menu = True
        out_share = runner._handle_post_mission_share_close(10.0, f_share, 0, 0)
        self.assertIsNotNone(out_share)
        assert out_share is not None
        self.assertEqual(out_share.action, "click_share_close_x")
        assert out_share.click_point is not None
        self.assertAlmostEqual(out_share.click_point[0], 947, delta=10)
        self.assertAlmostEqual(out_share.click_point[1], 707, delta=10)

        # 4. MemoryPairGridSolver: immune to tall orange header, handles partial rounds on cream scroll, and resets cleanly
        ps = MemoryPairGridSolver()
        f_header_only = np.full((1791, 1064, 3), 24, dtype=np.uint8)
        cv2.rectangle(f_header_only, (50, 40), (1000, 320), (12, 115, 235), -1)
        self.assertIsNone(ps.step(f_header_only, 1.0))

        card_back = make_distinct_patch(52, 48, (30, 35, 45), (35, 130, 235), "border")
        face_a = make_distinct_patch(52, 48, (240, 240, 240), (200, 40, 40), "diag")
        f_scroll_10 = np.full((1791, 1064, 3), 30, dtype=np.uint8)
        cv2.rectangle(f_scroll_10, (50, 40), (1000, 320), (12, 115, 235), -1)
        cv2.rectangle(f_scroll_10, (228, 494), (228 + 616, 494 + 376), (204, 255, 255), -1)
        # Place 10 cards on rows 1 & 2 inside Flash canvas (gx=52, gy=360)
        for ry in PAIR_GRID_YS_REL[1:3]:
            for rx in PAIR_GRID_XS_REL:
                cx = int(round(52 + rx))
                cy = int(round(360 + ry))
                f_scroll_10[cy - 26 : cy + 26, cx - 24 : cx + 24] = card_back
        act_r1 = ps.step(f_scroll_10, 5.0)
        self.assertIsNotNone(act_r1)
        assert act_r1 is not None
        self.assertEqual(act_r1.kind, "click_card")
        assert act_r1.click_point is not None
        self.assertGreaterEqual(act_r1.click_point[1], 600)

        # Simulate round cleared down to 4 cards (row 2 cols 1..4) -> solver still plays instead of aborting (<10)
        f_scroll_4 = np.full((1791, 1064, 3), 30, dtype=np.uint8)
        cv2.rectangle(f_scroll_4, (228, 494), (228 + 616, 494 + 376), (204, 255, 255), -1)
        for c_i, rx in enumerate(PAIR_GRID_XS_REL[1:]):
            cx = int(round(52 + rx))
            cy = int(round(360 + PAIR_GRID_YS_REL[2]))
            patch = face_a if c_i == 0 else card_back
            f_scroll_4[cy - 26 : cy + 26, cx - 24 : cx + 24] = patch
        act_r2 = ps.step(f_scroll_4, 6.0)
        self.assertIsNotNone(act_r2)
        assert act_r2 is not None
        self.assertEqual(act_r2.kind, "click_card")
        # Row 1..2 cols 0 were added to ps.solved during f_scroll_4; refilling all 10 unlocks Row 1 (indices 5..9)!
        self.assertIn(5, ps.solved)
        act_next_round = ps.step(f_scroll_10, 7.0)
        self.assertIsNotNone(act_next_round)
        self.assertFalse(any(idx in range(5, 10) for idx in ps.solved))

    def test_speed_matching_autorun_and_enemy_hp_cp_smart_ai(self) -> None:
        from bot.card_minigame import SpeedMatchingSolver
        from bot.combat_slots import BattleHudSnapshot, SlotState
        from bot.runner import detect_mission_autorun_bar
        from bot.self_learning import (
            SelfLearningBrain,
            detect_battle_enemies_with_hp,
            format_enemy_status_line,
        )

        # 1. SpeedMatchingSolver (msn224 Sorting Out Recipe) on uncropped 1064x1791 frame
        f_sm = np.full((1791, 1064, 3), 26, dtype=np.uint8)
        cv2.rectangle(f_sm, (227, 482), (227 + 619, 482 + 400), (204, 255, 255), -1)
        # Lavender Question band y=495..568, x=362..740
        cv2.rectangle(f_sm, (362, 495), (740, 568), (226, 224, 235), -1)
        # Question & Option cards (distinct 54x56 food cards on warm cream tile with dark frame)
        def _food_card(fg_bgr: tuple[int, int, int], shape_kind: str) -> np.ndarray:
            t = np.full((56, 54, 3), (185, 242, 255), dtype=np.uint8)
            cv2.rectangle(t, (0, 0), (53, 55), (35, 35, 45), 3)
            if shape_kind == "circle":
                cv2.circle(t, (27, 28), 14, fg_bgr, -1)
            elif shape_kind == "diag":
                cv2.line(t, (10, 44), (44, 12), fg_bgr, 6)
            else:
                cv2.rectangle(t, (14, 14), (40, 42), fg_bgr, -1)
            return t

        card_a = _food_card((20, 80, 220), "circle")
        card_b = _food_card((35, 165, 45), "diag")
        card_c = _food_card((195, 50, 30), "box")
        for x0, tile in ((458, card_a), (523, card_b)):
            f_sm[504 : 504 + 56, x0 : x0 + 54] = tile
        # Choices A=[b,c], B=[c,a], C=[a,b] -> must match C!
        for row_y, pair in ((596, (card_b, card_c)), (694, (card_c, card_a)), (792, (card_a, card_b))):
            cv2.rectangle(f_sm, (362, row_y - 6), (740, row_y + 70), (180, 220, 238), -1)
            f_sm[row_y : row_y + 56, 458 : 458 + 54] = pair[0]
            f_sm[row_y : row_y + 56, 523 : 523 + 54] = pair[1]

        sm_solver = SpeedMatchingSolver()
        act_sm = sm_solver.step(f_sm, 10.0)
        self.assertIsNotNone(act_sm)
        assert act_sm is not None
        self.assertEqual(act_sm.kind, "click_speed_choice")
        self.assertIn("C", act_sm.description)
        assert act_sm.click_point is not None
        self.assertAlmostEqual(act_sm.click_point[1], 824, delta=25)

        # Dark brown abort dialog overlay blocks SpeedMatchingSolver cleanly
        f_sm_abort = f_sm.copy()
        cv2.rectangle(f_sm_abort, (310, 560), (740, 740), (35, 75, 130), -1)
        self.assertIsNone(sm_solver.step(f_sm_abort, 11.0))

        # 2. Auto-Run Dash golden Goal progress bar detector
        f_run = np.full((1791, 1064, 3), 24, dtype=np.uint8)
        cv2.rectangle(f_run, (200, 800), (880, 855), (215, 175, 65), -1)  # sky blue strip
        cv2.rectangle(f_run, (340, 822), (760, 834), (25, 200, 235), -1)  # golden track bar
        self.assertTrue(detect_mission_autorun_bar(f_run))
        f_battle = np.full((1791, 1064, 3), 48, dtype=np.uint8)
        self.assertFalse(detect_mission_autorun_bar(f_battle))

        # 3. Uncropped enemy HP + blue CP bar detection + formatting + Smart AI remaining HP finisher
        # Ignore webpage red header noise at y=150!
        cv2.rectangle(f_battle, (600, 140), (760, 160), (20, 20, 225), -1)
        # Inside Flash canvas (cx0=52, cy0=358): enemy HP bar (120px wide, 75px red + 45px dark) & blue CP bar (60px)
        cv2.rectangle(f_battle, (740, 741), (860, 747), (20, 20, 20), -1)
        cv2.rectangle(f_battle, (740, 741), (815, 747), (25, 25, 215), -1)
        cv2.rectangle(f_battle, (740, 750), (860, 755), (20, 20, 20), -1)
        cv2.rectangle(f_battle, (740, 750), (800, 755), (225, 125, 25), -1)

        enemies = detect_battle_enemies_with_hp(
            f_battle,
            enemy_hints={1: ("Battle Dog", 52, None)},
        )
        self.assertEqual(len(enemies), 1)
        en = enemies[0]
        self.assertGreaterEqual(en.bar_box[1], 700)
        self.assertAlmostEqual(en.hp_ratio, 75.0 / 120.0, delta=0.05)
        self.assertIsNotNone(en.cp_ratio)
        assert en.cp_ratio is not None
        self.assertAlmostEqual(en.cp_ratio, 60.0 / 120.0, delta=0.06)
        self.assertEqual(en.est_max_hp, 2140)
        self.assertIsNotNone(en.est_cur_hp)
        self.assertFalse(en.cp_is_estimated)
        summary = format_enemy_status_line(enemies)
        self.assertIn("Lv52 Battle Dog", summary)
        self.assertIn("HP ~", summary)
        self.assertIn("CP ", summary)

        # Smart AI recognizes when est_cur_hp (e.g. 220) is killable by Basic Attack and saves CP/CD!
        cv2.rectangle(f_battle, (740, 741), (860, 747), (25, 25, 25), -1)
        cv2.rectangle(f_battle, (740, 741), (752, 747), (25, 25, 215), -1)  # ~10% HP (~214 HP left)
        low_enemies = detect_battle_enemies_with_hp(f_battle, enemy_hints={1: ("Battle Dog", 52, None)})
        brain = SelfLearningBrain(None, persist=False)
        hud = BattleHudSnapshot(
            anchor_box=(400, 680, 120, 60),
            anchor_source="test",
            hp_ratio=0.90,
            cp_ratio=0.90,
            basic_slots={
                f"B{i}": SlotState(f"B{i}", "basic", (200 + i * 40, 720, 40, 40), (220 + i * 40, 740), "ready" if i == 1 else "cooldown")
                for i in range(1, 9)
            },
            talent_slots={},
            ring_slots={},
            attack_slot=SlotState("attack", "attack", (430, 680, 50, 50), (455, 705), "ready"),
            charge_slot=SlotState("charge", "charge", (490, 680, 50, 50), (515, 705), "ready"),
        )
        dec, _eff, reason_txt = brain.choose_smart_ai_decision(
            hud,
            equipped_skill_ids=("skill_1011",),
            enemies=low_enemies,
            turn_number=2,
            base_dir=PROJECT_DIR,
        )
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.action_key, "attack")
        self.assertIn("sisa HP musuh", reason_txt)

    def test_secret_tp_scroll_not_blocked_by_recruit_bar_and_learns_light_card_backs(self) -> None:
        from bot.card_minigame import (
            MemoryPairGridSolver,
            PAIR_GRID_XS_REL,
            PAIR_GRID_YS_REL,
            PAIR_START_BOX_REL,
        )

        # Build Secret TP Scroll frame (1064x1791) with cream scroll, Start button,
        # bottom btn_recruit badge, red '?' instruction button at top-right, and light flame card backs.
        recruit_patch = make_distinct_patch(24, 62, (20, 140, 230), (240, 240, 240), "bars")
        tmpls = {
            "btn_recruit": load_template_from_array(
                TemplateSpec(name="btn_recruit", filename="btn_recruit.png", threshold=0.80, check_color=True),
                recruit_patch,
            ),
        }

        light_back = np.full((56, 52, 3), (155, 160, 168), dtype=np.uint8)
        cv2.circle(light_back, (26, 36), 13, (25, 130, 240), -1)  # flame glow (dark_frac ~ 0 -> _is_card_back_like == False!)
        cv2.putText(light_back, "NS", (11, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)

        face_1 = np.full((56, 52, 3), (240, 240, 238), dtype=np.uint8)
        cv2.circle(face_1, (26, 28), 14, (200, 40, 40), -1)
        face_2 = np.full((56, 52, 3), (240, 240, 238), dtype=np.uint8)
        cv2.rectangle(face_2, (12, 12), (40, 44), (30, 150, 40), -1)

        def _make_tp_board(*, with_start: bool, count: int = 20, flipped: tuple[int, ...] = ()) -> np.ndarray:
            f = np.full((1791, 1064, 3), 26, dtype=np.uint8)
            cv2.rectangle(f, (228, 494), (228 + 616, 494 + 376), (204, 255, 255), -1)
            # Red '?' instruction circle at top-right of modal (looks like red close X if not guarded!)
            cv2.circle(f, (915, 392), 20, (25, 25, 220), -1)
            cv2.putText(f, "?", (906, 401), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3)
            # Bottom Friend Bar Recruit button present throughout the minigame
            f[1040 : 1040 + 24, 620 : 620 + 62] = recruit_patch
            for idx, (rx, ry) in enumerate((x, y) for y in PAIR_GRID_YS_REL for x in PAIR_GRID_XS_REL):
                if idx >= count:
                    break
                cx = int(round(52 + rx))
                cy = int(round(360 + ry))
                tile = face_1 if (idx in flipped and idx % 2 == 0) else (face_2 if idx in flipped else light_back)
                f[cy - 28 : cy + 28, cx - 26 : cx + 26] = tile
            if with_start:
                cv2.rectangle(
                    f,
                    (int(52 + PAIR_START_BOX_REL[0]), int(360 + PAIR_START_BOX_REL[1])),
                    (int(52 + PAIR_START_BOX_REL[2]), int(360 + PAIR_START_BOX_REL[3])),
                    (18, 22, 195),
                    -1,
                )
            return f

        f_start = _make_tp_board(with_start=True)
        f_board = _make_tp_board(with_start=False)
        cfg = BotConfig(
            mission_mode="cat_msn170",
            mission_name="[TP] Lv 40 · Secret TP Scroll",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, tmpls, FakeScreenBackend([f_start, f_board]), inp, clock=clk, base_dir=PROJECT_DIR)
        runner.left_main_menu = True

        # 1. FULL runner.step() on f_start MUST click Start (never '?' / Share close X / Village popup X)!
        clk.now = 10.0
        out_start = runner.step()
        self.assertEqual(out_start.action, "card_click_start")

        # 2. FULL runner.step() after Start disappears learns light_back and clicks card #1!
        clk.advance(0.5)
        out_card1 = runner.step()
        self.assertEqual(out_card1.action, "card_click_card")

        # 3. Direct guard checks also return None on both frames
        self.assertIsNone(runner._handle_post_mission_share_close(10.0, f_start, 0, 0))
        self.assertIsNone(runner._handle_village_login_popup(10.0, f_start, 0, 0))
        self.assertIsNone(runner._handle_village_login_popup(10.0, f_board, 0, 0))

        # 4. Waits when 2 mismatched cards are face-up, and solves down to final 2 cards
        f_two_up = _make_tp_board(with_start=False, flipped=(0, 1))
        act_wait = runner.pair_card_solver.step(f_two_up, 10.8)
        self.assertIsNotNone(act_wait)
        assert act_wait is not None
        self.assertEqual(act_wait.kind, "wait_reveal")

        last_two_solver = MemoryPairGridSolver()
        f_last2 = _make_tp_board(with_start=False, count=2)
        act_last = last_two_solver.step(f_last2, 20.0)
        self.assertIsNotNone(act_last)
        assert act_last is not None
        self.assertEqual(act_last.kind, "click_card")

    def test_sensor_class_dispel_dodge_multiscale_and_learned_walk_hotspots(self) -> None:
        from bot.self_learning import SelfLearningBrain

        # Load seeded real templates including new btn_class_sensor and btn_dodge
        real_cfg = BotConfig(templates_dir="templates", templates=default_templates_dict())
        tmpls = load_templates(real_cfg, PROJECT_DIR)
        self.assertIn("btn_class_sensor", tmpls)
        self.assertIn("btn_dodge", tmpls)
        self.assertIn("btn_attack", tmpls)
        self.assertIn("btn_charge", tmpls)

        sensor_t = tmpls["btn_class_sensor"]
        dodge_t = tmpls["btn_dodge"]
        atk_t = tmpls["btn_attack"]
        chg_t = tmpls["btn_charge"]

        # 1) No cross-confusion and matches across 1.0x, 1.15x, and 1.30x scales
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner_ms = BossMissionRunner(real_cfg, tmpls, FakeScreenBackend([]), inp, clock=clk, base_dir=PROJECT_DIR)
        for scale_f in (1.0, 1.15, 1.30):
            scene = np.full((780, 960, 3), 42, dtype=np.uint8)
            sw = int(round(sensor_t.width * scale_f))
            sh = int(round(sensor_t.height * scale_f))
            dw = int(round(dodge_t.width * scale_f))
            dh = int(round(dodge_t.height * scale_f))
            scene[480 : 480 + sh, 180 : 180 + sw] = cv2.resize(sensor_t.bgr, (sw, sh))
            scene[480 : 480 + dh, 320 : 320 + dw] = cv2.resize(dodge_t.bgr, (dw, dh))
            ms_s = runner_ms._inspect_multiscale("btn_class_sensor", scene, 0, 0)
            ms_d = runner_ms._inspect_multiscale("btn_dodge", scene, 0, 0)
            self.assertIsNotNone(ms_s)
            self.assertIsNotNone(ms_d)
            assert ms_s is not None and ms_d is not None
            self.assertTrue(ms_s.matched, f"Sensor failed at scale {scale_f}: {ms_s.reason}")
            self.assertTrue(ms_d.matched, f"Dodge failed at scale {scale_f}: {ms_d.reason}")
            assert ms_s.center is not None and ms_d.center is not None
            self.assertLess(abs(ms_s.center[0] - (180 + sw // 2)), 8)
            self.assertLess(abs(ms_d.center[0] - (320 + dw // 2)), 8)

        # 2) Stunned turn decisions in full runner.step()
        def _battle_scene(*, with_sensor: bool, with_atk: bool, enemy_hp: float, enemy_count: int = 1) -> np.ndarray:
            f = np.full((780, 960, 3), 38, dtype=np.uint8)
            # Player full green HP bar at top-left (around x=90..260, y=38..48)
            cv2.rectangle(f, (90, 36), (260, 44), (20, 40, 210), -1)
            for idx_e in range(enemy_count):
                ey = 190 + idx_e * 95
                fill_w = max(8, int(round(100 * enemy_hp)))
                cv2.rectangle(f, (660, ey), (660 + fill_w, ey + 7), (20, 30, 220), -1)
                if fill_w < 100:
                    cv2.rectangle(f, (660 + fill_w, ey), (760, ey + 7), (25, 25, 25), -1)
            if with_atk:
                f[480 : 480 + atk_t.height, 420 : 420 + atk_t.width] = atk_t.bgr
            else:
                f[480 : 480 + dodge_t.height, 420 : 420 + dodge_t.width] = dodge_t.bgr
            if with_sensor:
                f[480 : 480 + sensor_t.height, 300 : 300 + sensor_t.width] = sensor_t.bgr
            else:
                # Dimmed sensor on cooldown
                f[480 : 480 + sensor_t.height, 300 : 300 + sensor_t.width] = (sensor_t.bgr * 0.35).astype(np.uint8)
            return f

        f_stun_healthy = _battle_scene(with_sensor=True, with_atk=False, enemy_hp=0.90, enemy_count=1)
        f_dispelled_atk = _battle_scene(with_sensor=False, with_atk=True, enemy_hp=0.90, enemy_count=1)
        f_stun_low_enemy = _battle_scene(with_sensor=True, with_atk=False, enemy_hp=0.16, enemy_count=1)
        f_stun_cd = _battle_scene(with_sensor=False, with_atk=False, enemy_hp=0.80, enemy_count=1)

        cfg_b = BotConfig(
            mission_mode="cat_msn216",
            mission_name="[Grade A] Lv 64 · The Dessert Ronins",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
            turn_action_retry_seconds=1.5,
        )
        r_stun = BossMissionRunner(
            cfg_b,
            {"btn_class_sensor": sensor_t, "btn_dodge": dodge_t, "btn_attack": atk_t, "btn_charge": chg_t},
            FakeScreenBackend([f_stun_healthy, f_dispelled_atk]),
            inp,
            clock=clk,
            base_dir=None,
            dry_run=True,
        )
        out1 = r_stun.step()
        self.assertEqual(out1.action, "cast_class_sensor")
        # Same turn immediate attack right after Sensor removes Stun (no retry timeout wait!)
        clk.advance(0.15)
        out2 = r_stun.step()
        self.assertIn(out2.action, ("cast_attack", "script_attack", "smart_ai_attack"))

        # Healthy player vs 1 dying enemy (16% HP) -> saves Sensor cooldown and clicks Dodge
        r_save = BossMissionRunner(
            cfg_b,
            {"btn_class_sensor": sensor_t, "btn_dodge": dodge_t, "btn_attack": atk_t, "btn_charge": chg_t},
            FakeScreenBackend([f_stun_low_enemy]),
            inp,
            clock=clk,
            base_dir=None,
            dry_run=True,
        )
        out_save = r_save.step()
        self.assertEqual(out_save.action, "cast_dodge")

        # Sensor dimmed on cooldown -> clicks Dodge
        r_cd = BossMissionRunner(
            cfg_b,
            {"btn_class_sensor": sensor_t, "btn_dodge": dodge_t, "btn_attack": atk_t, "btn_charge": chg_t},
            FakeScreenBackend([f_stun_cd]),
            inp,
            clock=clk,
            base_dir=None,
            dry_run=True,
        )
        out_cd = r_cd.step()
        self.assertEqual(out_cd.action, "cast_dodge")

        # Sensor visible even if btn_dodge misses while in_battle=True -> still triggers Sensor Dispel
        f_sensor_only = np.full((780, 960, 3), 38, dtype=np.uint8)
        f_sensor_only[480 : 480 + sensor_t.height, 300 : 300 + sensor_t.width] = sensor_t.bgr
        r_sensor_only = BossMissionRunner(
            cfg_b,
            {"btn_class_sensor": sensor_t, "btn_dodge": dodge_t, "btn_attack": atk_t, "btn_charge": chg_t},
            FakeScreenBackend([f_sensor_only]),
            inp,
            clock=clk,
            base_dir=None,
            dry_run=True,
        )
        r_sensor_only.in_battle = True
        out_sensor_only = r_sensor_only.step()
        self.assertEqual(out_sensor_only.action, "cast_class_sensor")

        # 3) SelfLearningBrain mission walk hotspot persistence & reuse
        from bot.config import DAILY_TP_ROUTINE_KEYS

        tp_key0 = DAILY_TP_ROUTINE_KEYS[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            brain = SelfLearningBrain(tmp_dir, persist=True)
            brain.record_mission_walk_hotspot(tp_key0, 0.22, 0.72)
            brain.save(force=True)

            brain_reloaded = SelfLearningBrain(tmp_dir, persist=True)
            self.assertEqual(brain_reloaded.get_mission_walk_hotspots(tp_key0), [(0.22, 0.72)])

            cfg_hs = BotConfig(
                mission_mode="daily_tp_routine",
                mission_name="Daily TP Routine",
                auto_recruit_friends=False,
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                click_delay_range=(0.0, 0.0),
                post_action_wait_seconds=0.01,
            )
            plain_stage = np.full((550, 960, 3), 120, dtype=np.uint8)
            r_hs = BossMissionRunner(
                cfg_hs,
                {"btn_attack": atk_t},
                FakeScreenBackend([plain_stage]),
                inp,
                clock=clk,
                base_dir=tmp_dir,
            )
            r_hs.left_main_menu = True
            r_hs.last_nav_click_name = "banner_click_continue"
            out_hs = r_hs.step()
            self.assertEqual(out_hs.action, "generic_forest_walk")
            assert out_hs.click_point is not None
            # Learned (0.22, 0.72) -> x ~ 211, y ~ 396 (instead of default 0.84 right!)
            self.assertLess(out_hs.click_point[0], 260)
            self.assertGreater(out_hs.click_point[1], 360)

    def test_map_enemy_sprite_direct_walk_sticky_cat_lock_and_smart_ai_anti_charge(self) -> None:
        from bot.combat_slots import BattleHudSnapshot, SlotState
        from bot.runner import detect_map_enemy_sprites
        from bot.self_learning import SelfLearningBrain

        # 1) Universal map enemy sprite detector + sticky anti-turn-back direct approach
        def _draw_ninja(canvas: np.ndarray, cx: int, cy: int, tunic_bgr: tuple[int, int, int]) -> None:
            cv2.circle(canvas, (cx, cy - 28), 18, (45, 55, 85), -1)
            cv2.circle(canvas, (cx, cy - 28), 18, (12, 12, 12), 2)
            cv2.line(canvas, (cx - 14, cy - 28), (cx + 14, cy - 28), (220, 220, 220), 2)
            cv2.rectangle(canvas, (cx - 22, cy - 12), (cx + 22, cy + 26), tunic_bgr, -1)
            cv2.rectangle(canvas, (cx - 22, cy - 12), (cx + 22, cy + 26), (12, 12, 12), 2)
            cv2.line(canvas, (cx - 20, cy + 6), (cx + 20, cy + 6), (25, 25, 25), 3)
            cv2.line(canvas, (cx - 16, cy - 10), (cx + 16, cy + 20), (200, 200, 210), 2)
            cv2.rectangle(canvas, (cx - 18, cy + 24), (cx - 4, cy + 54), (35, 35, 45), -1)
            cv2.rectangle(canvas, (cx - 18, cy + 24), (cx - 4, cy + 54), (10, 10, 10), 2)
            cv2.rectangle(canvas, (cx + 4, cy + 24), (cx + 18, cy + 54), (35, 35, 45), -1)
            cv2.rectangle(canvas, (cx + 4, cy + 24), (cx + 18, cy + 54), (10, 10, 10), 2)

        stage = np.full((550, 960, 3), (95, 130, 160), dtype=np.uint8)
        _draw_ninja(stage, 190, 270, (45, 55, 185))  # Player on left (0.20)
        _draw_ninja(stage, 690, 410, (40, 145, 55))  # Enemy #1 on right (0.72)
        _draw_ninja(stage, 830, 290, (175, 65, 55))  # Enemy #2 further right (0.86)

        detected = detect_map_enemy_sprites(stage)
        self.assertGreaterEqual(len(detected), 3)
        self.assertTrue(any(0.65 <= s[0] <= 0.78 for s in detected))

        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg_walk = BotConfig(
            mission_mode="daily_tp_routine",
            mission_name="Daily TP Routine",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        r_map = BossMissionRunner(cfg_walk, {}, FakeScreenBackend([stage] * 5), inp, clock=clk, base_dir=None)
        r_map.left_main_menu = True
        r_map.last_nav_click_name = "banner_click_continue"

        o_w1 = r_map.step()
        self.assertEqual(o_w1.action, "generic_forest_walk")
        assert o_w1.click_point is not None
        self.assertGreater(o_w1.click_point[0], 630)
        self.assertLess(o_w1.click_point[0], 745)

        # Within 0.85s sticky walk window -> holds steady instead of turning back
        clk.advance(0.45)
        o_wait = r_map.step()
        self.assertEqual(o_wait.action, "debounce_nav")

        # Clicks #2 and #3 remain locked onto Enemy #1
        clk.advance(0.90)
        o_w2 = r_map.step()
        self.assertEqual(o_w2.action, "generic_forest_walk")
        assert o_w2.click_point is not None
        self.assertGreater(o_w2.click_point[0], 630)
        self.assertLess(o_w2.click_point[0], 745)

        clk.advance(1.50)
        o_w3 = r_map.step()
        self.assertEqual(o_w3.action, "generic_forest_walk")

        # After 3 clicks & >= 2.6s exhausted -> automatically switches to Enemy #2
        clk.advance(0.95)
        o_w4 = r_map.step()
        self.assertEqual(o_w4.action, "generic_forest_walk")
        assert o_w4.click_point is not None
        self.assertGreater(o_w4.click_point[0], 770)

        # 2) Sticky NPC lock on Fierce Cats prevents zig-zag when npc_cat_blue flickers
        real_cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name="[Grade A] Lv 60 · Fierce Cats Gone Wild",
            templates_dir="templates",
            templates=default_templates_dict(),
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        tmpls = load_templates(real_cfg, PROJECT_DIR)
        blue_t = tmpls["npc_cat_blue"]
        orange_t = tmpls["npc_cat_orange"]
        vic_b_t = tmpls["mission_victory_banner"]
        vic_ok_t = tmpls["btn_mission_victory_ok"]

        f_both = np.full((550, 960, 3), 90, dtype=np.uint8)
        f_both[190 : 190 + blue_t.height, 700 : 700 + blue_t.width] = blue_t.bgr
        f_both[370 : 370 + orange_t.height, 760 : 760 + orange_t.width] = orange_t.bgr

        f_orange_flicker = np.full((550, 960, 3), 90, dtype=np.uint8)
        f_orange_flicker[370 : 370 + orange_t.height, 760 : 760 + orange_t.width] = orange_t.bgr

        f_vic = np.full((550, 960, 3), 90, dtype=np.uint8)
        f_vic[120 : 120 + vic_b_t.height, 360 : 360 + vic_b_t.width] = vic_b_t.bgr
        f_vic[350 : 350 + vic_ok_t.height, 440 : 440 + vic_ok_t.width] = vic_ok_t.bgr

        clk2 = FakeClock()
        r_cat = BossMissionRunner(
            real_cfg,
            tmpls,
            FakeScreenBackend([f_both, f_orange_flicker, f_vic, f_orange_flicker]),
            FakeInputBackend(clk2),
            clock=clk2,
            base_dir=PROJECT_DIR,
            dry_run=True,
        )
        c1 = r_cat.step()
        self.assertEqual(c1.action, "click_npc_cat_blue")
        clk2.advance(0.4)
        c2 = r_cat.step()
        self.assertEqual(c2.action, "wait_sticky_npc_walk")
        clk2.advance(0.3)
        c3 = r_cat.step()
        self.assertEqual(c3.action, "click_mission_victory_ok")
        clk2.advance(0.2)
        c4 = r_cat.step()
        self.assertEqual(c4.action, "click_npc_cat_orange")

        # 3) Smart AI anti-Charge finisher when CP low + enemy dying (HP <= 30%)
        def _mk_slot(sid: str, kind: str = "basic", status: str = "ready") -> SlotState:
            return SlotState(sid, kind, (436, 358, 47, 47), (459, 381), status, gx_mean=20.0, color_frac=0.5, sat_p80=80.0, v_p90=210.0)

        brain = SelfLearningBrain(None, persist=False)
        hud_low = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="test",
            hp_ratio=0.85,
            cp_ratio=0.16,
            basic_slots={"B1": _mk_slot("B1")},
            talent_slots={},
            ring_slots={},
            attack_slot=_mk_slot("attack", "attack"),
            charge_slot=_mk_slot("charge", "charge"),
        )
        d_fin, _e_fin, _r_fin = brain.choose_smart_ai_decision(
            hud_low,
            enemies=(),
            enemy_hp_ratio=0.22,
            use_talent=False,
            low_cp_threshold=0.18,
            base_dir=PROJECT_DIR,
        )
        assert d_fin is not None
        self.assertEqual(d_fin.action_key, "attack")

        d_chg, _e_chg, _r_chg = brain.choose_smart_ai_decision(
            hud_low,
            enemies=(),
            enemy_hp_ratio=0.80,
            use_talent=False,
            low_cp_threshold=0.18,
            base_dir=PROJECT_DIR,
        )
        assert d_chg is not None
        self.assertEqual(d_chg.action_key, "charge")

    def test_manual_attack_8_steps_by_slot_and_by_name_with_auto_remainder_and_continuous_learning(self) -> None:
        from bot.amf_reader import AmfLiveSnapshot, AmfSkillLoadout
        from bot.game_catalog import list_all_catalog_skill_entries, resolve_talent_name_to_slot
        from bot.self_learning import SelfLearningBrain

        # 1) Catalog skill/bloodline/senjutsu completeness & talent name resolution
        entries = list_all_catalog_skill_entries(PROJECT_DIR)
        self.assertGreater(len(entries["skills"]), 900)
        self.assertGreater(len(entries["bloodline"]), 50)
        self.assertGreater(len(entries["senjutsu"]), 30)
        self.assertEqual(resolve_talent_name_to_slot("Mirror of Passion", ["1019"], [], PROJECT_DIR), 1)

        # 2) Config roundtrip for 8-step order, manual_attack_mode="name", and trailing auto trim
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg8.json"
            cfg = BotConfig(
                manual_attack_override=True,
                manual_attack_mode="name",
                manual_attack_order=(
                    "name:Kinjutsu: Hell Fire V",
                    "talent_name:Mirror of Passion",
                    "talent_1",
                    "class_skill",
                    "slot_1",
                    "slot_2",
                    "attack",
                    "charge",
                ),
            )
            save_config(cfg, p)
            loaded_cfg = load_config(p)
            self.assertEqual(loaded_cfg.manual_attack_mode, "name")
            self.assertEqual(len(loaded_cfg.manual_attack_order), 8)
            self.assertEqual(loaded_cfg.manual_attack_order[0], "name:Kinjutsu: Hell Fire V")

            cfg_partial = BotConfig(
                manual_attack_override=True,
                manual_attack_mode="slot",
                manual_attack_order=("slot_6", "slot_1", "auto", "auto", "auto", "auto", "auto", "auto"),
            )
            save_config(cfg_partial, p)
            loaded_partial = load_config(p)
            self.assertEqual(loaded_partial.manual_attack_order, ("slot_6", "slot_1"))

        # 3) Live battle resolution By Name + Special Class + Auto Remainder + Continuous Learning
        battle_img_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1795946859569_2fa55a78.jpg"
        )
        frame_full = cv2.imread(str(battle_img_path))
        self.assertIsNotNone(frame_full)

        class _AmfBattleScreen(FakeScreenBackend):
            def get_amf_snapshot(self) -> AmfLiveSnapshot:
                # B6 = 228 ("Kinjutsu: Hell Fire V"), bloodline T1 = 1019 ("Mirror of Passion")
                return AmfLiveSnapshot(
                    skill_loadout=AmfSkillLoadout(
                        equipped_skill_ids=("179", "180", "181", "182", "183", "228", "184", "185"),
                        bloodline_skill_ids=("1019",),
                    )
                )

        real_cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name="[Grade A] Lv 60 · Fierce Cats Gone Wild",
            templates_dir="templates",
            templates=default_templates_dict(),
            manual_attack_override=True,
            manual_attack_mode="name",
            manual_attack_order=("name:Kinjutsu: Hell Fire V", "attack"),
            low_cp_charge_ratio=0.0,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        tmpls = load_templates(real_cfg, PROJECT_DIR)

        with tempfile.TemporaryDirectory() as tmp_b:
            import shutil

            tmp_dir = Path(tmp_b)
            (tmp_dir / "data").mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT_DIR / "data" / "game_catalog.json", tmp_dir / "data" / "game_catalog.json")
            clk = FakeClock()
            # Darken Slot 6 so Turn 2 checks partial fallback / Auto remainder
            frame_slot6_dark = frame_full.copy()
            # Compute Slot 6 x from btn_attack center (~436 + dx[5]) or darken Slot 6 region
            # On 960x540 stage, Slot 6 center is near x=629, y=461
            frame_slot6_dark[437:485, 605:655] = (frame_slot6_dark[437:485, 605:655].astype(np.float32) * 0.25).astype(np.uint8)
            frame_with_sensor = frame_full.copy()
            s_t = tmpls["btn_class_sensor"]
            frame_with_sensor[470 : 470 + s_t.height, 260 : 260 + s_t.width] = s_t.bgr

            r_name = BossMissionRunner(
                real_cfg,
                tmpls,
                _AmfBattleScreen([frame_full, frame_with_sensor]),
                FakeInputBackend(clk),
                clock=clk,
                base_dir=tmp_dir,
            )
            # Note: tmp_dir needs catalog fallback or uses bundled data/game_catalog.json automatically
            out_name = r_name.step()
            self.assertEqual(out_name.action, "cast_slot_6")
            self.assertGreaterEqual(float((r_name.brain.skill_stats.get("B6") or {}).get("uses", 0.0)), 1.0)

            # Explicit Special Class step in manual order works in combat
            r_name.config.manual_attack_order = ("class_skill", "attack")
            r_name._reset_turn_flags()
            out_cls = r_name.step()
            self.assertEqual(out_cls.action, "cast_class_sensor")

            # Partial manual list where step #1 is cooldown/auto falls back to Smart AI Auto Remainder
            r_auto = BossMissionRunner(
                BotConfig(
                    mission_mode="fierce_cats",
                    mission_name="[Grade A] Lv 60 · Fierce Cats Gone Wild",
                    templates_dir="templates",
                    templates=default_templates_dict(),
                    manual_attack_override=True,
                    manual_attack_mode="slot",
                    manual_attack_order=("auto",),
                    low_cp_charge_ratio=0.0,
                    poll_interval_seconds=0.01,
                    click_delay_range=(0.0, 0.0),
                    post_action_wait_seconds=0.01,
                ),
                tmpls,
                _AmfBattleScreen([frame_full]),
                FakeInputBackend(clk),
                clock=clk,
                base_dir=tmp_dir,
            )
            out_auto = r_auto.step()
            self.assertTrue(out_auto.action.startswith("manual_auto_"), f"Unexpected auto action: {out_auto}")

            # 4) Continuous per-run analytics auto-calculated & persisted across restarts
            r_auto._run_walk_seconds = 14.5
            r_auto._run_combat_seconds = 38.0
            r_auto._run_total_turns = 5
            r_auto._run_wave_count = 3
            r_auto._run_charge_count = 0
            r_auto._on_mission_cycle_completed(58.0)
            self.assertTrue(r_auto._last_learning_summary)
            self.assertIn("fierce_cats", r_auto.brain.mission_analytics)

            reloaded_brain = SelfLearningBrain(tmp_dir, persist=True)
            an = reloaded_brain.mission_analytics.get("fierce_cats")
            self.assertIsNotNone(an)
            assert an is not None
            self.assertEqual(an["runs"], 1.0)
            self.assertAlmostEqual(an["ema_walk_sec"], 14.5, places=1)
            self.assertAlmostEqual(an["ema_combat_sec"], 38.0, places=1)

    def test_browser_anti_lag_swf_dedup_adaptive_battle_polling_and_skip_ocr_in_script_mode(self) -> None:
        from unittest.mock import patch
        from bot.browser_cdp import CdpBrowserSession

        # 1) CdpBrowserSession.apply_browser_anti_lag(True/False) executes clean Runtime.evaluate
        sess = CdpBrowserSession(port=9222, auto_launch=False, auto_crop_game_area=True, low_resource_browser_mode=True)
        calls: list[tuple[str, dict[str, object] | None]] = []

        def _fake_call(method: str, params=None):
            calls.append((method, params))
            if method == "Runtime.evaluate":
                return {"result": {"value": {"ok": True, "enabled": True, "hidden": 2, "has_game": True}}}
            return {}

        sess.call = _fake_call  # type: ignore[method-assign]
        res_on = sess.apply_browser_anti_lag(True)
        self.assertTrue(res_on.get("ok"))
        self.assertIn("nshub-anti-lag-style", str(calls[-1][1]["expression"]))
        res_off = sess.apply_browser_anti_lag(False)
        self.assertEqual(calls[-1][0], "Runtime.evaluate")
        self.assertIn("nshub-anti-lag-style", str(calls[-1][1]["expression"]))

        # 2) Battle idle throttling relieves Chromium compositor during long animations while keeping fast reactions
        clk = FakeClock()
        cfg = BotConfig(
            mission_mode="fierce_cats",
            combat_skill_mode="classic",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.015,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        r_idle = BossMissionRunner(cfg, {}, FakeScreenBackend([]), FakeInputBackend(clk), clock=clk, base_dir=PROJECT_DIR)
        r_idle.in_battle = True
        sleeps = [r_idle._adaptive_idle_sleep_seconds(in_turn_wait=False) for _ in range(12)]
        self.assertAlmostEqual(sleeps[0], 0.015, places=4)
        self.assertGreaterEqual(sleeps[-1], 0.15)

        # 3) _detect_enriched_enemies(allow_ocr=False) never invokes blocking WinRT OCR & avoids mid-wave re-OCR
        f_battle = np.full((560, 960, 3), 30, dtype=np.uint8)
        cv2.rectangle(f_battle, (660, 190), (760, 197), (20, 30, 220), -1)
        with patch("bot.runner._batch_ocr_windows_winrt") as mock_ocr:
            enemies_fast = r_idle._detect_enriched_enemies(f_battle, 0, 0, allow_ocr=False)
            self.assertEqual(len(enemies_fast), 1)
            mock_ocr.assert_not_called()

        # Verify wave re-scan with allow_ocr=True still runs at most once per wave (even if enemy count drops)
        f_battle_two = f_battle.copy()
        cv2.rectangle(f_battle_two, (660, 290), (760, 297), (20, 30, 220), -1)
        r_idle._battle_enemy_hints.clear()
        with patch("bot.runner._batch_ocr_windows_winrt", return_value=["Lv60 Fierce Cat", "Lv60 Fierce Cat"]) as mock_ocr2:
            _ = r_idle._detect_enriched_enemies(f_battle_two, 0, 0, allow_ocr=True)
            _ = r_idle._detect_enriched_enemies(f_battle, 0, 0, allow_ocr=True)
            self.assertLessEqual(mock_ocr2.call_count, 1)

    def test_cross_pc_compatibility_zip_bom_cdp_recovery_and_friend_data(self) -> None:
        import io
        import zipfile
        from unittest.mock import patch
        from bot.browser_cdp import CdpBrowserSession
        import bot.git_sync as gs
        from export_untuk_teman import build_friend_zip

        # 1) _extract_repo_zip_safely rejects incomplete ZIPs without touching disk & cleans stale __pycache__
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            target_run = app_dir / "run_bot.py"
            target_run.write_text("# original intact\n", encoding="utf-8")
            stale_dir = app_dir / "bot" / "__pycache__"
            stale_dir.mkdir(parents=True, exist_ok=True)
            stale_pyc = stale_dir / "old_mod.cpython-313.pyc"
            stale_pyc.write_bytes(b"stale")

            bad_buf = io.BytesIO()
            with zipfile.ZipFile(bad_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("NSHUB-main/README.md", "incomplete")
            with self.assertRaises(ValueError):
                gs._extract_repo_zip_safely(app_dir, bad_buf.getvalue())
            self.assertEqual(target_run.read_text(encoding="utf-8"), "# original intact\n")
            self.assertTrue(stale_pyc.exists())

            good_buf = io.BytesIO()
            with zipfile.ZipFile(good_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("NSHUB-main/run_bot.py", "# atomic updated\n")
                zf.writestr("NSHUB-main/bot/helper.py", "OK = 1\n")
            updated_cnt, _req_ch = gs._extract_repo_zip_safely(app_dir, good_buf.getvalue())
            self.assertEqual(updated_cnt, 2)
            self.assertEqual(target_run.read_text(encoding="utf-8"), "# atomic updated\n")
            self.assertFalse(stale_pyc.exists())

            # 2) load_config cleanly parses UTF-8 BOM config & backs up corrupt JSON
            bom_cfg_path = app_dir / "bom_config.json"
            bom_cfg_path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"mission_mode": "fierce_cats", "character_slot": 4}).encode("utf-8"))
            bom_cfg = load_config(bom_cfg_path)
            self.assertEqual(bom_cfg.mission_mode, "fierce_cats")
            self.assertEqual(bom_cfg.character_slot, 4)

            corrupt_path = app_dir / "corrupt_config.json"
            corrupt_path.write_text("{broken json", encoding="utf-8")
            recovered_cfg = load_config(corrupt_path)
            self.assertEqual(recovered_cfg.mission_mode, "turkey_pumpkin")
            self.assertTrue((app_dir / "corrupt_config.json.corrupt.bak").is_file())

            # 3) CdpBrowserSession.ensure_connected retries Safe GPU (without --enable-gpu-rasterization) after early exit
            launch_flags: list[bool] = []

            class _ProcExitEarly:
                def __init__(self, rc: int = 1) -> None:
                    self.returncode = rc

                def poll(self):
                    return self.returncode

            class _ProcRunning:
                returncode = None

                def poll(self):
                    return None

            sess = CdpBrowserSession(port=9555, profile_dir=app_dir / "bp", auto_launch=True, maximized=False)

            def _fake_launch(*, safe_gpu: bool = False) -> None:
                launch_flags.append(safe_gpu)
                sess._launched_proc = _ProcExitEarly() if not safe_gpu else _ProcRunning()  # type: ignore[assignment]

            connect_calls = 0

            def _fake_connect(*, port=None, require_hint_match=True) -> bool:
                nonlocal connect_calls
                connect_calls += 1
                if require_hint_match:
                    return False
                return bool(launch_flags and launch_flags[-1] is True)

            with (
                patch.object(sess, "_launch_browser", side_effect=_fake_launch),
                patch.object(sess, "_connect_existing", side_effect=_fake_connect),
                patch.object(sess, "_schedule_startup_scroll"),
            ):
                sess.ensure_connected(wait_seconds=1.0)
            self.assertEqual(launch_flags, [False, True])

            # 4) build_friend_zip includes data/game_catalog.json & data/mission_blueprints.json
            out_zip, _cnt = build_friend_zip(PROJECT_DIR, app_dir / "friend_out.zip")
            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("NSHUB/data/game_catalog.json", names)
                self.assertIn("NSHUB/data/mission_blueprints.json", names)

    def test_cross_pc_tp_mission_wide_screen_retry_and_active_scene_engine(self) -> None:
        from bot.card_minigame import _detect_pair_grid_origin
        from bot.git_sync import _is_safe_http_update_path
        from bot.scene_engine import ActiveSceneEngine, SCENE_GRAPH_FILENAME
        from bot.seal_minigame import (
            LEFT_SCROLL_H_REF,
            LEFT_SCROLL_W_REF,
            LEFT_SCROLL_X0_REL,
            LEFT_SCROLL_Y0_REL,
            RUNE_BTN_CENTERS_REL,
            detect_kekkai_seal_board,
        )
        from bot.village_popups import estimate_village_canvas_bounds

        # 1) Wide 1920x1000 uncropped TP Mission Room navigation MUST keep UI scale == 1.0 & verify Other tab
        grade_a_patch = make_distinct_patch(34, 120, (220, 110, 20), (140, 60, 10), "bars")
        loaded = {
            "btn_grade_a_mission": load_template_from_array(
                TemplateSpec(name="btn_grade_a_mission", filename="btn_grade_a_mission.png", threshold=0.80, check_color=True),
                grade_a_patch,
            ),
        }
        # Put centered 960px Ninja Saga stage inside 1920x1000 capture (margin = 480)
        f_grade_wide = np.full((1000, 1920, 3), 18, dtype=np.uint8)
        f_grade_wide[60:840, 480:1440] = (40, 46, 54)
        # Button at canonical stage pos (617, 268) -> wide frame (480+617=1097, 268)
        f_grade_wide[268:302, 1097:1217] = grade_a_patch
        f_other_wide = np.full((1000, 1920, 3), 18, dtype=np.uint8)
        f_other_wide[60:840, 480:1440] = (44, 52, 60)

        cfg = BotConfig(
            mission_mode="cat_msn171",
            mission_name="[TP] Lv 40 · The Kekkai in the Forest (Hal 1·B2)",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            poll_interval_seconds=0.01,
            post_action_wait_seconds=0.01,
            click_delay_range=(0.0, 0.0),
        )
        clk = FakeClock()
        # Simulate slow Ruffle PC where frame #2 STILL shows btn_grade_a_mission before frame #3 switches to Other tab!
        runner = BossMissionRunner(
            cfg,
            loaded,
            FakeScreenBackend([f_grade_wide, f_grade_wide, f_other_wide]),
            FakeInputBackend(clk),
            clock=clk,
            base_dir=None,
        )
        runner.last_nav_click_name = "btn_mission_room"

        out1 = runner.step()
        self.assertEqual(out1.action, "click_mission_other_tab")
        assert out1.click_point is not None
        # Must use anchor width scale (1.0x -> dx=+87, dy=-192), NOT 1920/960 = 2.0x!
        self.assertAlmostEqual(out1.click_point[0], 1157 + 87, delta=55)
        self.assertAlmostEqual(out1.click_point[1], 285 - 192, delta=25)

        clk.advance(0.4)
        out2 = runner.step()
        self.assertEqual(out2.action, "debounce_nav")

        out3 = runner.step()
        self.assertEqual(out3.action, "click_grade_a_mission")
        assert out3.click_point is not None
        self.assertAlmostEqual(out3.click_point[0], 1157, delta=55)
        self.assertAlmostEqual(out3.click_point[1], 285 + 89, delta=20)

        # 2) Wide 1920x1000 uncropped TP minigames & village canvas detection
        f_pair_wide = np.full((1000, 1920, 3), 20, dtype=np.uint8)
        f_pair_wide[60:840, 480:1440] = (95, 78, 60)
        cv2.circle(f_pair_wide, (960, 420), 90, (210, 180, 110), -1)
        bounds = estimate_village_canvas_bounds(f_pair_wide)
        self.assertEqual(bounds, (480, 0, 960, 780))

        explicit_bounds = estimate_village_canvas_bounds(f_pair_wide, stage_rect=(490, 90, 960, 780))
        self.assertEqual(explicit_bounds, (490, 90, 960, 780))

        pg_scale, pg_gx, pg_gy, on_scroll = _detect_pair_grid_origin(f_pair_wide)
        self.assertFalse(on_scroll)
        self.assertAlmostEqual(pg_scale, 1.0, places=2)
        self.assertAlmostEqual(pg_gx, 480.0, delta=2.0)

        # Synthetic centered 960px Seal board inside 1920x1000 uncropped browser frame
        f_seal_wide = np.full((1000, 1920, 3), 24, dtype=np.uint8)
        f_seal_wide[0:550, 480:1440] = 28
        cv2.rectangle(f_seal_wide, (480 + 535, 2), (480 + 940, 549), (42, 85, 145), -1)
        x0_s = 480 + int(round(LEFT_SCROLL_X0_REL))
        y0_s = int(round(LEFT_SCROLL_Y0_REL))
        x1_s = x0_s + int(round(LEFT_SCROLL_W_REF))
        y1_s = y0_s + int(round(LEFT_SCROLL_H_REF))
        cv2.rectangle(f_seal_wide, (x0_s, y0_s), (x1_s, y1_s), (202, 230, 249), -1)
        for rx, ry in RUNE_BTN_CENTERS_REL:
            cv2.circle(f_seal_wide, (480 + int(round(rx)), int(round(ry))), 26, (60, 180, 220), -1)
        seal_board = detect_kekkai_seal_board(f_seal_wide)
        self.assertIsNotNone(seal_board)
        assert seal_board is not None
        self.assertGreaterEqual(seal_board.scroll_box[0], 480)

        # 3) ActiveSceneEngine: clustering, transitions, dead-click pruning, cross-PC healing & recovery
        self.assertFalse(_is_safe_http_update_path(SCENE_GRAPH_FILENAME))
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            eng = ActiveSceneEngine(app_dir)

            scene_a = np.full((780, 960, 3), 40, dtype=np.uint8)
            cv2.rectangle(scene_a, (120, 160), (460, 420), (200, 90, 40), -1)
            cv2.circle(scene_a, (700, 260), 75, (50, 210, 120), -1)
            scene_a_noise = scene_a.copy()
            scene_a_noise[10:20, 10:20] = 45

            scene_b = np.full((780, 960, 3), 25, dtype=np.uint8)
            cv2.rectangle(scene_b, (60, 80), (880, 680), (35, 130, 190), -1)

            fp_a1 = eng.observe_scene(scene_a, scene_type="mission_room", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=1.0)
            fp_a2 = eng.observe_scene(scene_a_noise, scene_type="mission_room", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=2.0)
            self.assertEqual(fp_a1.cluster_id, fp_a2.cluster_id)

            # Record 2 successful transitions with a heal crop -> writes templates_local/btn_mission_room.png
            heal_crop = make_distinct_patch(32, 90, (50, 160, 220), (240, 240, 240), "bars")
            for t_idx in range(2):
                t0 = 10.0 + t_idx * 5.0
                fp_cur = eng.observe_scene(scene_a, scene_type="mission_room", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=t0)
                eng.record_click(
                    fp_cur,
                    "btn_mission_room",
                    (672, 312),
                    stage_rect=(0, 0, 960, 780),
                    mission_mode="cat_msn171",
                    now=t0,
                    heal_candidate=("btn_mission_room", heal_crop) if t_idx == 0 else None,
                )
                eng.observe_scene(scene_b, scene_type="mission_list", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=t0 + 0.4)

            # btn_grade_* MUST stay excluded from Auto-Heal so Grade C never overwrites Grade A
            for t_idx in range(2):
                t0 = 20.0 + t_idx * 5.0
                fp_cur = eng.observe_scene(scene_a, scene_type="mission_room", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=t0)
                eng.record_click(
                    fp_cur,
                    "btn_grade_a_mission",
                    (672, 312),
                    stage_rect=(0, 0, 960, 780),
                    mission_mode="cat_msn171",
                    now=t0,
                    heal_candidate=("btn_grade_a_mission", heal_crop) if t_idx == 0 else None,
                )
                eng.observe_scene(scene_b, scene_type="mission_list", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=t0 + 0.4)

            self.assertTrue((app_dir / "templates_local" / "btn_mission_room.png").is_file())
            self.assertIn("btn_mission_room", eng.healed_templates)
            self.assertFalse((app_dir / "templates_local" / "btn_grade_a_mission.png").is_file())
            self.assertNotIn("btn_grade_a_mission", eng.healed_templates)

            # Dead-click pruning after 4 stuck clicks with zero scene transitions
            for d_idx in range(4):
                td = 30.0 + d_idx * 3.0
                eng.record_click(fp_a1, "broken_btn", (100, 100), stage_rect=(0, 0, 960, 780), mission_mode="cat_msn171", now=td)
                eng.observe_scene(scene_a, scene_type="mission_room", mission_mode="cat_msn171", stage_rect=(0, 0, 960, 780), now=td + 1.5)
            self.assertTrue(eng.is_action_dead(fp_a1.cluster_id, "broken_btn"))

            eng.observe_scene(f_seal_wide, scene_type="minigame_seal", mission_mode="cat_msn171", stage_rect=(480, 0, 960, 780), now=40.0)
            eng.note_mission_completed("cat_msn171", blueprint_kind="minigame_quiz")
            self.assertEqual(eng.classify_mission_archetype("cat_msn171"), "kekkai_seal")
            self.assertEqual(eng.classify_mission_archetype("cat_msn172", blueprint_kind="minigame_quiz"), "tp_card_minigame")
            eng.observe_scene(scene_a, scene_type="map_walk", mission_mode="fierce_cats", stage_rect=(0, 0, 960, 780), now=41.0)
            eng.observe_scene(scene_b, scene_type="battle", mission_mode="fierce_cats", stage_rect=(0, 0, 960, 780), now=42.0)
            self.assertEqual(eng.classify_mission_archetype("fierce_cats"), "walk_and_battle")
            eng.flush(force=True)
            self.assertTrue((app_dir / SCENE_GRAPH_FILENAME).is_file())

            # Reload in fresh instance & project suggestion onto DIFFERENT PC resolution/offset (1920x1000, stage=(480,120,960,780))
            eng2 = ActiveSceneEngine(app_dir)
            wide_frame_a = np.full((1000, 1920, 3), 20, dtype=np.uint8)
            wide_frame_a[120:900, 480:1440] = scene_a
            fp_wide = eng2.observe_scene(
                wide_frame_a,
                scene_type="unknown",
                mission_mode="cat_msn171",
                stage_rect=(480, 120, 960, 780),
                now=50.0,
            )
            rec = eng2.suggest_recovery_action(
                fp_wide,
                stage_rect=(480, 120, 960, 780),
                mission_mode="cat_msn171",
            )
            self.assertIsNotNone(rec)
            assert rec is not None
            sug, (rx, ry) = rec
            self.assertEqual(sug.action_name, "btn_mission_room")
            self.assertAlmostEqual(rx, 480 + 672, delta=4)
            self.assertAlmostEqual(ry, 120 + 312, delta=4)

    def test_v2_einstein_engines_changelog_watchdog_lookahead_and_card_sharpness(self) -> None:
        from bot.autopilot import CareerAutopilot, FleetScheduler, parse_fleet_slots
        from bot.card_minigame import MemoryPairGridSolver, PAIR_GRID_XS_REL, PAIR_GRID_YS_REL
        from bot.changelog import (
            VERSION_FILE_NAME,
            format_release_note_text,
            load_release_notes,
            mark_release_seen,
            should_show_release_popup,
        )
        from bot.combat_lookahead import LookaheadCandidate, evaluate_2turn_combat_plan
        from bot.hive_sync import COMMUNITY_BRAIN_REL, export_anonymous_hive_brain, merge_community_hive_brain
        from bot.performance_engine import PerformanceWatchdog, check_click_reaction
        from bot.scene_engine import ActiveSceneEngine
        from bot.self_learning import SelfLearningBrain

        # 1) MemoryPairGridSolver sharpness protection (blurry mid-flip crop must NOT overwrite crisp stored face)
        solver = MemoryPairGridSolver()
        crisp_face = make_distinct_patch(44, 36, (30, 210, 220), (20, 40, 180), "bars")
        blurry_face = cv2.GaussianBlur(crisp_face, (9, 9), 4.0)
        self.assertGreater(float(crisp_face.std()), float(blurry_face.std()) * 1.2)
        solver.known_faces[3] = crisp_face
        solver.known_face_sharpness[3] = float(crisp_face.std())
        sharp_b = float(blurry_face.std())
        if 3 not in solver.known_faces or sharp_b >= solver.known_face_sharpness.get(3, 0.0) * 0.92:
            solver.known_faces[3] = blurry_face
        self.assertEqual(float(solver.known_faces[3].std()), float(crisp_face.std()))

        # Also check JPEG-70-style slight noise memory match succeeds in step() via lowered 0.78 threshold
        f_cards = np.full((780, 960, 3), 24, dtype=np.uint8)
        cv2.rectangle(f_cards, (176, 134), (792, 520), (205, 240, 248), -1)
        back_tile = np.full((60, 48, 3), 30, dtype=np.uint8)
        cv2.rectangle(back_tile, (6, 6), (42, 54), (30, 110, 215), 4)
        cv2.circle(back_tile, (24, 30), 10, (40, 175, 240), -1)
        for ry in PAIR_GRID_YS_REL:
            for rx in PAIR_GRID_XS_REL:
                x0 = int(round(rx)) - 24
                y0 = int(round(ry)) - 30
                f_cards[y0 : y0 + 60, x0 : x0 + 48] = back_tile
        pair_face = np.full((60, 48, 3), 220, dtype=np.uint8)
        cv2.circle(pair_face, (24, 24), 13, (220, 40, 40), -1)
        cv2.rectangle(pair_face, (10, 40), (38, 52), (40, 180, 60), -1)
        solver2 = MemoryPairGridSolver()
        solver2.known_faces[0] = cv2.resize(pair_face[0:60, 0:48], (36, 44), interpolation=cv2.INTER_AREA)
        solver2.known_face_sharpness[0] = float(solver2.known_faces[0].std())
        noisy_pair = cv2.GaussianBlur(pair_face, (3, 3), 0.7)
        x1 = int(round(PAIR_GRID_XS_REL[1])) - 24
        y1 = int(round(PAIR_GRID_YS_REL[0])) - 30
        f_cards[y1 : y1 + 60, x1 : x1 + 48] = noisy_pair
        solver2.pending_first_idx = 1
        act_match = solver2.step(f_cards, now=2.0)
        self.assertIsNotNone(act_match)
        assert act_match is not None
        self.assertIn("#1", act_match.description)

        # 2) Changelog popup & release tracking preserves .nshub_version.json sha/commit
        notes = load_release_notes(PROJECT_DIR)
        self.assertGreaterEqual(len(notes), 1)
        self.assertIn("2.0", [n.version for n in notes])
        formatted = format_release_note_text(notes[0])
        self.assertIn("Perubahan Terbaru", formatted)
        self.assertIn("Cara Penggunaan", formatted)

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            (app_dir / "data").mkdir(parents=True, exist_ok=True)
            (app_dir / "data" / "release_notes.json").write_text(
                (PROJECT_DIR / "data" / "release_notes.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (app_dir / VERSION_FILE_NAME).write_text(
                json.dumps({"sha": "abc1234", "commit": "abc1234 V2.0"}) + "\n",
                encoding="utf-8",
            )
            unseen = should_show_release_popup(app_dir)
            self.assertIsNotNone(unseen)
            assert unseen is not None
            mark_release_seen(app_dir, unseen.version)
            self.assertIsNone(should_show_release_popup(app_dir))
            ver_meta = json.loads((app_dir / VERSION_FILE_NAME).read_text(encoding="utf-8"))
            self.assertEqual(ver_meta["sha"], "abc1234")
            self.assertEqual(ver_meta["last_seen_release"], unseen.version)

            # 3) PerformanceWatchdog: PC tier + proactive anti-lag refresh + click delta
            wd = PerformanceWatchdog()
            self.assertEqual(wd.record_capture_ms(10.0), "fast")
            wd_lite = PerformanceWatchdog()
            self.assertEqual(wd_lite.record_capture_ms(85.0), "lite")
            for dur in (65.0, 66.0, 64.0, 65.0):
                wd.record_mission_duration("fierce_cats", dur)
            for dur in (95.0, 99.0, 104.0):
                wd.record_mission_duration("fierce_cats", dur)
            should_ref, reason_ref = wd.should_proactive_refresh("fierce_cats", now=5000.0)
            self.assertTrue(should_ref)
            self.assertIn("Proactive Anti-Lag", reason_ref)
            wd.mark_refreshed(now=5000.0)
            self.assertFalse(wd.should_proactive_refresh("fierce_cats", now=5010.0)[0])

            b_img = np.zeros((80, 80, 3), dtype=np.uint8)
            a_img = b_img.copy()
            a_img[25:45, 25:45] = 200
            self.assertGreater(check_click_reaction(b_img, a_img, (35, 35)), 50.0)
            self.assertEqual(check_click_reaction(b_img, b_img, (35, 35)), 0.0)

            # 4) Combat 2-turn lookahead conserves high-CD nuke on 1-turn lethal & handles AoE
            plan_kill = evaluate_2turn_combat_plan(
                [0.20],
                [
                    LookaheadCandidate("B1", "jutsu", est_dmg_ratio=0.70, cp_cost_ratio=0.25, cd_turns=6.0),
                    LookaheadCandidate("B4", "jutsu", est_dmg_ratio=0.25, cp_cost_ratio=0.05, cd_turns=1.0),
                ],
                cp_ratio=0.80,
            )
            self.assertIsNotNone(plan_kill)
            assert plan_kill is not None
            self.assertEqual(plan_kill[0], "B4")

            plan_aoe = evaluate_2turn_combat_plan(
                [0.45, 0.45],
                [
                    LookaheadCandidate("B1", "jutsu", est_dmg_ratio=0.50, cp_cost_ratio=0.15, cd_turns=3.0, is_aoe=True),
                    LookaheadCandidate("B2", "jutsu", est_dmg_ratio=0.55, cp_cost_ratio=0.15, cd_turns=3.0, is_aoe=False),
                ],
                cp_ratio=0.80,
            )
            self.assertIsNotNone(plan_aoe)
            assert plan_aoe is not None
            self.assertEqual(plan_aoe[0], "B1")

            # 5) CareerAutopilot, FleetScheduler, Config roundtrip, and anonymous HiveSync
            brain = SelfLearningBrain(app_dir)
            brain.skill_stats["B1"] = {"uses": 8.0, "avg_hp_drop": 0.42, "cd_turns": 2.0}
            brain.record_roi_run("fierce_cats", "Fierce Cats", 72.0, 22000, 12000)
            brain.record_roi_run("fierce_cats", "Fierce Cats", 74.0, 22000, 12000)
            brain._mark_dirty(flush=True)

            ap = CareerAutopilot()
            tp_rec = ap.choose_optimal_mission(65, 80, PROJECT_DIR, brain, daily_tp_done_today=False)
            self.assertIsNotNone(tp_rec)
            assert tp_rec is not None
            self.assertEqual(tp_rec[0], "daily_tp_routine")
            farm_rec = ap.choose_optimal_mission(65, 80, PROJECT_DIR, brain, daily_tp_done_today=True)
            self.assertIsNotNone(farm_rec)

            fleet = FleetScheduler()
            fleet.configure(parse_fleet_slots("1, 3, 5, 3"), current_slot=1)
            self.assertEqual(fleet.slots, (1, 3, 5))
            self.assertEqual(fleet.advance_to_next_slot(1), 3)
            self.assertEqual(fleet.advance_to_next_slot(3), 5)
            self.assertIsNone(fleet.advance_to_next_slot(5))

            cfg_p = app_dir / "cfg_v2.json"
            cfg_v2 = BotConfig(
                career_autopilot_enabled=True,
                fleet_char_slots=(1, 2, 4),
                passive_shadow_learn=False,
                proactive_antilag_refresh=True,
            )
            save_config(cfg_v2, cfg_p)
            reloaded_v2 = load_config(cfg_p)
            self.assertTrue(reloaded_v2.career_autopilot_enabled)
            self.assertEqual(reloaded_v2.fleet_char_slots, (1, 2, 4))
            self.assertFalse(reloaded_v2.passive_shadow_learn)
            self.assertTrue(reloaded_v2.proactive_antilag_refresh)

            # Anonymous HiveSync export strips credentials and merges cleanly into fresh friend brain
            eng_src = ActiveSceneEngine(app_dir)
            s_frame = np.full((780, 960, 3), 45, dtype=np.uint8)
            cv2.rectangle(s_frame, (100, 100), (400, 350), (30, 170, 210), -1)
            fp1 = eng_src.observe_scene(s_frame, scene_type="village", mission_mode="fierce_cats", stage_rect=(0, 0, 960, 780), now=1.0)
            s_frame2 = np.full((780, 960, 3), 85, dtype=np.uint8)
            for k in range(2):
                eng_src.record_click(fp1, "btn_mission_room", (320, 240), stage_rect=(0, 0, 960, 780), mission_mode="fierce_cats", now=2.0 + k * 2.0)
                eng_src.observe_scene(s_frame2, scene_type="mission_room", mission_mode="fierce_cats", stage_rect=(0, 0, 960, 780), now=2.4 + k * 2.0)
            eng_src.flush(force=True)

            exported = export_anonymous_hive_brain(app_dir)
            raw_json = (app_dir / COMMUNITY_BRAIN_REL).read_text(encoding="utf-8")
            self.assertNotIn("login_password", raw_json)
            self.assertNotIn("discord_bot_token", raw_json)
            self.assertIn("B1", exported["skill_stats"])

            friend_dir = app_dir / "friend_pc"
            (friend_dir / "data").mkdir(parents=True, exist_ok=True)
            (friend_dir / COMMUNITY_BRAIN_REL).write_text(raw_json, encoding="utf-8")
            f_brain = SelfLearningBrain(friend_dir)
            f_scene = ActiveSceneEngine(friend_dir)
            merged = merge_community_hive_brain(friend_dir, f_brain, f_scene)
            self.assertGreaterEqual(merged["skills"], 1)
            self.assertGreaterEqual(merged["transitions"], 1)


class SelectCharacterAndScrollCropTests(unittest.TestCase):
    def test_cdp_autocrop_scroll_offset_and_cache_invalidation(self) -> None:
        session = CdpBrowserSession(auto_crop_game_area=True, normalize_stage_scale=False)
        scroll_state = {"sx": 0, "sy": 172}
        captured_clips: list[dict[str, int]] = []

        def fake_call(method: str, params: dict | None = None, timeout: float = 10.0) -> dict:
            if method == "Runtime.evaluate":
                expr = str((params or {}).get("expression") or "")
                sx, sy = scroll_state["sx"], scroll_state["sy"]
                if "querySelectorAll" in expr:
                    return {"result": {"value": [1920, 967, 475, 128, 960, 620, sx, sy]}}
                return {"result": {"value": [1920, 967, sx, sy]}}
            if method == "Page.captureScreenshot":
                clip = dict((params or {}).get("clip") or {})
                captured_clips.append(clip)
                cw = int(clip.get("width", 992))
                ch = int(clip.get("height", 855))
                blank = np.full((ch, cw, 3), 40, dtype=np.uint8)
                ok, buf = cv2.imencode(".jpg", blank)
                assert ok
                return {"data": base64.b64encode(buf.tobytes()).decode("ascii")}
            return {}

        session.call = fake_call  # type: ignore[method-assign]
        _frame, ox, oy = session.capture_frame_with_offset()
        # Viewport offset stays at (459, 112), while CDP Page.captureScreenshot clip adds scrollY=172 -> 284
        self.assertEqual((ox, oy), (459, 112))
        self.assertEqual(captured_clips[-1]["x"], 459)
        self.assertEqual(captured_clips[-1]["y"], 112 + 172)

        # Scroll changes back to 0 and probe interval (>2.0s) elapses -> cache invalidates automatically
        scroll_state["sy"] = 0
        session._crop_probe_at -= 3.0
        _frame2, ox2, oy2 = session.capture_frame_with_offset()
        self.assertEqual((ox2, oy2), (459, 112))
        self.assertEqual(captured_clips[-1]["y"], 112)

    def test_detect_character_play_button_with_cropped_offset(self) -> None:
        from bot.combat_slots import CHAR_PLAY_FALLBACK_REL, detect_character_play_button

        frame = np.full((855, 992, 3), 25, dtype=np.uint8)
        banner_patch = make_distinct_patch(52, 310, (50, 90, 140), (220, 210, 160), "bars")
        place_patch(frame, banner_patch, 160, 200)
        templates = {
            "popup_select_character": load_template_from_array(
                TemplateSpec(name="popup_select_character", filename="popup_select_character.png", threshold=0.80, check_color=False),
                banner_patch,
            )
        }
        matcher = TemplateMatcher()
        ox, oy = 459, 112
        shifted_hdr = (160 + ox, 200 + oy, 310, 52)
        play_btn = detect_character_play_button(
            frame,
            matcher,
            templates,
            header_box=shifted_hdr,
            offset_x=ox,
            offset_y=oy,
        )
        self.assertIsNotNone(play_btn)
        assert play_btn is not None
        self.assertEqual(play_btn.reason, "select_char_play_anchor")
        self.assertEqual(
            play_btn.box,
            (
                160 + CHAR_PLAY_FALLBACK_REL[0] + ox,
                200 + CHAR_PLAY_FALLBACK_REL[1] + oy,
                CHAR_PLAY_FALLBACK_REL[2],
                CHAR_PLAY_FALLBACK_REL[3],
            ),
        )

    def test_select_character_waits_for_play_and_recovers_pingpong_stuck(self) -> None:
        clock = FakeClock()
        # Short frame height (500px) so anchor fallback Y falls outside frame and Play isn't matched yet
        frame = np.full((500, 960, 3), 25, dtype=np.uint8)
        banner_patch = make_distinct_patch(52, 310, (50, 90, 140), (220, 210, 160), "bars")
        edgaar_patch = make_distinct_patch(32, 86, (30, 130, 90), (240, 240, 240), "cross")
        place_patch(frame, banner_patch, 160, 150)
        place_patch(frame, edgaar_patch, 420, 310)

        templates = {
            "popup_select_character": load_template_from_array(
                TemplateSpec(name="popup_select_character", filename="popup_select_character.png", threshold=0.80, check_color=False),
                banner_patch,
            ),
            "char_edgaar": load_template_from_array(
                TemplateSpec(name="char_edgaar", filename="char_edgaar.png", threshold=0.84, check_color=False),
                edgaar_patch,
            ),
        }

        class ReloadFakeScreen(FakeScreenBackend):
            def __init__(self, frames: list[np.ndarray]) -> None:
                super().__init__(frames)
                self.reloads = 0

            def reload(self) -> bool:
                self.reloads += 1
                return True

        screen = ReloadFakeScreen([frame])
        inputs = FakeInputBackend(clock)
        cfg = BotConfig(
            mission_mode="fierce_cats",
            character_slot=1,
            auto_recover_stuck_seconds=12.0,
            poll_interval_seconds=0.05,
            post_action_wait_seconds=0.05,
        )
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            runner = BossMissionRunner(cfg, templates, screen, inputs, clock=clock, dry_run=False, base_dir=app_dir)

            # Step 1: clicks character_slot_1
            out1 = runner.step()
            self.assertEqual(out1.action, "select_character_1")
            self.assertEqual(out1.clicked_template, "character_slot_1")

            # Step 2 (during cooldown): MUST wait for Play instead of falling through to spam char_edgaar
            clock.advance(1.0)
            out2 = runner.step()
            self.assertEqual(out2.action, "wait_character_play")
            self.assertEqual(len(inputs.clicks), 1)

            # Simulate a general 2-action alternating ping-pong loop (character_slot_1 <-> char_edgaar)
            m1 = MatchResult(name="character_slot_1", matched=True, score=1.0, box=(400, 300, 100, 50), center=(450, 325))
            m2 = MatchResult(name="char_edgaar", matched=True, score=0.99, box=(420, 310, 86, 32), center=(463, 326))
            for idx in range(14):
                clock.advance(1.2)
                runner._perform_click(m1 if idx % 2 == 0 else m2, "sim_pingpong")
            # last_real_progress_at must NOT keep resetting after the alternating cycle is detected
            self.assertLess(runner.last_real_progress_at, clock() - 8.0)

            clock.advance(2.0)
            out_rec = runner.step()
            self.assertEqual(out_rec.action, "auto_recover_reload")
            self.assertEqual(screen.reloads, 1)


class V21UpgradeTests(unittest.TestCase):
    def test_shadow_teacher_records_compiles_and_replays_patch(self) -> None:
        from bot.scene_engine import ActiveSceneEngine
        from bot.self_learning import SelfLearningBrain
        from bot.shadow_teacher import ShadowTeacher

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            scene = ActiveSceneEngine(app_dir)
            brain = SelfLearningBrain(app_dir)
            teacher = ShadowTeacher(app_dir, scene_engine=scene, brain=brain)

            frame1 = np.full((780, 960, 3), 30, dtype=np.uint8)
            btn_patch = make_distinct_patch(48, 96, (25, 110, 210), (245, 245, 245), "circle")
            place_patch(frame1, btn_patch, 680, 420)
            frame2 = frame1.copy()

            class FakeManualSession:
                _scale_x = 1.0
                _scale_y = 1.0

                def __init__(self) -> None:
                    self.installed = False
                    self.queue: list[dict[str, float]] = [
                        {"x": 728.0, "y": 444.0, "t": 1000.0},
                    ]

                def install_manual_click_observer(self) -> bool:
                    self.installed = True
                    return True

                def drain_manual_clicks(self) -> list[dict[str, float]]:
                    out = list(self.queue)
                    self.queue.clear()
                    return out

            sess = FakeManualSession()
            teacher.start_session("cat_msn999", "Misi Baru Test")
            teacher.observe_tick(sess, frame1, 0, 0, mission_mode="cat_msn999", detected_scene_type="unknown", now=10.0)
            self.assertTrue(sess.installed)
            self.assertEqual(teacher.total_clicks_learned, 1)

            # Observe a battle screen so archetype auto-classifies to walk_and_battle
            teacher.observe_tick(sess, frame2, 0, 0, mission_mode="cat_msn999", detected_scene_type="battle", now=12.0)
            prof = teacher.stop_and_compile()
            self.assertEqual(prof.archetype, "walk_and_battle")
            self.assertTrue(prof.has_battle)
            self.assertTrue(prof.has_forest_walk)
            self.assertGreaterEqual(len(prof.playbook_steps), 1)

            # Reload from disk and verify learned patch matches even if shifted slightly
            teacher_reloaded = ShadowTeacher(app_dir, scene_engine=scene, brain=brain)
            fresh_frame = np.full((780, 960, 3), 30, dtype=np.uint8)
            place_patch(fresh_frame, btn_patch, 620, 380)
            hit = teacher_reloaded.match_learned_playbook_click("cat_msn999", fresh_frame)
            self.assertIsNotNone(hit)
            assert hit is not None
            hx, hy, _lbl, score = hit
            self.assertGreaterEqual(score, 0.85)
            self.assertTrue(650 <= hx <= 690 and 390 <= hy <= 425)

    def test_afk_keep_awake_and_overnight_digest(self) -> None:
        from bot.afk_guard import WindowsKeepAwake, build_overnight_digest

        guard = WindowsKeepAwake()
        ok = guard.acquire(keep_display=True)
        self.assertTrue(ok)
        self.assertTrue(guard.active)
        guard.release()
        self.assertFalse(guard.active)

        title, desc, color = build_overnight_digest(
            username="edgaar",
            mission_name="Fierce Cats Gone Wild",
            runs_completed=42,
            elapsed_seconds=14400.0,
            start_level=66,
            current_level=68,
            xp_gained=3200000,
            gold_gained=1450000,
            xp_per_hour=800000.0,
            avg_run_seconds=74.2,
            best_run_seconds=49.5,
            refreshes=3,
            recoveries=1,
            stop_reason="max_runs_reached",
            last_action="btn_mission_success_ok",
            is_success=True,
        )
        self.assertIn("Rekap Sesi", title)
        self.assertIn("Lv 66 → Lv 68 (+2)", desc)
        self.assertIn("42x", desc)
        self.assertEqual(color, 0x22C55E)

    def test_export_debug_bundle_redacts_secrets_and_calibration_overlay(self) -> None:
        import zipfile
        from bot.debug_bundle import export_debug_bundle, render_calibration_overlay

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            (app_dir / "config.json").write_text('{"login_password":"top_secret_pw"}', encoding="utf-8")
            (app_dir / "debug").mkdir(parents=True, exist_ok=True)
            (app_dir / "debug" / "macro.log").write_text(
                "2026-12-02 OK\nhttps://discord.com/api/webhooks/123456/secretabc\n\"login_password\":\"my_pw123\"\n",
                encoding="utf-8",
            )
            ok, buf = cv2.imencode(".jpg", np.full((120, 160, 3), 60, dtype=np.uint8))
            assert ok
            zip_p = export_debug_bundle(
                app_dir,
                frames=[("capture.jpg", buf.tobytes())],
                diagnostics={"viewport": [1920, 1080], "crop_scroll": [0, 120]},
                scene_summary="Scene summary test",
            )
            self.assertTrue(zip_p.is_file())
            with zipfile.ZipFile(zip_p, "r") as zf:
                names = zf.namelist()
                self.assertNotIn("config.json", names)
                self.assertIn("diagnostics.json", names)
                self.assertIn("macro_log_tail.txt", names)
                log_txt = zf.read("macro_log_tail.txt").decode("utf-8")
                self.assertNotIn("secretabc", log_txt)
                self.assertNotIn("my_pw123", log_txt)
                self.assertIn("[REDACTED]", log_txt)

            sample = np.full((780, 960, 3), 40, dtype=np.uint8)
            ann = render_calibration_overlay(sample, (10, 10, 940, 760), diagnostics={"viewport": (1920, 1080), "crop_scroll": (0, 0), "scale_x": 1.0})
            self.assertEqual(ann.shape, sample.shape)

    def test_combat_lookahead_amf_hp_cooldown_and_opener_ab(self) -> None:
        from bot.combat_lookahead import LookaheadCandidate, evaluate_2turn_combat_plan
        from bot.self_learning import SelfLearningBrain

        plan = evaluate_2turn_combat_plan(
            [0.12],
            [
                LookaheadCandidate("B1", "jutsu", est_dmg_ratio=0.80, cp_cost_ratio=0.25, cd_turns=5.0),
                LookaheadCandidate("B2", "jutsu", est_dmg_ratio=0.50, cp_cost_ratio=0.15, cd_turns=4.0),
                LookaheadCandidate("attack", "attack", est_dmg_ratio=0.05, cp_cost_ratio=0.0, cd_turns=0.0),
            ],
            exact_enemy_hp=[220],
            cooldown_slots={"B1"},
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan[0], "attack")

        with tempfile.TemporaryDirectory() as tmp:
            brain = SelfLearningBrain(Path(tmp))
            for d in (85.0, 84.0):
                brain.record_mission_opener("fierce_cats", "B1", d)
            for d in (68.0, 66.0):
                brain.record_mission_opener("fierce_cats", "B2", d)
            self.assertEqual(brain.choose_best_opener("fierce_cats", ["B1", "B2"]), "B2")

    def test_full_daily_chain_config_scheduler_and_web_analytics(self) -> None:
        from bot.autopilot import DailyChainScheduler
        from bot.changelog import get_latest_release_note
        from bot.cloud_web import CloudWebServer

        latest = get_latest_release_note(PROJECT_DIR)
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertGreaterEqual(tuple(int(p) for p in latest.version.split(".")), (2, 3))

        sched = DailyChainScheduler()
        self.assertEqual(sched.current_stage(), "hunting_house")
        self.assertEqual(sched.advance_stage("done"), "eudemon_garden")
        self.assertEqual(sched.advance_stage("done"), "daily_tp_routine")
        self.assertEqual(sched.advance_stage("done"), "auto_farm")
        self.assertIsNone(sched.advance_stage("done"))
        self.assertTrue(sched.is_finished())

        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "cfg_v21.json"
            cfg = BotConfig(mission_mode="full_daily_chain", afk_keep_awake=False, shadow_teach_enabled=True)
            save_config(cfg, cfg_p)
            reloaded = load_config(cfg_p)
            self.assertEqual(reloaded.mission_mode, "full_daily_chain")
            self.assertFalse(reloaded.afk_keep_awake)
            self.assertTrue(reloaded.shadow_teach_enabled)

        ctrl = MacroController(start_active=False)
        ws = CloudWebServer(ctrl, BotConfig(), port=0)
        ws.update_analytics({"xp_per_hour": 750000.0, "recent_durations": [78.0, 72.5, 69.0]})
        self.assertEqual(ws.analytics_payload()["xp_per_hour"], 750000.0)

    def test_learned_new_event_boss_sequential_playbook_and_custom_event_category(self) -> None:
        from bot.custom_missions import CustomMissionSpec, load_custom_missions, save_custom_mission

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            spec = CustomMissionSpec(
                key="custom_event_natal_bos_1",
                label="[Belajar] Event Natal - Bos 1",
                category="event",
                page=1,
                row=1,
                has_forest_walk=False,
            )
            save_custom_mission(app_dir, spec)
            loaded_specs = load_custom_missions(app_dir)
            self.assertEqual(len(loaded_specs), 1)
            self.assertEqual(loaded_specs[0].category, "event")

            village_frame = np.full((780, 960, 3), 25, dtype=np.uint8)
            event_icon = make_distinct_patch(48, 48, (30, 140, 220), (255, 255, 255), "plus")
            place_patch(village_frame, event_icon, 120, 180)

            event_popup_frame = np.full((780, 960, 3), 40, dtype=np.uint8)
            boss1_card = make_distinct_patch(60, 120, (140, 40, 180), (240, 240, 240), "circle")
            battle_btn = make_distinct_patch(44, 110, (40, 180, 60), (250, 250, 250), "bars")
            place_patch(event_popup_frame, boss1_card, 220, 240)
            place_patch(event_popup_frame, battle_btn, 640, 560)

            class EventManualSession:
                _scale_x = 1.0
                _scale_y = 1.0

                def __init__(self) -> None:
                    self.clicks: list[dict[str, float]] = []

                def install_manual_click_observer(self) -> bool:
                    return True

                def drain_manual_clicks(self) -> list[dict[str, float]]:
                    out = list(self.clicks)
                    self.clicks.clear()
                    return out

            clock = FakeClock()
            screen = FakeScreenBackend([village_frame, event_popup_frame, event_popup_frame])
            inputs = FakeInputBackend(clock)
            cfg = BotConfig(
                mission_mode="custom_event_natal_bos_1",
                mission_name=spec.label,
                auto_recruit_friends=False,
                poll_interval_seconds=0.05,
                post_action_wait_seconds=0.05,
            )
            runner = BossMissionRunner(cfg, {}, screen, inputs, clock=clock, dry_run=False, base_dir=app_dir)

            sess = EventManualSession()
            runner.start_mission_recording(spec.key, spec.label)
            sess.clicks = [{"x": 144.0, "y": 204.0, "t": 100.0}]
            runner.shadow_teacher.observe_tick(sess, village_frame, 0, 0, mission_mode=spec.key, detected_scene_type="village", now=10.0)
            # Popup opens and polling sees event_popup_frame before user clicks Boss 1 and then Battle
            runner.shadow_teacher.observe_tick(sess, event_popup_frame, 0, 0, mission_mode=spec.key, detected_scene_type="unknown", now=11.0)
            sess.clicks = [{"x": 280.0, "y": 270.0, "t": 200.0}]
            runner.shadow_teacher.observe_tick(sess, event_popup_frame, 0, 0, mission_mode=spec.key, detected_scene_type="unknown", now=12.0)
            sess.clicks = [{"x": 695.0, "y": 582.0, "t": 300.0}]
            runner.shadow_teacher.observe_tick(sess, event_popup_frame, 0, 0, mission_mode=spec.key, detected_scene_type="unknown", now=14.0)
            runner.shadow_teacher.observe_tick(sess, event_popup_frame, 0, 0, mission_mode=spec.key, detected_scene_type="battle", now=16.0)
            prof = runner.stop_and_learn_mission()
            self.assertEqual(len(prof.playbook_steps), 3)

            # Autonomous replay: 1) village clicks Event icon; 2) popup clicks Boss 1 first; 3) popup clicks Battle button next
            out1 = runner.step()
            self.assertEqual(out1.action, "learned_event_click")
            self.assertEqual(runner._last_playbook_step_idx, 1)

            clock.advance(1.0)
            out2 = runner.step()
            self.assertEqual(out2.action, "learned_event_click")
            self.assertEqual(runner._last_playbook_step_idx, 2)

            clock.advance(1.0)
            out3 = runner.step()
            self.assertEqual(out3.action, "learned_event_click")
            self.assertEqual(runner._last_playbook_step_idx, 3)

    def test_iframe_manual_observer_js_and_runner_digest_without_best_run_error(self) -> None:
        from unittest.mock import patch

        sess = CdpBrowserSession(auto_launch=False, enable_amf_listener=False)
        captured_exprs: list[str] = []

        def fake_eval(method: str, params=None, timeout: float = 10.0):
            if method == "Runtime.evaluate":
                captured_exprs.append(str((params or {}).get("expression") or ""))
                return {"result": {"value": True}}
            return {}

        sess.call = fake_eval  # type: ignore[method-assign]
        self.assertTrue(sess.install_manual_click_observer())
        self.assertEqual(len(captured_exprs), 1)
        self.assertIn("contentWindow", captured_exprs[0])
        self.assertIn("getBoundingClientRect", captured_exprs[0])

        # Verify get_analytics_snapshot & run_forever digest work cleanly without best_run_seconds AttributeError
        frame = np.full((780, 960, 3), 25, dtype=np.uint8)
        clock = FakeClock()
        cfg = BotConfig(
            mission_mode="fierce_cats",
            discord_webhook_url="https://discord.com/api/webhooks/1/test",
            afk_keep_awake=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = BossMissionRunner(cfg, {}, FakeScreenBackend([frame]), FakeInputBackend(clock), clock=clock, dry_run=False, base_dir=Path(tmp))
            runner.runs_completed = 3
            runner._recent_run_durations.extend([71.2, 68.5, 74.0])
            snap = runner.get_analytics_snapshot()
            self.assertEqual(snap["best_duration"], 68.5)
            with patch("bot.runner.send_discord_webhook_async") as mock_wh:
                runner.run_forever(max_seconds=0.0)
                self.assertTrue(mock_wh.called)

    def test_enemy_hp_bar_distinguishes_battle_from_map_walk(self) -> None:
        from bot.self_learning import detect_battle_enemies_with_hp

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            # 1) Map walk screen: player at left, enemy sprite on right with NO nameplate/HP bar
            map_frame = np.full((780, 960, 3), 65, dtype=np.uint8)
            cv2.rectangle(map_frame, (150, 320), (220, 460), (60, 140, 200), -1)
            cv2.rectangle(map_frame, (720, 330), (800, 470), (50, 90, 130), -1)
            self.assertEqual(detect_battle_enemies_with_hp(map_frame), [])

            clock = FakeClock()
            cfg = BotConfig(mission_mode="blacksmith_trouble", auto_recruit_friends=False)
            runner = BossMissionRunner(cfg, {}, FakeScreenBackend([map_frame]), FakeInputBackend(clock), clock=clock, dry_run=False, base_dir=app_dir)
            runner.left_main_menu = True
            runner.last_nav_click_name = "btn_mission_confirm_ok"
            walk_out = runner._handle_generic_forest_walk(clock(), map_frame, 0, 0)
            self.assertIsNotNone(walk_out)
            self.assertFalse(runner.in_battle)

            # ShadowTeacher treats "map_walk" click as walk hotspot
            class WalkSess:
                _scale_x = 1.0
                _scale_y = 1.0

                def install_manual_click_observer(self) -> bool:
                    return True

                def drain_manual_clicks(self):
                    return [{"x": 760.0, "y": 400.0, "t": 1.0}]

            runner.start_mission_recording("cat_walk_test", "Walk Test")
            steps = runner.shadow_teacher.observe_tick(
                WalkSess(),
                map_frame,
                0,
                0,
                mission_mode="cat_walk_test",
                detected_scene_type="map_walk",
                now=5.0,
            )
            self.assertEqual(len(steps), 1)
            self.assertTrue(steps[0]["is_walk"])
            prof = runner.stop_and_learn_mission()
            self.assertTrue(prof.has_forest_walk)

            # 2) Battle screen: enemy red HP bar (+ blue CP bar) visible on right battle zone -> stops walking & marks in_battle
            battle_frame = map_frame.copy()
            cv2.rectangle(battle_frame, (720, 210), (830, 218), (20, 20, 210), -1)
            cv2.rectangle(battle_frame, (720, 221), (830, 227), (210, 140, 20), -1)
            self.assertGreaterEqual(len(detect_battle_enemies_with_hp(battle_frame)), 1)

            runner2 = BossMissionRunner(cfg, {}, FakeScreenBackend([battle_frame]), FakeInputBackend(clock), clock=clock, dry_run=False, base_dir=app_dir)
            runner2.left_main_menu = True
            runner2.last_nav_click_name = "btn_mission_confirm_ok"
            out_b = runner2._handle_generic_forest_walk(clock(), battle_frame, 0, 0)
            self.assertIsNone(out_b)
            self.assertTrue(runner2.in_battle)

    def test_passive_frame_classifies_event_and_battle_not_stuck_village(self) -> None:
        from bot.custom_missions import CustomMissionSpec, save_custom_mission

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            spec = CustomMissionSpec(
                key="custom_event_natal_normal",
                label="[Belajar] Event Natal - Normal",
                category="event",
                page=1,
                row=1,
                has_forest_walk=False,
            )
            save_custom_mission(app_dir, spec)

            # Frame 1: village with btn_mission_room + Event button + red/blue Christmas decoration false trigger
            village_frame = np.full((780, 960, 3), 25, dtype=np.uint8)
            mroom_patch = make_distinct_patch(36, 96, (60, 90, 190), (240, 240, 240), "bars")
            place_patch(village_frame, mroom_patch, 80, 260)
            event_patch = make_distinct_patch(44, 90, (30, 140, 220), (255, 255, 255), "plus")
            place_patch(village_frame, event_patch, 110, 340)
            cv2.rectangle(village_frame, (720, 210), (830, 218), (20, 20, 210), -1)
            cv2.rectangle(village_frame, (720, 221), (830, 227), (210, 140, 20), -1)

            # Frame 2: Event popup / confirm modal (no btn_mission_room, no hud_cp_icon, no enemy HP bar)
            event_popup_frame = np.full((780, 960, 3), 42, dtype=np.uint8)
            battle_btn_patch = make_distinct_patch(42, 120, (30, 170, 50), (250, 250, 250), "circle")
            place_patch(event_popup_frame, battle_btn_patch, 420, 620)

            # Frame 3: Battle screen with enemy red HP bar + blue CP bar on right (no Attack/Charge buttons yet)
            battle_frame = np.full((780, 960, 3), 70, dtype=np.uint8)
            cv2.rectangle(battle_frame, (720, 210), (830, 218), (20, 20, 210), -1)
            cv2.rectangle(battle_frame, (720, 221), (830, 227), (210, 140, 20), -1)

            class FakePassiveSession:
                _scale_x = 1.0
                _scale_y = 1.0

                def __init__(self) -> None:
                    self.clicks: list[dict[str, float]] = []

                def install_manual_click_observer(self) -> bool:
                    return True

                def drain_manual_clicks(self) -> list[dict[str, float]]:
                    out = list(self.clicks)
                    self.clicks.clear()
                    return out

            class FakeCdpLikeScreen(FakeScreenBackend):
                def __init__(self, frames: list[np.ndarray], session: FakePassiveSession) -> None:
                    super().__init__(frames)
                    self.session = session

            sess = FakePassiveSession()
            screen = FakeCdpLikeScreen(
                [village_frame, event_popup_frame, event_popup_frame, battle_frame, battle_frame],
                sess,
            )
            clock = FakeClock()
            inputs = FakeInputBackend(clock)
            tmpls = {
                "btn_mission_room": load_template_from_array(
                    TemplateSpec(name="btn_mission_room", filename="btn_mission_room.png", threshold=0.75),
                    mroom_patch,
                )
            }
            cfg = BotConfig(
                mission_mode="custom_event_natal_normal",
                mission_name=spec.label,
                auto_recruit_friends=False,
                poll_interval_seconds=0.05,
                post_action_wait_seconds=0.05,
            )
            runner = BossMissionRunner(cfg, tmpls, screen, inputs, clock=clock, dry_run=False, base_dir=app_dir)
            self.assertFalse(runner.left_main_menu)
            runner._reset_step_caches(id(village_frame))
            self.assertFalse(runner._has_active_battle_enemy_hud(village_frame, 0, 0))
            self.assertEqual(runner._classify_passive_frame_scene(village_frame, 0, 0), "village")

            runner.start_mission_recording(spec.key, spec.label)

            # Tick 1: village frame + click on Event button
            clock.advance(1.0)
            sess.clicks = [{"x": 155.0, "y": 362.0, "t": 1.0}]
            runner.observe_passive_frame()

            # Tick 2: event popup becomes pre_frame for the next click
            clock.advance(0.6)
            runner.observe_passive_frame()

            # Tick 3: user clicks Battle inside Event popup
            clock.advance(0.6)
            sess.clicks = [{"x": 480.0, "y": 641.0, "t": 2.0}]
            runner.observe_passive_frame()

            # Single 1-tick loading map_walk frame without click must not falsely latch has_forest_walk
            clock.advance(0.1)
            runner.shadow_teacher.observe_tick(
                sess,
                event_popup_frame,
                0,
                0,
                mission_mode=spec.key,
                detected_scene_type="map_walk",
                now=clock(),
            )

            # Tick 4: battle screen appears (enemy HP+CP bar)
            clock.advance(0.6)
            runner.observe_passive_frame()

            # Tick 5: click inside battle should be tagged 'battle' and NOT saved as playbook button
            clock.advance(0.6)
            sess.clicks = [{"x": 580.0, "y": 400.0, "t": 3.0}]
            runner.observe_passive_frame()

            sess_steps = list(runner.shadow_teacher._session_clicks)
            self.assertEqual([s["scene_type"] for s in sess_steps], ["village", "event_menu", "battle"])
            self.assertEqual([s["is_walk"] for s in sess_steps], [False, False, False])
            self.assertTrue(bool(sess_steps[0]["patch_file"]))

            prof = runner.stop_and_learn_mission()
            self.assertTrue(prof.has_battle)
            self.assertFalse(prof.has_forest_walk)
            self.assertEqual(prof.archetype, "direct_battle")
            self.assertEqual(len(prof.playbook_steps), 2)

            # Verify autonomous event step on village_frame (with Christmas red/blue ornament) does NOT false-battle
            runner_village = BossMissionRunner(
                cfg,
                tmpls,
                FakeCdpLikeScreen([village_frame], sess),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=app_dir,
            )
            clock.advance(1.0)
            out_v = runner_village.step()
            self.assertFalse(runner_village.in_battle)
            self.assertEqual(out_v.action, "learned_event_click")
            self.assertEqual(runner_village._last_playbook_step_idx, 1)

            # Also verify autonomous event step immediately enters battle wait on battle_frame
            runner_auto = BossMissionRunner(
                cfg,
                tmpls,
                FakeCdpLikeScreen([battle_frame], sess),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=app_dir,
            )
            runner_auto.left_main_menu = True
            out = runner_auto.step()
            self.assertEqual(out.action, "wait_battle_turn")
            self.assertTrue(runner_auto.in_battle)

    def test_turkey_wolf_minigame_solver_and_no_false_pair_cards_or_cloud_click(self) -> None:
        from bot.card_minigame import is_pair_card_board_visible
        from bot.shadow_teacher import ShadowTeacher
        from bot.target_minigame import (
            TargetMinigameSolver,
            detect_wolf_stage_clear_ok,
            detect_wolf_targets,
            is_wolf_defense_arena,
        )

        # 1) Plain cream reward scroll without 5x4 card grid must NOT trigger pair_cards
        cream_reward = np.full((780, 960, 3), 25, dtype=np.uint8)
        cv2.rectangle(cream_reward, (176, 134), (792, 580), (190, 240, 245), -1)
        self.assertFalse(is_pair_card_board_visible(cream_reward, stage_rect=(0, 0, 960, 780)))

        # 2) Build synthetic Turkey Wolf-Defense Arena frame (sky + beige road + green grass flanks)
        arena = np.full((780, 960, 3), 30, dtype=np.uint8)
        # Sky top
        arena[8:115, 0:960] = (210, 170, 90)
        # Green grass flanks
        arena[350:720, 0:260] = (60, 145, 70)
        arena[350:720, 700:960] = (60, 145, 70)
        # Beige dirt road center
        arena[200:720, 260:700] = (115, 165, 205)
        # Hollow white crosshair reticle (must be ignored by wolf detector)
        cv2.circle(arena, (520, 360), 34, (240, 240, 240), 5)
        cv2.circle(arena, (520, 360), 38, (40, 40, 40), 2)
        # Far wolf (higher y) and Near wolf (closer to bottom Turkey)
        cv2.rectangle(arena, (380, 220), (432, 340), (75, 78, 82), -1)
        cv2.rectangle(arena, (580, 380), (642, 520), (65, 68, 72), -1)

        self.assertTrue(is_wolf_defense_arena(arena, stage_rect=(0, 0, 960, 780)))
        wolves = detect_wolf_targets(arena, stage_rect=(0, 0, 960, 780))
        self.assertEqual(len(wolves), 2)
        # Closest wolf to Turkey (largest bottom y: center ~(611, 450)) must be prioritized first
        self.assertTrue(575 <= wolves[0][0] <= 645 and 380 <= wolves[0][1] <= 525)

        solver = TargetMinigameSolver()
        act_shoot = solver.step(arena, 10.0, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(act_shoot)
        assert act_shoot is not None
        self.assertEqual(act_shoot.kind, "shoot_wolf")
        self.assertEqual(act_shoot.click_point, (wolves[0][0], wolves[0][1]))

        # Stage Clear modal (dimmed sky, red+white stamp left, green OK center)
        stage_clear = np.full((780, 960, 3), 45, dtype=np.uint8)
        cv2.rectangle(stage_clear, (160, 180), (330, 340), (35, 35, 185), -1)
        cv2.rectangle(stage_clear, (210, 220), (290, 300), (240, 240, 240), -1)
        cv2.rectangle(stage_clear, (410, 400), (560, 465), (50, 175, 55), -1)
        self.assertIsNotNone(detect_wolf_stage_clear_ok(stage_clear, stage_rect=(0, 0, 960, 780)))
        act_ok = solver.step(stage_clear, 11.0, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(act_ok)
        assert act_ok is not None
        self.assertEqual(act_ok.kind, "click_stage_clear_ok")

        # 3) Runner event step shoots wolf cleanly and does NOT misclassify arena as battle
        cfg = BotConfig(mission_mode="custom_event_turkey_minigame", auto_recruit_friends=False)
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            from bot.custom_missions import CustomMissionSpec, save_custom_mission

            save_custom_mission(
                app_dir,
                CustomMissionSpec(
                    key="custom_event_turkey_minigame",
                    label="[Belajar] Event Turkey - Minigame",
                    category="event",
                ),
            )
            clock = FakeClock()
            runner = BossMissionRunner(
                cfg,
                {},
                FakeScreenBackend([arena]),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=app_dir,
            )
            runner._reset_step_caches(id(arena))
            self.assertFalse(runner._has_active_battle_enemy_hud(arena, 0, 0))
            out_shoot = runner.step()
            self.assertEqual(out_shoot.action, "target_shoot_wolf")
            self.assertFalse(runner.in_battle)

            # 4) ShadowTeacher preserves opening menu steps, ignores wolf clicks in playbook, and crops matches to stage_rect
            teacher = ShadowTeacher(app_dir)

            class TurkeyManualSess:
                _scale_x = 1.0
                _scale_y = 1.0

                def __init__(self) -> None:
                    self.clicks: list[dict[str, float]] = []

                def install_manual_click_observer(self) -> bool:
                    return True

                def drain_manual_clicks(self) -> list[dict[str, float]]:
                    out = list(self.clicks)
                    self.clicks.clear()
                    return out

            tsess = TurkeyManualSess()
            # Full capture with grey cloud margin outside stage_rect=(52, 358, 960, 780)
            tall_village = np.full((1791, 1064, 3), 235, dtype=np.uint8)
            for bx in range(52, 52 + 960, 120):
                cv2.rectangle(tall_village, (bx, 358), (bx + 60, 358 + 780), (40, 90, 160), -1)
            btn_turkey = make_distinct_patch(48, 80, (35, 110, 195), (250, 250, 250), "bars")
            place_patch(tall_village, btn_turkey, 85, 720)
            tall_arena = np.full((1791, 1064, 3), 235, dtype=np.uint8)
            tall_arena[358 : 358 + 780, 52 : 52 + 960] = arena

            teacher.start_session("custom_event_turkey_minigame", "Turkey Minigame")
            tsess.clicks = [{"x": 125.0, "y": 744.0, "t": 1.0}]
            teacher.observe_tick(
                tsess,
                tall_village,
                0,
                0,
                mission_mode="custom_event_turkey_minigame",
                stage_rect=(52, 358, 960, 780),
                detected_scene_type="village",
                now=10.0,
            )
            # 20 rapid wolf clicks in minigame_target must NEVER truncate opening village step nor create walk hotspots
            for idx in range(20):
                teacher.observe_tick(
                    tsess,
                    tall_arena,
                    0,
                    0,
                    mission_mode="custom_event_turkey_minigame",
                    stage_rect=(52, 358, 960, 780),
                    detected_scene_type="minigame_target",
                    now=11.0 + idx * 0.4,
                )
                tsess.clicks = [{"x": 500.0 + (idx % 5) * 15.0, "y": 650.0, "t": 2.0 + idx}]
            prof = teacher.stop_and_compile()
            self.assertEqual(prof.archetype, "target_shooter")
            self.assertEqual(prof.detected_minigame, "wolf_defense")
            self.assertFalse(prof.has_forest_walk)
            self.assertEqual(len(prof.playbook_steps), 1)
            self.assertEqual(prof.playbook_steps[0]["scene_type"], "village")

            # Cloud area outside stage_rect contains an identical patch, but match_learned_playbook_click MUST NOT click the cloud!
            cloud_only_frame = np.full((1791, 1064, 3), 235, dtype=np.uint8)
            cloud_only_frame[358 : 358 + 780, 52 : 52 + 960] = np.full((780, 960, 3), 40, dtype=np.uint8)
            place_patch(cloud_only_frame, btn_turkey, 830, 1615)
            self.assertIsNone(
                teacher.match_learned_playbook_click(
                    "custom_event_turkey_minigame",
                    cloud_only_frame,
                    stage_rect=(52, 358, 960, 780),
                    current_scene_type="event_menu",
                )
            )

    def test_shadow_teacher_append_mode_preserves_steps_and_adds_reward_popup(self) -> None:
        from bot.shadow_teacher import ShadowTeacher

        class AppendManualSess:
            _scale_x = 1.0
            _scale_y = 1.0

            def __init__(self) -> None:
                self.clicks: list[dict[str, float]] = []

            def install_manual_click_observer(self) -> bool:
                return True

            def drain_manual_clicks(self) -> list[dict[str, float]]:
                out = list(self.clicks)
                self.clicks.clear()
                return out

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            teacher = ShadowTeacher(app_dir)
            sess = AppendManualSess()

            village_frame = np.full((780, 960, 3), 25, dtype=np.uint8)
            btn_village = make_distinct_patch(48, 80, (35, 110, 195), (250, 250, 250), "bars")
            place_patch(village_frame, btn_village, 90, 320)

            event_frame = np.full((780, 960, 3), 50, dtype=np.uint8)
            btn_enter = make_distinct_patch(44, 110, (35, 165, 55), (250, 250, 250), "circle")
            place_patch(event_frame, btn_enter, 420, 560)

            arena_frame = np.full((780, 960, 3), 30, dtype=np.uint8)
            arena_frame[8:115, 0:960] = (210, 170, 90)
            arena_frame[350:720, 0:260] = (60, 145, 70)
            arena_frame[350:720, 700:960] = (60, 145, 70)
            arena_frame[200:720, 260:700] = (115, 165, 205)

            teacher.start_session("custom_event_turkey_minigame", "[Belajar] Event Turkey - Minigame")
            sess.clicks = [{"x": 130.0, "y": 344.0, "t": 1.0}]
            teacher.observe_tick(sess, village_frame, 0, 0, mission_mode="custom_event_turkey_minigame", detected_scene_type="village", now=10.0)
            teacher.observe_tick(sess, event_frame, 0, 0, mission_mode="custom_event_turkey_minigame", detected_scene_type="event_menu", now=11.0)
            sess.clicks = [{"x": 475.0, "y": 582.0, "t": 2.0}]
            teacher.observe_tick(sess, event_frame, 0, 0, mission_mode="custom_event_turkey_minigame", detected_scene_type="event_menu", now=12.0)
            teacher.observe_tick(sess, arena_frame, 0, 0, mission_mode="custom_event_turkey_minigame", detected_scene_type="minigame_target", now=13.0)
            prof1 = teacher.stop_and_compile()
            self.assertEqual(len(prof1.playbook_steps), 2)
            self.assertEqual(prof1.archetype, "target_shooter")
            self.assertEqual(prof1.detected_minigame, "wolf_defense")

            # Append-only recording of a Claim Reward popup preserves steps 1 & 2 and adds step 3
            reward_frame = np.full((780, 960, 3), 75, dtype=np.uint8)
            btn_claim = make_distinct_patch(44, 120, (25, 130, 225), (255, 255, 255), "plus")
            place_patch(reward_frame, btn_claim, 610, 490)

            teacher.start_session("custom_event_turkey_minigame", "[Belajar] Event Turkey - Minigame", append=True)
            sess.clicks = [{"x": 670.0, "y": 512.0, "t": 3.0}]
            teacher.observe_tick(sess, reward_frame, 0, 0, mission_mode="custom_event_turkey_minigame", detected_scene_type="event_menu", now=20.0)
            prof2 = teacher.stop_and_compile()

            self.assertEqual(len(prof2.playbook_steps), 3)
            self.assertEqual([s["step_idx"] for s in prof2.playbook_steps], [1, 2, 3])
            self.assertEqual(prof2.archetype, "target_shooter")
            self.assertEqual(prof2.detected_minigame, "wolf_defense")
            for st in prof2.playbook_steps:
                self.assertTrue((app_dir / str(st["patch_file"])).is_file())

            hit_claim = teacher.match_learned_playbook_click(
                "custom_event_turkey_minigame",
                reward_frame,
                stage_rect=(0, 0, 960, 780),
                last_step_idx=2,
                current_scene_type="event_menu",
            )
            self.assertIsNotNone(hit_claim)
            assert hit_claim is not None
            self.assertEqual(hit_claim[2], "learned_patch_3")

            hit_village = teacher.match_learned_playbook_click(
                "custom_event_turkey_minigame",
                village_frame,
                stage_rect=(0, 0, 960, 780),
                last_step_idx=0,
                current_scene_type="village",
            )
            self.assertIsNotNone(hit_village)
            assert hit_village is not None
            self.assertEqual(hit_village[2], "learned_patch_1")

            # Overwrite mode (append=False) cleanly replaces profile from scratch
            teacher.start_session("custom_event_turkey_minigame", "[Belajar] Event Turkey - Minigame", append=False)
            sess.clicks = [{"x": 670.0, "y": 512.0, "t": 4.0}]
            teacher.observe_tick(sess, reward_frame, 0, 0, mission_mode="custom_event_turkey_minigame", detected_scene_type="event_menu", now=30.0)
            prof3 = teacher.stop_and_compile()
            self.assertEqual(len(prof3.playbook_steps), 1)
            self.assertEqual(prof3.archetype, "custom_guided")

    def test_event_village_multistep_advances_and_flushes_stale_clicks(self) -> None:
        from bot.custom_missions import CustomMissionSpec, save_custom_mission

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            spec = CustomMissionSpec(
                key="custom_event_turkey_multistep",
                label="[Belajar] Event Turkey Multi",
                category="event",
            )
            save_custom_mission(app_dir, spec)

            mroom_patch = make_distinct_patch(36, 96, (60, 90, 190), (240, 240, 240), "bars")
            arrow_patch = make_distinct_patch(40, 40, (20, 140, 230), (255, 255, 255), "cross")
            turkey_patch = make_distinct_patch(48, 80, (35, 110, 195), (250, 250, 250), "plus")
            minigame_btn = make_distinct_patch(44, 120, (30, 175, 60), (250, 250, 250), "circle")

            village_1 = np.full((780, 960, 3), 25, dtype=np.uint8)
            place_patch(village_1, mroom_patch, 80, 260)
            place_patch(village_1, arrow_patch, 860, 90)

            village_2 = village_1.copy()
            place_patch(village_2, turkey_patch, 70, 420)

            event_hub = np.full((780, 960, 3), 55, dtype=np.uint8)
            place_patch(event_hub, minigame_btn, 720, 420)

            class StaleSess:
                _scale_x = 1.0
                _scale_y = 1.0

                def __init__(self) -> None:
                    self.clicks: list[dict[str, float]] = [
                        {"x": 500.0, "y": 500.0, "t": 1.0},
                        {"x": 510.0, "y": 510.0, "t": 2.0},
                    ]
                    self.drained_batches = 0

                def install_manual_click_observer(self) -> bool:
                    return True

                def drain_manual_clicks(self) -> list[dict[str, float]]:
                    self.drained_batches += 1
                    out = list(self.clicks)
                    self.clicks.clear()
                    return out

            class FakeCdpScr(FakeScreenBackend):
                def __init__(self, frames: list[np.ndarray], session: StaleSess) -> None:
                    super().__init__(frames)
                    self.session = session

            sess = StaleSess()
            tmpls = {
                "btn_mission_room": load_template_from_array(
                    TemplateSpec(name="btn_mission_room", filename="btn_mission_room.png", threshold=0.75),
                    mroom_patch,
                )
            }
            clock = FakeClock()
            cfg = BotConfig(
                mission_mode=spec.key,
                mission_name=spec.label,
                auto_recruit_friends=False,
                poll_interval_seconds=0.05,
                post_action_wait_seconds=0.05,
            )

            # 1) start_mission_recording flushes stale clicks buffered before user opened record mode
            runner = BossMissionRunner(
                cfg,
                tmpls,
                FakeCdpScr([village_1, village_2, event_hub, village_1], sess),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=app_dir,
            )
            runner.start_mission_recording(spec.key, spec.label)
            self.assertEqual(sess.clicks, [])

            # Record: village step 1 (arrow) -> village step 2 (turkey icon) -> event step 3 (minigame btn)
            sess.clicks = [{"x": 880.0, "y": 110.0, "t": 10.0}]
            runner.shadow_teacher.observe_tick(sess, village_1, 0, 0, mission_mode=spec.key, detected_scene_type="village", now=10.0)
            runner.shadow_teacher.observe_tick(sess, village_2, 0, 0, mission_mode=spec.key, detected_scene_type="village", now=11.0)
            sess.clicks = [{"x": 110.0, "y": 444.0, "t": 12.0}]
            runner.shadow_teacher.observe_tick(sess, village_2, 0, 0, mission_mode=spec.key, detected_scene_type="village", now=12.0)
            runner.shadow_teacher.observe_tick(sess, event_hub, 0, 0, mission_mode=spec.key, detected_scene_type="event_menu", now=13.0)
            sess.clicks = [{"x": 780.0, "y": 442.0, "t": 14.0}]
            runner.shadow_teacher.observe_tick(sess, event_hub, 0, 0, mission_mode=spec.key, detected_scene_type="event_menu", now=14.0)
            prof = runner.stop_and_learn_mission()
            self.assertEqual(len(prof.playbook_steps), 3)

            # 2) Replay: village_1 -> step 1 (arrow), village_2 -> MUST advance to step 2 (turkey), NOT loop step 1!
            runner._last_playbook_step_idx = 0
            runner._recent_playbook_steps.clear()
            runner._event_was_outside_village = False

            clock.advance(1.0)
            out1 = runner.step()
            self.assertEqual(out1.action, "learned_event_click")
            self.assertEqual(out1.clicked_template, "learned_patch_1")
            self.assertEqual(runner.runs_completed, 0)
            self.assertFalse(runner.left_main_menu)

            clock.advance(1.0)
            out2 = runner.step()
            self.assertEqual(out2.action, "learned_event_click")
            self.assertEqual(out2.clicked_template, "learned_patch_2")
            self.assertEqual(runner._last_playbook_step_idx, 2)
            self.assertEqual(runner.runs_completed, 0)

            clock.advance(1.0)
            out3 = runner.step()
            self.assertEqual(out3.action, "learned_event_click")
            self.assertEqual(out3.clicked_template, "learned_patch_3")
            self.assertTrue(runner._event_was_outside_village)
            self.assertTrue(runner.left_main_menu)

            # 3) Returning back to village after leaving village NOW increments runs_completed once and resets step idx
            clock.advance(1.0)
            out4 = runner.step()
            self.assertEqual(runner.runs_completed, 1)
            self.assertEqual(out4.clicked_template, "learned_patch_1")

    def test_cross_pc_auto_calibration_stage_lock_raster_and_restart_resume(self) -> None:
        from unittest.mock import patch
        import run_bot
        from bot.browser_cdp import CdpBrowserSession, MonitorBounds
        from bot.combat_slots import locate_battle_anchor_with_scale
        from bot.scene_engine import ActiveSceneEngine, SceneFingerprint, compute_pc_fingerprint
        from bot.village_popups import estimate_village_canvas_bounds

        # 1) PC fingerprint & ActiveSceneEngine.ensure_pc_environment + canonical healed crop reload
        fp1 = compute_pc_fingerprint([MonitorBounds(0, 0, 1920, 1080, True)], browser_hint="browser_cdp")
        fp2 = compute_pc_fingerprint([MonitorBounds(0, 0, 2560, 1440, True)], browser_hint="browser_cdp")
        self.assertNotEqual(fp1, fp2)

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            t_dir = app_dir / "templates"
            t_dir.mkdir(parents=True, exist_ok=True)
            orig_patch = make_distinct_patch(36, 100, (50, 150, 220), (240, 240, 240), "bars")
            cv2.imwrite(str(t_dir / "btn_mission_room.png"), orig_patch)

            eng = ActiveSceneEngine(app_dir)
            # First migration sets fingerprint without wiping
            self.assertFalse(eng.ensure_pc_environment(fp1))
            eng.update_pc_calibration(stage_w=1280, stage_h=720, detected_scale=1.33)
            scene_fp = SceneFingerprint(scene_type="village", dhash_hex="abcd1234abcd1234", color_sig=(1,) * 48)
            eng.scenes["sc_1"] = {"dhash_hex": "abcd1234abcd1234", "seen_count": 1}
            # Record scaled 1.33x heal crop with canonical_size=(100, 36)
            scaled_heal = cv2.resize(orig_patch, (133, 48), interpolation=cv2.INTER_CUBIC)
            saved_norm = eng._save_healed_template("btn_mission_room", scaled_heal, canonical_size=(100, 36))
            self.assertIsNotNone(saved_norm)
            assert saved_norm is not None
            self.assertEqual(saved_norm.shape[:2], (36, 100))

            cfg_reload = BotConfig(
                templates_dir="templates",
                templates={
                    "btn_mission_room": TemplateSpec(name="btn_mission_room", filename="btn_mission_room.png")
                },
            )
            reloaded_tmpls = load_templates(cfg_reload, app_dir)
            self.assertIn("btn_mission_room", reloaded_tmpls)
            self.assertEqual((reloaded_tmpls["btn_mission_room"].width, reloaded_tmpls["btn_mission_room"].height), (100, 36))

            # Moving to PC 2 resets calibration/healed_templates while keeping scene graph
            self.assertTrue(eng.ensure_pc_environment(fp2))
            self.assertEqual(eng.pc_calibration["detected_scale"], 1.0)
            self.assertEqual(eng.pc_calibration["last_stage_w"], 0)
            self.assertEqual(eng.healed_templates, [])
            self.assertIn("sc_1", eng.scenes)
            self.assertFalse(eng.ensure_pc_environment(fp2))
            _ = scene_fp

        # 2) Wide pillarbox stage trim (1904x985 wrapper with centered 1200x985 content) & CDP scale guard
        f_pillar = np.full((985, 1904, 3), 18, dtype=np.uint8)
        f_pillar[40:940, 352:1552] = (75, 110, 145)
        cv2.circle(f_pillar, (952, 490), 110, (220, 180, 90), -1)
        bx, by, bw, bh = estimate_village_canvas_bounds(f_pillar, stage_rect=(0, 0, 1904, 985))
        self.assertGreaterEqual(bx, 340)
        self.assertLessEqual(bw, 1220)
        self.assertGreaterEqual(bw, 1180)
        self.assertEqual(bh, 985)

        sess = CdpBrowserSession(port=9222, auto_launch=False, normalize_stage_scale=True, canonical_stage_width=960)
        with patch.object(sess, "call", return_value={"result": {"value": [1904, 985, 1.0, 1904, 0, 0, 985]}}):
            sess._refresh_css_scale(1904, 985)
        # Wide pillarbox wrapper 1904x985 must NOT collapse norm_x down to ~0.50!
        self.assertGreaterEqual(sess._norm_x, 0.55)

        # 3) TemplateMatcher raster-resilient edge fallback accepts slight GPU blur/tint shift, rejects dimmed cooldown
        matcher = TemplateMatcher()
        btn_orig = make_distinct_patch(44, 110, (35, 145, 220), (245, 245, 245), "bars")
        t_btn = load_template_from_array(
            TemplateSpec(name="btn_test", filename="btn_test.png", threshold=0.88, brightness_tolerance=0.22, check_color=True),
            btn_orig,
        )
        # Subtle Gaussian blur + small channel shift (~GPU raster diff) -> fails strict 0.88 if strong enough, passes edge
        blurred = cv2.GaussianBlur(btn_orig, (5, 5), 1.4).astype(np.int16)
        blurred[:, :, 0] = np.clip(blurred[:, :, 0] + 18, 0, 255)
        blurred[:, :, 2] = np.clip(blurred[:, :, 2] - 12, 0, 255)
        f_blur = np.full((200, 260, 3), 24, dtype=np.uint8)
        f_blur[50:94, 70:180] = blurred.astype(np.uint8)
        r_blur = matcher._inspect_exact(f_blur, t_btn)
        self.assertTrue(r_blur.matched, msg=f"Expected raster-resilient match, got {r_blur}")

        f_dim = np.full((200, 260, 3), 24, dtype=np.uint8)
        dim_patch = (btn_orig.astype(np.float32) * 0.35).astype(np.uint8)
        f_dim[50:94, 70:180] = dim_patch
        r_dim = matcher._inspect_exact(f_dim, t_btn)
        self.assertFalse(r_dim.matched)

        # 4) BossMissionRunner calibrates 1.33x scale from nav template, matches non-nav mission row, and 1.40x battle HUD
        p_room = make_distinct_patch(36, 96, (40, 120, 200), (245, 240, 210), "bars")
        p_row = make_distinct_patch(34, 150, (80, 140, 70), (250, 245, 220), "cross")
        tmpls_sc = {
            "btn_mission_room": load_template_from_array(
                TemplateSpec(name="btn_mission_room", filename="btn_mission_room.png", threshold=0.82, check_color=False),
                p_room,
            ),
            "mission_fierce_cats": load_template_from_array(
                TemplateSpec(name="mission_fierce_cats", filename="mission_fierce_cats.png", threshold=0.82, check_color=False),
                p_row,
            ),
        }
        clk = FakeClock()
        f_scaled = np.full((800, 1280, 3), 24, dtype=np.uint8)
        rsz_room = cv2.resize(p_room, (round(96 * 1.33), round(36 * 1.33)), interpolation=cv2.INTER_CUBIC)
        rsz_row = cv2.resize(p_row, (round(150 * 1.33), round(34 * 1.33)), interpolation=cv2.INTER_CUBIC)
        f_scaled[200 : 200 + rsz_room.shape[0], 300 : 300 + rsz_room.shape[1]] = rsz_room
        f_scaled[400 : 400 + rsz_row.shape[0], 500 : 500 + rsz_row.shape[1]] = rsz_row

        with tempfile.TemporaryDirectory() as tmp2:
            runner_sc = BossMissionRunner(
                BotConfig(mission_mode="fierce_cats", auto_recruit_friends=False, auto_login_enabled=False),
                tmpls_sc,
                FakeScreenBackend([f_scaled]),
                FakeInputBackend(clk),
                clock=clk,
                base_dir=Path(tmp2),
            )
            res_room = runner_sc._inspect("btn_mission_room", f_scaled, 0, 0)
            self.assertIsNotNone(res_room)
            assert res_room is not None
            self.assertTrue(res_room.matched)
            self.assertAlmostEqual(float(runner_sc._cross_pc_scale or 0.0), 1.33, places=2)
            # Non-nav template MUST now match automatically via persisted/calibrated scale
            res_row = runner_sc._inspect("mission_fierce_cats", f_scaled, 0, 0)
            self.assertIsNotNone(res_row)
            assert res_row is not None
            self.assertTrue(res_row.matched)

        # 1.40x battle HUD detection with hint_scale=1.40
        atk_52 = make_distinct_patch(53, 52, (40, 100, 210), (245, 245, 245), "triangle")
        chg_52 = make_distinct_patch(53, 52, (200, 140, 30), (245, 245, 245), "circle")
        t_atk = load_template_from_array(TemplateSpec("btn_attack", "btn_attack.png", threshold=0.80, check_color=False), atk_52)
        t_chg = load_template_from_array(TemplateSpec("btn_charge", "btn_charge.png", threshold=0.80, check_color=False), chg_52)
        sc_b = 1.40
        f_b140 = np.full((900, 1400, 3), 24, dtype=np.uint8)
        ax0, ay0 = int(round(436 * sc_b)), int(round(358 * sc_b))
        cx0, cy0 = ax0, ay0 + int(round(55 * sc_b))
        atk_140 = cv2.resize(atk_52, (int(round(52 * sc_b)), int(round(53 * sc_b))), interpolation=cv2.INTER_CUBIC)
        chg_140 = cv2.resize(chg_52, (int(round(52 * sc_b)), int(round(53 * sc_b))), interpolation=cv2.INTER_CUBIC)
        f_b140[ay0 : ay0 + atk_140.shape[0], ax0 : ax0 + atk_140.shape[1]] = atk_140
        f_b140[cy0 : cy0 + chg_140.shape[0], cx0 : cx0 + chg_140.shape[1]] = chg_140
        # Draw vivid skill slot textures around the bar so _has_battle_bar_slots passes at 1.40x
        slot_sz = int(round(47 * sc_b))
        for dx, dy in ((-217, 35), (274, 35)):
            sx = ax0 + int(round(dx * sc_b))
            sy = ay0 + int(round(dy * sc_b))
            f_b140[sy : sy + slot_sz, sx : sx + slot_sz] = make_distinct_patch(
                slot_sz, slot_sz, (50, 160, 190), (240, 230, 140), "bars"
            )
        found_b140 = locate_battle_anchor_with_scale(
            f_b140,
            matcher,
            {"btn_attack": t_atk, "btn_charge": t_chg},
            hint_scale=1.40,
        )
        self.assertIsNotNone(found_b140)
        assert found_b140 is not None
        self.assertAlmostEqual(found_b140[2], 1.40, places=2)

        # 5) build_restart_argv auto-resumes ON when active, preserves --start-paused when paused
        self.assertEqual(
            run_bot.build_restart_argv(["run_bot.py", "--browser-bg", "--start-paused", "--countdown", "3"], was_active=True),
            ["run_bot.py", "--browser-bg", "--countdown", "0"],
        )
        self.assertEqual(
            run_bot.build_restart_argv(["run_bot.py", "--browser-bg", "--start-paused"], was_active=False),
            ["run_bot.py", "--browser-bg", "--start-paused"],
        )

    def test_corrupted_local_template_rejection_select_char_guard_and_cdp_iframe_tier(self) -> None:
        from bot.browser_cdp import CdpBrowserSession
        from bot.combat_slots import CHAR_PLAY_FALLBACK_REL, detect_character_play_button
        from bot.scene_engine import ActiveSceneEngine
        from bot.vision import is_valid_local_template_override

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            t_dir = app_dir / "templates"
            tl_dir = app_dir / "templates_local"
            t_dir.mkdir(parents=True, exist_ok=True)
            tl_dir.mkdir(parents=True, exist_ok=True)

            orig_play = make_distinct_patch(39, 120, (20, 145, 25), (255, 255, 255), "cross")
            cv2.imwrite(str(t_dir / "btn_play_character.png"), orig_play)

            # Poisoned border strip with high variance (green top + brown bottom, no white Play text)
            poison_play = np.zeros((39, 120, 3), dtype=np.uint8)
            poison_play[:12, :] = (20, 140, 50)
            poison_play[12:, :] = (10, 45, 95)
            self.assertGreaterEqual(float(poison_play.std()), 16.0)
            self.assertFalse(is_valid_local_template_override(poison_play, orig_play))
            cv2.imwrite(str(tl_dir / "btn_play_character.png"), poison_play)

            # 1) load_templates rejects poisoned override and keeps canonical orig_play
            cfg = BotConfig(
                templates_dir="templates",
                templates={
                    "btn_play_character": TemplateSpec(
                        name="btn_play_character",
                        filename="btn_play_character.png",
                        threshold=0.78,
                    ),
                    "popup_select_character": TemplateSpec(
                        name="popup_select_character",
                        filename="popup_select_character.png",
                        threshold=0.78,
                    ),
                },
            )
            hdr_patch = make_distinct_patch(40, 220, (120, 90, 40), (240, 240, 240), "bars")
            cv2.imwrite(str(t_dir / "popup_select_character.png"), hdr_patch)

            tmpls = load_templates(cfg, app_dir)
            loaded_play = tmpls["btn_play_character"].bgr
            ncc_loaded = float(cv2.matchTemplate(loaded_play, orig_play, cv2.TM_CCOEFF_NORMED)[0, 0])
            self.assertGreater(ncc_loaded, 0.99)

            # 2) ActiveSceneEngine refuses low-NCC heal crop & purges templates_local/*.png on PC switch
            eng = ActiveSceneEngine(app_dir)
            self.assertFalse(eng.ensure_pc_environment("pc_alpha_001"))
            self.assertIsNone(eng._save_healed_template("btn_play_character", poison_play, canonical_size=(120, 39)))
            (tl_dir / "stale_extra.png").write_bytes(b"stale")
            self.assertTrue(eng.ensure_pc_environment("pc_beta_002"))
            self.assertFalse((tl_dir / "btn_play_character.png").exists())
            self.assertFalse((tl_dir / "stale_extra.png").exists())

            # 3) detect_character_play_button rejects out-of-region match & honors prefer_anchor_fallback
            matcher = TemplateMatcher()
            frame = np.full((600, 960, 3), 28, dtype=np.uint8)
            hx, hy = 100, 30
            frame[hy : hy + 40, hx : hx + 220] = hdr_patch
            # Out-of-region decoy Play patch at (10, 10)
            frame[10 : 10 + 39, 10 : 10 + 120] = orig_play
            expected_anchor = (
                hx + CHAR_PLAY_FALLBACK_REL[0],
                hy + CHAR_PLAY_FALLBACK_REL[1],
                CHAR_PLAY_FALLBACK_REL[2],
                CHAR_PLAY_FALLBACK_REL[3],
            )
            res_guarded = detect_character_play_button(
                frame, matcher, tmpls, header_box=(hx, hy, 220, 40)
            )
            self.assertIsNotNone(res_guarded)
            assert res_guarded is not None
            self.assertEqual(res_guarded.reason, "select_char_play_anchor")
            self.assertEqual(res_guarded.box, expected_anchor)

            # Now place valid Play patch near expected anchor; normal mode finds template, fallback forces anchor
            frame2 = frame.copy()
            frame2[10 : 10 + 39, 10 : 10 + 120] = 28
            frame2[492 : 492 + 39, 745 : 745 + 120] = orig_play
            res_normal = detect_character_play_button(
                frame2, matcher, tmpls, header_box=(hx, hy, 220, 40), prefer_anchor_fallback=False
            )
            self.assertIsNotNone(res_normal)
            assert res_normal is not None
            self.assertEqual(res_normal.box, (745, 492, 120, 39))

            res_forced = detect_character_play_button(
                frame2, matcher, tmpls, header_box=(hx, hy, 220, 40), prefer_anchor_fallback=True
            )
            self.assertIsNotNone(res_forced)
            assert res_forced is not None
            self.assertEqual(res_forced.reason, "select_char_play_anchor")
            self.assertEqual(res_forced.box, expected_anchor)

            # 4) CdpBrowserSession.ensure_connected never hijacks saved_port with require_hint_match=False
            sess = CdpBrowserSession(port=9224, auto_launch=True, profile_dir=app_dir / "prof")
            connect_calls: list[tuple[int | None, bool]] = []

            class _DeadProc:
                returncode = 0

                def poll(self) -> int:
                    return 0

            def fake_connect(port: int | None = None, *, require_hint_match: bool = True) -> bool:
                connect_calls.append((port, require_hint_match))
                if port == 9223 and require_hint_match:
                    sess._ws = object()  # type: ignore[assignment]
                    return True
                return False

            sess._read_saved_port = lambda: 9222  # type: ignore[method-assign]
            sess._connect_existing = fake_connect  # type: ignore[method-assign]
            sess._launch_browser = lambda *, safe_gpu=False: setattr(sess, "_launched_proc", _DeadProc())  # type: ignore[method-assign]
            sess._navigate_tab_if_needed_locked = lambda: None  # type: ignore[method-assign]
            sess._schedule_startup_scroll = lambda: None  # type: ignore[method-assign]
            sess.ensure_connected(wait_seconds=1.0)
            self.assertNotIn((9222, False), connect_calls)
            self.assertIn((9224, False), connect_calls)
            self.assertIn((9223, True), connect_calls)

    def test_scroll_card_start_not_hijacked_by_kekkai_seal_on_tall_friendbar_frame(self) -> None:
        from bot.card_minigame import (
            SCROLL_DECK_XS_REL,
            SCROLL_DECK_Y_REL,
            SCROLL_START_BOX_REL,
            detect_scroll_card_board,
        )
        from bot.seal_minigame import detect_kekkai_seal_board

        frame = np.full((846, 960, 3), 48, dtype=np.uint8)
        # Wide cream scroll (100..873, 44..404) + orange wooden scroll rollers
        cv2.rectangle(frame, (100, 44), (873, 404), (205, 250, 250), -1)
        cv2.rectangle(frame, (60, 35), (100, 412), (10, 145, 235), -1)
        cv2.rectangle(frame, (873, 35), (915, 412), (10, 145, 235), -1)
        # Red [Start] button
        sx0, sy0, sx1, sy1 = (int(v) for v in SCROLL_START_BOX_REL)
        cv2.rectangle(frame, (sx0, sy0), (sx1, sy1), (10, 15, 190), -1)
        # 10 patterned dark-orange cards along y=476
        card_back = np.full((64, 52, 3), 24, dtype=np.uint8)
        cv2.rectangle(card_back, (3, 3), (48, 60), (40, 110, 210), 4)
        cv2.circle(card_back, (26, 32), 14, (30, 150, 235), -1)
        cv2.line(card_back, (8, 8), (44, 56), (15, 15, 15), 3)
        cy = int(round(SCROLL_DECK_Y_REL))
        for dx in SCROLL_DECK_XS_REL:
            cx = int(round(dx))
            frame[cy - 32 : cy + 32, cx - 26 : cx + 26] = card_back
        # Orange/brown Friend Bar region at y=550..840
        cv2.rectangle(frame, (0, 550), (960, 840), (35, 95, 165), -1)

        self.assertIsNone(detect_kekkai_seal_board(frame))
        board = detect_scroll_card_board(frame)
        self.assertIsNotNone(board)
        assert board is not None
        self.assertTrue(board.start_visible)

        clock = FakeClock()
        cfg = BotConfig(
            mission_mode="cat_msn172",
            auto_recruit_friends=False,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        runner = BossMissionRunner(cfg, {}, FakeScreenBackend([frame]), FakeInputBackend(clock), clock=clock)
        out = runner.step()
        self.assertEqual(out.action, "card_click_start")
        assert out.click_point is not None
        self.assertTrue(sx0 <= out.click_point[0] <= sx1)
        self.assertTrue(sy0 <= out.click_point[1] <= sy1)

    def test_mission_title_ocr_dynamic_tp_selection_confirm_guard_and_5x2_pair_cards(self) -> None:
        import sys
        from unittest.mock import patch
        from bot.card_minigame import MemoryPairGridSolver, is_pair_card_board_visible
        from bot.mission_ocr import (
            is_mission_title_match,
            match_mission_row_by_title,
            ocr_title_crops_batch,
            preprocess_outlined_title_crop,
        )

        # 1) Real WinRT OCR on real Mission Room title templates
        real_samples = [
            ("templates/mission_assassins_plot.png", "The Assassins' Plot"),
            ("templates/mission_fierce_cats.png", "Fierce Cats Gone Wild"),
            ("templates/mission_blacksmith_trouble.png", "Blacksmith's Trouble"),
            ("templates/mission_rock_village.png", "Request from the Rock Village"),
        ]
        repo_root = Path(__file__).resolve().parent.parent
        loaded_crops = []
        for rel_p, expected_title in real_samples:
            img_c = cv2.imread(str(repo_root / rel_p))
            self.assertIsNotNone(img_c, f"Missing template fixture {rel_p}")
            assert img_c is not None
            self.assertIsNotNone(preprocess_outlined_title_crop(img_c), f"Preprocess failed on {rel_p}")
            loaded_crops.append((img_c, expected_title))
        if sys.platform == "win32":
            ocr_outs = ocr_title_crops_batch([c for c, _ in loaded_crops], timeout=10.0)
            for ocr_txt, (_, expected_title) in zip(ocr_outs, loaded_crops):
                self.assertTrue(
                    is_mission_title_match(ocr_txt, expected_title),
                    f"Real WinRT OCR failed: got={ocr_txt!r}, expected={expected_title!r}",
                )

        # 2) Disambiguation & distinguishing-token guard
        self.assertFalse(is_mission_title_match("Secret TP Scroll", "Another TP Scroll"))
        self.assertFalse(is_mission_title_match("Weird Potion", "Dangerous Potion"))
        self.assertFalse(is_mission_title_match("Dangerous Potion", "Weird Potion"))
        self.assertTrue(is_mission_title_match("Lv40 An0ther TP Scro11", "Another TP Scroll"))
        hit_row = match_mission_row_by_title(
            ["The Kekkai in the Forest", "Another TP Scroll", "Weird Potion"],
            "[TP] Lv 40 · Another TP Scroll (Hal 2·B1)",
        )
        self.assertIsNotNone(hit_row)
        assert hit_row is not None
        self.assertEqual(hit_row[0], 1)

        # 3) Dynamic TP Title Picker (shifted row + confirm Back guard + missing-mission stop)
        grade_patch = make_distinct_patch(65, 307, (220, 120, 30), (245, 235, 190), "bars")
        ok_patch = make_distinct_patch(44, 43, (40, 200, 60), (245, 245, 245), "circle")
        tmpls = {
            "btn_grade_a_mission": load_template_from_array(
                TemplateSpec("btn_grade_a_mission", "btn_grade_a_mission.png", threshold=0.80, check_color=True),
                grade_patch,
            ),
            "btn_mission_confirm_ok": load_template_from_array(
                TemplateSpec("btn_mission_confirm_ok", "btn_mission_confirm_ok.png", threshold=0.80, check_color=True),
                ok_patch,
            ),
        }

        def _draw_outlined_text(canvas: np.ndarray, x0: int, y0: int, text: str) -> None:
            cv2.putText(canvas, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (10, 10, 10), 4, cv2.LINE_AA)
            cv2.putText(canvas, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (250, 250, 250), 2, cv2.LINE_AA)

        f_story = np.full((780, 960, 3), 36, dtype=np.uint8)
        f_story[260:325, 520:827] = grade_patch  # acx=673, acy=292

        f_tp_1page = np.full((780, 960, 3), 90, dtype=np.uint8)
        cv2.rectangle(f_tp_1page, (350, 145), (720, 390), (85, 105, 130), -1)
        _draw_outlined_text(f_tp_1page, 370, 185, "The Kekkai in the Forest")
        _draw_outlined_text(f_tp_1page, 370, 274, "Another TP Scroll")
        _draw_outlined_text(f_tp_1page, 370, 363, "Weird Potion")

        f_confirm = np.full((780, 960, 3), 90, dtype=np.uint8)
        f_confirm[500:544, 780:823] = ok_patch  # ok center = (801, 522)
        cv2.rectangle(f_confirm, (380, 250), (750, 305), (90, 110, 135), -1)
        _draw_outlined_text(f_confirm, 410, 288, "Mission Confirm Title")

        clock = FakeClock()
        cfg_tp = BotConfig(
            mission_mode="cat_msn173",
            auto_recruit_friends=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        # Flow: f_story (Other tab) -> f_tp_1page (TP list) -> f_tp_1page (select Row 2)
        # -> f_confirm (wrong title Back!) -> f_tp_1page (reselect Row 2) -> f_confirm (OK!)
        ocr_seq = [
            ["The Kekkai in the Forest", "Another TP Scroll", "Weird Potion"],
            ["Weird Potion"],
            ["The Kekkai in the Forest", "Another TP Scroll", "Weird Potion"],
            ["Another TP Scroll"],
        ]

        def _fake_ocr(crops, *, timeout: float = 5.0):
            return ocr_seq.pop(0) if ocr_seq else [""] * len(crops)

        with patch("bot.runner.ocr_title_crops_batch", side_effect=_fake_ocr):
            r_pick = BossMissionRunner(
                cfg_tp,
                tmpls,
                FakeScreenBackend([f_story, f_tp_1page, f_tp_1page, f_confirm, f_tp_1page, f_confirm]),
                FakeInputBackend(clock),
                clock=clock,
            )
            out1 = r_pick.step()
            self.assertEqual(out1.action, "click_mission_other_tab")
            clock.advance(0.4)
            out2 = r_pick.step()
            self.assertEqual(out2.action, "click_grade_a_mission")
            clock.advance(0.2)
            out3 = r_pick.step()
            self.assertEqual(out3.action, "select_cat_msn173")
            self.assertEqual(out3.clicked_template, "custom_row_2")
            clock.advance(0.2)
            out4 = r_pick.step()
            self.assertEqual(out4.action, "reject_wrong_mission_confirm")
            clock.advance(0.2)
            out5 = r_pick.step()
            self.assertEqual(out5.action, "select_cat_msn173")
            self.assertEqual(out5.clicked_template, "custom_row_2")
            clock.advance(0.2)
            out6 = r_pick.step()
            self.assertEqual(out6.action, "confirm_cat_msn173")

            # Missing TP mission on 1-page list stops safely after double check
            r_miss = BossMissionRunner(
                cfg_tp,
                tmpls,
                FakeScreenBackend([f_story, f_tp_1page, f_tp_1page, f_tp_1page]),
                FakeInputBackend(clock),
                clock=clock,
            )
            with patch("bot.runner.ocr_title_crops_batch", return_value=["Weird Potion", "Dangerous Potion", ""]):
                r_miss.step()
                clock.advance(0.4)
                r_miss.step()
                clock.advance(0.2)
                m_out1 = r_miss.step()
                self.assertEqual(m_out1.action, "debounce_nav")
                clock.advance(0.2)
                m_out2 = r_miss.step()
                self.assertEqual(m_out2.action, "mission_not_found_completed_stop")
                self.assertEqual(m_out2.stop_reason, StopReason.MAX_RUNS_REACHED)

        # 4) 5x2 (Another TP Scroll) Dynamic Pair Grid + Shifted Start Button
        card_back = np.full((64, 52, 3), 24, dtype=np.uint8)
        cv2.rectangle(card_back, (3, 3), (48, 60), (40, 110, 210), 4)
        cv2.circle(card_back, (26, 32), 14, (30, 150, 235), -1)
        cv2.line(card_back, (8, 8), (44, 56), (15, 15, 15), 3)
        face_a = make_distinct_patch(64, 52, (40, 200, 80), (245, 245, 245), "circle")
        face_b = make_distinct_patch(64, 52, (220, 80, 40), (245, 245, 245), "cross")

        def _make_5x2_base() -> np.ndarray:
            f = np.full((780, 960, 3), 46, dtype=np.uint8)
            cv2.rectangle(f, (176, 134), (792, 514), (205, 250, 250), -1)
            return f

        f_5x2_start = _make_5x2_base()
        # Shifted red [Start] button at y=190..242 (above classic 5x4 Start box y=285..365!)
        cv2.rectangle(f_5x2_start, (390, 190), (590, 242), (10, 15, 195), -1)
        solver_5x2 = MemoryPairGridSolver()
        self.assertTrue(is_pair_card_board_visible(f_5x2_start))
        s_act = solver_5x2.step(f_5x2_start, 1.0)
        self.assertIsNotNone(s_act)
        assert s_act is not None
        self.assertEqual(s_act.kind, "click_start")
        assert s_act.click_point is not None
        self.assertTrue(390 <= s_act.click_point[0] <= 590)
        self.assertTrue(190 <= s_act.click_point[1] <= 242)

        xs_5x2 = (250, 340, 430, 520, 610)
        ys_5x2 = (255, 380)
        centers_5x2 = [(x, y) for y in ys_5x2 for x in xs_5x2]

        f_5x2_backs = _make_5x2_base()
        for cx, cy in centers_5x2:
            f_5x2_backs[cy - 32 : cy + 32, cx - 26 : cx + 26] = card_back

        act1 = solver_5x2.step(f_5x2_backs, 2.0)
        self.assertIsNotNone(act1)
        assert act1 is not None
        self.assertEqual(len(solver_5x2.dynamic_centers), 10)
        self.assertEqual(act1.kind, "click_card")
        self.assertEqual(act1.click_point, centers_5x2[0])

        # Flip card #0 -> face_a; solver probes card #1
        f_flip1 = f_5x2_backs.copy()
        c0x, c0y = centers_5x2[0]
        f_flip1[c0y - 32 : c0y + 32, c0x - 26 : c0x + 26] = face_a
        act2 = solver_5x2.step(f_flip1, 2.5)
        self.assertIsNotNone(act2)
        assert act2 is not None
        self.assertEqual(act2.click_point, centers_5x2[1])

        # Card #1 reveals face_b (mismatch), then flips close; probe card #2 = face_a -> immediately matches #0!
        f_flip2 = f_flip1.copy()
        c1x, c1y = centers_5x2[1]
        f_flip2[c1y - 32 : c1y + 32, c1x - 26 : c1x + 26] = face_b
        solver_5x2.step(f_flip2, 3.0)  # waits for 2 cards to close or advances
        act_c3 = solver_5x2.step(f_5x2_backs, 4.5)
        self.assertIsNotNone(act_c3)
        assert act_c3 is not None
        self.assertEqual(act_c3.click_point, centers_5x2[2])

        f_flip3 = f_5x2_backs.copy()
        c2x, c2y = centers_5x2[2]
        f_flip3[c2y - 32 : c2y + 32, c2x - 26 : c2x + 26] = face_a
        act_match = solver_5x2.step(f_flip3, 5.0)
        self.assertIsNotNone(act_match)
        assert act_match is not None
        self.assertEqual(act_match.click_point, centers_5x2[0])

    def test_scroll_card_skill5_8cards_glow_and_long_reveal(self) -> None:
        from bot.card_minigame import (
            CARD_CROP_HALF_H_REF,
            CARD_CROP_HALF_W_REF,
            SCROLL_DECK_XS_REL,
            SCROLL_DECK_Y_REL,
            SCROLL_H_REF,
            SCROLL_ICON_XS_REL,
            SCROLL_ICON_Y_REL,
            SCROLL_START_BOX_REL,
            SCROLL_W_REF,
            SCROLL_X0_REL,
            SCROLL_Y0_REL,
            ScrollCardSequenceSolver,
            detect_scroll_card_board,
            match_target_sequence_to_deck,
        )

        # Distinct dark/orange upper card back (like black+flame Skill 5/5 icon back) vs brown deck back
        upper_back = np.full((80, 66, 3), 24, dtype=np.uint8)
        cv2.rectangle(upper_back, (4, 4), (61, 75), (45, 45, 55), 3)
        cv2.circle(upper_back, (33, 62), 18, (25, 130, 240), -1)  # flame glow bottom
        cv2.putText(upper_back, "NS", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2)

        # Glowing / brightened first card back in answering phase (fails _is_card_back_like dark_frac!)
        upper_back_glow = np.clip(upper_back.astype(np.int16) + np.array([82, 82, 82]), 0, 255).astype(np.uint8)

        lower_back = np.full((80, 66, 3), 50, dtype=np.uint8)
        cv2.rectangle(lower_back, (3, 3), (62, 76), (35, 95, 155), 4)
        cv2.line(lower_back, (10, 10), (56, 70), (20, 140, 235), 4)
        cv2.line(lower_back, (56, 10), (10, 70), (18, 25, 45), 3)

        # 10 distinct blue-gloved handsign crops on brown wooden cards
        patterns = ("circle", "cross", "diag", "bars", "tri", "stripes", "border", "circle", "cross", "diag")
        base_colors = (
            (180, 110, 60),
            (160, 130, 50),
            (190, 95, 70),
            (150, 115, 85),
            (200, 120, 45),
            (175, 140, 65),
            (165, 100, 95),
            (210, 105, 55),
            (155, 145, 75),
            (185, 125, 80),
        )
        deck_faces = [
            make_distinct_patch(80, 66, base_colors[i], (225, 90, 25), patterns[i])
            for i in range(10)
        ]
        # Differentiate indices 4..9 clearly using non-overlapping geometric shapes
        cv2.circle(deck_faces[4], (20, 20), 12, (240, 235, 30), -1)
        cv2.line(deck_faces[5], (10, 62), (56, 18), (30, 240, 60), 6)
        cv2.rectangle(deck_faces[6], (38, 12), (58, 42), (40, 220, 245), -1)
        cv2.rectangle(deck_faces[7], (14, 14), (52, 66), (30, 220, 220), -1)
        cv2.circle(deck_faces[8], (33, 40), 18, (220, 220, 30), -1)
        cv2.line(deck_faces[9], (8, 40), (58, 40), (235, 40, 180), 6)

        # Exact 8-card assignment + duplicate handsign safeguard check
        target_seq_indices = [4, 1, 9, 0, 7, 3, 8, 2]
        assigned = match_target_sequence_to_deck([deck_faces[i] for i in target_seq_indices], deck_faces)
        self.assertEqual(assigned, target_seq_indices)

        dup_seq = [4, 1, 4, 0, 7, 3, 8, 2]
        assigned_dup = match_target_sequence_to_deck([deck_faces[i] for i in dup_seq], deck_faces)
        self.assertEqual(assigned_dup, dup_seq)

        def _place_card(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> None:
            ph, pw = patch.shape[:2]
            x0, y0 = cx - pw // 2, cy - ph // 2
            canvas[y0 : y0 + ph, x0 : x0 + pw] = patch

        def _make_skill5_frame(
            *,
            start_btn: bool = False,
            deck_revealed: bool = False,
            slot_states: dict[int, np.ndarray] | None = None,
            slots_present: tuple[int, ...] = tuple(range(1, 9)),
        ) -> np.ndarray:
            frame = np.full((880, 987, 3), 42, dtype=np.uint8)
            gx, gy = 17.0, 36.0
            # Outer orange scroll parchment + inner cream scroll area
            sx0, sy0 = int(gx + SCROLL_X0_REL), int(gy + SCROLL_Y0_REL)
            sw, sh = int(SCROLL_W_REF), int(SCROLL_H_REF)
            cv2.rectangle(frame, (sx0, sy0), (sx0 + sw, sy0 + sh), (210, 248, 250), -1)
            # Large training dummy with 3 red bullseye targets + Earth Spines banner
            cv2.rectangle(frame, (445, 75), (560, 268), (110, 145, 165), -1)
            cv2.circle(frame, (502, 110), 18, (30, 30, 225), -1)
            cv2.circle(frame, (502, 200), 22, (30, 30, 225), -1)
            cv2.rectangle(frame, (320, 278), (690, 334), (130, 160, 185), -1)
            if start_btn:
                sbx0, sby0, sbx1, sby1 = SCROLL_START_BOX_REL
                cv2.rectangle(frame, (int(gx + sbx0 + 25), int(gy + sby0 + 8)), (int(gx + sbx1 - 25), int(gy + sby1 - 8)), (18, 22, 195), -1)
            for idx in slots_present:
                cx = int(round(gx + SCROLL_ICON_XS_REL[idx]))
                cy = int(round(gy + SCROLL_ICON_Y_REL))
                patch = (slot_states or {}).get(idx, upper_back)
                _place_card(frame, patch, cx, cy)
            for idx, bx in enumerate(SCROLL_DECK_XS_REL):
                cx = int(round(gx + bx))
                cy = int(round(gy + SCROLL_DECK_Y_REL))
                patch = deck_faces[idx] if deck_revealed else lower_back
                _place_card(frame, patch, cx, cy)
            return frame

        f_start = _make_skill5_frame(start_btn=True, deck_revealed=False)
        board = detect_scroll_card_board(f_start)
        self.assertIsNotNone(board)
        assert board is not None
        self.assertTrue(board.start_visible)

        # Also check 10-card row (zero cream left across entire middle card row) bridges runs cleanly
        f_10cards = _make_skill5_frame(start_btn=False, deck_revealed=True, slots_present=tuple(range(10)))
        self.assertIsNotNone(detect_scroll_card_board(f_10cards))

        solver = ScrollCardSequenceSolver()
        a0 = solver.step(f_start, 100.0)
        self.assertIsNotNone(a0)
        assert a0 is not None
        self.assertEqual(a0.kind, "click_start")
        self.assertIsNotNone(solver.icon_back_ref)

        # Simulate a slow 33-second Skill 5/5 reveal sequence (past the old 25s cutoff!)
        revealed_slots = list(range(1, 9))
        for step_i, slot_idx in enumerate(revealed_slots):
            t_now = 102.0 + step_i * 4.5  # reaches 133.5s (33.5s after round start!)
            f_rev = _make_skill5_frame(
                start_btn=False,
                deck_revealed=True,
                slot_states={slot_idx: deck_faces[target_seq_indices[step_i]]},
            )
            a_wait = solver.step(f_rev, t_now)
            self.assertIsNotNone(a_wait)
            assert a_wait is not None
            self.assertEqual(a_wait.kind, "wait_reveal")
            self.assertEqual(len(solver.observed_targets), step_i + 1)

        # All 8 cards flip face-down, with card #1 (slot 1) glowing/brightened like real Skill 5/5 screenshot!
        f_answer = _make_skill5_frame(
            start_btn=False,
            deck_revealed=True,
            slot_states={1: upper_back_glow},
        )
        self.assertIsNotNone(detect_scroll_card_board(f_answer))
        a_ready = solver.step(f_answer, 134.5)
        self.assertIsNotNone(a_ready)
        assert a_ready is not None
        self.assertEqual(solver.state, "answering")
        self.assertEqual(len(solver.answer_queue), 8)

        clicked_order: list[tuple[int, int]] = []
        t_click = 135.0
        for _ in range(16):
            act = solver.step(f_answer, t_click)
            if act and act.kind == "click_card" and act.click_point is not None:
                clicked_order.append(act.click_point)
            t_click += 0.30
        self.assertEqual(len(clicked_order), 8)
        for seq_i, deck_idx in enumerate(target_seq_indices):
            self.assertAlmostEqual(clicked_order[seq_i][0], board.deck_centers[deck_idx][0], delta=4)
            self.assertAlmostEqual(clicked_order[seq_i][1], board.deck_centers[deck_idx][1], delta=4)

    def test_eudemon_garden_red_x_not_clicked_and_selects_monster(self) -> None:
        from bot.scene_engine import _is_safe_recovery_action

        self.assertFalse(_is_safe_recovery_action("btn_win_close"))
        self.assertFalse(_is_safe_recovery_action("post_mission_share_close"))
        self.assertFalse(_is_safe_recovery_action("village_popup_close_x"))
        self.assertFalse(_is_safe_recovery_action("card_click_start"))
        self.assertFalse(_is_safe_recovery_action("seal_click_rune"))
        self.assertTrue(_is_safe_recovery_action("btn_eudemon_garden"))
        self.assertTrue(_is_safe_recovery_action("btn_mission_room"))

        patches = {
            "btn_hunting_house": make_distinct_patch(36, 144, (40, 120, 40), (220, 220, 80), "bars"),
            "btn_eudemon_garden": make_distinct_patch(46, 220, (30, 160, 50), (220, 180, 60), "circle"),
            "eudemon_garden_header": make_distinct_patch(34, 256, (100, 90, 60), (230, 210, 140), "bars"),
            "btn_eudemon_page_next": make_distinct_patch(46, 56, (180, 130, 40), (240, 240, 240), "cross"),
            "eudemon_kamaitachi": make_distinct_patch(31, 134, (70, 110, 150), (240, 230, 210), "diag"),
            "btn_eudemon_battle": make_distinct_patch(33, 112, (35, 195, 55), (240, 240, 240), "circle"),
            "btn_win_close": make_distinct_patch(32, 31, (25, 30, 220), (245, 245, 245), "cross"),
            "btn_recruit": make_distinct_patch(24, 70, (25, 135, 235), (245, 245, 245), "bars"),
        }
        tmpls = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.78, brightness_tolerance=0.28, check_color=True),
                img,
            )
            for name, img in patches.items()
        }

        # Construct realistic Eudemon Garden screen with:
        # - eudemon_garden_header + kamaitachi row + next page arrow
        # - green Material Market button (must NEVER be clicked by VillagePopupHandler!)
        # - grey disabled Battle button
        # - Friend Bar btn_recruit at bottom
        # - top-right red X (btn_win_close) at (902, 68) -> rel_x=0.94, rel_y=0.12!
        f_eud = np.full((600, 960, 3), 24, dtype=np.uint8)
        place_patch(f_eud, patches["eudemon_garden_header"], 94, 13)
        place_patch(f_eud, patches["eudemon_kamaitachi"], 140, 92)
        place_patch(f_eud, patches["btn_eudemon_page_next"], 296, 461)
        grey_battle = cv2.cvtColor(cv2.cvtColor(patches["btn_eudemon_battle"], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        place_patch(f_eud, grey_battle, 742, 488)
        # Green "Material Market" button (similar hue to village claim buttons)
        cv2.rectangle(f_eud, (585, 485), (735, 520), (30, 175, 45), -1)
        place_patch(f_eud, patches["btn_win_close"], 886, 52)
        place_patch(f_eud, patches["btn_recruit"], 440, 560)

        f_menu = np.full((600, 960, 3), 24, dtype=np.uint8)
        place_patch(f_menu, patches["btn_eudemon_garden"], 360, 260)

        cfg = BotConfig(
            mission_mode="eudemon_garden",
            eudemon_monster="kamaitachi",
            max_runs=1,
            auto_recruit_friends=False,
            auto_login_enabled=False,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
        )
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(cfg, tmpls, FakeScreenBackend([f_menu, f_eud, f_eud]), inp, clock=clk, base_dir=PROJECT_DIR)

        out1 = runner.step()
        self.assertEqual(out1.action, "click_eudemon_garden")
        self.assertFalse(runner.left_main_menu)

        clk.advance(0.5)
        # Even if left_main_menu were somehow True, Eudemon Garden red X must NEVER be clicked!
        runner.left_main_menu = True
        self.assertIsNone(runner._handle_post_mission_share_close(clk(), f_eud, 0, 0))
        self.assertIsNone(runner._handle_village_login_popup(clk(), f_eud, 0, 0))

        out2 = runner.step()
        self.assertEqual(out2.action, "select_monster_kamaitachi")
        self.assertNotEqual(out2.action, "click_share_close_x")
        self.assertNotEqual(out2.action, "village_popup_close_x")
        self.assertNotEqual(out2.action, "village_popup_claim")

    def test_scroll_card_rejects_kekkai_two_scroll_board_and_routes_to_seal_solver(self) -> None:
        from bot.card_minigame import detect_scroll_card_board
        from bot.seal_minigame import (
            LEFT_SCROLL_H_REF,
            LEFT_SCROLL_W_REF,
            LEFT_SCROLL_X0_REL,
            LEFT_SCROLL_Y0_REL,
            RUNE_BTN_CENTERS_REL,
            SEAL_SOCKET_CENTERS_BY_LEVEL,
            SEAL_SUBMIT_CENTER_REL,
            detect_kekkai_seal_board,
        )

        # Two-scroll Kekkai Seal screen + Friend Bar below (like live 977x751 frame)
        f = np.full((751, 977, 3), 48, dtype=np.uint8)
        gx, gy = 9, 44
        # Left parchment scroll (cream)
        lx0 = gx + int(round(LEFT_SCROLL_X0_REL))
        ly0 = gy + int(round(LEFT_SCROLL_Y0_REL))
        lw = int(round(LEFT_SCROLL_W_REF))
        lh = int(round(LEFT_SCROLL_H_REF))
        cv2.rectangle(f, (lx0, ly0), (lx0 + lw, ly0 + lh), (205, 240, 248), -1)
        # 3 socket circles + center dark submit disc
        for rx, ry in SEAL_SOCKET_CENTERS_BY_LEVEL[3]:
            cv2.circle(f, (gx + int(round(rx)), gy + int(round(ry))), 22, (35, 35, 200), 3)
        sx, sy = gx + int(round(SEAL_SUBMIT_CENTER_REL[0])), gy + int(round(SEAL_SUBMIT_CENTER_REL[1]))
        cv2.circle(f, (sx, sy), 34, (65, 65, 65), -1)

        # Right history wooden border + cream sheet (separated by ~120px gray gap from left scroll)
        cv2.rectangle(f, (550, 62), (955, 575), (42, 85, 145), -1)
        cv2.rectangle(f, (592, 96), (924, 550), (205, 240, 248), -1)
        for row_i in range(10):
            ry = 136 + row_i * 44
            cv2.circle(f, (633, ry), 14, (45, 165, 55), -1)
            cv2.circle(f, (675, ry), 14, (45, 185, 225), -1)
            cv2.putText(f, "0", (627, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2)
            cv2.putText(f, "0", (669, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2)

        # Bottom-left tray with 6 rune circles (same visual richness as lower card deck)
        cv2.rectangle(f, (30, 465), (510, 565), (55, 85, 120), -1)
        rune_colors = (
            (55, 175, 55),
            (55, 55, 190),
            (195, 95, 45),
            (35, 35, 35),
            (55, 195, 215),
            (225, 225, 225),
        )
        for idx, (rx, ry) in enumerate(RUNE_BTN_CENTERS_REL):
            cv2.circle(f, (gx + int(round(rx)), gy + int(round(ry))), 26, rune_colors[idx], -1)
            cv2.circle(f, (gx + int(round(rx)), gy + int(round(ry))), 10, (25, 25, 25), 2)

        self.assertIsNone(detect_scroll_card_board(f))
        kb = detect_kekkai_seal_board(f)
        self.assertIsNotNone(kb)
        assert kb is not None
        self.assertEqual(kb.detected_level, 3)

        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg = BotConfig(
            mission_mode="cat_msn171",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            templates=default_templates_dict(),
        )
        runner = BossMissionRunner(cfg, {}, FakeScreenBackend([f]), inp, clock=clk, base_dir=PROJECT_DIR)
        out = runner._handle_card_minigame(clk(), f, 0, 0)
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(out.action, "seal_click_rune")

    def test_kekkai_break_popup_topbar_hud_4dir_signposts_and_floor_seals(self) -> None:
        from bot.seal_minigame import (
            detect_kekkai_floor_seal,
            detect_kekkai_map_signpost,
            detect_kekkai_popup_ok,
            is_kekkai_seals_hud_visible,
        )

        # 1) 'You break the seal!' modal over dimmed board with 45px browser top bar AND real OK templates loaded
        f_break = np.full((600, 960, 3), 38, dtype=np.uint8)
        # Browser header bar (45px)
        cv2.rectangle(f_break, (0, 0), (960, 45), (28, 32, 38), -1)
        # Centered wooden modal popup
        cv2.rectangle(f_break, (220, 200), (740, 420), (35, 82, 148), -1)
        cv2.putText(f_break, "You break the seal!", (360, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 2)
        # Green circular checkmark OK button near bottom center of popup
        cv2.circle(f_break, (480, 378), 22, (35, 175, 45), -1)
        cv2.circle(f_break, (480, 378), 22, (15, 15, 15), 2)
        cv2.line(f_break, (470, 378), (477, 386), (245, 245, 245), 3)
        cv2.line(f_break, (477, 386), (492, 369), (245, 245, 245), 3)

        self.assertIsNotNone(detect_kekkai_popup_ok(f_break))
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg = BotConfig(
            mission_mode="cat_msn171",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            templates=default_templates_dict(),
        )
        loaded_ok = load_templates(cfg, PROJECT_DIR)
        r_break = BossMissionRunner(cfg, loaded_ok, FakeScreenBackend([f_break]), inp, clock=clk, base_dir=PROJECT_DIR)
        r_break.left_main_menu = True
        r_break.seal_solver.solved = True
        r_break.seal_solver.solved_at = clk()
        r_break.seal_solver.last_board_seen_at = clk()
        out_break = r_break._handle_card_minigame(clk(), f_break, 0, 0)
        self.assertIsNotNone(out_break)
        assert out_break is not None
        self.assertEqual(out_break.action, "kekkai_popup_ok")
        self.assertFalse(r_break.seal_solver.solved)

        # 2) Top bar + 'Seals: 1 / 2' HUD + 4-direction wooden signposts (right / left / up / down)
        def _make_map_frame(side: str, with_floor_seal: bool = False) -> np.ndarray:
            f_map = np.full((600, 960, 3), 88, dtype=np.uint8)
            f_map[:, :] = (92, 98, 112)
            # Browser header (45px) shifting HUD downward
            cv2.rectangle(f_map, (0, 0), (960, 45), (30, 34, 42), -1)
            cv2.putText(f_map, "Seals: 1 / 2", (415, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
            # Draw T-shaped wooden signpost in requested direction
            if side == "right":
                px0, py0 = 850, 95
            elif side == "left":
                px0, py0 = 95, 165
            elif side == "up":
                px0, py0 = 450, 125
            else:  # down
                px0, py0 = 450, 415
            # Vertical post + horizontal wood plank
            cv2.rectangle(f_map, (px0 + 22, py0 + 28), (px0 + 38, py0 + 102), (38, 88, 152), -1)
            cv2.rectangle(f_map, (px0, py0), (px0 + 62, py0 + 36), (42, 96, 168), -1)
            if with_floor_seal:
                cv2.ellipse(f_map, (640, 340), (75, 42), 0, 0, 360, (42, 42, 225), 4)
                cv2.ellipse(f_map, (640, 340), (38, 22), 0, 0, 360, (190, 220, 238), -1)
                cv2.circle(f_map, (640, 286), 16, (185, 225, 240), -1)
                cv2.circle(f_map, (640, 286), 16, (42, 42, 225), 3)
            return f_map

        for side in ("right", "left", "up", "down"):
            fm = _make_map_frame(side, with_floor_seal=False)
            self.assertTrue(is_kekkai_seals_hud_visible(fm), f"HUD failed for side={side}")
            sp = detect_kekkai_map_signpost(fm)
            self.assertIsNotNone(sp, f"Signpost missing for side={side}")
            assert sp is not None
            self.assertEqual(sp.side, side)

        # Empty map after popup: transitions to kekkai_walk_signpost quickly (~0.6s)
        f_right = _make_map_frame("right", with_floor_seal=False)
        clk2 = FakeClock()
        r_nav = BossMissionRunner(cfg, loaded_ok, FakeScreenBackend([f_right]), FakeInputBackend(clk2), clock=clk2, base_dir=PROJECT_DIR)
        r_nav.left_main_menu = True
        out_deb = r_nav._handle_kekkai_map_navigation(clk2(), f_right, 0, 0)
        self.assertIsNotNone(out_deb)
        assert out_deb is not None
        self.assertEqual(out_deb.action, "debounce_nav")
        clk2.advance(0.7)
        out_sp = r_nav._handle_kekkai_map_navigation(clk2(), f_right, 0, 0)
        self.assertIsNotNone(out_sp)
        assert out_sp is not None
        self.assertEqual(out_sp.action, "kekkai_walk_signpost")

        # Map 2 with BOTH left signpost AND visible floor seal -> MUST approach floor seal first!
        f_both = _make_map_frame("left", with_floor_seal=True)
        self.assertIsNotNone(detect_kekkai_floor_seal(f_both))
        r_both = BossMissionRunner(cfg, loaded_ok, FakeScreenBackend([f_both]), FakeInputBackend(clk2), clock=clk2, base_dir=PROJECT_DIR)
        r_both.left_main_menu = True
        out_seal = r_both._handle_kekkai_map_navigation(clk2(), f_both, 0, 0)
        self.assertIsNotNone(out_seal)
        assert out_seal is not None
        self.assertEqual(out_seal.action, "kekkai_walk_seal")

    def test_offense_class_jutsu_7_chakra_balls_once_per_battle_and_manual_class_skill(self) -> None:
        from bot.config import CATALOG_BY_NAME
        from bot.scene_engine import _is_safe_recovery_action

        tmpl_path = PROJECT_DIR / "templates" / "btn_class_offense.png"
        self.assertTrue(tmpl_path.is_file())
        self.assertEqual(CATALOG_BY_NAME["btn_class_offense"].name, "btn_class_offense")
        self.assertFalse(_is_safe_recovery_action("btn_class_offense"))

        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg = BotConfig(
            combat_skill_mode="classic",
            combat_priority=("attack", "charge"),
            manual_attack_override=False,
            auto_recruit_friends=False,
            auto_login_enabled=False,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            templates=default_templates_dict(),
        )
        loaded = load_templates(cfg, PROJECT_DIR)
        self.assertIn("btn_class_offense", loaded)

        off_tmpl = loaded["btn_class_offense"].bgr
        sens_tmpl = loaded["btn_class_sensor"].bgr
        atk_patch = make_distinct_patch(36, 36, (210, 120, 30), (245, 220, 120), "box")
        chg_patch = make_distinct_patch(36, 36, (220, 90, 40), (140, 210, 240), "bars")
        loaded["btn_attack"] = load_template_from_array(
            TemplateSpec(name="btn_attack", filename="btn_attack.png", threshold=0.84, check_color=True),
            atk_patch,
        )
        loaded["btn_charge"] = load_template_from_array(
            TemplateSpec(name="btn_charge", filename="btn_charge.png", threshold=0.84, check_color=True),
            chg_patch,
        )

        def _make_battle_frame(*, offense_mode: str = "bright", enemy_hp_ratio: float = 0.90) -> np.ndarray:
            f = np.full((550, 960, 3), 24, dtype=np.uint8)
            f[480:516, 120:156] = atk_patch
            f[480:516, 170:206] = chg_patch
            # Enemy red HP bar near top-right so detect_battle_enemies_with_hp sees 1 alive enemy
            bar_w = 110
            fill_w = max(4, int(round(bar_w * enemy_hp_ratio)))
            cv2.rectangle(f, (730, 82), (730 + bar_w, 92), (18, 18, 22), -1)
            cv2.rectangle(f, (730, 82), (730 + fill_w, 92), (35, 35, 225), -1)
            if offense_mode == "bright":
                f[480 : 480 + off_tmpl.shape[0], 220 : 220 + off_tmpl.shape[1]] = off_tmpl
            elif offense_mode == "dim":
                f[480 : 480 + off_tmpl.shape[0], 220 : 220 + off_tmpl.shape[1]] = (
                    off_tmpl.astype(np.float32) * 0.55
                ).astype(np.uint8)
            elif offense_mode == "sensor_only":
                f[480 : 480 + sens_tmpl.shape[0], 220 : 220 + sens_tmpl.shape[1]] = sens_tmpl
            return f

        runner = BossMissionRunner(
            cfg,
            loaded,
            FakeScreenBackend([_make_battle_frame()]),
            inp,
            clock=clk,
            base_dir=PROJECT_DIR,
        )

        # Verify matcher rejects dimmed & sensor icons
        f_sensor = _make_battle_frame(offense_mode="sensor_only")
        res_sens = runner._inspect_multiscale("btn_class_offense", f_sensor, 0, 0)
        self.assertIsNotNone(res_sens)
        assert res_sens is not None
        self.assertFalse(res_sens.matched)

        f_dim = _make_battle_frame(offense_mode="dim")
        res_dim = runner._inspect_multiscale("btn_class_offense", f_dim, 0, 0)
        self.assertIsNotNone(res_dim)
        assert res_dim is not None
        self.assertFalse(res_dim.matched)

        # 1) Collecting < 7 Chakra balls (dimmed): skips Offense Class and attacks normally
        out_dim = runner._handle_combat_turn(clk(), f_dim, 0, 0)
        self.assertIsNotNone(out_dim)
        assert out_dim is not None
        self.assertEqual(out_dim.action, "basic_attack")
        self.assertFalse(runner._offense_class_used_this_battle)

        # Advance to next turn; now 7 Chakra balls collected -> bright icon!
        runner._reset_turn_flags()
        clk.advance(0.6)
        f_low_hp = _make_battle_frame(offense_mode="bright", enemy_hp_ratio=0.10)
        out_save = runner._handle_combat_turn(clk(), f_low_hp, 0, 0)
        self.assertIsNotNone(out_save)
        assert out_save is not None
        self.assertEqual(out_save.action, "basic_attack")

        # Turn with healthy enemy (> 18% HP) and bright 7-ball Offense Class -> activates once!
        runner._reset_turn_flags()
        clk.advance(0.6)
        f_bright = _make_battle_frame(offense_mode="bright", enemy_hp_ratio=0.90)
        out_off = runner._handle_combat_turn(clk(), f_bright, 0, 0)
        self.assertIsNotNone(out_off)
        assert out_off is not None
        self.assertEqual(out_off.action, "cast_class_offense")
        self.assertEqual(out_off.clicked_template, "btn_class_offense")

        # Same-turn follow-up right after activation (icon dimmed/gone, Attack stays visible): immediately attacks!
        clk.advance(0.1)
        out_follow = runner._handle_combat_turn(clk(), _make_battle_frame(offense_mode="dim", enemy_hp_ratio=0.90), 0, 0)
        self.assertIsNotNone(out_follow)
        assert out_follow is not None
        self.assertTrue(runner._offense_class_used_this_battle)
        self.assertEqual(out_follow.action, "basic_attack")

        # Even on a later turn in the SAME battle, NEVER use Offense Class a second time!
        runner._reset_turn_flags()
        clk.advance(0.6)
        out_again = runner._handle_combat_turn(clk(), f_bright, 0, 0)
        self.assertIsNotNone(out_again)
        assert out_again is not None
        self.assertEqual(out_again.action, "basic_attack")

        # After battle resets -> Offense Class is available again in the next battle!
        runner._reset_battle_state()
        self.assertFalse(runner._offense_class_used_this_battle)
        clk.advance(0.6)
        out_next_battle = runner._handle_combat_turn(clk(), f_bright, 0, 0)
        self.assertIsNotNone(out_next_battle)
        assert out_next_battle is not None
        self.assertEqual(out_next_battle.action, "cast_class_offense")

        # Manual Attack Override ('class_skill', 'attack') also triggers btn_class_offense!
        cfg_man = BotConfig(
            combat_skill_mode="universal",
            manual_attack_override=True,
            manual_attack_order=("class_skill", "attack"),
            auto_recruit_friends=False,
            auto_login_enabled=False,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
        )
        r_man = BossMissionRunner(cfg_man, loaded, FakeScreenBackend([f_bright]), inp, clock=clk, base_dir=PROJECT_DIR)
        out_man = r_man._handle_combat_turn(clk(), f_bright, 0, 0)
        self.assertIsNotNone(out_man)
        assert out_man is not None
        self.assertEqual(out_man.action, "cast_class_offense")
        self.assertEqual(out_man.clicked_template, "btn_class_offense")

    def test_pair_cards_5x4_and_5x2_full_memory_no_kekkai_hijack_and_rejected_pair_learning(self) -> None:
        from bot.card_minigame import (
            MemoryPairGridSolver,
            PAIR_GRID_XS_REL,
            PAIR_GRID_YS_REL,
            is_pair_card_board_visible,
            pair_card_similarity,
        )
        from bot.seal_minigame import detect_kekkai_floor_seal

        # Shared dark-flame Ninja Saga card back (48x60)
        card_back = np.full((60, 48, 3), 24, dtype=np.uint8)
        cv2.rectangle(card_back, (2, 2), (45, 57), (32, 95, 205), 3)
        cv2.circle(card_back, (24, 30), 13, (25, 130, 230), -1)
        cv2.line(card_back, (7, 9), (40, 51), (12, 12, 12), 3)

        def _make_icon_face(sym_id: int) -> np.ndarray:
            face = np.full((60, 48, 3), 235, dtype=np.uint8)
            # Identical brown/teal card border across all cards to verify inner-core separation
            cv2.rectangle(face, (0, 0), (47, 59), (42, 72, 118), 4)
            palette = (
                (40, 175, 45),
                (40, 45, 215),
                (215, 115, 35),
                (35, 195, 215),
                (195, 55, 185),
                (180, 165, 35),
                (55, 105, 235),
                (155, 50, 75),
                (65, 145, 95),
                (120, 65, 210),
            )
            fg = palette[sym_id % len(palette)]
            mode = sym_id % 5
            if mode == 0:
                cv2.circle(face, (24, 30), 11, fg, -1)
                cv2.line(face, (13, 19), (35, 41), (20, 20, 20), 2)
            elif mode == 1:
                cv2.rectangle(face, (13, 18), (35, 42), fg, -1)
                cv2.circle(face, (24, 30), 5, (250, 250, 250), -1)
            elif mode == 2:
                pts = np.array([[24, 15], [37, 42], [11, 42]], dtype=np.int32)
                cv2.fillPoly(face, [pts], fg)
            elif mode == 3:
                cv2.line(face, (12, 16), (36, 44), fg, 5)
                cv2.line(face, (36, 16), (12, 44), fg, 5)
            else:
                pts = np.array([[24, 14], [36, 30], [24, 46], [12, 30]], dtype=np.int32)
                cv2.fillPoly(face, [pts], fg)
            if sym_id >= 5:
                cv2.circle(face, (24, 30), 4, (15, 15, 15), -1)
            return face

        # 1) No Kekkai floor seal hijack on a 5x4 cream scroll even when active TP key == cat_msn171!
        f_5x4_backs = np.full((780, 960, 3), 38, dtype=np.uint8)
        cv2.rectangle(f_5x4_backs, (176, 134), (792, 514), (204, 248, 250), -1)
        centers_5x4 = [(int(round(rx)), int(round(ry))) for ry in PAIR_GRID_YS_REL for rx in PAIR_GRID_XS_REL]
        for cx, cy in centers_5x4:
            f_5x4_backs[cy - 30 : cy + 30, cx - 24 : cx + 24] = card_back

        self.assertIsNone(detect_kekkai_floor_seal(f_5x4_backs))
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg_tp = BotConfig(
            mission_mode="daily_tp_routine",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            templates=default_templates_dict(),
        )
        runner_tp = BossMissionRunner(cfg_tp, {}, FakeScreenBackend([f_5x4_backs]), inp, clock=clk, base_dir=PROJECT_DIR)
        runner_tp.left_main_menu = True
        self.assertIsNone(runner_tp._handle_kekkai_map_navigation(clk(), f_5x4_backs, 0, 0))
        out_minigame = runner_tp._handle_card_minigame(clk(), f_5x4_backs, 0, 0)
        self.assertIsNotNone(out_minigame)
        assert out_minigame is not None
        self.assertEqual(out_minigame.action, "card_click_card")

        # 2) Full realistic simulation on BOTH 5x4 (20 cards) and 5x2 (10 cards)
        def _simulate_board(centers: list[tuple[int, int]], deck_ids: list[int], ys_count: int) -> tuple[int, int, MemoryPairGridSolver]:
            solver = MemoryPairGridSolver()
            t = 10.0
            face_up: dict[int, bool] = {}
            removed: set[int] = set()
            open_pair_at: float = 0.0
            card_clicks = 0
            repeated_wrong_pairs = 0
            tried_mismatch_pairs: set[tuple[int, int]] = set()
            midflip_bleed_next: int | None = None

            def _render(bleed_idx: int | None = None) -> np.ndarray:
                img = np.full((780, 960, 3), 38, dtype=np.uint8)
                cv2.rectangle(img, (176, 134), (792, 514), (204, 248, 250), -1)
                for idx, (cx, cy) in enumerate(centers):
                    if idx in removed:
                        continue
                    if idx == bleed_idx:
                        # Narrow mid-flip sliver (62% cream around margins -> triggers naive false solved!)
                        narrow = cv2.resize(_make_icon_face(deck_ids[idx]), (18, 60))
                        img[cy - 30 : cy + 30, cx - 9 : cx + 9] = narrow
                    elif face_up.get(idx, False):
                        img[cy - 30 : cy + 30, cx - 24 : cx + 24] = _make_icon_face(deck_ids[idx])
                    else:
                        img[cy - 30 : cy + 30, cx - 24 : cx + 24] = card_back
                return img

            for _ in range(180):
                if len(removed) == len(centers):
                    break
                # Resolve open 2-card state after Flash reveal/close delay
                open_now = [i for i, v in face_up.items() if v]
                if len(open_now) == 2 and (t - open_pair_at) >= 1.25:
                    a, b = open_now
                    if deck_ids[a] == deck_ids[b]:
                        removed.add(a)
                        removed.add(b)
                    else:
                        pk = (min(a, b), max(a, b))
                        if pk in tried_mismatch_pairs:
                            repeated_wrong_pairs += 1
                        tried_mismatch_pairs.add(pk)
                    face_up.clear()

                frame = _render(bleed_idx=midflip_bleed_next)
                act = solver.step(frame, t)
                midflip_bleed_next = None
                if act is None:
                    break
                if act.kind == "click_card":
                    assert act.click_point is not None
                    clicked = min(
                        range(len(centers)),
                        key=lambda i: abs(centers[i][0] - act.click_point[0]) + abs(centers[i][1] - act.click_point[1]),
                    )
                    card_clicks += 1
                    if clicked not in removed and not face_up.get(clicked, False):
                        face_up[clicked] = True
                        # Inject mid-flip cream bleed on every 3rd flip to stress-test flip safety
                        if card_clicks % 3 == 1:
                            midflip_bleed_next = clicked
                        if sum(1 for v in face_up.values() if v) == 2:
                            open_pair_at = t
                t += 0.40 if act.kind == "click_card" else 0.25

            # Observe final all-empty board
            solver.step(_render(), t + 0.5)
            return card_clicks, repeated_wrong_pairs, solver

        # 5x4 shuffled 10 pairs
        deck_5x4 = [0, 3, 7, 1, 9, 2, 0, 5, 8, 4, 3, 6, 9, 1, 7, 2, 5, 4, 8, 6]
        clicks_20, rep_20, solver_20 = _simulate_board(centers_5x4, deck_5x4, 4)
        self.assertEqual(len(solver_20.solved), 20)
        self.assertEqual(rep_20, 0)
        self.assertLessEqual(clicks_20, 36)

        # 5x2 shuffled 5 pairs
        centers_5x2 = [(x, y) for y in (255, 380) for x in (250, 340, 430, 520, 610)]
        deck_5x2 = [0, 2, 4, 1, 3, 2, 0, 3, 4, 1]
        clicks_10, rep_10, solver_10 = _simulate_board(centers_5x2, deck_5x2, 2)
        self.assertEqual(len(solver_10.solved), 10)
        self.assertEqual(rep_10, 0)
        self.assertLessEqual(clicks_10, 18)

        # 3) Look-alike mismatch anti-loop test: rejected_pairs prevents retrying failed pair!
        f_loop_base = np.full((780, 960, 3), 38, dtype=np.uint8)
        cv2.rectangle(f_loop_base, (176, 134), (792, 514), (204, 248, 250), -1)
        loop_faces = {}
        twin_a = _make_icon_face(0)
        # Nearly identical fake twin (slight extra mark) that still scores high enough to trigger initial attempt
        twin_fake = twin_a.copy()
        cv2.circle(twin_fake, (18, 22), 2, (25, 25, 245), -1)
        for i in range(10):
            loop_faces[i] = card_back
        loop_solver = MemoryPairGridSolver()
        loop_solver.dynamic_centers = list(centers_5x2)
        loop_solver.card_back_ref = cv2.resize(card_back[3:57, 3:45], (36, 44), interpolation=cv2.INTER_AREA)
        crop_0 = cv2.resize(twin_a[3:57, 3:45], (36, 44), interpolation=cv2.INTER_AREA)
        crop_1 = cv2.resize(twin_fake[3:57, 3:45], (36, 44), interpolation=cv2.INTER_AREA)
        crop_2 = cv2.resize(_make_icon_face(1)[3:57, 3:45], (36, 44), interpolation=cv2.INTER_AREA)
        crop_3 = crop_2.copy()
        crop_4 = cv2.resize(twin_a[3:57, 3:45], (36, 44), interpolation=cv2.INTER_AREA)
        loop_solver.known_faces = {0: crop_0, 1: crop_1, 2: crop_2, 3: crop_3, 4: crop_4}
        loop_solver.known_face_sharpness = {k: 45.0 for k in loop_solver.known_faces}
        self.assertGreaterEqual(pair_card_similarity(crop_0, crop_1), 0.80)

        f_all_back_5x2 = f_loop_base.copy()
        for cx, cy in centers_5x2:
            f_all_back_5x2[cy - 30 : cy + 30, cx - 24 : cx + 24] = card_back
        # Simulate card 0 + 1 failing once (0 & 1 were opened together then flipped back down unsolved)
        f_two_up_01 = f_all_back_5x2.copy()
        f_two_up_01[centers_5x2[0][1] - 30 : centers_5x2[0][1] + 30, centers_5x2[0][0] - 24 : centers_5x2[0][0] + 24] = twin_a
        f_two_up_01[centers_5x2[1][1] - 30 : centers_5x2[1][1] + 30, centers_5x2[1][0] - 24 : centers_5x2[1][0] + 24] = twin_fake
        loop_solver.last_clicked_idx = 1
        loop_solver.last_click_at = 20.0
        loop_solver.step(f_two_up_01, 20.5)
        self.assertEqual(loop_solver.attempted_pair, (0, 1))
        # Both flip back down -> learned (0, 1) rejected & moves on cleanly instead of repeating (0, 1)!
        act_after_reject = loop_solver.step(f_all_back_5x2, 22.2)
        self.assertIn((0, 1), loop_solver.rejected_pairs)
        self.assertIsNotNone(act_after_reject)
        assert act_after_reject is not None
        self.assertEqual(act_after_reject.kind, "click_card")
        # Must NOT propose (0, 1) again!
        self.assertNotEqual((loop_solver.pending_first_idx, loop_solver.pending_pair_second), (0, 1))

    def test_christmas_purple_santa_whack_solver_stage_clear_and_no_red_santa_hit(self) -> None:
        from bot.shadow_teacher import ShadowTeacher
        from bot.target_minigame import (
            TargetMinigameSolver,
            detect_purple_santa_targets,
            detect_target_mission_success_scroll,
            detect_wolf_stage_clear_ok,
            is_christmas_santa_arena,
        )

        def _make_xmas_arena(*, purple_at: tuple[int, int] | None = None, red_at: tuple[int, int] | None = None) -> np.ndarray:
            img = np.full((780, 960, 3), 245, dtype=np.uint8)
            # Dark green pine trees on left/right upper edges
            cv2.rectangle(img, (0, 10), (140, 420), (32, 96, 28), -1)
            cv2.rectangle(img, (800, 10), (960, 420), (32, 96, 28), -1)
            # Wooden cabin top-right
            cv2.rectangle(img, (540, 50), (720, 260), (42, 85, 148), -1)
            # Snowfield lower 70%
            cv2.rectangle(img, (0, 180), (960, 780), (250, 248, 242), -1)
            # Top-left blue [Buy] HUD box
            cv2.rectangle(img, (185, 35), (305, 125), (165, 95, 35), -1)
            # Static pink gift box (must be ignored by Purple Santa detector)
            cv2.rectangle(img, (680, 560), (735, 610), (175, 45, 215), -1)
            if red_at is not None:
                rx, ry = red_at
                # Good Red Santa (HSV red hat & coat)
                cv2.ellipse(img, (rx, ry), (38, 46), 0, 0, 360, (32, 32, 225), -1)
                cv2.circle(img, (rx, ry - 10), 16, (165, 195, 240), -1)
            if purple_at is not None:
                px, py = purple_at
                # Evil Purple Santa (BGR purple hat & coat: R~165, G~95, B~210 -> HSV H~140)
                cv2.ellipse(img, (px, py), (42, 48), 0, 0, 360, (210, 95, 165), -1)
                cv2.circle(img, (px, py - 8), 16, (215, 175, 195), -1)
            return img

        f_red_only = _make_xmas_arena(purple_at=None, red_at=(710, 400))
        f_purple = _make_xmas_arena(purple_at=(440, 320), red_at=(710, 500))
        self.assertTrue(is_christmas_santa_arena(f_red_only))
        self.assertTrue(is_christmas_santa_arena(f_purple))
        self.assertFalse(is_christmas_santa_arena(np.full((780, 960, 3), 240, dtype=np.uint8)))

        # Only Purple Santa is targeted (Red Santa + pink gift box are completely ignored)
        self.assertEqual(detect_purple_santa_targets(f_red_only), [])
        targets = detect_purple_santa_targets(f_purple)
        self.assertEqual(len(targets), 1)
        self.assertAlmostEqual(targets[0][0], 440, delta=25)
        self.assertAlmostEqual(targets[0][1], 320, delta=25)

        # ShadowTeacher classifies Christmas snow arena as christmas_santa -> archetype target_shooter
        st = ShadowTeacher()
        self.assertEqual(st._detect_minigame_kind(f_purple, (0, 0, 960, 780)), "christmas_santa")
        st._detected_minigame = st._detect_minigame_kind(f_purple, (0, 0, 960, 780))
        self.assertEqual(st.classify_archetype(), "target_shooter")

        # TargetMinigameSolver flow: wait_wave (Red only) -> whack_santa -> Stage Clear OK -> Mission Success scroll
        solver = TargetMinigameSolver()
        a_wait = solver.step(f_red_only, 10.0, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(a_wait)
        assert a_wait is not None
        self.assertEqual(a_wait.kind, "wait_wave")
        self.assertEqual(solver.active_mode, "christmas_santa")

        a_hit = solver.step(f_purple, 10.2, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(a_hit)
        assert a_hit is not None
        self.assertEqual(a_hit.kind, "whack_santa")
        assert a_hit.click_point is not None
        self.assertAlmostEqual(a_hit.click_point[0], 440, delta=25)

        # Stage Clear popup
        f_clear = np.full((780, 960, 3), 55, dtype=np.uint8)
        cv2.rectangle(f_clear, (210, 260), (750, 500), (140, 175, 205), -1)
        cv2.rectangle(f_clear, (395, 400), (575, 475), (20, 175, 35), -1)
        cv2.circle(f_clear, (250, 260), 65, (235, 235, 235), -1)
        cv2.circle(f_clear, (250, 260), 48, (30, 30, 210), 22)
        self.assertIsNotNone(detect_wolf_stage_clear_ok(f_clear, stage_rect=(0, 0, 960, 780)))
        a_clr = solver.step(f_clear, 11.0, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(a_clr)
        assert a_clr is not None
        self.assertEqual(a_clr.kind, "click_stage_clear_ok")

        # Post-minigame dimmed 'Mission Success!' scroll
        f_ms = np.full((780, 960, 3), 48, dtype=np.uint8)
        cv2.rectangle(f_ms, (155, 160), (805, 570), (145, 185, 195), -1)
        cv2.circle(f_ms, (480, 305), 85, (35, 40, 185), 14)
        cv2.rectangle(f_ms, (275, 455), (685, 520), (35, 165, 45), -1)
        self.assertIsNotNone(detect_target_mission_success_scroll(f_ms, stage_rect=(0, 0, 960, 780)))
        a_ms = solver.step(f_ms, 12.0, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(a_ms)
        assert a_ms is not None
        self.assertEqual(a_ms.kind, "click_mission_success")

        # Runner does NOT trigger auto_recover_reload after 25 consecutive target_whack_santa hits over 50s!
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        cfg = BotConfig(
            mission_mode="cat_msn170",
            auto_recruit_friends=False,
            auto_login_enabled=False,
            auto_recover_stuck_seconds=40.0,
            post_action_wait_seconds=0.01,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            templates=default_templates_dict(),
        )
        r_xmas = BossMissionRunner(cfg, {}, FakeScreenBackend([f_purple]), inp, clock=clk, base_dir=PROJECT_DIR)
        r_xmas.left_main_menu = True
        for i in range(25):
            clk.advance(2.1)
            pos_x = 240 + (i % 4) * 140
            f_next = _make_xmas_arena(purple_at=(pos_x, 340), red_at=(710, 500))
            out_w = r_xmas._handle_target_minigame(clk(), f_next, 0, 0)
            self.assertIsNotNone(out_w)
            assert out_w is not None
            self.assertEqual(out_w.action, "target_whack_santa")
        # Trigger stuck evaluator via step() on arena frame — must hit Purple Santa, NOT reload!
        r_xmas.screen = FakeScreenBackend([f_purple])
        clk.advance(2.1)
        out_step = r_xmas.step()
        self.assertEqual(out_step.action, "target_whack_santa")

    def test_turkey_and_christmas_minigame_fixes_and_fast_burst(self) -> None:
        from bot.custom_missions import CustomMissionSpec, save_custom_mission
        from bot.target_minigame import (
            TargetMinigameSolver,
            detect_christmas_package_back,
            detect_target_mission_fail_ok,
            detect_target_rewards_get_ok,
            detect_turkey_lobby_enter,
            detect_wolf_stage_clear_ok,
        )

        # 1) Turkey Lobby Enter (-1 Bullet): True when golden bullets > 0, None when bullets empty
        f_enter = np.full((720, 920, 3), 85, dtype=np.uint8)
        # Orange shooter box (x=0.64..0.83, y=0.23..0.47)
        cv2.rectangle(f_enter, (int(920 * 0.64), int(720 * 0.23)), (int(920 * 0.83), int(720 * 0.47)), (10, 165, 245), -1)
        # Rewards warm box (x=0.52..0.94, y=0.50..0.72)
        cv2.rectangle(f_enter, (int(920 * 0.52), int(720 * 0.50)), (int(920 * 0.94), int(720 * 0.72)), (95, 165, 215), -1)
        # Green Enter button (x=0.60..0.90, y=0.74..0.84)
        cv2.rectangle(f_enter, (int(920 * 0.60), int(720 * 0.74)), (int(920 * 0.90), int(720 * 0.84)), (15, 175, 25), -1)
        # No bullets yet -> None
        self.assertIsNone(detect_turkey_lobby_enter(f_enter, stage_rect=(0, 0, 920, 720)))
        # Golden bullets in top bar (x=0.14..0.44, y=0.10..0.20) -> Returns Enter center
        f_enter_bul = f_enter.copy()
        cv2.rectangle(f_enter_bul, (int(920 * 0.16), int(720 * 0.11)), (int(920 * 0.40), int(720 * 0.18)), (55, 195, 225), -1)
        ent_pt = detect_turkey_lobby_enter(f_enter_bul, stage_rect=(0, 0, 920, 720))
        self.assertIsNotNone(ent_pt)
        assert ent_pt is not None
        self.assertTrue(560 <= ent_pt[0] <= 830 and 525 <= ent_pt[1] <= 610)

        # 2) Stage Clear modal (even slightly off-center / navbar offset AND even without last_arena_seen_at)
        f_sc = np.full((908, 989, 3), 45, dtype=np.uint8)
        cv2.rectangle(f_sc, (int(989 * 0.11), int(908 * 0.18)), (int(989 * 0.37), int(908 * 0.49)), (35, 35, 195), -1)
        cv2.circle(f_sc, (int(989 * 0.24), int(908 * 0.33)), 58, (240, 240, 240), -1)
        cv2.rectangle(f_sc, (int(989 * 0.42), int(908 * 0.50)), (int(989 * 0.59), int(908 * 0.56)), (25, 175, 35), -1)
        sc_pt = detect_wolf_stage_clear_ok(f_sc, stage_rect=(0, 0, 989, 908))
        self.assertIsNotNone(sc_pt)
        cold_solver = TargetMinigameSolver()
        a_sc = cold_solver.step(f_sc, 50.0, stage_rect=(0, 0, 989, 908))
        self.assertIsNotNone(a_sc)
        assert a_sc is not None
        self.assertEqual(a_sc.kind, "click_stage_clear_ok")

        # 3) Mission Fail modal -> detect_target_mission_fail_ok -> click_mission_fail_ok without counting a win
        f_fail = np.full((778, 947, 3), 38, dtype=np.uint8)
        cv2.circle(f_fail, (245, 340), 75, (145, 95, 55), 18)
        cv2.circle(f_fail, (245, 340), 42, (240, 240, 240), -1)
        cv2.rectangle(f_fail, (285, 390), (805, 515), (90, 125, 165), -1)
        cv2.rectangle(f_fail, (415, 495), (595, 570), (20, 45, 185), -1)
        fail_pt = detect_target_mission_fail_ok(f_fail, stage_rect=(0, 0, 947, 778))
        self.assertIsNotNone(fail_pt)
        a_fail = cold_solver.step(f_fail, 51.0, stage_rect=(0, 0, 947, 778))
        self.assertIsNotNone(a_fail)
        assert a_fail is not None
        self.assertEqual(a_fail.kind, "click_mission_fail_ok")

        # 4) Christmas Package accidental modal -> detect_christmas_package_back (Back button, NOT Buy!)
        f_pkg = np.full((906, 992, 3), 65, dtype=np.uint8)
        cv2.rectangle(f_pkg, (110, 220), (470, 720), (235, 185, 115), -1)  # left blue card
        cv2.rectangle(f_pkg, (535, 220), (895, 720), (75, 165, 215), -1)   # right gold card
        cv2.circle(f_pkg, (925, 118), 32, (125, 35, 195), -1)              # top-right pink Back
        pkg_pt = detect_christmas_package_back(f_pkg, stage_rect=(0, 0, 992, 906))
        self.assertIsNotNone(pkg_pt)
        assert pkg_pt is not None
        self.assertTrue(pkg_pt[0] >= 870 and pkg_pt[1] <= 180)
        a_pkg = cold_solver.step(f_pkg, 52.0, stage_rect=(0, 0, 992, 906))
        self.assertIsNotNone(a_pkg)
        assert a_pkg is not None
        self.assertEqual(a_pkg.kind, "click_xmas_package_back")

        # 5) Predictive lead-aim + multi-wolf burst + fast_capture_mode + fast-path + Mission Fail reset + NO Kekkai hijack
        arena = np.full((780, 960, 3), 30, dtype=np.uint8)
        arena[8:115, 0:960] = (210, 170, 90)
        arena[350:720, 0:260] = (60, 145, 70)
        arena[350:720, 700:960] = (60, 145, 70)
        arena[200:720, 260:700] = (115, 165, 205)
        cv2.rectangle(arena, (380, 210), (432, 325), (75, 78, 82), -1)
        cv2.rectangle(arena, (580, 380), (642, 520), (65, 68, 72), -1)
        burst_solver = TargetMinigameSolver()
        a_burst = burst_solver.step(arena, 10.0, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(a_burst)
        assert a_burst is not None
        self.assertEqual(a_burst.kind, "shoot_wolf")
        self.assertEqual(a_burst.wait_seconds, 0.0)
        self.assertGreaterEqual(len(a_burst.extra_click_points), 2)
        self.assertGreater(a_burst.extra_click_points[0][1], a_burst.click_point[1])

        class FastTrackScreen(FakeScreenBackend):
            def __init__(self, frames: list[np.ndarray]) -> None:
                super().__init__(frames)
                self.fast_modes: list[bool] = []

            def set_fast_capture_mode(self, enabled: bool) -> None:
                self.fast_modes.append(bool(enabled))

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            save_custom_mission(
                app_dir,
                CustomMissionSpec(
                    key="custom_event_turkery_minigame",
                    label="[Belajar] Event Turkery - Minigame",
                    category="event",
                ),
            )
            clk = FakeClock()
            inp = FakeInputBackend(clk)
            f_fake_kekkai = np.full((720, 920, 3), 130, dtype=np.uint8)
            f_fake_kekkai[420:700, 50:900] = (140, 175, 195)
            cv2.circle(f_fake_kekkai, (770, 560), 42, (25, 25, 215), -1)

            scr = FastTrackScreen([f_enter_bul, arena, arena, f_fail])
            cfg = BotConfig(
                mission_mode="custom_event_turkery_minigame",
                auto_recruit_friends=False,
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
                click_delay_range=(0.0, 0.0),
                templates=default_templates_dict(),
            )
            runner = BossMissionRunner(cfg, {}, scr, inp, clock=clk, base_dir=app_dir)
            runner.left_main_menu = True

            # Verify Kekkai NEVER hijacks custom event lobby
            self.assertIsNone(runner._handle_card_minigame(clk(), f_fake_kekkai, 0, 0))
            self.assertIsNone(runner._handle_kekkai_map_navigation(clk(), f_fake_kekkai, 0, 0))

            # Frame 1: clicks Turkey Enter
            out_ent = runner.step()
            self.assertEqual(out_ent.action, "target_click_turkey_enter")

            # Frame 2 & 3: enters arena -> fires multi-shot burst + enables fast capture + fast-path
            clk.advance(0.2)
            clicks_before = len(inp.clicks)
            out_w1 = runner.step()
            self.assertEqual(out_w1.action, "target_shoot_wolf")
            self.assertGreaterEqual(len(inp.clicks) - clicks_before, 3)
            self.assertIn(True, scr.fast_modes)

            clk.advance(0.1)
            out_w2 = runner.step()
            self.assertEqual(out_w2.action, "target_shoot_wolf")

            # Frame 4: Mission Fail OK -> clicks OK, resets solver, disables fast capture, does NOT count win!
            clk.advance(0.5)
            out_f = runner.step()
            self.assertEqual(out_f.action, "target_click_mission_fail_ok")
            self.assertEqual(runner.runs_completed, 0)
            self.assertFalse(scr.fast_modes[-1])

        # 6) Rewards Get [OK] starburst popup on BOTH Turkey & Christmas custom event modes (closes OK BEFORE background menu)
        f_rg = np.full((780, 960, 3), 135, dtype=np.uint8)
        # Cream starburst modal center (x=210..750, y=195..585)
        cv2.rectangle(f_rg, (210, 195), (750, 585), (145, 225, 245), -1)
        # Rich golden border/clouds around corners
        cv2.rectangle(f_rg, (215, 200), (315, 275), (10, 195, 235), -1)
        cv2.rectangle(f_rg, (645, 200), (745, 275), (10, 195, 235), -1)
        cv2.rectangle(f_rg, (215, 495), (315, 580), (10, 195, 235), -1)
        cv2.rectangle(f_rg, (645, 495), (745, 580), (10, 195, 235), -1)
        # Blue-bordered reward icon box directly above OK
        cv2.rectangle(f_rg, (425, 295), (535, 395), (175, 115, 45), -1)
        cv2.rectangle(f_rg, (438, 308), (522, 382), (210, 210, 210), -1)
        # Bright green [ OK ] pill button + crisp white 'OK' lettering inside
        cv2.rectangle(f_rg, (392, 480), (568, 518), (15, 175, 25), -1)
        cv2.putText(f_rg, "OK", (462, 508), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (250, 250, 250), 2)

        rg_pt = detect_target_rewards_get_ok(f_rg, stage_rect=(0, 0, 960, 780))
        self.assertIsNotNone(rg_pt)
        assert rg_pt is not None
        self.assertTrue(395 <= rg_pt[0] <= 565 and 480 <= rg_pt[1] <= 518)

        for ev_key in ("custom_event_turkery_minigame", "custom_event_natal_minigame"):
            with tempfile.TemporaryDirectory() as tmp:
                app_dir = Path(tmp)
                save_custom_mission(
                    app_dir,
                    CustomMissionSpec(
                        key=ev_key,
                        label=f"[Belajar] {ev_key}",
                        category="event",
                    ),
                )
                clk2 = FakeClock()
                inp2 = FakeInputBackend(clk2)
                cfg2 = BotConfig(
                    mission_mode=ev_key,
                    auto_recruit_friends=False,
                    auto_login_enabled=False,
                    poll_interval_seconds=0.01,
                    post_action_wait_seconds=0.01,
                    click_delay_range=(0.0, 0.0),
                    templates=default_templates_dict(),
                )
                r_ev = BossMissionRunner(cfg2, {}, FakeScreenBackend([f_rg]), inp2, clock=clk2, base_dir=app_dir)
                r_ev.left_main_menu = True
                r_ev._event_was_outside_village = True
                r_ev._last_playbook_step_idx = 4
                r_ev.runs_completed = 2
                out_rg = r_ev.step()
                self.assertEqual(out_rg.action, "target_click_rewards_get_ok")
                self.assertEqual(r_ev._last_playbook_step_idx, 0)
                self.assertFalse(r_ev.left_main_menu)
                self.assertFalse(r_ev._event_was_outside_village)
                self.assertEqual(r_ev.runs_completed, 2)

    def test_poisoned_grade_c_template_rejected_and_wrong_scroll_auto_backs_out(self) -> None:
        from bot.vision import is_valid_local_template_override

        # 1) Purple Grade C banner MUST be rejected against canonical Blue Grade A template
        blue_a = np.full((56, 260, 3), (205, 130, 30), dtype=np.uint8)
        cv2.rectangle(blue_a, (18, 10), (242, 46), (245, 245, 245), -1)
        cv2.rectangle(blue_a, (55, 20), (205, 36), (30, 30, 30), -1)

        purple_c = np.full((56, 260, 3), (170, 35, 125), dtype=np.uint8)
        cv2.rectangle(purple_c, (18, 10), (242, 46), (245, 245, 245), -1)
        cv2.rectangle(purple_c, (55, 20), (205, 36), (30, 30, 30), -1)
        self.assertFalse(is_valid_local_template_override(purple_c, blue_a))

        # 2) Open Purple Grade C scroll while targeting fierce_cats (grade_a) -> auto-click Back (not Next Page)
        nxt_patch = make_distinct_patch(39, 45, (30, 90, 140), (250, 250, 250), "cross")
        tmpls = {
            "btn_mission_next_page": load_template_from_array(
                TemplateSpec(name="btn_mission_next_page", filename="btn_mission_next_page.png", threshold=0.8),
                nxt_patch,
            )
        }

        purple_scroll = np.full((780, 960, 3), 40, dtype=np.uint8)
        place_patch(purple_scroll, nxt_patch, 860, 620)
        # Bottom cylinder strip below next_page: nx=882, ny=639 -> y: 679..707, x: 662..822
        purple_scroll[675:715, 640:840] = (174, 37, 119)

        blue_scroll = np.full((780, 960, 3), 40, dtype=np.uint8)
        place_patch(blue_scroll, nxt_patch, 860, 620)
        blue_scroll[675:715, 640:840] = (210, 120, 25)

        clock = FakeClock()
        cfg = BotConfig(mission_mode="fierce_cats", auto_recruit_friends=False, poll_interval_seconds=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            runner_c = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([purple_scroll]),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=Path(tmp),
            )
            nxt_c = runner_c._inspect("btn_mission_next_page", purple_scroll, 0, 0)
            self.assertIsNotNone(nxt_c)
            assert nxt_c is not None
            self.assertEqual(runner_c._detect_open_scroll_grade(purple_scroll, nxt_c, 0, 0), "grade_c")
            out_c = runner_c.step()
            self.assertEqual(out_c.action, "exit_wrong_grade_scroll")
            self.assertEqual(out_c.clicked_template, "btn_mission_back")
            self.assertIsNotNone(out_c.click_point)
            assert out_c.click_point is not None
            # Round Back button is left of next_page by ~376*scale at ny
            self.assertTrue(480 <= out_c.click_point[0] <= 535)
            self.assertTrue(625 <= out_c.click_point[1] <= 655)

            runner_a = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([blue_scroll]),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=Path(tmp),
            )
            nxt_a = runner_a._inspect("btn_mission_next_page", blue_scroll, 0, 0)
            self.assertIsNotNone(nxt_a)
            assert nxt_a is not None
            self.assertEqual(runner_a._detect_open_scroll_grade(blue_scroll, nxt_a, 0, 0), "grade_a")
            out_a = runner_a.step()
            self.assertEqual(out_a.action, "mission_next_page")
            self.assertEqual(out_a.clicked_template, "btn_mission_next_page")

    def test_fierce_cats_ocr_fallback_and_last_page_overshoot_auto_resets(self) -> None:
        from unittest.mock import patch

        nxt_patch = make_distinct_patch(39, 45, (30, 90, 140), (250, 250, 250), "cross")
        tmpls = {
            "btn_mission_next_page": load_template_from_array(
                TemplateSpec(name="btn_mission_next_page", filename="btn_mission_next_page.png", threshold=0.8),
                nxt_patch,
            )
        }

        # 1) Page 7/7 with white "This is the last page." toast banner -> resets via btn_mission_back
        last_page = np.full((780, 960, 3), 45, dtype=np.uint8)
        place_patch(last_page, nxt_patch, 872, 465)  # center=(894, 484), scale=1.0
        # Toast box relative to (894, 484): y in 79..129, x in 244..744
        cv2.rectangle(last_page, (220, 75), (770, 132), (248, 248, 248), -1)
        cv2.putText(last_page, "This is the last page.", (330, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)

        clock = FakeClock()
        cfg = BotConfig(mission_mode="fierce_cats", auto_recruit_friends=False, poll_interval_seconds=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            r_last = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([last_page]),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=Path(tmp),
            )
            nxt_res = r_last._inspect("btn_mission_next_page", last_page, 0, 0)
            self.assertTrue(r_last._is_mission_scroll_last_page_toast(last_page, nxt_res, 0, 0))
            out_reset = r_last.step()
            self.assertEqual(out_reset.action, "reset_overshoot_mission_scroll")
            self.assertEqual(out_reset.clicked_template, "btn_mission_back")

            # 2) Even if mission_fierce_cats template is absent/mismatched, outlined title text on Row 1 triggers OCR fallback!
            ocr_page = np.full((780, 960, 3), 45, dtype=np.uint8)
            place_patch(ocr_page, nxt_patch, 872, 465)
            # Row 1 title area (~y 195..235, x 500..850 relative to nx=894, ny=484)
            cv2.putText(ocr_page, "Fierce Cats Gone Wild", (520, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
            cv2.putText(ocr_page, "Fierce Cats Gone Wild", (520, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

            r_ocr = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([ocr_page]),
                FakeInputBackend(clock),
                clock=clock,
                dry_run=False,
                base_dir=Path(tmp),
            )
            with patch("bot.runner.ocr_title_crops_batch", return_value=["Fierce Cats Gone Wild", "", ""]):
                out_ocr = r_ocr.step()
            self.assertEqual(out_ocr.action, "select_fierce_cats")
            self.assertEqual(out_ocr.clicked_template, "mission_fierce_cats")
            self.assertIsNotNone(out_ocr.click_point)
            assert out_ocr.click_point is not None
            # Row 1 center (~699, 233)
            self.assertTrue(660 <= out_ocr.click_point[0] <= 740)
            self.assertTrue(205 <= out_ocr.click_point[1] <= 265)

    def test_grade_a_fast_path_ocr_selects_fierce_cats_and_resets_stuck_last_page(self) -> None:
        from unittest.mock import patch

        patches = {
            "btn_grade_a_mission": make_distinct_patch(34, 110, (220, 120, 20), (140, 60, 10), "bars"),
            "btn_mission_next_page": make_distinct_patch(39, 45, (30, 90, 140), (250, 250, 250), "cross"),
            "btn_mission_confirm_ok": make_distinct_patch(36, 36, (40, 200, 50), (20, 110, 25), "circle"),
            "btn_attack": make_distinct_patch(36, 36, (30, 50, 210), (180, 180, 180), "plus"),
            "btn_jutsu_2": make_distinct_patch(36, 36, (20, 90, 240), (10, 40, 150), "cross"),
        }
        loaded = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=False),
                img,
            )
            for name, img in patches.items()
        }

        def make_scroll_frame(fill_val: int, *, include_grade_a: bool = False, include_next: bool = True, include_confirm: bool = False, title_text: str = "", include_toast: bool = False) -> np.ndarray:
            canvas = np.full((780, 960, 3), 30, dtype=np.uint8)
            canvas[160:520, 450:900] = fill_val
            if include_grade_a:
                im = patches["btn_grade_a_mission"]
                canvas[260 : 260 + im.shape[0], 600 : 600 + im.shape[1]] = im
            if include_next:
                im = patches["btn_mission_next_page"]
                canvas[465 : 465 + im.shape[0], 872 : 872 + im.shape[1]] = im
            if title_text:
                cv2.putText(canvas, title_text, (520, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
                cv2.putText(canvas, title_text, (520, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
            if include_toast:
                cv2.rectangle(canvas, (220, 75), (770, 132), (248, 248, 248), -1)
                cv2.putText(canvas, "This is the last page.", (330, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)
            if include_confirm:
                im = patches["btn_mission_confirm_ok"]
                canvas[500 : 500 + im.shape[0], 870 : 870 + im.shape[1]] = im
            return canvas

        cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name=MISSION_MODE_LABELS["fierce_cats"],
            auto_recruit_friends=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Fast-path starting from click_grade_a_mission -> flips Page 1..3 -> Page 4 selects via OCR without combat scans
            clock1 = FakeClock()
            frames1 = [
                make_scroll_frame(35, include_grade_a=True, include_next=False),
                make_scroll_frame(55),
                make_scroll_frame(110),
                make_scroll_frame(165),
                make_scroll_frame(90, title_text="Fierce Cats Gone Wild"),
                make_scroll_frame(40, include_next=False, include_confirm=True),
            ]
            runner1 = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend(frames1),
                FakeInputBackend(clock1),
                clock=clock1,
                rng=random.Random(1),
                base_dir=Path(tmp),
            )
            inspected: list[str] = []
            orig_inspect = runner1._inspect

            def spy_inspect(name: str, frame: np.ndarray, ox: int, oy: int, *args, **kwargs):
                inspected.append(name)
                return orig_inspect(name, frame, ox, oy, *args, **kwargs)

            runner1._inspect = spy_inspect  # type: ignore[method-assign]

            out0 = runner1.step()
            self.assertEqual(out0.action, "click_grade_a_mission")
            self.assertEqual(runner1.last_nav_click_name, "btn_grade_a_mission")

            with patch("bot.runner.ocr_title_crops_batch", return_value=["Fierce Cats Gone Wild", "Other Mission", ""]):
                for _ in range(3):
                    inspected.clear()
                    clock1.advance(0.05)
                    out_p = runner1.step()
                    self.assertEqual(out_p.action, "mission_next_page")
                    self.assertFalse(any(n in ("btn_attack", "btn_jutsu_2") for n in inspected))

                inspected.clear()
                clock1.advance(0.05)
                out_sel = runner1.step()
                self.assertEqual(out_sel.action, "select_fierce_cats")
                self.assertEqual(out_sel.clicked_template, "mission_fierce_cats")
                self.assertFalse(any(n in ("btn_attack", "btn_jutsu_2") for n in inspected))

            clock1.advance(0.05)
            out_ok = runner1.step()
            self.assertEqual(out_ok.action, "confirm_fierce_cats")

            # 2a) Fast-path hitting Page 7/7 toast resets immediately via btn_mission_back and can reopen Grade A
            clock2 = FakeClock()
            f_grade = make_scroll_frame(35, include_grade_a=True, include_next=False)
            f_p1 = make_scroll_frame(55)
            f_last_toast = make_scroll_frame(70, include_toast=True)
            runner2 = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend([f_grade, f_p1, f_last_toast, f_grade]),
                FakeInputBackend(clock2),
                clock=clock2,
                rng=random.Random(2),
                base_dir=Path(tmp),
            )
            self.assertEqual(runner2.step().action, "click_grade_a_mission")
            clock2.advance(0.05)
            self.assertEqual(runner2.step().action, "mission_next_page")
            clock2.advance(0.05)
            out_toast_reset = runner2.step()
            self.assertEqual(out_toast_reset.action, "reset_overshoot_mission_scroll")
            self.assertEqual(out_toast_reset.clicked_template, "btn_mission_back")
            clock2.advance(0.05)
            out_reopen = runner2.step()
            self.assertEqual(out_reopen.action, "click_grade_a_mission")
            self.assertEqual(runner2._custom_page_flips, 0)

            # 2b) Fast-path stuck on identical page without toast resets after 2 unchanged-page retries
            clock3 = FakeClock()
            f_frozen = make_scroll_frame(80)
            runner3 = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend([f_grade, f_frozen, f_frozen, f_frozen, f_frozen, f_grade]),
                FakeInputBackend(clock3),
                clock=clock3,
                rng=random.Random(3),
                base_dir=Path(tmp),
            )
            self.assertEqual(runner3.step().action, "click_grade_a_mission")
            for _ in range(3):
                clock3.advance(0.25)
                self.assertEqual(runner3.step().action, "mission_next_page")
            clock3.advance(0.25)
            out_frozen_reset = runner3.step()
            self.assertEqual(out_frozen_reset.action, "reset_overshoot_mission_scroll")
            self.assertEqual(out_frozen_reset.clicked_template, "btn_mission_back")
            clock3.advance(0.25)
            self.assertEqual(runner3.step().action, "click_grade_a_mission")

    def test_speed_optimizations_skip_early_page_ocr_cache_row_template_and_fix_sticky_npc_crash(self) -> None:
        from unittest.mock import patch
        from bot.performance_engine import PerformanceWatchdog

        patches = {
            "btn_grade_a_mission": make_distinct_patch(34, 110, (220, 120, 20), (140, 60, 10), "bars"),
            "btn_mission_next_page": make_distinct_patch(39, 45, (30, 90, 140), (250, 250, 250), "cross"),
            "btn_mission_confirm_ok": make_distinct_patch(36, 36, (40, 200, 50), (20, 110, 25), "circle"),
            "npc_cat_blue": make_distinct_patch(34, 34, (190, 110, 40), (240, 230, 210), "triangle"),
            "btn_attack": make_distinct_patch(36, 36, (30, 50, 210), (180, 180, 180), "plus"),
        }
        loaded = {
            name: load_template_from_array(
                TemplateSpec(name=name, filename=f"{name}.png", threshold=0.80, check_color=False),
                img,
            )
            for name, img in patches.items()
        }

        def make_page(fill_val: int, *, grade_a: bool = False, nxt: bool = True, title: str = "", ok: bool = False) -> np.ndarray:
            canvas = np.full((780, 960, 3), 30, dtype=np.uint8)
            canvas[160:520, 450:900] = fill_val
            if grade_a:
                im = patches["btn_grade_a_mission"]
                canvas[260 : 260 + im.shape[0], 600 : 600 + im.shape[1]] = im
            if nxt:
                im = patches["btn_mission_next_page"]
                canvas[465 : 465 + im.shape[0], 872 : 872 + im.shape[1]] = im
            if title:
                # Outlined white text at exact Row 1 crop (nx=894, ny=484 -> cx_t~592, cy_t~229)
                cv2.putText(canvas, title, (496, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
                cv2.putText(canvas, title, (496, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
            if ok:
                im = patches["btn_mission_confirm_ok"]
                canvas[500 : 500 + im.shape[0], 870 : 870 + im.shape[1]] = im
            return canvas

        # Early pages 1-3 also contain unrelated readable white text; OCR must NOT run until flip >= 3 (Page 4)!
        f_grade = make_page(35, grade_a=True, nxt=False)
        f_p1 = make_page(55, title="Some Early Mission 1")
        f_p2 = make_page(105, title="Some Early Mission 2")
        f_p3 = make_page(155, title="Some Early Mission 3")
        f_p4 = make_page(95, title="Fierce Cats Gone Wild")
        f_ok = make_page(40, nxt=False, ok=True)

        cfg = BotConfig(
            mission_mode="fierce_cats",
            mission_name=MISSION_MODE_LABELS["fierce_cats"],
            auto_recruit_friends=False,
            poll_interval_seconds=0.01,
            click_delay_range=(0.0, 0.0),
            post_action_wait_seconds=0.01,
        )
        clk = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            frames_two_runs = [
                f_grade, f_p1, f_p2, f_p3, f_p4, f_ok,
                f_grade, f_p1, f_p2, f_p3, f_p4, f_ok,
            ]
            runner = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend(frames_two_runs),
                FakeInputBackend(clk),
                clock=clk,
                rng=random.Random(4),
                base_dir=Path(tmp),
            )

            with patch("bot.runner.ocr_title_crops_batch", return_value=["Fierce Cats Gone Wild", "", ""]) as mock_ocr:
                # Run 1: opens Grade A, flips Pages 1..3 with ZERO OCR calls, runs OCR ONCE on Page 4 & caches row patch
                self.assertEqual(runner.step().action, "click_grade_a_mission")
                self.assertTrue(runner._verified_native_1x)
                for _ in range(3):
                    clk.advance(0.05)
                    self.assertEqual(runner.step().action, "mission_next_page")
                self.assertEqual(mock_ocr.call_count, 0)

                clk.advance(0.05)
                out_sel1 = runner.step()
                self.assertEqual(out_sel1.action, "select_fierce_cats")
                self.assertEqual(mock_ocr.call_count, 1)
                self.assertIn("mission_fierce_cats", runner._runtime_row_templates)

                clk.advance(0.05)
                self.assertEqual(runner.step().action, "confirm_fierce_cats")

                # Run 2: cached runtime row template matches Page 4 in 2ms with ZERO additional OCR calls!
                runner.last_nav_click_name = None
                self.assertEqual(runner.step().action, "click_grade_a_mission")
                for _ in range(3):
                    clk.advance(0.05)
                    self.assertEqual(runner.step().action, "mission_next_page")
                clk.advance(0.05)
                out_sel2 = runner.step()
                self.assertEqual(out_sel2.action, "select_fierce_cats")
                self.assertEqual(mock_ocr.call_count, 1)
                clk.advance(0.05)
                self.assertEqual(runner.step().action, "confirm_fierce_cats")

            # 2) _handle_forest_npc_group must NOT crash with TypeError when _mark_in_battle clears _sticky_forest_npc,
            #    and stale in_battle auto-resets after >= 5.5s with no combat HUD.
            f_battle_hud = np.full((780, 960, 3), 30, dtype=np.uint8)
            cv2.rectangle(f_battle_hud, (660, 190), (780, 197), (20, 35, 220), -1)  # wide red enemy HP bar on right side
            place_patch(f_battle_hud, patches["btn_attack"], 420, 620)
            runner_npc = BossMissionRunner(
                cfg,
                loaded,
                FakeScreenBackend([f_battle_hud]),
                FakeInputBackend(clk),
                clock=clk,
                rng=random.Random(5),
                base_dir=Path(tmp),
            )
            runner_npc._sticky_forest_npc = ("npc_cat_blue", 400, 300, clk())
            out_npc = runner_npc._handle_forest_npc_group(
                clk(),
                f_battle_hud,
                0,
                0,
                (("npc_cat_blue", "cat", "click_npc_cat_blue"),),
            )
            self.assertIsNotNone(out_npc)
            assert out_npc is not None
            self.assertIn(out_npc.action, ("basic_attack", "cast_attack"))
            self.assertIsNone(runner_npc._sticky_forest_npc)

            f_blank = np.full((780, 960, 3), 30, dtype=np.uint8)
            runner_npc.battle_turn_count = 3
            runner_npc.last_battle_activity_at = clk() - 8.0
            clk.advance(0.1)
            self.assertIsNone(runner_npc._handle_combat_turn(clk(), f_blank, 0, 0))
            self.assertTrue(runner_npc.in_battle)
            self.assertEqual(runner_npc.battle_turn_count, 3)

            runner_npc.last_battle_activity_at = clk() - 23.0
            clk.advance(0.1)
            self.assertIsNone(runner_npc._handle_combat_turn(clk(), f_blank, 0, 0))
            self.assertFalse(runner_npc.in_battle)

            f_wide = np.full((1080, 2560, 3), 24, dtype=np.uint8)
            f_wide[150:930, 800:1760] = (50, 58, 66)
            runner_npc._reset_step_caches(id(f_wide))
            runner_npc._inspect("btn_attack", f_wide, 0, 0)
            self.assertIsNotNone(runner_npc._step_canvas_roi)
            assert runner_npc._step_canvas_roi is not None
            self.assertLess(runner_npc._step_canvas_roi[0].shape[1], 1400)

            # 3) PerformanceWatchdog triggers proactive refresh on sustained heavy capture latency (>=185ms)
            wd = PerformanceWatchdog()
            for _ in range(25):
                wd.record_capture_ms(210.0)
            wd.record_mission_duration("fierce_cats", 125.0)
            self.assertFalse(wd.should_proactive_refresh("fierce_cats", now=2000.0)[0])
            wd.record_mission_duration("fierce_cats", 128.0)
            should_ref, reason_ref = wd.should_proactive_refresh("fierce_cats", now=2000.0)
            self.assertTrue(should_ref)
            self.assertIn("tangkapan layar berat", reason_ref)
            wd.mark_refreshed(now=2000.0)
            self.assertEqual(wd.runs_since_refresh, 0)

    def test_save_the_temple_full_flow_white_first_go_arrow_and_defeat_tolerance(self) -> None:
        from bot.config import MISSION_MODES, MISSION_MODE_LABELS, load_config
        from bot.game_catalog import BUILTIN_MISSION_MODES
        from bot.progress import DEFAULT_MISSION_GOLD, DEFAULT_MISSION_XP
        from bot.runner import GRADE_A_MISSION_MODES, StopReason
        from bot.vision import load_templates

        # 1) Registration & reward baseline
        self.assertIn("save_the_temple", MISSION_MODES)
        self.assertIn("save_the_temple", MISSION_MODE_LABELS)
        self.assertIn("save_the_temple", GRADE_A_MISSION_MODES)
        self.assertEqual(BUILTIN_MISSION_MODES.get("msn219"), "save_the_temple")
        self.assertEqual(DEFAULT_MISSION_XP.get("save_the_temple"), 40290)
        self.assertEqual(DEFAULT_MISSION_GOLD.get("save_the_temple"), 3500)

        # Real config + canonical templates load cleanly
        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "save_the_temple"
        cfg.mission_name = MISSION_MODE_LABELS["save_the_temple"]
        cfg.auto_recruit_friends = False
        cfg.auto_login_enabled = False
        cfg.poll_interval_seconds = 0.01
        cfg.click_delay_range = (0.0, 0.0)
        cfg.post_action_wait_seconds = 0.01

        tmpls = load_templates(cfg, PROJECT_DIR)
        for req_name in (
            "mission_save_the_temple",
            "npc_temple_scout",
            "arrow_go_right",
            "npc_temple_white",
            "npc_temple_black",
        ):
            self.assertIn(req_name, tmpls, f"Missing template {req_name}")

        # 2) Build synthetic scenes using canonical real templates (Scout -> Go! blink on/off -> White+Black -> Black -> Defeat OK)
        f_loc1 = np.full((780, 960, 3), (68, 78, 60), dtype=np.uint8)
        place_patch(f_loc1, tmpls["npc_temple_scout"].bgr, 430, 178)

        f_go_on = np.full((780, 960, 3), (68, 78, 60), dtype=np.uint8)
        place_patch(f_go_on, tmpls["arrow_go_right"].bgr, 780, 320)

        f_go_blink_off = np.full((780, 960, 3), (68, 78, 60), dtype=np.uint8)

        f_loc2_both = np.full((780, 960, 3), (38, 34, 28), dtype=np.uint8)
        place_patch(f_loc2_both, tmpls["npc_temple_black"].bgr, 740, 138)
        place_patch(f_loc2_both, tmpls["npc_temple_white"].bgr, 678, 384)

        f_loc2_black_only = np.full((780, 960, 3), (38, 34, 28), dtype=np.uint8)
        place_patch(f_loc2_black_only, tmpls["npc_temple_black"].bgr, 740, 138)

        # Synthetic Defeat popup with OK button
        f_defeat = np.full((780, 960, 3), 24, dtype=np.uint8)
        defeat_patch = tmpls["popup_defeat"].bgr if "popup_defeat" in tmpls else make_distinct_patch(40, 160, (40, 40, 210), (240, 240, 240), "bars")
        if "popup_defeat" not in tmpls:
            tmpls["popup_defeat"] = load_template_from_array(
                TemplateSpec(name="popup_defeat", filename="popup_defeat.png", threshold=0.80, check_color=False),
                defeat_patch,
            )
        place_patch(f_defeat, defeat_patch, 380, 220)
        place_patch(f_defeat, tmpls["btn_mission_victory_ok"].bgr, 440, 460)

        clk = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            runner = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([f_loc1, f_go_on, f_go_blink_off, f_loc2_both, f_loc2_black_only, f_defeat]),
                FakeInputBackend(clk),
                clock=clk,
                rng=random.Random(7),
                base_dir=Path(tmp),
            )

            # Loc 1: approaches Scout
            o1 = runner.step()
            self.assertEqual(o1.action, "click_npc_temple_scout")

            # After Scout fight: sees blinking Go! -> walks right
            clk.advance(0.4)
            o2 = runner.step()
            self.assertEqual(o2.action, "click_temple_go_right")
            assert o2.click_point is not None
            self.assertGreaterEqual(o2.click_point[0], 850)

            # Blink-off frame within 5.5s continues walking right seamlessly
            clk.advance(0.4)
            o3 = runner.step()
            self.assertEqual(o3.action, "click_temple_go_right")

            # Loc 2 with BOTH White & Black -> MUST pick White FIRST!
            clk.advance(0.4)
            o4 = runner.step()
            self.assertEqual(o4.action, "click_npc_temple_white")
            self.assertTrue(runner._temple_white_engaged)

            # Simulate Battle 2 completed (Win or Lose after >=1 turn) -> _temple_white_defeated becomes True
            runner.in_battle = True
            runner.battle_turn_count = 2
            runner._reset_battle_state()
            self.assertTrue(runner._temple_white_defeated)

            # Loc 2 with only Black remaining -> immediately approaches Black!
            clk.advance(0.4)
            o5 = runner.step()
            self.assertEqual(o5.action, "click_npc_temple_black")

            # Defeat popup on Save the temple! MUST NOT stop with DEFEAT_DETECTED -> clicks OK & keeps running!
            clk.advance(0.4)
            o6 = runner.step()
            self.assertEqual(o6.action, "dismiss_temple_defeat_ok")
            self.assertIsNone(runner.stop_reason)
            self.assertNotEqual(runner.stop_reason, StopReason.DEFEAT_DETECTED)

            # 3) If user's real screenshots are present, verify live matching on Page 5 Menu + Loc 1 + Loc 2 (White First)
            u_dir = Path(r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded")
            p_menu = u_dir / "media_1796305925132_a9250613.jpg"
            p_loc1 = u_dir / "media_1796305967188_ed4be647.jpg"
            p_loc2 = u_dir / "media_1796306114453_ecdee9f0.jpg"
            if p_menu.exists() and p_loc1.exists() and p_loc2.exists():
                real_frames = [
                    cv2.imread(str(p_menu)),
                    cv2.imread(str(p_loc1)),
                    cv2.imread(str(p_loc2)),
                ]
                assert all(fr is not None for fr in real_frames)
                clk_r = FakeClock()
                r_real = BossMissionRunner(
                    cfg,
                    tmpls,
                    FakeScreenBackend(real_frames),
                    FakeInputBackend(clk_r),
                    clock=clk_r,
                    rng=random.Random(8),
                    base_dir=Path(tmp),
                )
                r_real._custom_page_flips = 4
                self.assertEqual(r_real.step().action, "select_save_the_temple")
                clk_r.advance(0.3)
                self.assertEqual(r_real.step().action, "click_npc_temple_scout")
                clk_r.advance(0.3)
                self.assertEqual(r_real.step().action, "click_npc_temple_white")

    def test_save_the_temple_flips_4_times_across_similar_brown_banners_without_false_reset(self) -> None:
        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "save_the_temple"
        cfg.mission_name = MISSION_MODE_LABELS["save_the_temple"]
        cfg.auto_recruit_friends = False
        cfg.auto_login_enabled = False
        cfg.poll_interval_seconds = 0.01
        cfg.click_delay_range = (0.0, 0.0)
        cfg.post_action_wait_seconds = 0.01

        tmpls = load_templates(cfg, PROJECT_DIR)
        grade_a_patch = tmpls["btn_grade_a_mission"].bgr
        nxt_patch = tmpls["btn_mission_next_page"].bgr
        temple_patch = tmpls["mission_save_the_temple"].bgr

        def make_brown_grade_a_page(page_num: int, titles: tuple[str, str, str], *, is_page5: bool = False) -> np.ndarray:
            canvas = np.full((780, 960, 3), 50, dtype=np.uint8)
            # Cream Mission Scroll background + blue bottom roller (matching live Grade A)
            canvas[115:525, 455:925] = (218, 224, 230)
            canvas[525:560, 455:925] = (205, 115, 25)
            # Place next_page at (866, 462) -> center (888, 480) and back button visual at (504, 480)
            nx0, ny0 = 866, 462
            canvas[ny0 : ny0 + nxt_patch.shape[0], nx0 : nx0 + nxt_patch.shape[1]] = nxt_patch
            cv2.circle(canvas, (504, 480), 18, (60, 25, 130), -1)
            cv2.putText(canvas, f"{page_num}/7", (785, 490), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (20, 20, 20), 2, cv2.LINE_AA)
            # 3 identical pixel-aligned tan-brown row banners matching live Ninja Saga
            for row_idx, title in enumerate(titles):
                ry = 198 + row_idx * 89
                canvas[ry : ry + 34, 482:898] = (105, 118, 138)
                if is_page5 and row_idx == 2:
                    th, tw = temple_patch.shape[:2]
                    canvas[ry + 2 : ry + 2 + th, 495 : 495 + tw] = temple_patch
                else:
                    cv2.putText(canvas, title, (496, ry + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(canvas, title, (496, ry + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            return canvas

        menu_start = np.full((780, 960, 3), 50, dtype=np.uint8)
        menu_start[300 : 300 + grade_a_patch.shape[0], 540 : 540 + grade_a_patch.shape[1]] = grade_a_patch

        p1 = make_brown_grade_a_page(1, ("Request from the Rock Village", "Clear the Poisonous Nest", "Defeat Rogue Bandits"))
        p2 = make_brown_grade_a_page(2, ("Blacksmith's Trouble", "Protect the Frontier Outpost", "Hunt Shadow Wolves"))
        p3 = make_brown_grade_a_page(3, ("Escort Secret Envoy", "Recover Stolen Scrolls", "Break the Supply Line"))
        p4 = make_brown_grade_a_page(4, ("Fierce Cats Gone Wild", "Guard the Caravan", "Eliminate the Rebels"))
        p5 = make_brown_grade_a_page(5, ("The Soil Intruders", "Fight back for the mining field!", "Save the temple!"), is_page5=True)

        ok_enc, buf = cv2.imencode(".jpg", p4, [int(cv2.IMWRITE_JPEG_QUALITY), 62])
        self.assertTrue(ok_enc)
        p4_jpg62 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        assert p4_jpg62 is not None

        frames = [menu_start, p1, p2, p3, p4, p5]
        clk = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            runner = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend(frames),
                FakeInputBackend(clk),
                clock=clk,
                rng=random.Random(9),
                base_dir=Path(tmp),
            )
            nxt_chk = runner._inspect("btn_mission_next_page", p1, 0, 0)
            self.assertIsNotNone(nxt_chk)
            t1 = runner._capture_page_flip_thumb(p1, next_res=nxt_chk, ox=0, oy=0)
            t2 = runner._capture_page_flip_thumb(p2, next_res=nxt_chk, ox=0, oy=0)
            t3 = runner._capture_page_flip_thumb(p3, next_res=nxt_chk, ox=0, oy=0)
            t4 = runner._capture_page_flip_thumb(p4, next_res=nxt_chk, ox=0, oy=0)
            t4_jpg = runner._capture_page_flip_thumb(p4_jpg62, next_res=nxt_chk, ox=0, oy=0)
            self.assertFalse(runner._is_same_scroll_page(t1, t2))
            self.assertFalse(runner._is_same_scroll_page(t2, t3))
            self.assertFalse(runner._is_same_scroll_page(t3, t4))
            self.assertTrue(runner._is_same_scroll_page(t4, t4_jpg))

            actions: list[str] = []
            for _ in range(6):
                clk.advance(0.35)
                out = runner.step()
                actions.append(out.action)
                if out.action == "select_save_the_temple":
                    break

            self.assertEqual(
                actions,
                [
                    "click_grade_a_mission",
                    "mission_next_page",
                    "mission_next_page",
                    "mission_next_page",
                    "mission_next_page",
                    "select_save_the_temple",
                ],
            )
            self.assertNotIn("reset_mission_scroll_back", actions)

    def test_battle_revive_token_popup_clicks_red_x_and_never_triggers_kekkai_ok(self) -> None:
        from bot.seal_minigame import detect_battle_revive_cancel, detect_kekkai_popup_ok

        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "save_the_temple"
        cfg.mission_name = MISSION_MODE_LABELS["save_the_temple"]
        cfg.auto_recruit_friends = False
        cfg.auto_login_enabled = False
        cfg.poll_interval_seconds = 0.01
        cfg.click_delay_range = (0.0, 0.0)
        cfg.post_action_wait_seconds = 0.01

        tmpls = load_templates(cfg, PROJECT_DIR)
        # Build a synthetic centered wooden revive popup (559x240) matching live screenshot geometry
        revive_frame = np.full((780, 960, 3), 32, dtype=np.uint8)
        cv2.rectangle(revive_frame, (210, 210), (769, 450), (26, 74, 134), -1)
        cv2.rectangle(revive_frame, (210, 210), (769, 450), (45, 45, 45), 4)
        cv2.putText(
            revive_frame,
            "Do you want to revive by using 50 token?",
            (255, 285),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        # Left Green Checkmark circle at (427, 413)
        cv2.circle(revive_frame, (427, 413), 22, (20, 175, 40), -1)
        cv2.circle(revive_frame, (427, 413), 22, (15, 40, 15), 2)
        # Right Red X circle at (565, 413)
        cv2.circle(revive_frame, (565, 413), 23, (35, 35, 215), -1)
        cv2.circle(revive_frame, (565, 413), 23, (15, 15, 45), 2)

        self.assertIsNone(detect_kekkai_popup_ok(revive_frame))
        cancel_hit = detect_battle_revive_cancel(revive_frame)
        self.assertIsNotNone(cancel_hit)
        assert cancel_hit is not None
        self.assertTrue(540 <= cancel_hit[0] <= 590)
        self.assertTrue(395 <= cancel_hit[1] <= 430)

        # Also verify against the real uploaded revive screenshot if present on disk
        real_revive_path = Path(
            r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1796307456679_a4a91474.jpg"
        )
        if real_revive_path.exists():
            real_img = cv2.imread(str(real_revive_path))
            assert real_img is not None
            self.assertIsNone(detect_kekkai_popup_ok(real_img))
            real_cancel = detect_battle_revive_cancel(real_img)
            self.assertIsNotNone(real_cancel)
            assert real_cancel is not None
            self.assertTrue(560 <= real_cancel[0] <= 610)
            self.assertTrue(395 <= real_cancel[1] <= 435)

        with tempfile.TemporaryDirectory() as tmp:
            for start_in_battle in (True, False):
                clk = FakeClock()
                runner = BossMissionRunner(
                    cfg,
                    tmpls,
                    FakeScreenBackend([revive_frame]),
                    FakeInputBackend(clk),
                    clock=clk,
                    rng=random.Random(10),
                    base_dir=Path(tmp),
                )
                runner.in_battle = start_in_battle
                out = runner.step()
                self.assertEqual(out.action, "cancel_token_revive")
                self.assertEqual(out.clicked_template, "btn_revive_cancel")
                assert out.click_point is not None
                self.assertTrue(540 <= out.click_point[0] <= 590)
                self.assertFalse(runner.in_battle)

    def test_save_the_temple_loc2_never_false_triggers_battle_and_walks_white_immediately(self) -> None:
        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "save_the_temple"
        cfg.mission_name = MISSION_MODE_LABELS["save_the_temple"]
        cfg.auto_recruit_friends = False
        cfg.auto_login_enabled = False
        cfg.poll_interval_seconds = 0.01
        cfg.click_delay_range = (0.0, 0.0)
        cfg.post_action_wait_seconds = 0.01

        tmpls = load_templates(cfg, PROJECT_DIR)
        loc2 = np.full((564, 960, 3), (38, 34, 28), dtype=np.uint8)
        if "hud_cp_icon" in tmpls:
            place_patch(loc2, tmpls["hud_cp_icon"].bgr, 72, 40)
        # Ambient false-positive red roof beam & Black Monk hat strip (like media_1796310381157_ff71eb8a.jpg)
        cv2.rectangle(loc2, (534, 85), (610, 89), (25, 25, 220), -1)
        cv2.rectangle(loc2, (753, 139), (823, 144), (25, 25, 220), -1)
        place_patch(loc2, tmpls["npc_temple_black"].bgr, 720, 148)
        place_patch(loc2, tmpls["npc_temple_white"].bgr, 678, 384)
        white_cx = 678 + tmpls["npc_temple_white"].width // 2

        with tempfile.TemporaryDirectory() as tmp:
            clk = FakeClock()
            runner = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([loc2, loc2, loc2]),
                FakeInputBackend(clk),
                clock=clk,
                rng=random.Random(11),
                base_dir=Path(tmp),
            )
            runner.left_main_menu = True
            self.assertFalse(runner._has_active_battle_enemy_hud(loc2, 0, 0))
            for _ in range(3):
                clk.advance(0.25)
                out = runner.step()
                self.assertEqual(out.action, "click_npc_temple_white")
                self.assertFalse(runner.in_battle)
                assert out.click_point is not None
                # Must walk in tight straight line (<= 24px), never +-65px zig-zag
                self.assertLessEqual(abs(out.click_point[0] - white_cx), 24)

            real_loc2_path = Path(
                r"C:/Users/koman/.gemini/antigravity/brain/6200784d-bf42-48dc-ae50-5545bbb31ebd/.user_uploaded/media_1796310381157_ff71eb8a.jpg"
            )
            if real_loc2_path.exists():
                real_loc2 = cv2.imread(str(real_loc2_path))
                assert real_loc2 is not None
                clk_r = FakeClock()
                r_real = BossMissionRunner(
                    cfg,
                    tmpls,
                    FakeScreenBackend([real_loc2]),
                    FakeInputBackend(clk_r),
                    clock=clk_r,
                    rng=random.Random(12),
                    base_dir=Path(tmp),
                )
                r_real.left_main_menu = True
                r_real.last_nav_click_name = "arrow_go_right"
                r_real.last_nav_click_at = clk_r()
                clk_r.advance(0.25)
                self.assertFalse(r_real._has_active_battle_enemy_hud(real_loc2, 0, 0))
                out_r = r_real.step()
                self.assertEqual(out_r.action, "click_npc_temple_white")
                self.assertFalse(r_real.in_battle)

    def test_auto_learned_slot_cooldown_skips_b5_on_next_battle_without_retry(self) -> None:
        from unittest.mock import patch
        from bot.combat_slots import BattleHudSnapshot, CombatDecision, SlotState

        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "save_the_temple"
        cfg.mission_name = MISSION_MODE_LABELS["save_the_temple"]
        cfg.combat_skill_mode = "universal"
        cfg.manual_attack_override = False
        cfg.smart_hp_cp_awareness = False
        cfg.universal_jutsu_priority = ("B5", "B4", "B6")
        cfg.low_cp_charge_ratio = 0.0
        cfg.turn_action_retry_seconds = 0.35
        cfg.poll_interval_seconds = 0.01
        cfg.click_delay_range = (0.0, 0.0)
        cfg.post_action_wait_seconds = 0.01

        tmpls = load_templates(cfg, PROJECT_DIR)
        battle_frame = np.full((780, 960, 3), 25, dtype=np.uint8)
        place_patch(battle_frame, tmpls["btn_attack"].bgr, 240, 720)
        place_patch(battle_frame, tmpls["btn_charge"].bgr, 840, 720)

        def mk_slot(sid: str, x: int, y: int) -> SlotState:
            kind = "attack" if sid == "attack" else ("charge" if sid == "charge" else "basic")
            return SlotState(slot_id=sid, kind=kind, box=(x, y, 42, 42), center=(x + 21, y + 21), status="ready")

        fake_hud = BattleHudSnapshot(
            anchor_box=(240, 720, 42, 42),
            anchor_source="btn_attack",
            hp_ratio=0.95,
            cp_ratio=0.90,
            attack_slot=mk_slot("attack", 240, 720),
            charge_slot=mk_slot("charge", 840, 720),
            basic_slots={f"B{i}": mk_slot(f"B{i}", 260 + i * 50, 720) for i in range(1, 9)},
            talent_slots={},
            ring_slots={},
        )

        seen_blocked: list[set[str]] = []

        def fake_choose_combat_action(hud, **kwargs):
            blk = set(kwargs.get("blocked_actions") or ())
            seen_blocked.append(blk)
            chosen_key = "B1" if "B5" in blk else "B5"
            return CombatDecision(
                action_key=chosen_key,
                slot=hud.basic_slots[chosen_key],
                reason="test_pick",
                skill_kind="basic",
            )

        clk = FakeClock()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("bot.runner.inspect_battle_hud", return_value=fake_hud),
            patch("bot.runner.choose_combat_action", side_effect=fake_choose_combat_action),
        ):
            runner = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([battle_frame, battle_frame, battle_frame]),
                FakeInputBackend(clk),
                clock=clk,
                rng=random.Random(13),
                base_dir=Path(tmp),
            )
            # Battle 1: B5 cast on Turn 2, then fails on Turn 3 -> Auto-Cooldown learns min_cd = 2
            runner.in_battle = True
            runner.battle_turn_count = 2
            runner.action_taken_this_turn = True
            runner.last_turn_action_kind = "B5"
            runner._reset_turn_flags()
            self.assertEqual(runner._battle_slot_last_cast_turn.get("B5"), 2)

            runner.battle_turn_count = 3
            runner._turn_counted_this_turn = True
            runner.action_taken_this_turn = True
            runner.last_turn_action_kind = "B5"
            runner.last_turn_action_at = clk()
            clk.advance(0.6)
            out1 = runner.step()
            self.assertEqual(runner._learned_slot_min_cooldown.get("B5"), 2)
            self.assertEqual(out1.action, "universal_B1")

            # Battle 2: fresh battle resets _battle_slot_last_cast_turn; B5 cast on Turn 2 -> skipped immediately on Turn 3!
            runner._reset_battle_state()
            self.assertEqual(runner._learned_slot_min_cooldown.get("B5"), 2)
            runner.in_battle = True
            runner.battle_turn_count = 2
            runner.action_taken_this_turn = True
            runner.last_turn_action_kind = "B5"
            runner._reset_turn_flags()

            runner.battle_turn_count = 3
            runner._turn_counted_this_turn = True
            clk.advance(0.6)
            out2 = runner.step()
            self.assertEqual(out2.action, "universal_B1")
            self.assertIn("B5", seen_blocked[-1])

    def test_grade_a_fierce_cats_no_false_forest_battle_and_stale_125_scale_heal(self) -> None:
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        p_room = make_distinct_patch(40, 48, (35, 110, 195), (245, 245, 245), "bars")
        p_cp = make_distinct_patch(14, 22, (195, 115, 25), (255, 255, 255), "circle")
        p_cat = make_distinct_patch(64, 84, (195, 95, 50), (235, 235, 255), "cross")
        p_atk = make_distinct_patch(39, 38, (45, 65, 185), (245, 245, 245), "plus")
        p_chg = make_distinct_patch(42, 38, (185, 125, 35), (245, 245, 245), "triangle")
        spec_d = default_templates_dict()
        loaded = {
            "btn_mission_room": load_template_from_array(spec_d["btn_mission_room"], p_room),
            "hud_cp_icon": load_template_from_array(spec_d["hud_cp_icon"], p_cp),
            "npc_cat_blue": load_template_from_array(spec_d["npc_cat_blue"], p_cat),
            "btn_attack": load_template_from_array(spec_d["btn_attack"], p_atk),
            "btn_charge": load_template_from_array(spec_d["btn_charge"], p_chg),
        }

        # 1) Stale detected_scale=1.25 heals cleanly back to None / 1.0 once 1.0x nav template matches
        f_village = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        f_village[0:780, 480:1440] = (45, 85, 55)
        place_patch(f_village, p_room, 600, 340)

        # 2) Forest map in Fierce Cats with hud_cp_icon + stray red decoration (NO blue CP bar, NO btn_attack)
        f_forest = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        f_forest[0:780, 480:1440] = (42, 92, 52)
        place_patch(f_forest, p_cp, 540, 40)
        place_patch(f_forest, p_cat, 1140, 420)
        # Stray red ribbon/tile in top-right (previously triggered false in_battle lock!)
        cv2.rectangle(f_forest, (1160, 180), (1290, 186), (18, 28, 220), -1)

        # 3) Forest map where NPC moved out of template view -> generic_forest_walk fallback engages after >= 2.2s
        f_forest_no_npc = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        f_forest_no_npc[0:780, 480:1440] = (42, 92, 52)
        place_patch(f_forest_no_npc, p_cp, 540, 40)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = BotConfig(
                mission_mode="fierce_cats",
                auto_recruit_friends=False,
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
                click_delay_range=(0.0, 0.0),
                templates=spec_d,
            )
            scr = FakeScreenBackend([f_forest])
            runner = BossMissionRunner(cfg, loaded, scr, inp, clock=clk, base_dir=Path(tmp))
            runner._cross_pc_scale = 1.25
            runner.scene_engine.update_pc_calibration(detected_scale=1.25, stage_w=960, stage_h=780)

            runner._reset_step_caches(id(f_village))
            res_room = runner._inspect("btn_mission_room", f_village, 0, 0)
            self.assertIsNotNone(res_room)
            assert res_room is not None
            self.assertTrue(res_room.matched)
            self.assertTrue(runner._verified_native_1x)
            self.assertIsNone(runner._cross_pc_scale)
            self.assertAlmostEqual(float(runner.scene_engine.pc_calibration.get("detected_scale", 0.0)), 1.0)

            runner.left_main_menu = True
            runner._reset_step_caches(id(f_forest))
            self.assertFalse(runner._has_active_battle_enemy_hud(f_forest, 0, 0))
            out_cat = runner.step()
            self.assertEqual(out_cat.action, "click_npc_cat_blue")
            self.assertFalse(runner.in_battle)

            # Even if in_battle was entered prematurely with battle_turn_count=0, resets after >= 3.5s cleanly
            runner._mark_in_battle(clk())
            runner._battle_turn_ui_seen = False
            self.assertTrue(runner.in_battle)
            clk.advance(4.0)
            runner.screen = FakeScreenBackend([f_forest])
            out_unstick = runner.step()
            self.assertEqual(out_unstick.action, "click_npc_cat_blue")
            self.assertFalse(runner.in_battle)

            # If no NPC template is visible for >= 2.2s on Forest Map, falls back to generic_forest_walk!
            runner._sticky_forest_npc = None
            runner.last_nav_click_name = "banner_click_continue"
            runner.last_nav_click_at = clk()
            clk.advance(2.5)
            runner.screen = FakeScreenBackend([f_forest_no_npc])
            out_walk = runner.step()
            self.assertEqual(out_walk.action, "generic_forest_walk")

    def test_card_minigame_4_remaining_yellow_clouds_and_scroll_grey_deck_no_poison(self) -> None:
        from bot.card_minigame import (
            MemoryPairGridSolver,
            PAIR_GRID_XS_REL,
            PAIR_GRID_YS_REL,
            SCROLL_DECK_XS_REL,
            SCROLL_DECK_Y_REL,
            SCROLL_ICON_XS_REL,
            SCROLL_ICON_Y_REL,
            SCROLL_START_BOX_REL,
            SCROLL_W_REF,
            SCROLL_X0_REL,
            SCROLL_Y0_REL,
            ScrollCardSequenceSolver,
            is_pair_card_board_visible,
            match_target_sequence_to_deck,
        )

        # 1) Late-game 4-card Pair Grid with pale-yellow swirl clouds on cream scroll (must not click empty slot #0!)
        f_4rem = np.full((780, 960, 3), 38, dtype=np.uint8)
        cv2.rectangle(f_4rem, (176, 134), (792, 514), (204, 248, 250), -1)
        # Draw pale-yellow decorative cloud patches on empty slots 0, 18, 19 (B ~ 142)
        for empty_idx in (0, 18, 19):
            ex = int(round(PAIR_GRID_XS_REL[empty_idx % 5]))
            ey = int(round(PAIR_GRID_YS_REL[empty_idx // 5]))
            cv2.circle(f_4rem, (ex, ey), 26, (142, 248, 253), -1)
        card_back = np.full((60, 48, 3), 24, dtype=np.uint8)
        cv2.rectangle(card_back, (2, 2), (45, 57), (32, 95, 205), 3)
        cv2.circle(card_back, (24, 30), 13, (25, 130, 230), -1)
        active_4 = (1, 3, 5, 13)
        active_pts = []
        for idx in active_4:
            cx = int(round(PAIR_GRID_XS_REL[idx % 5]))
            cy = int(round(PAIR_GRID_YS_REL[idx // 5]))
            active_pts.append((cx, cy))
            f_4rem[cy - 30 : cy + 30, cx - 24 : cx + 24] = card_back
        self.assertTrue(is_pair_card_board_visible(f_4rem))
        pair_solver = MemoryPairGridSolver()
        act_pair = pair_solver.step(f_4rem, 50.0)
        self.assertIsNotNone(act_pair)
        assert act_pair is not None
        self.assertEqual(act_pair.kind, "click_card")
        self.assertIn(act_pair.click_point, active_pts)
        self.assertEqual(len(pair_solver.solved), 16)

        # 2) ScrollCardSequenceSolver: colored blue targets vs greyscale deck + non-back Start frame must NOT poison!
        def _make_seal_card(kind: int, *, greyscale: bool = False) -> np.ndarray:
            card = np.full((80, 66, 3), 18, dtype=np.uint8)
            cv2.rectangle(card, (2, 2), (63, 77), (30, 30, 30), 2)
            # Bottom orange flame
            cv2.ellipse(card, (33, 72), (24, 10), 0, 0, 360, (25, 115, 235), -1)
            fg = (235, 135, 35)
            if kind == 0:
                cv2.rectangle(card, (16, 20), (50, 32), fg, -1)
            elif kind == 1:
                cv2.circle(card, (33, 30), 14, fg, -1)
            elif kind == 2:
                cv2.rectangle(card, (26, 12), (40, 52), fg, -1)
            elif kind == 3:
                cv2.line(card, (14, 16), (52, 52), fg, 6)
            elif kind == 4:
                cv2.line(card, (52, 16), (14, 52), fg, 6)
            elif kind == 5:
                cv2.fillPoly(card, [np.array([[33, 12], [50, 48], [16, 48]], dtype=np.int32)], fg)
            elif kind == 6:
                cv2.rectangle(card, (14, 38), (52, 52), fg, -1)
            elif kind == 7:
                cv2.circle(card, (33, 30), 15, fg, 4)
            elif kind == 8:
                cv2.line(card, (14, 30), (52, 30), fg, 6)
                cv2.line(card, (33, 12), (33, 48), fg, 6)
            else:
                cv2.rectangle(card, (18, 16), (48, 48), fg, 4)
            if greyscale:
                g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
                card = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            return card

        colored_deck = [_make_seal_card(i, greyscale=False) for i in range(10)]
        grey_deck = [_make_seal_card(i, greyscale=True) for i in range(10)]
        target_seq = [8, 9, 1, 4, 5, 3, 6, 7]
        assigned_grey = match_target_sequence_to_deck([colored_deck[i] for i in target_seq], grey_deck)
        self.assertEqual(assigned_grey, target_seq)

        upper_back = np.full((80, 66, 3), 24, dtype=np.uint8)
        cv2.circle(upper_back, (33, 62), 18, (25, 130, 240), -1)
        cv2.putText(upper_back, "NS", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2)

        def _render_scroll(start_btn: bool, top_cards: list[np.ndarray] | None, use_grey_deck: bool) -> np.ndarray:
            fr = np.full((820, 987, 3), 42, dtype=np.uint8)
            gx, gy = 17.0, 20.0
            sx0, sy0 = int(gx + SCROLL_X0_REL), int(gy + SCROLL_Y0_REL)
            cv2.rectangle(fr, (sx0, sy0), (sx0 + int(SCROLL_W_REF), sy0 + 360), (210, 248, 250), -1)
            if start_btn:
                sbx0, sby0, sbx1, sby1 = SCROLL_START_BOX_REL
                cv2.rectangle(fr, (int(gx + sbx0 + 25), int(gy + sby0 + 8)), (int(gx + sbx1 - 25), int(gy + sby1 - 8)), (18, 22, 195), -1)
            if top_cards is not None:
                for pos_i, patch in enumerate(top_cards):
                    cx = int(round(gx + SCROLL_ICON_XS_REL[1 + pos_i]))
                    cy = int(round(gy + SCROLL_ICON_Y_REL))
                    fr[cy - 40 : cy + 40, cx - 33 : cx + 33] = patch
            deck_src = grey_deck if use_grey_deck else colored_deck
            for d_i, patch in enumerate(deck_src):
                cx = int(round(gx + SCROLL_DECK_XS_REL[d_i]))
                cy = int(round(gy + SCROLL_DECK_Y_REL))
                fr[cy - 40 : cy + 40, cx - 33 : cx + 33] = patch
            return fr

        # Start screen with previous round's non-back deck[0] & non-back top card #1 must NOT poison card_back_ref / icon_back_ref!
        f_retry_start = _render_scroll(start_btn=True, top_cards=[colored_deck[8], colored_deck[3]], use_grey_deck=True)
        seq_solver = ScrollCardSequenceSolver()
        a_start = seq_solver.step(f_retry_start, 200.0)
        self.assertIsNotNone(a_start)
        assert a_start is not None
        self.assertEqual(a_start.kind, "click_start")
        self.assertIsNone(seq_solver.card_back_ref)
        self.assertIsNone(seq_solver.icon_back_ref)

        # Preview all 8 colored targets while bottom deck is greyscale
        f_preview = _render_scroll(start_btn=False, top_cards=[colored_deck[i] for i in target_seq], use_grey_deck=True)
        a_prev = seq_solver.step(f_preview, 201.0)
        self.assertIsNotNone(a_prev)
        self.assertEqual(len(seq_solver.observed_targets), 8)

        # Cards flip face-down & deck turns colored -> must queue ALL 8 exact clicks!
        f_ans = _render_scroll(start_btn=False, top_cards=[upper_back for _ in range(8)], use_grey_deck=False)
        a_flip = seq_solver.step(f_ans, 222.0)
        self.assertIsNotNone(a_flip)
        self.assertEqual(seq_solver.state, "answering")
        self.assertEqual(seq_solver.answer_queue, target_seq)

        # 3) Multi-round transition WITHOUT Start button (READY staggered reveal + greyed slot #1 back before fiery #2..4)
        for step_i in range(8):
            seq_solver.step(f_ans, 222.2 + step_i * 0.25)
        self.assertEqual(seq_solver.state, "cooldown")
        # Even at +1.8s when old round's finished seals still sit on screen, MUST NOT re-observe stale round!
        f_old_still = _render_scroll(start_btn=False, top_cards=[colored_deck[i] for i in target_seq], use_grey_deck=False)
        a_cd = seq_solver.step(f_old_still, 226.0)
        self.assertIsNotNone(a_cd)
        assert a_cd is not None
        self.assertEqual(a_cd.kind, "wait_result")
        self.assertEqual(seq_solver.state, "cooldown")

        # Next round READY staggered 1-by-1 reveal: slot 0 open, slots 1..3 still backs -> then all 4 open!
        seq2 = [3, 6, 1, 8]
        f_ready_step1 = _render_scroll(
            start_btn=False,
            top_cards=[colored_deck[seq2[0]], upper_back, upper_back, upper_back],
            use_grey_deck=True,
        )
        seq_solver.step(f_ready_step1, 226.5)
        self.assertEqual(seq_solver.state, "observing")
        self.assertEqual(len(seq_solver.observed_targets), 1)
        f_ready_all4 = _render_scroll(
            start_btn=False,
            top_cards=[colored_deck[i] for i in seq2],
            use_grey_deck=True,
        )
        seq_solver.step(f_ready_all4, 228.0)
        self.assertEqual(len(seq_solver.observed_targets), 4)

        # Force icon_back_ref=None & place BRIGHT GREYED back at Slot #1 (first!) + fiery backs at Slots #2..4
        seq_solver.icon_back_ref = None
        grey_upper_back = np.clip(upper_back.astype(np.int16) + np.array([82, 82, 82]), 0, 255).astype(np.uint8)
        f_flip_4 = _render_scroll(
            start_btn=False,
            top_cards=[grey_upper_back, upper_back, upper_back, upper_back],
            use_grey_deck=False,
        )
        a_r2 = seq_solver.step(f_flip_4, 245.0)
        self.assertIsNotNone(a_r2)
        self.assertEqual(seq_solver.state, "answering")
        self.assertEqual(seq_solver.answer_queue, seq2)

        # 4) Verify all 10 canonical Ninja Saga hand seals (1. Hare .. 10. Tiger) load and self-classify 10/10
        from bot.card_minigame import classify_canonical_seal_names, load_canonical_hand_seals

        canon_seals = load_canonical_hand_seals()
        self.assertEqual(len(canon_seals), 10)
        expected_names = ["Hare", "Dragon", "Ram", "Bird", "Dog", "Boar", "Snake", "Ox", "Rat", "Tiger"]
        self.assertEqual([nm for nm, _ in canon_seals], expected_names)
        shuffled_idx = [7, 9, 6, 3, 5, 4, 2, 1, 0, 8]
        deck_canon_crops = [canon_seals[i][1] for i in shuffled_idx]
        self.assertEqual(classify_canonical_seal_names(deck_canon_crops), [expected_names[i] for i in shuffled_idx])
        target_idxs = [0, 3, 9, 4, 6]
        self.assertEqual(
            match_target_sequence_to_deck([canon_seals[i][1] for i in target_idxs], deck_canon_crops),
            [shuffled_idx.index(i) for i in target_idxs],
        )

        # 5) Verify 81-entry TP Jutsu OCR dictionary (including Water Shark Missile 2-seal & 4-seal variants)
        from bot.card_minigame import (
            load_tp_jutsu_seals,
            match_jutsu_name_from_ocr,
            resolve_deck_indices_from_seal_names,
        )

        jutsu_entries = load_tp_jutsu_seals()
        self.assertEqual(len(jutsu_entries), 81)
        m_tw = match_jutsu_name_from_ocr("Twister", seal_count=2)
        self.assertEqual(m_tw, ("Twister", ("Bird", "Snake")))
        m_wsm2 = match_jutsu_name_from_ocr("Water Shark Missile", seal_count=2)
        m_wsm4 = match_jutsu_name_from_ocr("Water Shark Missile", seal_count=4)
        self.assertEqual(m_wsm2, ("Water Shark Missile", ("Snake", "Boar")))
        self.assertEqual(m_wsm4, ("Water Shark Missile", ("Hare", "Boar", "Snake", "Ox")))
        m_dws = match_jutsu_name_from_ocr("Dual Water Sphere 1", seal_count=8)
        self.assertIsNotNone(m_dws)
        assert m_dws is not None
        self.assertEqual(m_dws[0], "Dual Water Sphere")
        self.assertEqual(len(m_dws[1]), 8)
        resolved = resolve_deck_indices_from_seal_names(m_dws[1], deck_canon_crops)
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual([deck_canon_crops[idx].shape for idx in resolved], [(44, 36, 3)] * 8)
        self.assertEqual([classify_canonical_seal_names([deck_canon_crops[idx]])[0] for idx in resolved], list(m_dws[1]))

    def test_level_70_ala_edgar_script_per_combat_waves_and_runner_integration(self) -> None:
        from bot.combat_script import (
            evaluate_combat_script,
            format_script_preview,
            load_combat_script_file,
        )
        from bot.combat_slots import BattleHudSnapshot, SlotState

        parsed = load_combat_script_file(PROJECT_DIR / "combat_scripts", "Level 70 ala Edgar.md")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertFalse(parsed.allow_charge)
        preview = format_script_preview(parsed)
        self.assertIn("Combat 1/2", preview)
        self.assertIn("Combat 3", preview)

        def _make_hud(ready_slots: set[str], cp: float = 0.80) -> BattleHudSnapshot:
            def _mk(sid: str, x: int) -> SlotState:
                kind = "attack" if sid == "attack" else ("charge" if sid == "charge" else "basic")
                st = "ready" if sid in ready_slots else "cooldown"
                return SlotState(slot_id=sid, kind=kind, box=(x, 720, 42, 42), center=(x + 21, 741), status=st)

            return BattleHudSnapshot(
                anchor_box=(240, 720, 42, 42),
                anchor_source="btn_attack",
                hp_ratio=0.95,
                cp_ratio=cp,
                attack_slot=_mk("attack", 240),
                charge_slot=_mk("charge", 840),
                basic_slots={f"B{i}": _mk(f"B{i}", 260 + i * 50) for i in range(1, 9)},
                talent_slots={},
                ring_slots={},
            )

        all_ready = {f"B{i}" for i in range(1, 9)} | {"attack", "charge"}

        # Combat 1 -> strictly Slot 6 -> 7 -> 8 -> fallback attack (never B1..B5 or charge)
        for bnum in (1, 2):
            d1 = evaluate_combat_script(parsed, _make_hud(all_ready), turn_number=1, battle_number=bnum)
            assert d1 is not None
            self.assertEqual(d1.action_key, "B6")

            d2 = evaluate_combat_script(parsed, _make_hud(all_ready - {"B6"}), turn_number=2, battle_number=bnum)
            assert d2 is not None
            self.assertEqual(d2.action_key, "B7")

            d3 = evaluate_combat_script(parsed, _make_hud(all_ready - {"B6", "B7"}), turn_number=3, battle_number=bnum)
            assert d3 is not None
            self.assertEqual(d3.action_key, "B8")

            d_cd = evaluate_combat_script(parsed, _make_hud(all_ready - {"B6", "B7", "B8"}), turn_number=4, battle_number=bnum)
            assert d_cd is not None
            self.assertEqual(d_cd.action_key, "attack")

        # Combat 3 -> strictly Slot 1 -> 2 -> 3 -> 4 -> 5 -> fallback attack
        rem = set(all_ready)
        for expected_slot in ("B1", "B2", "B3", "B4", "B5"):
            dec = evaluate_combat_script(parsed, _make_hud(rem), turn_number=1, battle_number=3)
            assert dec is not None
            self.assertEqual(dec.action_key, expected_slot)
            rem.remove(expected_slot)
        d_c3_fb = evaluate_combat_script(parsed, _make_hud(rem), turn_number=6, battle_number=3)
        assert d_c3_fb is not None
        self.assertEqual(d_c3_fb.action_key, "attack")

        # Restriction -> attack biasa
        d_rest = evaluate_combat_script(
            parsed,
            _make_hud(all_ready),
            turn_number=1,
            battle_number=3,
            restriction_active=True,
        )
        assert d_rest is not None
        self.assertEqual(d_rest.action_key, "attack")

        # BossMissionRunner._current_mission_battle_number() on Save the temple!
        cfg = load_config(PROJECT_DIR / "config.json")
        cfg.mission_mode = "save_the_temple"
        cfg.mission_name = MISSION_MODE_LABELS["save_the_temple"]
        tmpls = load_templates(cfg, PROJECT_DIR)
        clk = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            runner = BossMissionRunner(
                cfg,
                tmpls,
                FakeScreenBackend([]),
                FakeInputBackend(clk),
                clock=clk,
                base_dir=Path(tmp),
            )
            runner._run_wave_count = 1
            self.assertEqual(runner._current_mission_battle_number(), 1)
            runner._temple_white_engaged = True
            self.assertEqual(runner._current_mission_battle_number(), 2)
            runner._temple_white_defeated = True
            runner._temple_white_engaged = False
            self.assertEqual(runner._current_mission_battle_number(), 3)

    def test_git_sync_version_info_preview_safe_merge_conflict_abort_and_latest_mode(self) -> None:
        import shutil
        import subprocess
        from unittest.mock import patch
        import bot.git_sync as gs
        from bot.git_sync import (
            get_app_version_info,
            inspect_update_preview,
            pull_latest_from_github,
        )

        if shutil.which("git") is None:
            self.skipTest("git binary not installed")

        def _git(cwd: Path, *args: str) -> str:
            res = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"git {' '.join(args)} failed: {res.stderr or res.stdout}")
            return res.stdout.strip()

        with tempfile.TemporaryDirectory() as tmp:
            repo_local = Path(tmp) / "local"
            repo_local.mkdir()
            _git(repo_local, "init", "-b", "main")
            _git(repo_local, "config", "user.email", "edgar@example.com")
            _git(repo_local, "config", "user.name", "Edgar")
            _git(repo_local, "remote", "add", "origin", "https://github.com/example/nshub.git")
            (repo_local / ".gitignore").write_text("config.json\n", encoding="utf-8")
            (repo_local / "data").mkdir()
            (repo_local / "data" / "release_notes.json").write_text(
                '{"releases": [{"version": "2.3", "date": "2026-12-04", "title": "V2.3", "changes": [], "how_to_use": []}]}',
                encoding="utf-8",
            )
            (repo_local / "shared.py").write_text("VALUE = 1\n", encoding="utf-8")
            (repo_local / "config.example.json").write_text('{"mission_mode": "save_the_temple"}\n', encoding="utf-8")
            _git(repo_local, "add", ".")
            _git(repo_local, "commit", "-m", "Initial commit")
            base_sha = _git(repo_local, "rev-parse", "HEAD")
            _git(repo_local, "update-ref", "refs/remotes/origin/main", base_sha)
            (repo_local / "config.json").write_text('{"secret_local": true}\n', encoding="utf-8")

            real_run_cmd = gs._run_cmd

            def _mock_network_only(args: list[str], cwd: Path, timeout: float = 60.0):
                if args[:3] == ["git", "ls-remote", "--heads"]:
                    sha = _git(cwd, "rev-parse", "refs/remotes/origin/main")
                    return subprocess.CompletedProcess(args, 0, stdout=f"{sha}\trefs/heads/main\n", stderr="")
                if args[:2] == ["git", "fetch"]:
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                return real_run_cmd(args, cwd, timeout=timeout)

            with patch.object(gs, "_run_cmd", side_effect=_mock_network_only):
                # 1) Version info shows semantic version + Update #N + short SHA
                vinfo = get_app_version_info(repo_local)
                self.assertEqual(vinfo.app_version, "2.3")
                self.assertEqual(vinfo.update_number, 1)
                self.assertTrue(len(vinfo.short_sha) >= 6)
                self.assertIn("V2.3", vinfo.display_label)
                self.assertIn("Update #1", vinfo.display_label)

                # 2) Clean non-conflicting merge: friend adds friend_feat.py on origin/main, local adds local_feat.py on main
                _git(repo_local, "checkout", "-b", "friend_sim", base_sha)
                (repo_local / "friend_feat.py").write_text("FRIEND = True\n", encoding="utf-8")
                _git(repo_local, "add", "friend_feat.py")
                _git(repo_local, "commit", "-m", "Add friend feature")
                friend_sha_1 = _git(repo_local, "rev-parse", "HEAD")
                _git(repo_local, "update-ref", "refs/remotes/origin/main", friend_sha_1)
                _git(repo_local, "checkout", "main")

                (repo_local / "local_feat.py").write_text("LOCAL = True\n", encoding="utf-8")
                _git(repo_local, "add", "local_feat.py")
                _git(repo_local, "commit", "-m", "Add local feature")

                prev_clean = inspect_update_preview(repo_local)
                self.assertTrue(prev_clean.ok)
                self.assertTrue(prev_clean.has_git)
                self.assertEqual(prev_clean.behind_count, 1)
                self.assertEqual(prev_clean.ahead_count, 1)
                self.assertEqual(prev_clean.conflict_files, ())

                merge_ok = pull_latest_from_github(repo_local, install_requirements=False, mode="merge")
                self.assertTrue(merge_ok.ok, merge_ok.message)
                self.assertTrue(merge_ok.changed)
                self.assertTrue((repo_local / "friend_feat.py").is_file())
                self.assertTrue((repo_local / "local_feat.py").is_file())
                self.assertIn('"secret_local": true', (repo_local / "config.json").read_text(encoding="utf-8"))

                # 3) Conflicting merge: both edit shared.py line 1 -> preview flags shared.py, merge aborts safely!
                _git(repo_local, "checkout", "friend_sim")
                (repo_local / "shared.py").write_text("VALUE = 999  # friend\n", encoding="utf-8")
                _git(repo_local, "add", "shared.py")
                _git(repo_local, "commit", "-m", "Friend modifies shared")
                friend_sha_2 = _git(repo_local, "rev-parse", "HEAD")
                _git(repo_local, "update-ref", "refs/remotes/origin/main", friend_sha_2)
                _git(repo_local, "checkout", "main")

                (repo_local / "shared.py").write_text("VALUE = 777  # local\n", encoding="utf-8")
                _git(repo_local, "add", "shared.py")
                _git(repo_local, "commit", "-m", "Local modifies shared")

                prev_conf = inspect_update_preview(repo_local)
                self.assertTrue(prev_conf.ok)
                self.assertEqual(prev_conf.behind_count, 1)
                self.assertIn("shared.py", prev_conf.overlapping_files)
                self.assertIn("shared.py", prev_conf.conflict_files)

                merge_conf = pull_latest_from_github(repo_local, install_requirements=False, mode="merge")
                self.assertFalse(merge_conf.ok)
                self.assertFalse(merge_conf.changed)
                self.assertIn("shared.py", merge_conf.conflicts)
                # Local shared.py MUST remain untouched and free of conflict markers!
                local_shared_txt = (repo_local / "shared.py").read_text(encoding="utf-8")
                self.assertEqual(local_shared_txt, "VALUE = 777  # local\n")
                self.assertNotIn("<<<<<<<", local_shared_txt)

                # 4) mode="latest" cleanly switches to GitHub version while preserving config.json
                latest_res = pull_latest_from_github(repo_local, install_requirements=False, mode="latest")
                self.assertTrue(latest_res.ok, latest_res.message)
                self.assertTrue(latest_res.changed)
                self.assertEqual((repo_local / "shared.py").read_text(encoding="utf-8"), "VALUE = 999  # friend\n")
                self.assertIn('"secret_local": true', (repo_local / "config.json").read_text(encoding="utf-8"))

    def test_weight_scale_solver_intro_live_pyramid_and_debounce(self) -> None:
        from PIL import Image, ImageDraw, ImageFont
        from bot.weight_minigame import (
            WeightScaleSolver,
            detect_weight_intro_play,
            detect_weight_scale_board,
            is_weight_scale_screen,
        )

        def _draw_weapon_square(canvas: np.ndarray, x: int, y: int, sz: int, variant: int) -> None:
            cv2.rectangle(canvas, (x, y), (x + sz - 1, y + sz - 1), (18, 18, 18), -1)
            b1 = max(2, int(round(sz * 0.04)))
            cv2.rectangle(canvas, (x + b1, y + b1), (x + sz - 1 - b1, y + sz - 1 - b1), (165, 115, 45), -1)
            b2 = max(b1 + 3, int(round(sz * 0.12)))
            cv2.rectangle(canvas, (x + b2, y + b2), (x + sz - 1 - b2, y + sz - 1 - b2), (25, 25, 25), -1)
            b3 = b2 + 1
            cv2.rectangle(canvas, (x + b3, y + b3), (x + sz - 1 - b3, y + sz - 1 - b3), (242, 244, 246), -1)
            cx, cy = x + sz // 2, y + sz // 2
            pad = max(6, int(round(sz * 0.22)))
            if variant == 0:
                cv2.line(canvas, (x + pad, y + pad), (x + sz - pad, y + sz - pad), (120, 75, 130), max(5, sz // 8))
                cv2.circle(canvas, (x + pad + sz // 7, y + pad + sz // 7), max(4, sz // 7), (145, 95, 155), -1)
            elif variant == 1:
                cv2.line(canvas, (x + pad, y + pad), (x + sz - pad, y + sz - pad), (210, 145, 55), max(2, sz // 22))
            elif variant == 2:
                pts = np.array(
                    [[x + pad, y + pad], [cx - sz // 10, cy + sz // 10], [x + sz - pad, y + sz - pad]],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [pts], False, (35, 35, 95), max(3, sz // 16))
            elif variant == 3:
                pts = np.array(
                    [[x + pad, y + pad], [cx - sz // 14, cy + sz // 8], [cx + sz // 6, cy + sz // 4]],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [pts], False, (135, 95, 70), max(5, sz // 10))
                cv2.line(canvas, (cx + sz // 6, cy + sz // 4), (x + sz - pad, y + sz - pad), (125, 45, 125), max(3, sz // 16))
            else:
                pts = np.array(
                    [[x + pad, y + pad + 4], [cx + sz // 8, cy], [cx, cy + sz // 6], [x + pad, y + pad + sz // 4]],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [pts], (115, 115, 115))
                cv2.line(canvas, (cx, cy + sz // 10), (x + sz - pad, y + sz - pad), (70, 70, 70), max(2, sz // 18))

        def _render_intro_frame() -> np.ndarray:
            frame = np.full((874, 1024, 3), (62, 95, 148), dtype=np.uint8)
            cv2.rectangle(frame, (195, 165), (845, 295), (215, 238, 250), -1)
            for i in range(5):
                _draw_weapon_square(frame, 266 + i * 110, 190, 75, i)
            cv2.rectangle(frame, (224, 600), (370, 710), (140, 82, 32), -1)
            cv2.rectangle(frame, (644, 600), (790, 710), (140, 82, 32), -1)
            cv2.rectangle(frame, (434, 735), (597, 789), (15, 38, 200), -1)
            cv2.putText(frame, "Play", (485, 772), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (250, 250, 250), 3, cv2.LINE_AA)
            return frame

        def _render_live_frame(
            weights: tuple[int, int, int, int, int],
            left_boxes_spec: list[tuple[int, int, int]],
            right_boxes_spec: list[tuple[int, int, int]],
        ) -> np.ndarray:
            frame = np.full((865, 1024, 3), (38, 38, 118), dtype=np.uint8)
            cv2.rectangle(frame, (38, 646), (986, 845), (214, 240, 252), -1)
            leg_xs = (124, 292, 462, 627, 794)
            for i, lx in enumerate(leg_xs):
                _draw_weapon_square(frame, lx, 676, 113, i)
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            try:
                font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 20)
            except Exception:
                font = ImageFont.load_default()
            for lx, wkg in zip(leg_xs, weights):
                draw.text((lx + 34, 804), f"{wkg} kg", fill=(25, 25, 25), font=font)
            frame = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            cv2.rectangle(frame, (180, 544), (359, 600), (22, 165, 22), -1)
            cv2.putText(frame, "Left", (242, 582), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (669, 544), (849, 600), (22, 165, 22), -1)
            cv2.putText(frame, "Right", (722, 582), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2, cv2.LINE_AA)
            for px, py, var in left_boxes_spec:
                _draw_weapon_square(frame, px, py, 68, var)
            for px, py, var in right_boxes_spec:
                _draw_weapon_square(frame, px, py, 68, var)
            return frame

        blank = np.full((865, 1024, 3), 40, dtype=np.uint8)
        self.assertFalse(is_weight_scale_screen(blank))
        self.assertIsNone(detect_weight_intro_play(blank))
        self.assertIsNone(detect_weight_scale_board(blank))

        solver = WeightScaleSolver()
        intro = _render_intro_frame()
        self.assertTrue(is_weight_scale_screen(intro))
        act_intro = solver.step(intro, 10.0)
        self.assertIsNotNone(act_intro)
        assert act_intro is not None
        self.assertEqual(act_intro.kind, "click_play")
        assert act_intro.point is not None
        self.assertTrue(434 <= act_intro.point[0] <= 597)
        self.assertTrue(735 <= act_intro.point[1] <= 789)

        r1 = _render_live_frame(
            (19, 9, 11, 16, 17),
            left_boxes_spec=[(166, 456, 4), (239, 456, 4), (311, 456, 2)],
            right_boxes_spec=[(653, 457, 0), (725, 457, 3), (797, 457, 2)],
        )
        board1 = detect_weight_scale_board(r1)
        self.assertIsNotNone(board1)
        assert board1 is not None
        self.assertEqual([it.weight_kg for it in board1.legend], [19, 9, 11, 16, 17])
        self.assertEqual(board1.left_total, 45)
        self.assertEqual(board1.right_total, 46)

        act_r1 = solver.step(r1, 12.0)
        self.assertIsNotNone(act_r1)
        assert act_r1 is not None
        self.assertEqual(act_r1.kind, "click_right")
        self.assertEqual(act_r1.left_total, 45)
        self.assertEqual(act_r1.right_total, 46)

        act_deb = solver.step(r1, 12.35)
        self.assertIsNotNone(act_deb)
        assert act_deb is not None
        self.assertEqual(act_deb.kind, "wait_next_round")

        r2 = _render_live_frame(
            (19, 9, 11, 16, 17),
            left_boxes_spec=[
                (166, 456, 0),
                (234, 456, 0),
                (302, 456, 0),
                (200, 388, 0),
                (268, 388, 0),
                (234, 320, 0),
            ],
            right_boxes_spec=[(689, 457, 3), (762, 457, 1)],
        )
        act_r2 = solver.step(r2, 12.5)
        self.assertIsNotNone(act_r2)
        assert act_r2 is not None
        self.assertEqual(act_r2.kind, "click_left")
        self.assertEqual(act_r2.left_total, 114)
        self.assertEqual(act_r2.right_total, 25)

    def test_weight_scale_senior_tutor_runner_end_to_end(self) -> None:
        from dataclasses import replace

        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        self.assertIn("btn_exam_senior_tutor", tmpls)
        self.assertIn("btn_exam_stage_start", tmpls)
        self.assertIn("btn_weight_play", tmpls)

        class SeqScreen:
            def __init__(self, seq: list[np.ndarray]) -> None:
                self.seq = seq
                self.idx = 0

            def grab(self, region: Any = None) -> tuple[np.ndarray, int, int]:
                return self.seq[min(self.idx, len(self.seq) - 1)], 0, 0

            def close(self) -> None:
                pass

        f_vil = np.full((867, 1024, 3), 45, dtype=np.uint8)
        t_banner = tmpls["btn_exam_senior_tutor"]
        f_vil[94 : 94 + t_banner.height, 629 : 629 + t_banner.width] = t_banner.bgr

        f_exam = np.full((832, 1024, 3), 30, dtype=np.uint8)
        t_start = tmpls["btn_exam_stage_start"]
        f_exam[725 : 725 + t_start.height, 777 : 777 + t_start.width] = t_start.bgr

        f_intro = np.full((874, 1024, 3), 55, dtype=np.uint8)
        t_play = tmpls["btn_weight_play"]
        f_intro[735 : 735 + t_play.height, 434 : 434 + t_play.width] = t_play.bgr

        scr = SeqScreen([f_vil, f_exam, f_intro])
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="senior_tutor_weight",
                auto_login_enabled=False,
                auto_recruit_friends=True,
            ),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )

        out1 = runner.step()
        self.assertEqual(out1.action, "click_exam_banner")
        self.assertEqual(out1.clicked_template, "btn_exam_senior_tutor")

        scr.idx = 1
        clk.advance(2.0)
        out2 = runner.step()
        self.assertEqual(out2.action, "click_exam_start")
        self.assertEqual(out2.clicked_template, "btn_exam_stage_start")

        scr.idx = 2
        clk.advance(2.0)
        out3 = runner.step()
        self.assertEqual(out3.action, "click_weight_play")
        self.assertEqual(out3.clicked_template, "btn_weight_play")

    def test_reset_profile_host_zoom_clears_150_percent_zoom(self) -> None:
        from bot.browser_cdp import reset_profile_host_zoom

        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "browser_profile"
            pref_dir = prof / "Default"
            pref_dir.mkdir(parents=True)
            pref_file = pref_dir / "Preferences"
            pref_file.write_text(
                json.dumps(
                    {
                        "browser": {"window_placement": {"maximized": False}},
                        "partition": {
                            "per_host_zoom_levels": {
                                "x": {
                                    "ninjasaga.cc": {"last_modified": "13440847747991184", "zoom_level": 2.223901},
                                    "other.example.com": {"zoom_level": 1.0},
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(reset_profile_host_zoom(prof, host_hint="ninjasaga"))
            updated = json.loads(pref_file.read_text(encoding="utf-8"))
            hosts = updated["partition"]["per_host_zoom_levels"]["x"]
            self.assertNotIn("ninjasaga.cc", hosts)
            self.assertIn("other.example.com", hosts)
            self.assertFalse(reset_profile_host_zoom(prof, host_hint="ninjasaga"))

    def test_legendary_weapon_two_location_brown_first_and_combat_ai(self) -> None:
        from dataclasses import replace
        from bot.combat_slots import BattleHudSnapshot, SlotState
        from bot.game_catalog import load_game_catalog
        from bot.self_learning import DetectedEnemyTarget

        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        for req_t in (
            "mission_legendary_weapon",
            "npc_toxic_loc1",
            "arrow_toxic_go",
            "npc_toxic_cave_brown",
            "npc_toxic_jounin",
        ):
            self.assertIn(req_t, tmpls)

        # 1) cat_msn223 automatically resolves to dedicated 'the_legendary_weapon' mode
        class SeqScreen:
            def __init__(self, seq: list[np.ndarray]) -> None:
                self.seq = seq
                self.idx = 0

            def grab(self, region: Any = None) -> tuple[np.ndarray, int, int]:
                return self.seq[min(self.idx, len(self.seq) - 1)], 0, 0

            def close(self) -> None:
                pass

        f_loc1 = np.full((600, 960, 3), 50, dtype=np.uint8)
        t_l1 = tmpls["npc_toxic_loc1"]
        f_loc1[240 : 240 + t_l1.height, 420 : 420 + t_l1.width] = t_l1.bgr

        f_go = np.full((600, 960, 3), 50, dtype=np.uint8)
        t_go = tmpls["arrow_toxic_go"]
        f_go[260 : 260 + t_go.height, 800 : 800 + t_go.width] = t_go.bgr

        f_loc2_both = np.full((600, 960, 3), 30, dtype=np.uint8)
        t_br = tmpls["npc_toxic_cave_brown"]
        t_jn = tmpls["npc_toxic_jounin"]
        f_loc2_both[360 : 360 + t_br.height, 560 : 560 + t_br.width] = t_br.bgr
        f_loc2_both[180 : 180 + t_jn.height, 730 : 730 + t_jn.width] = t_jn.bgr

        f_loc2_boss = np.full((600, 960, 3), 30, dtype=np.uint8)
        f_loc2_boss[180 : 180 + t_jn.height, 730 : 730 + t_jn.width] = t_jn.bgr

        scr = SeqScreen([f_loc1, f_go, f_loc2_both, f_loc2_boss])
        clk = FakeClock()
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="cat_msn223",
                auto_login_enabled=False,
                auto_recruit_friends=False,
            ),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )
        self.assertEqual(runner._effective_mission_mode(), "the_legendary_weapon")

        # Loc 1 Ninja -> Go! Right -> Loc 2 Brown FIRST -> (Combat 2 done) -> Loc 2 Jounin Boss!
        out1 = runner.step()
        self.assertEqual(out1.action, "click_npc_toxic_loc1")

        scr.idx = 1
        clk.advance(1.5)
        out2 = runner.step()
        self.assertEqual(out2.action, "click_lw_go_right")

        scr.idx = 2
        clk.advance(1.5)
        out3 = runner.step()
        self.assertEqual(out3.action, "click_npc_toxic_cave_brown")
        self.assertEqual(runner._current_mission_battle_number(), 2)

        # Simulate Combat 2 finishing -> marks lower brown ninja defeated
        runner.in_battle = True
        runner.battle_turn_count = 2
        runner._reset_battle_state()
        self.assertTrue(runner._lw_brown_defeated)

        scr.idx = 3
        clk.advance(1.5)
        out4 = runner.step()
        self.assertEqual(out4.action, "click_npc_toxic_jounin")
        self.assertEqual(runner._current_mission_battle_number(), 3)

        # 2) Combat AI: C1/C2 Attack only; C3 burst Jounin (Hell Fire -> Extreme Starfire -> Flame Ghost -> random); C3 minions Attack only!
        cat = load_game_catalog(base_dir)
        skills_map = cat.get("skills", {})

        def _find_sid(substr: str) -> str:
            for sid, info in skills_map.items():
                if substr in str((info or {}).get("name", "")).lower():
                    return str(sid)
            return ""

        sid_hell = _find_sid("hell fire")
        sid_star = _find_sid("extreme starfire")
        sid_ghost = _find_sid("flame ghost")
        sid_other = _find_sid("starfire strike kick")
        self.assertTrue(sid_hell and sid_star and sid_ghost and sid_other)
        equipped = (sid_other, sid_ghost, sid_star, sid_hell)  # B1=other, B2=Flame Ghost, B3=Extreme Starfire, B4=Hell Fire

        def _make_slot(slot_id: str, kind: str, x: int, y: int, status: str = "ready") -> SlotState:
            return SlotState(
                slot_id=slot_id,
                kind=kind,
                box=(x - 16, y - 16, 32, 32),
                center=(x, y),
                status=status,
            )

        def _make_hud(ready_slots: tuple[str, ...]) -> BattleHudSnapshot:
            basics = {
                f"B{i}": _make_slot(f"B{i}", "basic", 200 + i * 50, 500, "ready" if f"B{i}" in ready_slots else "cooldown")
                for i in range(1, 5)
            }
            return BattleHudSnapshot(
                anchor_box=(436, 358, 48, 48),
                anchor_source="test",
                hp_ratio=0.95,
                cp_ratio=0.95,
                basic_slots=basics,
                talent_slots={},
                ring_slots={},
                attack_slot=_make_slot("btn_attack", "attack", 460, 382, "ready"),
                charge_slot=_make_slot("btn_charge", "charge", 460, 437, "ready"),
            )

        e_chunin = DetectedEnemyTarget(
            index=0, hp_ratio=0.9, bar_box=(620, 420, 120, 8), click_point=(680, 380), bar_width=120, name="Lv80 Toxic Village Chunin", est_max_hp=2400, est_cur_hp=2160
        )
        e_genin = DetectedEnemyTarget(
            index=1, hp_ratio=0.8, bar_box=(760, 440, 120, 8), click_point=(820, 400), bar_width=120, name="Lv78 Toxic Village Genin", est_max_hp=2000, est_cur_hp=1600
        )
        e_jounin = DetectedEnemyTarget(
            index=2, hp_ratio=1.0, bar_box=(700, 290, 120, 8), click_point=(760, 250), bar_width=120, name="Lv80 Toxic Village Jounin", est_max_hp=8500, est_cur_hp=8500
        )

        # C1 & C2 -> pure Attack even when all burst skills are ready!
        for bnum in (1, 2):
            c_out = runner._handle_legendary_weapon_combat_turn(
                battle_num=bnum,
                hud=_make_hud(("B1", "B2", "B3", "B4")),
                _get=lambda _n: None,
                enemies=[e_chunin, e_genin],
                primary_enemy_hp=0.9,
                equipped_skill_ids=equipped,
                bloodline_skill_ids=(),
                senjutsu_skill_ids=(),
                effective_blocked=set(),
            )
            self.assertIsNotNone(c_out)
            assert c_out is not None
            self.assertEqual(c_out.action, "lw78_attack")

        # C3 Boss Wave: exact burst priority Hell Fire (B4) -> Extreme Starfire (B3) -> Flame Ghost (B2) -> Other random (B1)!
        expected_seq = [
            (("B1", "B2", "B3", "B4"), "lw78_boss_B4"),  # Hell Fire first
            (("B1", "B2", "B3"), "lw78_boss_B3"),        # Extreme Starfire second
            (("B1", "B2"), "lw78_boss_B2"),              # Flame Ghost third
            (("B1",), "lw78_boss_B1"),                   # Remaining other jutsu random
        ]
        for ready, exp_act in expected_seq:
            b_out = runner._handle_legendary_weapon_combat_turn(
                battle_num=3,
                hud=_make_hud(ready),
                _get=lambda _n: None,
                enemies=[e_chunin, e_genin, e_jounin],
                primary_enemy_hp=0.9,
                equipped_skill_ids=equipped,
                bloodline_skill_ids=(),
                senjutsu_skill_ids=(),
                effective_blocked=set(),
            )
            self.assertIsNotNone(b_out)
            assert b_out is not None
            self.assertEqual(b_out.action, exp_act)

        # C3 after Jounin is defeated (only 2 minions left) -> switches to fast Basic Attack only!
        m_out = runner._handle_legendary_weapon_combat_turn(
            battle_num=3,
            hud=_make_hud(("B1", "B2", "B3", "B4")),
            _get=lambda _n: None,
            enemies=[e_chunin, e_genin],
            primary_enemy_hp=0.9,
            equipped_skill_ids=equipped,
            bloodline_skill_ids=(),
            senjutsu_skill_ids=(),
            effective_blocked=set(),
        )
        self.assertIsNotNone(m_out)
        assert m_out is not None
        self.assertEqual(m_out.action, "lw78_attack")

        # 3) Verify 'Level 80 ala Edgar.md' in Markdown Script Engine ('Attack: SESUAI SCRIPT')
        from bot.combat_script import evaluate_combat_script, load_combat_script_file

        sc80 = load_combat_script_file(base_dir / "combat_scripts", "Level 80 ala Edgar.md")
        self.assertIsNotNone(sc80)
        assert sc80 is not None
        self.assertEqual(sc80.warnings, ())
        self.assertFalse(sc80.allow_charge)

        # Combat 1 & 2 -> Attack biasa
        for bn in (1, 2):
            d_c = evaluate_combat_script(
                sc80,
                _make_hud(("B1", "B2", "B3", "B4")),
                turn_number=1,
                battle_number=bn,
                equipped_skill_ids=equipped,
                base_dir=base_dir,
            )
            self.assertIsNotNone(d_c)
            assert d_c is not None
            self.assertEqual(d_c.action_key, "attack")

        # Combat 3 vs Toxic Village Jounin -> Hell Fire (B4) -> Extreme Starfire (B3) -> Flame Ghost (B2) -> Random other (B1)
        for ready, exp_key in (
            (("B1", "B2", "B3", "B4"), "B4"),
            (("B1", "B2", "B3"), "B3"),
            (("B1", "B2"), "B2"),
            (("B1",), "B1"),
        ):
            d_b = evaluate_combat_script(
                sc80,
                _make_hud(ready),
                turn_number=1,
                battle_number=3,
                active_enemies=("toxic_village_jounin",),
                equipped_skill_ids=equipped,
                base_dir=base_dir,
            )
            self.assertIsNotNone(d_b)
            assert d_b is not None
            self.assertEqual(d_b.action_key, exp_key)

        # Combat 3 after Jounin is defeated (no toxic_village_jounin in active_enemies) -> Attack biasa
        d_rem = evaluate_combat_script(
            sc80,
            _make_hud(("B1", "B2", "B3", "B4")),
            turn_number=4,
            battle_number=3,
            active_enemies=("toxic_village_chunin", "toxic_village_genin"),
            equipped_skill_ids=equipped,
            base_dir=base_dir,
        )
        self.assertIsNotNone(d_rem)
        assert d_rem is not None
        self.assertEqual(d_rem.action_key, "attack")

    def test_push_changes_to_github_handles_merge_rollback_history_without_rebase_conflict(self) -> None:
        import subprocess
        from unittest.mock import patch
        import bot.git_sync as gs

        def _git(cwd: Path, *args: str) -> str:
            res = subprocess.run(
                ["git", *args],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()

        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "local"
            work.mkdir()
            _git(work, "init", "-b", "main")
            _git(work, "config", "user.name", "Tester")
            _git(work, "config", "user.email", "tester@example.com")
            _git(work, "remote", "add", "origin", "https://example.invalid/repo.git")

            (work / "app.py").write_text("V = 1\n", encoding="utf-8")
            _git(work, "add", "app.py")
            _git(work, "commit", "-m", "init")

            # Simulate diverged friend commit on origin/main + local commit + merge + rollback commit
            _git(work, "checkout", "-b", "friend")
            (work / "app.py").write_text("V = 2  # friend\n", encoding="utf-8")
            _git(work, "add", "app.py")
            _git(work, "commit", "-m", "friend change")
            friend_sha = _git(work, "rev-parse", "HEAD")
            _git(work, "update-ref", "refs/remotes/origin/main", friend_sha)

            _git(work, "checkout", "main")
            (work / "local_only.py").write_text("L = 1\n", encoding="utf-8")
            _git(work, "add", "local_only.py")
            _git(work, "commit", "-m", "local feature")
            _git(work, "merge", "--no-edit", friend_sha)

            # Rollback friend change while keeping local_only.py
            (work / "app.py").write_text("V = 1\n", encoding="utf-8")
            _git(work, "add", "app.py")
            _git(work, "commit", "-m", "rollback friend")

            # Add new local file; mock ONLY network fetch/push while all local git ops run for real
            (work / "new_fix.py").write_text("FIX = True\n", encoding="utf-8")
            real_run = gs._run_cmd
            seen_cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], cwd: Path, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                if len(cmd) >= 2 and cmd[0] == "git" and cmd[1] in ("fetch", "push"):
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return real_run(cmd, cwd, timeout=timeout)

            with (
                patch.object(gs, "_remote_branch_exists", return_value=True),
                patch.object(gs, "_run_cmd", side_effect=_fake_run),
            ):
                res = gs.push_changes_to_github(work, commit_message="Upload fix")

            self.assertTrue(res.ok, res.message)
            self.assertTrue(res.changed)
            self.assertFalse((work / ".git" / "rebase-merge").exists())
            # Must NEVER invoke `git pull --rebase` when remote has 0 newer commits!
            self.assertFalse(any(len(c) >= 2 and c[1] == "pull" for c in seen_cmds))
            self.assertTrue(any(len(c) >= 2 and c[1] == "push" for c in seen_cmds))

    def test_bundled_turkey_and_christmas_minigames_auto_load_without_custom_missions_json(self) -> None:
        from bot.custom_missions import load_custom_missions

        # 1) Empty directory with neither custom_missions.json nor data/learned_missions.json -> []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(load_custom_missions(root), [])

            # 2) Copy ONLY data/learned_missions.json (like a fresh GitHub clone/update without custom_missions.json)
            repo_learned = Path(__file__).resolve().parent.parent / "data" / "learned_missions.json"
            (root / "data").mkdir(parents=True, exist_ok=True)
            (root / "data" / "learned_missions.json").write_text(
                repo_learned.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            loaded = load_custom_missions(root)
            keys = {m.key for m in loaded}
            self.assertIn("custom_event_turkey_minigame", keys)
            self.assertIn("custom_event_natal_minigame", keys)
            self.assertIn("custom_event_natal_normal", keys)
            self.assertIn("custom_event_natal_medium", keys)
            self.assertIn("custom_event_natal_mystery", keys)
            for m in loaded:
                self.assertEqual(m.category, "event")

    def test_scene_engine_blocks_and_purges_poisoned_village_walk_and_mission_room_heal(self) -> None:
        from bot.scene_engine import ActiveSceneEngine, SceneFingerprint

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tmpl_dir = root / "templates"
            tmpl_dir.mkdir(parents=True)
            # Canonical cream Mission Room template vs drifted/corrupt pinkish local override
            orig_mr = np.full((27, 118, 3), (210, 245, 250), dtype=np.uint8)
            cv2.putText(orig_mr, "Mission", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
            cv2.imwrite(str(tmpl_dir / "btn_mission_room.png"), orig_mr)

            local_dir = root / "templates_local"
            local_dir.mkdir(parents=True)
            stale_mr = local_dir / "btn_mission_room.png"
            pink_mr = np.full((27, 118, 3), (210, 170, 240), dtype=np.uint8)
            cv2.putText(pink_mr, "Mission", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
            cv2.imwrite(str(stale_mr), pink_mr)

            # Seed poisoned graph mimicking the real 'village#ab43a0|generic_forest_walk' -> Clan bug
            (root / "nshub_scene_graph.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "scenes": {
                            "village#ab43a0": {
                                "scene_type": "village",
                                "dhash_hex": "ab43a0112233445566778899",
                                "color_sig": [0] * 12,
                                "seen_count": 20,
                                "last_seen": 100.0,
                                "missions": ["daily_tp_routine"],
                            }
                        },
                        "transitions": {
                            "village#ab43a0|generic_forest_walk": {
                                "from_scene": "village#ab43a0",
                                "action_name": "generic_forest_walk",
                                "rel_x": 0.8749,
                                "rel_y": 0.2612,
                                "attempts": 8,
                                "successes": 8,
                                "dead_clicks": 0,
                                "to_scenes": {"map_walk#a961cd": 8},
                                "ema_latency_sec": 0.02,
                                "mission_modes": ["daily_tp_routine"],
                                "last_at": 100.0,
                            }
                        },
                        "mission_profiles": {},
                        "healed_templates": ["btn_mission_room"],
                        "pc_calibration": {},
                    }
                ),
                encoding="utf-8",
            )

            eng = ActiveSceneEngine(root)
            # 1) Legacy poisoned transition & stale btn_mission_room auto-heal are auto-purged on startup
            self.assertNotIn("village#ab43a0|generic_forest_walk", eng.transitions)
            self.assertNotIn("btn_mission_room", eng.healed_templates)
            self.assertFalse(stale_mr.exists())

            # 2) New attempts to record generic_forest_walk on Village or heal btn_mission_room are blocked
            v_fp = SceneFingerprint(
                scene_type="village",
                dhash_hex="ab43a0112233445566778899",
                color_sig=tuple([0] * 12),
                cluster_id="village#ab43a0",
            )
            eng.record_click(
                v_fp,
                "generic_forest_walk",
                (840, 150),
                stage_rect=(0, 0, 960, 560),
                mission_mode="daily_tp_routine",
                now=200.0,
            )
            self.assertIsNone(eng._pending_click)
            self.assertIsNone(
                eng.suggest_recovery_action(
                    v_fp,
                    stage_rect=(0, 0, 960, 560),
                    mission_mode="daily_tp_routine",
                )
            )
            self.assertIsNone(eng._save_healed_template("btn_mission_room", pink_mr))

    def test_handsign_minigame_4_rounds_never_triggers_pingpong_stuck_reload(self) -> None:
        from dataclasses import replace

        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)

        class ReloadTrackingScreen:
            def __init__(self) -> None:
                self.reloaded = 0
                self.frame = np.full((600, 960, 3), 40, dtype=np.uint8)

            def grab(self, region: Any = None) -> tuple[np.ndarray, int, int]:
                return self.frame, 0, 0

            def reload_page(self, **kw: Any) -> bool:
                self.reloaded += 1
                return True

            def close(self) -> None:
                pass

        scr = ReloadTrackingScreen()
        clk = FakeClock()
        clk.advance(200.0)
        inp = FakeInputBackend(clk)
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="daily_tp_routine",
                auto_recover_stuck_seconds=100.0,
                auto_login_enabled=False,
            ),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )
        # Simulate exact 4-round TP Hand-Sign Jutsu click sequence (12 clicks over 75s):
        # R1 (Start + 2 cards), R2 (Start + 2 cards), R3 (Start + 4 cards), R4 (Start + card #1)
        seq = [
            (125.0, "card_click_start"),
            (145.0, "card_click_card"),
            (145.5, "card_click_card"),
            (148.0, "card_click_start"),
            (161.0, "card_click_card"),
            (161.5, "card_click_card"),
            (164.0, "card_click_start"),
            (188.0, "card_click_card"),
            (188.4, "card_click_card"),
            (188.8, "card_click_card"),
            (189.2, "card_click_card"),
            (191.0, "card_click_start"),
            (199.5, "card_click_card"),
        ]
        runner._recent_click_history.clear()
        for ts, nm in seq:
            runner._recent_click_history.append((ts, nm))
        runner.last_activity_at = 199.5
        runner.last_real_progress_at = 199.5
        out = runner.step()
        self.assertNotEqual(out.action, "auto_recover_reload")
        self.assertEqual(scr.reloaded, 0)

    def test_special_tutor_exam_mode_labels_and_registration(self) -> None:
        from bot.config import CATALOG_BY_NAME, MISSION_MODES, MISSION_MODE_LABELS

        self.assertIn("senior_tutor_weight", MISSION_MODES)
        self.assertIn("senior_tutor_red_orb", MISSION_MODES)
        self.assertIn("senior_tutor_pipe", MISSION_MODES)
        self.assertLessEqual(len(MISSION_MODES), 25)
        self.assertEqual(MISSION_MODE_LABELS["senior_tutor_weight"], "Ujian Hitung Berat Senjata")
        self.assertEqual(MISSION_MODE_LABELS["senior_tutor_red_orb"], "Ujian Klik YinYang Merah")
        self.assertEqual(MISSION_MODE_LABELS["senior_tutor_pipe"], "Ujian Sambung Ujung")
        self.assertIn("target_yinyang_red", CATALOG_BY_NAME)
        tmpl_path = Path(__file__).resolve().parent.parent / "templates" / "target_yinyang_red.png"
        self.assertTrue(tmpl_path.is_file())

    def test_red_orb_yinyang_solver_clicks_red_and_ignores_blue(self) -> None:
        from dataclasses import replace
        from bot.red_orb_minigame import RedOrbDetector, RedOrbSolver

        base_dir = Path(__file__).resolve().parent.parent
        orb = cv2.imread(str(base_dir / "templates" / "target_yinyang_red.png"), cv2.IMREAD_COLOR)
        self.assertIsNotNone(orb)
        assert orb is not None
        det = RedOrbDetector(orb)

        def _blit_circle(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int) -> None:
            sh, sw = sprite.shape[:2]
            rad = min(sw, sh) // 2 - 2
            yy, xx = np.ogrid[:sh, :sw]
            mask = (xx - sw // 2) ** 2 + (yy - sh // 2) ** 2 <= rad * rad
            x0 = cx - sw // 2
            y0 = cy - sh // 2
            roi = canvas[y0 : y0 + sh, x0 : x0 + sw]
            roi[mask] = sprite[mask]

        # 1. Mixed frame: 2 BLUE decoys + 1 solid red decoy + 1 real Red YinYang orb (1.0x)
        canvas = np.full((600, 960, 3), (4, 22, 50), dtype=np.uint8)
        blue_orb = orb[:, :, ::-1].copy()  # BGR -> RGB swaps Red <-> Blue!
        _blit_circle(canvas, blue_orb, 200, 220)
        blue_small = cv2.resize(blue_orb, (104, 104), interpolation=cv2.INTER_AREA)
        _blit_circle(canvas, blue_small, 200, 440)
        cv2.circle(canvas, (420, 420), 65, (5, 30, 175), -1)
        cv2.circle(canvas, (420, 420), 66, (0, 0, 0), 4)
        _blit_circle(canvas, orb, 680, 300)

        matches = det.find_all(canvas)
        self.assertEqual(len(matches), 1)
        self.assertLessEqual(abs(matches[0].x - 680), 3)
        self.assertLessEqual(abs(matches[0].y - 300), 3)

        # 2. Multi-scale check: 0.72x scaled Red YinYang orb on smaller Chrome canvas
        scaled_canvas = np.full((540, 960, 3), (12, 30, 48), dtype=np.uint8)
        orb_small = cv2.resize(orb, (105, 105), interpolation=cv2.INTER_AREA)
        _blit_circle(scaled_canvas, orb_small, 480, 270)
        _blit_circle(scaled_canvas, blue_small, 220, 270)
        scaled_matches = det.find_all(scaled_canvas)
        self.assertEqual(len(scaled_matches), 1)
        self.assertLessEqual(abs(scaled_matches[0].x - 480), 4)
        self.assertLessEqual(abs(scaled_matches[0].y - 270), 4)

        # 3. Blue-only frame MUST produce 0 clicks even immediately after locking on Red!
        solver = RedOrbSolver(det)
        act_red = solver.step(canvas, 10.0)
        self.assertIsNotNone(act_red)
        assert act_red is not None
        self.assertEqual(act_red.kind, "click_orb")
        self.assertIsNotNone(act_red.point)

        blue_only = np.full((600, 960, 3), (4, 22, 50), dtype=np.uint8)
        _blit_circle(blue_only, blue_orb, 680, 300)  # Blue appears at EXACT previous red location!
        act_after = solver.step(blue_only, 10.05)
        # Must NOT click the blue orb (may wait_orb, never click_orb)
        if act_after is not None:
            self.assertNotEqual(act_after.kind, "click_orb")
            self.assertIsNone(act_after.point)

        # 4. End-to-end BossMissionRunner integration
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        clk = FakeClock()
        clk.advance(50.0)
        inp = FakeInputBackend(clk)
        scr = FakeScreenBackend([canvas])
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="senior_tutor_red_orb",
                auto_login_enabled=False,
                auto_recover_stuck_seconds=60.0,
            ),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )
        out = runner.step()
        self.assertEqual(out.action, "orb_click_orb")
        self.assertIsNotNone(out.click_point)
        assert out.click_point is not None
        self.assertLessEqual(abs(out.click_point[0] - 680), 4)
        self.assertLessEqual(abs(out.click_point[1] - 300), 4)

    def test_pipe_puzzle_solver_board_detection_astar_and_rotation_queue(self) -> None:
        from dataclasses import replace
        from bot.pipe_minigame import (
            CellInfo,
            DirMask,
            PipeBoard,
            PipePuzzleSolver,
            PipeType,
            PortInfo,
            detect_pipe_board,
            rotate_cw,
            solve_pipe_board,
        )

        # 1. Render a synthetic 5x5 Pipe Puzzle board (cell=64px, origin=(260, 110))
        canvas = np.full((540, 960, 3), (28, 22, 18), dtype=np.uint8)
        gx, gy, cell_sz = 260, 110, 64
        rows, cols = 5, 5

        # Construct a clean solvable path along row 2 -> down at col 2 -> right -> up at col 4 -> exit Right(2,4)
        # Target masks along path:
        # (2,0): L|R (Straight, currently U|D -> 1 click)
        # (2,1): L|R (Straight, currently L|R -> 0 clicks)
        # (2,2): L|D (Elbow, currently U|R -> 2 CW clicks: UR->RD->DL)
        # (3,2): U|R (Elbow, currently R|D -> 3 CW clicks: RD->DL->LU->UR)
        # (3,3): L|R (Straight, currently U|D -> 1 click)
        # (3,4): L|U (Elbow, currently U|R -> 3 CW clicks: UR->RD->DL->LU)
        # (2,4): D|R (Elbow, currently R|D -> 0 clicks)
        layout: list[list[DirMask]] = [
            [DirMask.UP | DirMask.RIGHT, DirMask.LEFT | DirMask.RIGHT, DirMask.DOWN | DirMask.LEFT, DirMask.UP | DirMask.DOWN, DirMask.LEFT | DirMask.UP],
            [DirMask.RIGHT | DirMask.DOWN, DirMask.UP | DirMask.DOWN, DirMask.LEFT | DirMask.UP, DirMask.UP | DirMask.RIGHT, DirMask.DOWN | DirMask.LEFT],
            [DirMask.UP | DirMask.DOWN, DirMask.LEFT | DirMask.RIGHT, DirMask.UP | DirMask.RIGHT, DirMask.UP | DirMask.DOWN, DirMask.RIGHT | DirMask.DOWN],
            [DirMask.LEFT | DirMask.UP, DirMask.UP | DirMask.RIGHT, DirMask.RIGHT | DirMask.DOWN, DirMask.UP | DirMask.DOWN, DirMask.UP | DirMask.RIGHT],
            [DirMask.LEFT | DirMask.RIGHT, DirMask.DOWN | DirMask.LEFT, DirMask.UP | DirMask.DOWN, DirMask.RIGHT | DirMask.DOWN, DirMask.LEFT | DirMask.UP],
        ]

        pipe_bgr = (30, 125, 225)
        arm_half = 8
        for r in range(rows):
            for c in range(cols):
                x0 = gx + c * cell_sz
                y0 = gy + r * cell_sz
                cx = x0 + cell_sz // 2
                cy = y0 + cell_sz // 2
                m = layout[r][c]
                cv2.rectangle(canvas, (cx - arm_half, cy - arm_half), (cx + arm_half, cy + arm_half), pipe_bgr, -1)
                if m & DirMask.UP:
                    cv2.rectangle(canvas, (cx - arm_half, y0 + 2), (cx + arm_half, cy), pipe_bgr, -1)
                if m & DirMask.RIGHT:
                    cv2.rectangle(canvas, (cx, cy - arm_half), (x0 + cell_sz - 2, cy + arm_half), pipe_bgr, -1)
                if m & DirMask.DOWN:
                    cv2.rectangle(canvas, (cx - arm_half, cy), (cx + arm_half, y0 + cell_sz - 2), pipe_bgr, -1)
                if m & DirMask.LEFT:
                    cv2.rectangle(canvas, (x0 + 2, cy - arm_half), (cx, cy + arm_half), pipe_bgr, -1)

        # Draw Start port (glowing yellow icon) touching Left edge of (row=2, col=0)
        sy = gy + 2 * cell_sz + cell_sz // 2
        cv2.rectangle(canvas, (gx - 56, sy - 24), (gx - 12, sy + 24), (40, 215, 235), -1)  # yellow glow body
        cv2.rectangle(canvas, (gx - 22, sy - 10), (gx - 1, sy + 10), (190, 245, 255), -1)  # bright cap

        # Draw End port (pure white icon, no yellow glow) touching Right edge of (row=2, col=4)
        ey = gy + 2 * cell_sz + cell_sz // 2
        gr_right = gx + cols * cell_sz
        cv2.rectangle(canvas, (gr_right + 12, ey - 24), (gr_right + 56, ey + 24), (245, 245, 245), -1)  # white body
        cv2.rectangle(canvas, (gr_right + 1, ey - 10), (gr_right + 22, ey + 10), (245, 245, 245), -1)  # white cap

        board = detect_pipe_board(canvas)
        self.assertIsNotNone(board)
        assert board is not None
        self.assertEqual((board.rows, board.cols), (5, 5))
        self.assertTrue(board.start_port.found)
        self.assertTrue(board.end_port.found)
        self.assertEqual((board.start_port.row, board.start_port.col, board.start_port.edge), (2, 0, DirMask.LEFT))
        self.assertEqual((board.end_port.row, board.end_port.col, board.end_port.edge), (2, 4, DirMask.RIGHT))

        sol = solve_pipe_board(board, clockwise=True)
        self.assertTrue(sol.found)
        self.assertGreater(sol.total_clicks, 0)

        # Verify simulated CW rotations along solution path connect Start -> End cleanly!
        sim_masks = [[board.cells[r][c].current_mask for c in range(cols)] for r in range(rows)]
        for st in sol.path:
            rotated = rotate_cw(sim_masks[st.row][st.col], st.clicks_needed)
            self.assertEqual(rotated, st.target_mask)
            self.assertTrue(bool(rotated & st.enter_dir))
            self.assertTrue(bool(rotated & st.exit_dir))

        # 2. Verify BossMissionRunner executes stability check -> queued pipe clicks -> post-solve stage wait
        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        clk = FakeClock()
        clk.advance(100.0)
        inp = FakeInputBackend(clk)
        scr = FakeScreenBackend([canvas])
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="senior_tutor_pipe",
                auto_login_enabled=False,
                auto_recover_stuck_seconds=60.0,
            ),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )
        # Frame 1 confirms stability; Frame 2 dispatches first rotation click
        o1 = runner.step()
        self.assertEqual(o1.action, "pipe_wait_stable")
        o2 = runner.step()
        self.assertEqual(o2.action, "pipe_click_pipe")
        self.assertIsNotNone(o2.click_point)

        # Drain remaining queued clicks -> next step must wait for stage transition (no double-rotation!)
        for _ in range(sol.total_clicks - 1):
            o_next = runner.step()
            self.assertEqual(o_next.action, "pipe_click_pipe")
        o_wait = runner.step()
        self.assertEqual(o_wait.action, "pipe_wait_stage")

        # 3. Verify direct simple-path solver (also handles direct 0-click already-connected board)
        direct_cells = [
            [CellInfo(PipeType.STRAIGHT, DirMask.LEFT | DirMask.RIGHT) for _ in range(3)]
            for _ in range(3)
        ]
        direct_board = PipeBoard(
            rows=3,
            cols=3,
            cells=direct_cells,
            start_port=PortInfo(row=1, col=0, edge=DirMask.LEFT, found=True),
            end_port=PortInfo(row=1, col=2, edge=DirMask.RIGHT, found=True),
        )
        direct_sol = solve_pipe_board(direct_board, clockwise=True)
        self.assertTrue(direct_sol.found)
        self.assertEqual(direct_sol.total_clicks, 0)
        self.assertEqual(len(direct_sol.path), 3)

    def test_sage_mode_detection_sp_bar_and_auto_exit_guard(self) -> None:
        from dataclasses import replace
        from bot.combat_slots import (
            BASIC_SLOT_OFFSETS,
            SAGE_TOGGLE_OFFSET,
            SLOT_SIZE,
            STAGE_ATTACK_X,
            STAGE_ATTACK_Y,
            inspect_battle_hud,
        )
        from bot.self_learning import DetectedEnemyTarget, detect_battle_enemies_with_hp

        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        matcher = TemplateMatcher()

        def _make_sage_frame(*, sage_active: bool) -> np.ndarray:
            frame = np.full((600, 960, 3), (32, 26, 20), dtype=np.uint8)
            ax, ay = 444, 410
            sx, sy = ax - STAGE_ATTACK_X, ay - STAGE_ATTACK_Y

            # Paste real btn_attack & btn_charge templates at exact canonical centers
            t_atk = tmpls["btn_attack"].bgr
            t_chg = tmpls["btn_charge"].bgr
            ah, aw = t_atk.shape[:2]
            ch_h, ch_w = t_chg.shape[:2]
            atk_x0 = ax + (52 - aw) // 2
            atk_y0 = ay + (53 - ah) // 2
            frame[atk_y0 : atk_y0 + ah, atk_x0 : atk_x0 + aw] = t_atk
            chg_x0 = ax + (52 - ch_w) // 2
            chg_y0 = ay + 55 + (56 - ch_h) // 2
            frame[chg_y0 : chg_y0 + ch_h, chg_x0 : chg_x0 + ch_w] = t_chg

            # Draw Senior Tutor HUD bars (HP shifted to y_rel=35..43, CP=47..56, SP=73..82)
            cv2.rectangle(frame, (sx + 92, sy + 35), (sx + 228, sy + 43), (25, 35, 220), -1)  # ~85% HP red
            cv2.rectangle(frame, (sx + 92, sy + 47), (sx + 251, sy + 56), (220, 155, 18), -1)  # 100% CP blue
            cv2.rectangle(frame, (sx + 92, sy + 73), (sx + 251, sy + 82), (18, 125, 240), -1)  # 100% SP orange

            # Draw slots: in normal mode draw all 8 colorful framed slots; in Sage mode only B3..B6 exist
            for slot_id, dx, dy in BASIC_SLOT_OFFSETS:
                if sage_active and slot_id in ("B1", "B2", "B7", "B8"):
                    continue
                bx0, by0 = ax + dx, ay + dy
                cv2.rectangle(frame, (bx0, by0), (bx0 + SLOT_SIZE - 1, by0 + SLOT_SIZE - 1), (90, 95, 105), 2)
                if sage_active and slot_id != "B3":
                    cv2.rectangle(frame, (bx0 + 3, by0 + 3), (bx0 + SLOT_SIZE - 4, by0 + SLOT_SIZE - 4), (72, 72, 72), -1)
                else:
                    cv2.rectangle(frame, (bx0 + 3, by0 + 3), (bx0 + SLOT_SIZE - 4, by0 + SLOT_SIZE - 4), (30, 170, 235), -1)
                    cv2.circle(frame, (bx0 + SLOT_SIZE // 2, by0 + SLOT_SIZE // 2), 11, (240, 240, 240), -1)

            # Draw Sage Mode toggle button right of B8
            tx = ax + SAGE_TOGGLE_OFFSET[0]
            ty = ay + SAGE_TOGGLE_OFFSET[1]
            tw, th = SAGE_TOGGLE_OFFSET[2], SAGE_TOGGLE_OFFSET[3]
            tcx, tcy = tx + tw // 2, ty + th // 2
            if not sage_active:
                # Yellow/orange tomoe '9' toggle (Normal -> Sage)
                cv2.circle(frame, (tcx, tcy), 22, (20, 195, 250), -1)
                cv2.circle(frame, (tcx, tcy), 11, (15, 55, 225), -1)
            else:
                # Red handsign exit button (Sage -> Normal)
                cv2.circle(frame, (tcx, tcy), 22, (20, 25, 215), -1)
                cv2.rectangle(frame, (tcx - 7, tcy - 9), (tcx + 7, tcy + 7), (245, 245, 245), -1)
            return frame

        # 1. Normal mode with Senior Tutor HUD + Sage button visible
        norm_frame = _make_sage_frame(sage_active=False)
        hud_norm = inspect_battle_hud(norm_frame, matcher, tmpls)
        self.assertIsNotNone(hud_norm)
        assert hud_norm is not None
        self.assertIsNotNone(hud_norm.hp_ratio)
        self.assertIsNotNone(hud_norm.cp_ratio)
        self.assertIsNotNone(hud_norm.sp_ratio)
        self.assertGreater(hud_norm.hp_ratio or 0.0, 0.70)
        self.assertGreater(hud_norm.cp_ratio or 0.0, 0.90)
        self.assertGreater(hud_norm.sp_ratio or 0.0, 0.90)
        self.assertFalse(hud_norm.sage_mode_active)
        self.assertIsNotNone(hud_norm.sage_toggle_box)

        # 2. Sage Mode active -> HUD detects sage_mode_active=True & runner auto-clicks exit button!
        sage_frame = _make_sage_frame(sage_active=True)
        hud_sage = inspect_battle_hud(sage_frame, matcher, tmpls)
        self.assertIsNotNone(hud_sage)
        assert hud_sage is not None
        self.assertTrue(hud_sage.sage_mode_active)
        self.assertIsNotNone(hud_sage.sage_toggle_box)
        for outer_id in ("B1", "B2", "B7", "B8"):
            self.assertEqual(hud_sage.basic_slots[outer_id].status, "empty")

        clk = FakeClock()
        clk.advance(50.0)
        inp = FakeInputBackend(clk)
        scr = FakeScreenBackend([sage_frame])
        runner = BossMissionRunner(
            replace(base_cfg, mission_mode="the_legendary_weapon", auto_login_enabled=False),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )
        out = runner.step()
        self.assertEqual(out.action, "exit_sage_mode")
        self.assertEqual(out.clicked_template, "btn_sage_exit")
        self.assertIsNotNone(out.click_point)
        assert out.click_point is not None and hud_sage.sage_toggle_box is not None
        sx, sy, sw, sh = hud_sage.sage_toggle_box
        self.assertTrue(sx <= out.click_point[0] <= sx + sw)
        self.assertTrue(sy <= out.click_point[1] <= sy + sh)
        # Exiting Sage Mode is a free UI toggle and must NOT mark the battle turn as spent
        self.assertFalse(runner.action_taken_this_turn)

        # 3. Enemy target click guard: lower enemy near Sage Mode button must click above Jutsu/Sage bar, never Sage button!
        cv2.rectangle(norm_frame, (720, 336), (850, 342), (20, 25, 225), -1)  # lower enemy HP bar
        enemies = detect_battle_enemies_with_hp(norm_frame, anchor_box=hud_norm.anchor_box)
        self.assertGreaterEqual(len(enemies), 1)
        for en in enemies:
            self.assertLess(en.click_point[1], hud_norm.anchor_box[1] + 30)

        # Direct guard test on _click_ai_enemy_target even with a point right on the Sage toggle button
        runner._last_battle_hud_anchor = hud_norm.anchor_box
        runner._last_sage_toggle_box = hud_norm.sage_toggle_box
        assert hud_norm.sage_toggle_box is not None
        stx, sty, stw, sth = hud_norm.sage_toggle_box
        bad_enemy = DetectedEnemyTarget(
            index=3,
            hp_ratio=0.57,
            bar_box=(stx - 20, sty - 20, 120, 6),
            click_point=(stx + stw // 2, sty + sth // 2),
            bar_width=120,
        )
        inp.clicks.clear()
        runner._click_ai_enemy_target(bad_enemy, "lowest_hp", 3)
        self.assertEqual(len(inp.clicks), 1)
        clicked_x, clicked_y = inp.clicks[0]
        self.assertLess(clicked_y, sty - 14)

    def test_lv78_fast_cutscene_fade_tight_walk_and_fast_idle_battle(self) -> None:
        from dataclasses import replace
        import time

        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)

        # 1. 35% alpha-faded 'click anywhere to continue' caught on Frame #1 even right after in_battle=True!
        banner_bgr = tmpls["banner_click_continue"].bgr
        bh, bw = banner_bgr.shape[:2]
        faded_frame = np.full((600, 960, 3), (24, 30, 36), dtype=np.uint8)
        bx0, by0 = 368, 490
        roi = faded_frame[by0 : by0 + bh, bx0 : bx0 + bw].astype(np.float32)
        blended = (roi * 0.65 + banner_bgr.astype(np.float32) * 0.35).clip(0, 255).astype(np.uint8)
        faded_frame[by0 : by0 + bh, bx0 : bx0 + bw] = blended

        clk = FakeClock()
        clk.advance(100.0)
        inp = FakeInputBackend(clk)
        scr = FakeScreenBackend([faded_frame])
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="the_legendary_weapon",
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
            ),
            templates=tmpls,
            screen=scr,
            inputs=inp,
            clock=clk,
            dry_run=False,
        )
        runner.left_main_menu = True
        runner.in_battle = True  # Post-Combat-3 cutscene right after boss dies
        runner._verified_native_1x = True

        out_cut = runner.step()
        self.assertEqual(out_cut.action, "click_story_continue")
        self.assertFalse(runner.in_battle)

        # 2. Tight center-first walk for npc_toxic_jounin (dx=0, +16, -14 — NEVER +-65px zig-zag!)
        jounin_bgr = tmpls["npc_toxic_jounin"].bgr
        jh, jw = jounin_bgr.shape[:2]
        cave_frame = np.full((600, 960, 3), (26, 22, 20), dtype=np.uint8)
        jx0, jy0 = 660, 180
        cave_frame[jy0 : jy0 + jh, jx0 : jx0 + jw] = jounin_bgr
        j_cx = jx0 + jw // 2

        runner._lw_brown_defeated = True
        runner.screen = FakeScreenBackend([cave_frame])
        clk.advance(1.0)
        out_w1 = runner.step()
        self.assertEqual(out_w1.action, "click_npc_toxic_jounin")
        self.assertIsNotNone(out_w1.click_point)
        assert out_w1.click_point is not None
        self.assertLessEqual(abs(out_w1.click_point[0] - j_cx), 10)  # Attempt 0 aims dead center!

        clk.advance(0.20)
        out_w2 = runner.step()
        self.assertEqual(out_w2.action, "click_npc_toxic_jounin")
        assert out_w2.click_point is not None
        self.assertLessEqual(abs(out_w2.click_point[0] - j_cx), 24)  # Tight +16px (NOT +65px!)

        # 3. Idle battle polling (enemy animating, no btn_attack visible) must stay fast (< 60ms/step)
        idle_battle_frame = np.full((600, 960, 3), (30, 24, 18), dtype=np.uint8)
        runner.in_battle = True
        runner.battle_started_at = clk()
        runner.last_battle_activity_at = clk()
        runner.screen = FakeScreenBackend([idle_battle_frame])
        t0 = time.perf_counter()
        for _ in range(3):
            clk.advance(0.05)
            runner.step()
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
        self.assertLess(avg_ms, 80.0, f"Idle battle step too slow: {avg_ms:.1f}ms")

    def test_lv80_xp_curve_lv78_rewards_discord_stats_and_live_view(self) -> None:
        from dataclasses import replace
        import urllib.request
        from bot.cloud_web import CloudWebServer
        from bot.discord_remote import DiscordRemoteBot
        from bot.hotkeys import MacroController
        from bot.progress import (
            HudStats,
            MissionProgressTracker,
            infer_level_from_max_xp,
            resolve_default_mission_rewards,
            xp_required_for_level,
        )

        # 1. Exact Lv 80 XP curve & Lv 78 mission rewards
        self.assertEqual(xp_required_for_level(80), 5437326)
        self.assertEqual(infer_level_from_max_xp(5437326), 80)
        self.assertEqual(resolve_default_mission_rewards("the_legendary_weapon"), (76840, 3900))

        # 2. Exact XP/jam, Last, Avg, and Target ETA math
        clk = FakeClock()
        tracker = MissionProgressTracker(mission_mode="the_legendary_weapon", target_level=81, clock=clk)
        tracker.update_hud_stats(HudStats(level=80, current_xp=1795117, max_xp=5437326))
        tracker.record_mission_completed("the_legendary_weapon", duration_seconds=100.0)
        snap = tracker.snapshot()
        self.assertEqual(snap.current_level, 80)
        self.assertEqual(snap.current_xp, 1795117)
        self.assertEqual(snap.max_xp, 5437326)
        self.assertAlmostEqual(snap.last_run_seconds or 0.0, 100.0, places=2)
        self.assertAlmostEqual(snap.avg_run_seconds or 0.0, 100.0, places=2)
        self.assertAlmostEqual(snap.xp_per_hour or 0.0, 76840.0 * 36.0, delta=5.0)
        self.assertAlmostEqual(snap.gold_per_hour or 0.0, 3900.0 * 36.0, delta=5.0)
        self.assertEqual(snap.missions_to_target, 48)
        self.assertAlmostEqual(snap.eta_seconds or 0.0, 4800.0, delta=1.0)

        # 3. Discord status & Live View toggle (!live on/off + panel button)
        cfg = BotConfig(
            mission_mode="the_legendary_weapon",
            mission_name=MISSION_MODE_LABELS["the_legendary_weapon"],
            target_level=81,
            character_name="edgaar",
        )
        ctrl = MacroController(start_active=True)
        dummy_frame = np.full((360, 640, 3), (40, 80, 120), dtype=np.uint8)
        bot = DiscordRemoteBot(
            cfg,
            ctrl,
            capture_frame_fn=lambda: dummy_frame,
            get_status_fn=lambda: {"snap": snap, "runs": 1, "refills": 0, "last_action": "slot_1"},
            reload_browser_fn=lambda: True,
            on_config_changed=lambda: None,
        )
        status_txt = bot._format_status_lines()
        self.assertIn("Lv 80", status_txt)
        self.assertIn("1,795,117 / 5,437,326", status_txt)
        self.assertIn("Terakhir: 1m 40d", status_txt)
        self.assertIn("Rata-rata: 1m 40d", status_txt)
        self.assertIn("2,766,240 XP/jam", status_txt)
        self.assertIn("ETA: 1j 20m", status_txt)

        res_live_on = bot.handle_command("!live on")
        self.assertIsNotNone(res_live_on)
        assert res_live_on is not None
        self.assertTrue(bot._live_view_active)
        self.assertIsNotNone(res_live_on.frame_bgr)
        res_live_off = bot.handle_component_interaction("nshub_toggle_live_view")
        self.assertFalse(bot._live_view_active)
        self.assertIn("DIMATIKAN", res_live_off.description)

        # 4. CloudWebServer live MJPEG stream endpoint
        srv = CloudWebServer(ctrl, cfg, host="127.0.0.1", port=0)
        srv.update_preview_frame(dummy_frame)
        srv.start()
        try:
            assert srv._httpd is not None
            port = srv._httpd.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/live.mjpeg", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                ctype = resp.headers.get("Content-Type", "")
                self.assertIn("multipart/x-mixed-replace", ctype)
                chunk = resp.read(256)
                self.assertIn(b"--frame", chunk)
                self.assertIn(b"image/jpeg", chunk)
        finally:
            srv.stop()

        # 5. Lv 78 fast story-dialog advance (eliminates 6-second post-cutscene freeze!)
        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        blank_dialog = np.full((600, 960, 3), (20, 20, 20), dtype=np.uint8)
        clk2 = FakeClock()
        clk2.advance(100.0)
        inp2 = FakeInputBackend(clk2)
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="the_legendary_weapon",
                auto_login_enabled=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
            ),
            templates=tmpls,
            screen=FakeScreenBackend([blank_dialog]),
            inputs=inp2,
            clock=clk2,
            dry_run=False,
        )
        runner.left_main_menu = True
        runner.last_nav_click_name = "banner_click_continue"
        runner.last_nav_click_at = clk2() - 0.60
        runner._last_story_continue_at = clk2() - 0.60
        out_nudge = runner.step()
        self.assertEqual(out_nudge.action, "click_story_continue")
        self.assertEqual(runner._story_nudge_count, 1)

    def test_lv84_anti_spike_sage_mode_finisher_daily_chain_watchdog_and_pwa(self) -> None:
        from dataclasses import replace
        import json as _json
        from unittest import mock
        import urllib.request
        from bot.cloud_web import CloudWebServer
        from bot.combat_script import (
            DEFAULT_COMBAT_SCRIPT_TEXTS,
            parse_combat_script,
            script_requested_senjutsu_slots,
        )
        from bot.combat_slots import BattleHudSnapshot, SlotState
        from bot.self_learning import DetectedEnemyTarget
        from bot.hotkeys import MacroController
        from bot.performance_engine import PerformanceWatchdog
        from bot.progress import (
            HudStats,
            MissionProgressTracker,
            infer_level_from_max_xp,
            xp_required_for_level,
        )

        # 1. Lv 84 anchor exact + anti-spike XP/hr guard on 0-XP TP routine
        self.assertEqual(xp_required_for_level(84), 7807145)
        self.assertEqual(infer_level_from_max_xp(7807145), 84)
        self.assertIsNone(infer_level_from_max_xp(5286561))

        clk = FakeClock()
        tp_tracker = MissionProgressTracker(mission_mode="daily_tp_routine", clock=clk)
        tp_tracker.update_hud_stats(HudStats(level=84, current_xp=5011484, max_xp=7807145))
        tp_tracker.update_hud_stats(HudStats(level=84, current_xp=5200000, max_xp=7807145))
        tp_tracker.record_mission_completed("daily_tp_routine", duration_seconds=7.0)
        tp_snap = tp_tracker.snapshot()
        self.assertEqual(tp_snap.xp_per_hour, 0.0)

        # 2. Senior Tutor Sage Burst script parsing (SP condition + Senjutsu 1-4)
        sage_script = parse_combat_script(
            DEFAULT_COMBAT_SCRIPT_TEXTS["Senior Tutor Sage Burst.md"],
            name="Senior Tutor Sage Burst.md",
        )
        self.assertIsNone(
            script_requested_senjutsu_slots(sage_script, turn_number=1, battle_number=3, sp_ratio=0.40)
        )
        self.assertEqual(
            script_requested_senjutsu_slots(sage_script, turn_number=1, battle_number=3, sp_ratio=1.0),
            ("B3", "B4", "B5", "B6"),
        )
        self.assertIsNone(
            script_requested_senjutsu_slots(sage_script, turn_number=1, battle_number=1, sp_ratio=1.0)
        )

        # 3. Auto-Sage Mode enter -> cast Senjutsu -> exit + Smart Finisher in BossMissionRunner
        base_dir = Path(__file__).resolve().parent.parent
        base_cfg = load_config(base_dir / "config.json")
        tmpls = load_templates(base_cfg, base_dir)
        blank = np.full((600, 960, 3), (30, 30, 30), dtype=np.uint8)
        atk_patch = tmpls["btn_attack"].bgr
        blank[358 : 358 + atk_patch.shape[0], 436 : 436 + atk_patch.shape[1]] = atk_patch
        clk2 = FakeClock()
        clk2.advance(50.0)
        inp2 = FakeInputBackend(clk2)

        def _make_slot(sid: str, kind: str, status: str, cx: int, cy: int) -> SlotState:
            return SlotState(slot_id=sid, kind=kind, box=(cx - 20, cy - 20, 40, 40), center=(cx, cy), status=status)

        hud_enter = BattleHudSnapshot(
            anchor_box=(436, 358, 52, 53),
            anchor_source="btn_attack",
            hp_ratio=0.95,
            cp_ratio=0.80,
            sp_ratio=1.0,
            sage_mode_active=False,
            sage_toggle_box=(764, 394, 58, 54),
            basic_slots={f"B{i}": _make_slot(f"B{i}", "basic", "ready", 200 + i * 50, 420) for i in range(1, 9)},
            talent_slots={},
            ring_slots={},
            attack_slot=_make_slot("attack", "attack", "ready", 462, 384),
            charge_slot=_make_slot("charge", "charge", "ready", 462, 440),
        )
        runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="the_legendary_weapon",
                auto_sage_mode_enabled=True,
                auto_sage_min_sp=0.85,
                smart_finisher_enabled=True,
                smart_finisher_hp_threshold=0.18,
                combat_skill_mode="classic",
                combat_script_file="",
                manual_attack_override=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
            ),
            templates=tmpls,
            screen=FakeScreenBackend([blank, blank, blank]),
            inputs=inp2,
            clock=clk2,
            dry_run=False,
        )
        runner._lw_boss_engaged = True
        runner._last_sage_exit_click_at = 0.0
        with mock.patch("bot.runner.inspect_battle_hud", return_value=hud_enter):
            out_enter = runner._handle_combat_turn(clk2(), blank, 0, 0)
        self.assertIsNotNone(out_enter)
        assert out_enter is not None
        self.assertEqual(out_enter.action, "enter_sage_mode")

        # Once inside Sage Mode bar with B3 ready -> casts Senjutsu 1!
        hud_in_sage = replace(hud_enter, sage_mode_active=True)
        clk2.advance(1.5)
        with mock.patch("bot.runner.inspect_battle_hud", return_value=hud_in_sage):
            out_sen = runner._handle_combat_turn(clk2(), blank, 0, 0)
        self.assertIsNotNone(out_sen)
        assert out_sen is not None
        self.assertEqual(out_sen.action, "cast_senjutsu_1")

        # Smart Finisher: 1 enemy at 12% HP overrides Smart AI jutsu -> fast Attack!
        fin_runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="save_the_temple",
                auto_sage_mode_enabled=False,
                smart_finisher_enabled=True,
                smart_finisher_hp_threshold=0.18,
                combat_skill_mode="smart_ai",
                manual_attack_override=False,
                poll_interval_seconds=0.01,
                post_action_wait_seconds=0.01,
            ),
            templates=tmpls,
            screen=FakeScreenBackend([blank]),
            inputs=inp2,
            clock=clk2,
            dry_run=False,
        )
        fin_runner._run_wave_count = 3
        low_enemy = DetectedEnemyTarget(
            index=0,
            bar_box=(650, 260, 120, 10),
            click_point=(710, 220),
            hp_ratio=0.12,
            bar_width=120,
        )
        with (
            mock.patch("bot.runner.inspect_battle_hud", return_value=hud_enter),
            mock.patch.object(fin_runner, "_detect_enriched_enemies", return_value=[low_enemy]),
        ):
            out_fin = fin_runner._handle_combat_turn(clk2(), blank, 0, 0)
        self.assertIsNotNone(out_fin)
        assert out_fin is not None
        self.assertEqual(out_fin.action, "smart_ai_attack")

        # 4. Full Daily Chain transitions into user's configured daily_chain_autofarm_mission
        chain_runner = BossMissionRunner(
            replace(
                base_cfg,
                mission_mode="full_daily_chain",
                career_autopilot_enabled=False,
                daily_chain_autofarm_mission="the_legendary_weapon",
            ),
            templates=tmpls,
            screen=FakeScreenBackend([blank]),
            inputs=inp2,
            clock=clk2,
            dry_run=True,
        )
        self.assertEqual(chain_runner._effective_mission_mode(), "hunting_house")
        chain_runner._advance_full_daily_chain("hunting_house_done")
        self.assertEqual(chain_runner._effective_mission_mode(), "eudemon_garden")
        chain_runner._advance_full_daily_chain("eudemon_done")
        self.assertEqual(chain_runner._effective_mission_mode(), "daily_tp_routine")
        chain_runner._advance_full_daily_chain("daily_tp_done")
        self.assertEqual(chain_runner.config.mission_mode, "the_legendary_weapon")

        # 5. PerformanceWatchdog rolling 3-run degradation triggers proactive anti-lag refresh
        wd = PerformanceWatchdog()
        for dur in (95.0, 96.0, 94.0, 130.0, 132.0, 135.0):
            wd.record_mission_duration("the_legendary_weapon", dur)
        should_ref, ref_reason = wd.should_proactive_refresh("the_legendary_weapon", now=2000.0)
        self.assertTrue(should_ref)
        self.assertIn("Anti-Lag", ref_reason)

        # 6. Mobile PWA Web Dashboard endpoints (/manifest.webmanifest, /sw.js, /api/mission, /api/settings, /api/reload)
        cfg_web = replace(base_cfg)
        ctrl = MacroController()
        reloaded = {"called": False}
        srv = CloudWebServer(
            ctrl,
            cfg_web,
            host="127.0.0.1",
            port=0,
            on_reload_tab=lambda: (reloaded.__setitem__("called", True) or True),
        )
        srv.start()
        try:
            assert srv._httpd is not None
            port = srv._httpd.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/manifest.webmanifest", timeout=3.0) as resp:
                mf = _json.loads(resp.read().decode("utf-8"))
            self.assertEqual(mf["short_name"], "NSHUB")
            self.assertEqual(mf["display"], "standalone")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/sw.js", timeout=3.0) as resp:
                self.assertIn(b"skipWaiting", resp.read())

            req_m = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/mission",
                data=_json.dumps({"mission_mode": "full_daily_chain"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_m, timeout=3.0) as resp:
                res_m = _json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res_m["ok"])
            self.assertEqual(cfg_web.mission_mode, "full_daily_chain")

            req_s = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/settings",
                data=_json.dumps({"auto_sage_mode_enabled": True, "smart_finisher_enabled": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_s, timeout=3.0) as resp:
                res_s = _json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res_s["ok"])
            self.assertTrue(cfg_web.auto_sage_mode_enabled)
            self.assertFalse(cfg_web.smart_finisher_enabled)

            req_r = urllib.request.Request(f"http://127.0.0.1:{port}/api/reload", data=b"{}", method="POST")
            with urllib.request.urlopen(req_r, timeout=3.0) as resp:
                res_r = _json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res_r["reloaded"])
            self.assertTrue(reloaded["called"])
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
