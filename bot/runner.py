"""State-machine mission runner for Ninja Saga Event Boss (Turkey -> Pumpkin)."""

from __future__ import annotations

import gc
import logging
import random
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np

from bot.amf_reader import (
    is_friend_on_recruit_cooldown,
    resolve_friend_cards_with_amf,
)
from bot.card_minigame import (
    MemoryPairGridSolver,
    ScrollCardSequenceSolver,
    SpeedMatchingSolver,
    _detect_pair_grid_origin,
    detect_scroll_card_board,
    is_pair_card_board_visible,
)
from bot.seal_minigame import (
    KekkaiSealSolver,
    detect_battle_revive_cancel,
    detect_kekkai_floor_seal,
    detect_kekkai_map_signpost,
    detect_kekkai_popup_ok,
    detect_kekkai_seal_board,
    estimate_kekkai_stage_bounds,
    is_kekkai_seals_hud_visible,
)
from bot.target_minigame import (
    TargetMinigameSolver,
    detect_target_mission_fail_ok,
    detect_turkey_lobby_enter,
    detect_wolf_stage_clear_ok,
    is_christmas_santa_arena,
    is_target_minigame_arena,
    is_wolf_defense_arena,
)
from bot.village_popups import (
    VillagePopupHandler,
    detect_village_popup_close_x,
    estimate_village_canvas_bounds,
)
from bot.weight_minigame import WeightScaleSolver, is_weight_scale_screen
from bot.red_orb_minigame import RedOrbSolver, is_red_orb_screen
from bot.pipe_minigame import PipePuzzleSolver, is_pipe_puzzle_screen
from bot.afk_guard import WindowsKeepAwake, build_overnight_digest
from bot.autopilot import CareerAutopilot, DailyChainScheduler, FleetScheduler
from bot.debug_bundle import export_debug_bundle as build_debug_zip_bundle
from bot.hive_sync import merge_community_hive_brain
from bot.performance_engine import PerformanceWatchdog
from bot.scene_engine import ActiveSceneEngine, SceneFingerprint, compute_pc_fingerprint
from bot.shadow_teacher import ShadowTeacher
from bot.custom_missions import CustomMissionSpec, load_custom_missions
from bot.mission_ocr import (
    compute_confirm_modal_title_box,
    compute_mission_list_row_title_boxes,
    extract_clean_mission_title_name,
    is_mission_title_match,
    match_mission_row_by_title,
    normalize_mission_title,
    ocr_title_crops_batch,
    preprocess_outlined_title_crop,
)
from bot.game_catalog import (
    get_catalog_mission_by_key,
    resolve_skill_name_to_slot,
    resolve_talent_name_to_slot,
)
from bot.mission_blueprint import get_mission_blueprint
from bot.combat_script import (
    ParsedCombatScript,
    evaluate_combat_script,
    load_combat_script_file,
    script_requested_senjutsu_slots,
)
from bot.combat_slots import (
    CombatDecision,
    choose_combat_action,
    compute_character_slot_box,
    detect_character_play_button,
    detect_eudemon_monster_row,
    detect_eudemon_page,
    detect_eudemon_selected_row,
    detect_team_party_status,
    detect_thanksgiving_enemy_card,
    inspect_battle_hud,
    is_eudemon_battle_disabled,
    locate_battle_anchor_with_scale,
    locate_eudemon_header,
    locate_eudemon_page_arrow,
    locate_select_character_banner,
)
from bot.config import (
    BotConfig,
    DAILY_TP_ROUTINE_KEYS,
    EUDEMON_MONSTER_BY_KEY,
    GameRegion,
    JUTSU_ACTIONS,
    MANUAL_ATTACK_LABELS,
    MANUAL_ATTACK_OPTIONS,
    MISSION_MODE_LABELS,
    SLOT_ACTIONS,
    TemplateSpec,
    format_manual_attack_item,
    normalize_eudemon_monster,
    normalize_priority_skill,
    normalize_thanksgiving_enemy,
)
from bot.discord_notify import send_discord_webhook_async
from bot.dpi import is_emergency_stop_triggered
from bot.hotkeys import MacroController
from bot.progress import (
    MissionProgressTracker,
    _batch_ocr_windows_winrt,
    _normalize_ocr_fuzzy,
    find_recruit_button_by_custom_name,
    format_duration_short,
    pick_smart_recruit_cards,
    read_hud_xp_and_level,
    scan_friendlist_cards,
)
from bot.self_learning import (
    DetectedEnemyTarget,
    SelfLearningBrain,
    choose_ai_enemy_target,
    detect_battle_enemies_with_hp,
    estimate_enemy_hp_ratio,
    format_enemy_status_line,
)
from bot.vision import LoadedTemplate, MatchResult, TemplateMatcher, load_template_from_array, save_debug_frame
import re
import sys

logger = logging.getLogger("ninjasaga_boss_macro")


class MacroPausedInterrupt(Exception):
    """Internal signal raised when the user toggles the macro OFF mid-step."""


def detect_mission_autorun_bar(frame_bgr: np.ndarray) -> bool:
    """Detect Ninja Saga Dash/Auto-Run 'Goal' golden progress bar + sky background."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] < 160 or frame_bgr.shape[1] < 240:
        return False
    cx0, cy0, cw, ch = estimate_village_canvas_bounds(frame_bgr)
    fh, fw = frame_bgr.shape[:2]
    y0 = max(0, cy0 + int(round(ch * 0.56)))
    y1 = min(fh, cy0 + int(round(ch * 0.64)))
    x0 = max(0, cx0 + int(round(cw * 0.18)))
    x1 = min(fw, cx0 + int(round(cw * 0.86)))
    if y1 <= y0 + 16 or x1 <= x0 + 80:
        return False
    roi = frame_bgr[y0:y1, x0:x1]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    gold_frac = float(((r >= 200) & (g >= 170) & (b <= 70)).mean())
    sky_blue_frac = float(((b >= 170) & (g >= 140) & (r <= 120)).mean())
    return gold_frac >= 0.05 and sky_blue_frac >= 0.28


def detect_map_enemy_sprites(
    frame: np.ndarray,
    stage_bounds: tuple[int, int, int, int] | None = None,
) -> list[tuple[float, float, int, int]]:
    """Detect walkable humanoid/enemy sprites on Ninja Saga mission maps without per-mission templates."""
    if frame is None or frame.ndim < 2 or frame.shape[0] < 200 or frame.shape[1] < 320:
        return []
    sx0, sy0, sw, sh = stage_bounds if stage_bounds is not None else estimate_kekkai_stage_bounds(frame)
    if sw < 300 or sh < 200:
        return []
    stage = frame[sy0 : sy0 + sh, sx0 : sx0 + sw]
    y0, y1 = int(sh * 0.34), int(sh * 0.90)
    x0, x1 = int(sw * 0.05), int(sw * 0.96)
    if y1 <= y0 + 20 or x1 <= x0 + 40:
        return []
    roi = stage[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    # Reject high-frequency textured noise / static non-walk scenes cleanly.
    if float(np.count_nonzero(edges)) / max(1, edges.size) > 0.14:
        return []
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 19))
    fg = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    sprites: list[tuple[float, float, int, int]] = []
    min_bh, max_bh = int(sh * 0.11), int(sh * 0.42)
    min_bw, max_bw = int(sw * 0.03), int(sw * 0.24)
    for idx in range(1, n):
        bx, by, bw, bh, area = stats[idx]
        if bh < min_bh or bh > max_bh or bw < min_bw or bw > max_bw:
            continue
        if area < int(bw * bh * 0.25):
            continue
        pe = float(np.count_nonzero(edges[by : by + bh, bx : bx + bw])) / max(1, bw * bh)
        if pe < 0.055:
            continue
        # Cartoon character/NPC sprites always have crisp dark outlines.
        if float(np.percentile(gray[by : by + bh, bx : bx + bw], 10)) > 95.0:
            continue
        cx = (x0 + bx + bw / 2.0) / float(sw)
        cy = (y0 + by + bh / 2.0) / float(sh)
        sprites.append((float(cx), float(cy), int(bw), int(bh)))
    return sprites


ACTION_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "jutsu_purple": ("btn_jutsu_purple", "Jutsu 1: Advanced Toad Skill (Slot 8)", "cast_jutsu_purple"),
    "jutsu_2": ("btn_jutsu_2", "Jutsu 2: Kinjutsu: Hell Fire III (Slot 4)", "cast_jutsu_2"),
    "jutsu_3": ("btn_jutsu_3", "Jutsu 3: Martial Fire Combo (Slot 1)", "cast_jutsu_3"),
    "jutsu_4": ("btn_jutsu_4", "Jutsu 4: Dual Fire Wave (Slot 2)", "cast_jutsu_4"),
    "jutsu_5": ("btn_jutsu_5", "Jutsu 5: Bursted Lightning Slash (Slot 5)", "cast_jutsu_5"),
    "jutsu_6": ("btn_jutsu_6", "Jutsu 6: Starfire Explosion (Slot 3)", "cast_jutsu_6"),
    "jutsu_7": ("btn_jutsu_7", "Jutsu 7: Lightning Energy Burst (Slot 6)", "cast_jutsu_7"),
    "jutsu_8": ("btn_jutsu_8", "Jutsu 8: Lightning Flash Cry (Slot 7)", "cast_jutsu_8"),
    "attack": ("btn_attack", "Attack biasa", "basic_attack"),
    "charge": ("btn_charge", "Charge chakra", "charge_chakra"),
}

SLOT_DX_FROM_ATTACK: tuple[int, ...] = (-217, -164, -111, -58, 114, 167, 221, 274)
SLOT_DY_FROM_ATTACK: int = 35
SLOT_DY_FROM_CHARGE: int = -21
GRADE_A_MISSION_MODES: tuple[str, ...] = (
    "assassins_plot",
    "blacksmith_trouble",
    "rock_village",
    "fierce_cats",
    "save_the_temple",
    "the_legendary_weapon",
)
OTHER_TAB_MISSION_CATEGORIES: tuple[str, ...] = ("special", "daily", "tp")
GRADE_A_FAST_NAV_NAMES: tuple[str, ...] = (
    "btn_mission_room",
    "btn_grade_a_mission",
    "btn_mission_other_tab",
    "btn_mission_next_page",
    "btn_mission_back",
    "exit_wrong_grade_scroll",
    "mission_assassins_plot",
    "mission_blacksmith_trouble",
    "mission_rock_village",
    "mission_fierce_cats",
    "mission_save_the_temple",
    "mission_legendary_weapon",
)
_GRADE_A_ACTIVE_MISSION_NAV_NAMES: frozenset[str] = frozenset(
    {
        "btn_mission_confirm_ok",
        "banner_click_continue",
        "btn_mission_victory_ok",
        "btn_revive_cancel",
        "dismiss_temple_defeat_ok",
        "npc_temple_scout",
        "arrow_go_right",
        "npc_temple_white",
        "npc_temple_black",
        "npc_toxic_loc1",
        "arrow_toxic_go",
        "npc_toxic_cave_brown",
        "npc_toxic_jounin",
        "npc_cat_blue",
        "npc_cat_orange",
        "npc_battle_dog",
        "npc_rock_red",
        "npc_rock_brown",
        "npc_assassin_leader_purple",
    }
)
_CROSS_PC_NAV_TEMPLATES: frozenset[str] = frozenset(
    {
        "btn_mission_room",
        "btn_grade_a_mission",
        "btn_mission_next_page",
        "btn_mission_confirm_ok",
        "btn_char_play",
        "btn_play_character",
        "btn_mission_success_ok",
        "btn_mission_victory_ok",
        "btn_win_close",
        "btn_attack",
        "btn_charge",
        "btn_battle_orange",
        "btn_battle_green",
        "btn_event_turkey",
        "btn_eudemon_garden",
        "btn_hunting_house",
        "banner_click_continue",
        "mission_victory_banner",
        "popup_mission_success",
        "btn_recruit",
        "mission_blacksmith_trouble",
        "mission_rock_village",
        "mission_fierce_cats",
        "mission_save_the_temple",
        "mission_legendary_weapon",
        "mission_assassins_plot",
        "hud_cp_icon",
        "level_up_banner",
    }
)


class StopReason(str, Enum):
    """Reasons why the automation runner exited."""

    MAX_RUNS_REACHED = "max_runs_reached"
    TARGET_LEVEL_REACHED = "target_level_reached"
    SESSION_TIME_REACHED = "session_time_reached"
    OUT_OF_HEARTS = "out_of_hearts"
    OUT_OF_ATTEMPTS = "out_of_attempts"
    CAPTCHA_DETECTED = "captcha_detected"
    DEFEAT_DETECTED = "defeat_detected"
    BATTLE_TIMEOUT = "battle_timeout"
    UNKNOWN_TIMEOUT = "unknown_timeout"
    USER_INTERRUPTED = "user_interrupted"


class ScreenBackend(Protocol):
    """Abstraction over screen grabbing (real mss or synthetic test frames)."""

    def grab(self, region: GameRegion | None) -> tuple[np.ndarray, int, int]:
        ...


class InputBackend(Protocol):
    """Abstraction over mouse/sleep actions (real pyautogui or test spy)."""

    def click(self, x: int, y: int) -> None:
        ...

    def move(self, x: int, y: int, duration: float = 0.0) -> None:
        ...

    def sleep(self, seconds: float) -> None:
        ...


class MssScreenBackend:
    """Fast persistent mss screen grabber."""

    def __init__(self) -> None:
        import mss

        self._sct = mss.mss()

    def grab(self, region: GameRegion | None) -> tuple[np.ndarray, int, int]:
        monitor = region.to_mss_monitor() if region else self._sct.monitors[1]
        shot = self._sct.grab(monitor)
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]
        return np.ascontiguousarray(frame), int(monitor["left"]), int(monitor["top"])

    def close(self) -> None:
        self._sct.close()


class PyAutoGuiInputBackend:
    """Human-jittered Windows mouse backend respecting MacroController ON/OFF/STOP."""

    def __init__(
        self,
        rng: random.Random | None = None,
        emergency_stop_fn: Callable[[], bool] = is_emergency_stop_triggered,
        controller: MacroController | None = None,
    ) -> None:
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        self._pyautogui = pyautogui
        self._rng = rng or random.Random()
        self._emergency_stop_fn = emergency_stop_fn
        self._controller = controller

    def _check_control(self) -> None:
        if self._controller is not None:
            if self._controller.stop_requested:
                raise KeyboardInterrupt("Dihentikan melalui kontrol macro")
            if self._controller.is_paused:
                raise MacroPausedInterrupt()
        elif self._emergency_stop_fn():
            raise KeyboardInterrupt("Emergency stop triggered (F8 atau pojok kiri-atas)")

    def click(self, x: int, y: int) -> None:
        self._check_control()
        duration = self._rng.uniform(0.02, 0.05)
        self._pyautogui.moveTo(x, y, duration=duration)
        self._check_control()
        self._pyautogui.click()

    def move(self, x: int, y: int, duration: float = 0.0) -> None:
        self._check_control()
        self._pyautogui.moveTo(x, y, duration=max(0.0, duration))

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            self._check_control()
            return
        deadline = time.monotonic() + seconds
        while True:
            self._check_control()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._controller is not None:
                self._controller.sleep_interruptible(min(0.08, remaining))
            else:
                time.sleep(min(0.08, remaining))


@dataclass(frozen=True)
class StepOutcome:
    """Summary of one state-machine evaluation tick."""

    action: str
    clicked_template: str | None = None
    click_point: tuple[int, int] | None = None
    stop_reason: StopReason | None = None


class BossMissionRunner:
    """Condition-driven runner for the 10-step Turkey -> Pumpkin Boss loop."""

    def __init__(
        self,
        config: BotConfig,
        templates: dict[str, LoadedTemplate],
        screen: ScreenBackend,
        inputs: InputBackend,
        *,
        dry_run: bool = False,
        debug_dir: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        emergency_stop_fn: Callable[[], bool] | None = None,
        controller: MacroController | None = None,
        on_step: Callable[[StepOutcome, int, int], None] | None = None,
        on_mission_switched: Callable[[str, str], None] | None = None,
        base_dir: Path | None = None,
        brain: SelfLearningBrain | None = None,
    ) -> None:
        self.config = config
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.templates = templates
        self.screen = screen
        self.inputs = inputs
        self.dry_run = dry_run
        self.debug_dir = debug_dir
        self.clock = clock
        self.rng = rng or random.Random()
        self.emergency_stop_fn = emergency_stop_fn
        self.controller = controller
        self.on_step = on_step
        self.on_mission_switched = on_mission_switched
        self.matcher = TemplateMatcher()
        self.brain = (
            brain
            if brain is not None
            else SelfLearningBrain(self.base_dir, persist=(base_dir is not None and not dry_run))
        )

        self.runs_completed: int = 0
        self.token_refills_used: int = 0
        self.in_battle: bool = False
        self.battle_started_at: float | None = None
        self.last_battle_activity_at: float | None = None
        self.unknown_since: float | None = None
        self.pumpkin_selected_this_round: bool = False
        self.in_assassins_boss_wave: bool = False

        # Per-turn combat state
        self.action_taken_this_turn: bool = False
        self.last_turn_action_kind: str | None = None
        self.last_turn_action_at: float = 0.0
        self.blocked_actions_this_turn: set[str] = set()
        self.restriction_seen_this_turn: bool = False
        self.jutsu_menu_opened_this_turn: bool = False
        self.drawer_close_attempted: bool = False

        # Navigation debounce
        self.last_nav_click_name: str | None = None
        self.last_nav_click_at: float = 0.0

        # Per-round friend recruit state (Wyz & emdiphi on Main Menu)
        self.recruit_done_this_round: bool = False
        self.recruited_friends_this_round: set[str] = set()
        self.recruit_attempts_this_round: dict[str, int] = {}
        self.pending_recruit_friend: str | None = None
        self.pending_recruit_at: float = 0.0
        self.left_main_menu: bool = False
        self.run_counted_this_cycle: bool = False

        # Live mission timing, Level/XP tracking, and Target-Level ETA
        self.progress = MissionProgressTracker(
            mission_mode=config.mission_mode,
            target_level=config.target_level,
            clock=self.clock,
        )
        self.current_run_started_at: float | None = None
        self._last_hud_scan_at: float = 0.0

        # Discord inactivity watchdog & periodic character report
        self.last_activity_at: float = self.clock()
        self.last_activity_desc: str = "Menunggu mulai"
        self.last_discord_alert_at: float = 0.0
        self.last_discord_report_at: float = self.clock()

        # Session timer, periodic auto-refresh, stuck auto-recovery, & auto-login
        self.session_started_at: float = self.clock()
        self.last_browser_refresh_at: float = self.clock()
        self.last_recovery_at: float = 0.0
        self.browser_refreshes_count: int = 0
        self.auto_recoveries_count: int = 0
        self._forest_walk_attempts: int = 0
        self._repeat_click_name: str | None = None
        self._repeat_click_count: int = 0
        self._repeat_click_since: float = self.clock()
        self._recent_click_history: deque[tuple[float, str]] = deque(maxlen=64)
        self.last_real_progress_at: float = self.clock()
        self._last_login_check_at: float = 0.0
        self._warned_missing_login_creds_at: float = 0.0
        self.monster_selected_this_round: bool = False
        self._disabled_battle_since: float | None = None
        self._char_slot_clicked_at: float | None = None
        self._char_slot_clicked_num: int | None = None
        self._char_select_since: float | None = None
        self._char_select_attempts: int = 0
        self._char_select_recalibrated_at: float = 0.0
        self._last_universal_kind: str | None = None
        self._team_count_before_recruit: int | None = None
        self._cannot_recruit_dismiss_count: int = 0
        self._recruited_x_this_round: list[int] = []
        self._pending_recruit_box: tuple[int, int, int, int] | None = None
        self._last_clicked_recruit_friend: str | None = None
        self._last_clicked_recruit_box: tuple[int, int, int, int] | None = None
        self._last_clicked_recruit_at: float = 0.0
        self._last_known_team_count: int | None = None
        self._smart_retry_count: int = 0
        self.battle_turn_count: int = 0
        self._battle_turn_ui_seen: bool = False
        self._offense_class_used_this_battle: bool = False
        self._turn_counted_this_turn: bool = False
        self._cached_combat_script: tuple[str, float, ParsedCombatScript] | None = None
        self._last_page_flip_thumb: np.ndarray | None = None
        self.custom_missions: dict[str, CustomMissionSpec] = {}
        self._custom_page_flips: int = 0
        self._mission_other_tab_clicked: bool = False
        self._mission_other_tab_clicked_at: float = 0.0
        self._mission_other_tab_retries: int = 0
        self._last_grade_a_box: tuple[int, int, int, int] | None = None
        self._mission_grade_anchor_box: tuple[int, int, int, int] | None = None
        self._title_scan_last_thumb: np.ndarray | None = None
        self._title_scan_same_page_flips: int = 0
        self._title_scan_cached_texts: tuple[str, ...] | None = None
        self._title_scan_single_page_misses: int = 0
        self._confirm_wrong_title_backs: int = 0
        self.scroll_card_solver = ScrollCardSequenceSolver()
        self.pair_card_solver = MemoryPairGridSolver()
        self.speed_match_solver = SpeedMatchingSolver()
        self.seal_solver = KekkaiSealSolver()
        self.target_solver = TargetMinigameSolver()
        self.weight_solver = WeightScaleSolver()
        self.red_orb_solver = RedOrbSolver()
        self.pipe_solver = PipePuzzleSolver()
        self._kekkai_signpost_attempts: int = 0
        self._kekkai_last_signpost_side: str | None = None
        self._kekkai_last_floor_seal_at: float = 0.0
        self._kekkai_last_floor_seal_pos: tuple[int, int] | None = None
        self._kekkai_no_seal_since: float | None = None
        self.village_popup_handler = VillagePopupHandler()
        self.last_enemy_summary: str = ""
        self._battle_enemy_hints: dict[int, tuple[str, int | None, int | None]] = {}
        self._enemy_hints_wave_count: int = 0
        self._tp_routine_index: int = 0
        self._tp_routine_completed: list[str] = []
        self._tp_routine_row_select_attempts: int = 0
        self._consecutive_idle_steps: int = 0
        self._last_forest_npc_and_offset: tuple[str, int] | None = None
        self._pending_latency_kind: str | None = None
        self._pending_latency_at: float = 0.0
        self._last_marginal_match: tuple[str, np.ndarray, float] | None = None
        self._last_frame_ctx: tuple[np.ndarray, int, int] | None = None
        self._last_battle_cp_ratio: float | None = None
        self._last_battle_sp_ratio: float | None = None
        self._last_battle_hud_anchor: tuple[int, int, int, int] | None = None
        self._last_sage_toggle_box: tuple[int, int, int, int] | None = None
        self._last_sage_exit_click_at: float = 0.0
        self._last_story_continue_at: float = 0.0
        self._last_story_nudge_at: float = 0.0
        self._story_nudge_count: int = 0
        self._battle_slot_last_cast_turn: dict[str, int] = {}
        self._learned_slot_min_cooldown: dict[str, int] = {}
        self._learned_slot_loadout_sig: tuple[str, ...] = ()
        self._step_inspect_cache: dict[tuple[str, int, int], MatchResult | None] = {}
        self._step_frame_id: int = 0
        self._step_canvas_roi: tuple[np.ndarray, int, int] | None = None
        self._step_stage_rect: tuple[int, int, int, int] | None = None
        self._step_minigame_active: bool | None = None
        self._multiscale_tmpl_cache: dict[tuple[str, float], LoadedTemplate] = {}
        self._cross_pc_scale: float | None = None
        self._verified_native_1x: bool = False
        self._runtime_row_templates: dict[str, LoadedTemplate] = {}
        self._last_scale_probe_at: float = -10.0
        self._last_auto_recal_at: float = -100.0
        self._last_scale_matched: dict[str, tuple[float, np.ndarray]] = {}
        self.scene_engine = ActiveSceneEngine(self.base_dir)
        try:
            from bot.browser_cdp import get_monitors

            _mons = get_monitors()
        except Exception:
            _mons = None
        pc_fp = compute_pc_fingerprint(_mons, browser_hint=self.config.input_mode)
        if self.scene_engine.ensure_pc_environment(pc_fp):
            logger.info(
                "Lingkungan PC baru terdeteksi (%s) — kalibrasi skala & healed template di-reset otomatis.",
                pc_fp,
            )
        else:
            persisted_sc = float(self.scene_engine.pc_calibration.get("detected_scale", 1.0) or 1.0)
            if 0.55 <= persisted_sc <= 1.85 and abs(persisted_sc - 1.0) > 0.02:
                self._cross_pc_scale = round(persisted_sc, 2)
        self.perf_watchdog = PerformanceWatchdog()
        self.autopilot = CareerAutopilot()
        self.daily_chain = DailyChainScheduler()
        self.fleet_scheduler = FleetScheduler()
        self.fleet_scheduler.configure(self.config.fleet_char_slots, current_slot=self.config.character_slot)
        self.shadow_teacher = ShadowTeacher(self.base_dir, scene_engine=self.scene_engine, brain=self.brain)
        if self.config.shadow_teach_enabled:
            self.shadow_teacher.start_session(self.config.mission_mode, self.config.mission_name)
        self.keep_awake = WindowsKeepAwake()
        self._recent_debug_frames: deque[tuple[str, bytes]] = deque(maxlen=5)
        self._last_debug_frame_at: float = 0.0
        self._current_run_opener_slot: str | None = None
        self._recent_run_durations: deque[float] = deque(maxlen=30)
        self._last_playbook_click_at: float = 0.0
        self._last_playbook_step_idx: int = 0
        self._recent_playbook_steps: dict[int, float] = {}
        self._event_was_outside_village: bool = False
        self._cdp_reconnect_failures: int = 0
        self._current_scene_fp: SceneFingerprint | None = None
        self._last_scene_observe_at: float = 0.0
        self._last_scene_recovery_at: float = 0.0
        self._last_passive_observe_at: float = 0.0
        try:
            merge_community_hive_brain(self.base_dir, self.brain, self.scene_engine)
        except Exception:
            pass
        self._last_walk_coord: tuple[str, float, float, float] | None = None
        self._sticky_forest_npc: tuple[str, int, int, float] | None = None
        self._sticky_generic_walk: tuple[float, float, float, int] | None = None
        self._exhausted_walk_spots: list[tuple[float, float]] = []
        self._temple_go_seen_at: float = 0.0
        self._temple_go_y: int | None = None
        self._temple_white_engaged: bool = False
        self._temple_white_defeated: bool = False
        self._temple_white_absent_streak: int = 0
        self._lw_go_seen_at: float = 0.0
        self._lw_go_x: int | None = None
        self._lw_go_y: int | None = None
        self._lw_brown_engaged: bool = False
        self._lw_brown_defeated: bool = False
        self._lw_brown_absent_streak: int = 0
        self._lw_boss_engaged: bool = False
        self._lw_jounin_defeated: bool = False
        self._run_walk_seconds: float = 0.0
        self._run_walk_started_at: float | None = None
        self._run_combat_seconds: float = 0.0
        self._run_total_turns: int = 0
        self._run_wave_count: int = 0
        self._run_charge_count: int = 0
        self._last_learning_summary: str = ""

        self.stop_reason: StopReason | None = None
        if base_dir is not None:
            self.reload_custom_missions()

    def _infer_current_scene_type(self) -> str:
        """Infer lightweight semantic scene_type using already-known runner state & cached template hits."""
        if self.in_battle:
            return "battle"
        if self._step_minigame_active:
            return "minigame_seal" if (self.seal_solver.last_board_seen_at > 0.0) else "minigame_card"
        nav = str(self.last_nav_click_name or "")
        for key, res in self._step_inspect_cache.items():
            if res is None or not res.matched:
                continue
            tname = key[0]
            if tname in ("btn_mission_success_ok", "btn_mission_victory_ok", "mission_success_banner", "popup_mission_success", "mission_victory_banner"):
                return "victory"
            if tname in ("eudemon_garden_header", "btn_eudemon_garden", "btn_eudemon_page_next", "btn_eudemon_battle"):
                return "hunting_menu"
            if tname in ("btn_battle_orange", "btn_battle_green"):
                return "event_menu"
            if tname == "btn_mission_confirm_ok":
                return "confirm_modal"
            if tname == "btn_mission_next_page":
                return "mission_list"
            if tname == "btn_grade_a_mission":
                return "mission_room"
            if tname == "btn_mission_room":
                return "village"
            if tname in ("btn_char_play", "btn_play_character", "char_slot_level"):
                return "select_char"
            if tname == "banner_click_continue":
                return "story_dialog"
        if nav.startswith("seal_"):
            return "minigame_seal"
        if nav.startswith("card_"):
            return "minigame_card"
        if nav == "banner_click_continue":
            return "story_dialog"
        if nav in ("generic_forest_walk", "forest_walk_right", "kekkai_walk_search"):
            return "map_walk"
        if nav.startswith("village_popup_"):
            return "popup"
        if nav == "btn_mission_room" or nav == "btn_mission_other_tab":
            return "mission_room"
        if nav.startswith("select_") or nav in ("btn_grade_a_mission", "btn_mission_next_page"):
            return "mission_list"
        if nav == "btn_mission_confirm_ok":
            return "map_walk" if self.left_main_menu else "confirm_modal"
        return "village" if not self.left_main_menu else "unknown"

    def _observe_current_scene(
        self,
        now: float,
        frame: np.ndarray,
        *,
        scene_type_override: str | None = None,
    ) -> None:
        """Record active screen cluster, classify mission archetype & hot-reload confirmed healed templates."""
        has_pending = self.scene_engine._pending_click is not None
        if not has_pending and self.in_battle and (now - self._last_scene_observe_at) < 0.25:
            return
        self._last_scene_observe_at = now
        stage_rect = self._get_stage_rect(frame)
        bp_kind = ""
        cat_m = get_catalog_mission_by_key(self.base_dir, str(self.config.mission_mode or ""))
        if cat_m is not None:
            bp_obj = get_mission_blueprint(self.base_dir, cat_m.msn_id)
            if bp_obj is not None:
                bp_kind = bp_obj.kind
        scene_type = (
            str(scene_type_override)
            if scene_type_override is not None
            else self._infer_current_scene_type()
        )
        self._current_scene_fp = self.scene_engine.observe_scene(
            frame,
            scene_type=scene_type,
            mission_mode=self.config.mission_mode,
            stage_rect=stage_rect,
            now=now,
            blueprint_kind=bp_kind,
        )
        healed = self.scene_engine.pop_last_healed_template()
        if healed is not None:
            t_name, crop_bgr = healed
            old_tmpl = self.templates.get(t_name)
            if old_tmpl is not None:
                try:
                    self.templates[t_name] = load_template_from_array(old_tmpl.spec, crop_bgr)
                    self._multiscale_tmpl_cache = {
                        k: v for k, v in self._multiscale_tmpl_cache.items() if k[0] != t_name
                    }
                    logger.info(
                        "SceneEngine Auto-Heal aktif live untuk '%s' (templates_local/%s.png)",
                        t_name,
                        t_name,
                    )
                except Exception:
                    pass

    def reload_custom_missions(self) -> None:
        specs = load_custom_missions(self.base_dir)
        self.custom_missions = {s.key: s for s in specs}

    def _set_target_fast_capture(self, enabled: bool) -> None:
        set_fast = getattr(self.screen, "set_fast_capture_mode", None)
        if callable(set_fast):
            try:
                set_fast(bool(enabled))
            except Exception:
                pass

    def _reset_minigame_solvers(self) -> None:
        self.scroll_card_solver.reset()
        self.pair_card_solver.reset()
        self.speed_match_solver.reset()
        self.seal_solver.reset()
        self.target_solver.reset()
        self.weight_solver.reset()
        self.red_orb_solver.reset()
        self.pipe_solver.reset()
        self._set_target_fast_capture(False)
        self._kekkai_signpost_attempts = 0
        self._kekkai_last_signpost_side = None
        self._kekkai_last_floor_seal_at = 0.0
        self._kekkai_last_floor_seal_pos = None
        self._kekkai_no_seal_since = None
        self._reset_temple_state()

    def _reset_temple_state(self) -> None:
        """Reset multi-location Save the temple! & The Legendary Weapon tracking state."""
        self._temple_go_seen_at = 0.0
        self._temple_go_y = None
        self._temple_white_engaged = False
        self._temple_white_defeated = False
        self._temple_white_absent_streak = 0
        self._lw_go_seen_at = 0.0
        self._lw_go_x = None
        self._lw_go_y = None
        self._lw_brown_engaged = False
        self._lw_brown_defeated = False
        self._lw_brown_absent_streak = 0
        self._lw_boss_engaged = False
        self._lw_jounin_defeated = False

    def _current_mission_battle_number(self) -> int:
        """Return 1-based combat/wave number within the current mission run (1, 2, 3...)."""
        eff_mode = self._effective_mission_mode()
        if eff_mode == "save_the_temple":
            if self._temple_white_defeated or self.last_nav_click_name == "npc_temple_black":
                return 3
            if self._temple_white_engaged or self.last_nav_click_name == "npc_temple_white":
                return 2
            return max(1, min(2, int(self._run_wave_count) or 1))
        if eff_mode == "the_legendary_weapon":
            if self._lw_boss_engaged or self._lw_brown_defeated or self.last_nav_click_name == "npc_toxic_jounin":
                return 3
            if self._lw_brown_engaged or self.last_nav_click_name == "npc_toxic_cave_brown":
                return 2
            return max(1, min(2, int(self._run_wave_count) or 1))
        return max(1, int(self._run_wave_count) or 1)

    def _effective_mission_mode(self) -> str:
        mode = str(self.config.mission_mode or "")
        if mode == "full_daily_chain":
            return self.daily_chain.current_stage()
        if mode == "cat_msn219":
            return "save_the_temple"
        if mode == "cat_msn223":
            return "the_legendary_weapon"
        return mode

    def _advance_full_daily_chain(self, stage_reason: str) -> bool:
        """Advance Full Daily Chain cleanly between Hunting House -> Eudemon -> Daily TP -> Auto-Farm."""
        if str(self.config.mission_mode or "") != "full_daily_chain":
            return False
        nxt = self.daily_chain.advance_stage(stage_reason)
        self._reset_battle_state()
        self._reset_recruit_state()
        self._reset_minigame_solvers()
        self.monster_selected_this_round = False
        self._disabled_battle_since = None
        logger.info("[Full Daily Chain] Tahap '%s' selesai -> lanjut: %s", stage_reason, nxt or "selesai")
        if nxt == "auto_farm":
            choice = (
                self.autopilot.choose_optimal_mission(
                    self.progress.current_level,
                    self.config.target_level,
                    self.base_dir,
                    self.brain,
                    daily_tp_done_today=True,
                )
                if self.config.career_autopilot_enabled
                else None
            )
            if choice is None:
                pref_mode = str(self.config.daily_chain_autofarm_mission or "the_legendary_weapon").strip()
                if pref_mode and pref_mode != "full_daily_chain":
                    choice = (pref_mode, "target auto-farm pilihan user")
            if choice is not None:
                new_mode, r_txt = choice
                new_cat = get_catalog_mission_by_key(self.base_dir, new_mode)
                new_name = (
                    new_cat.dropdown_label
                    if new_cat is not None
                    else MISSION_MODE_LABELS.get(new_mode, new_mode)
                )
                self.config.mission_mode = new_mode
                self.config.mission_name = new_name
                self.progress.mission_mode = new_mode
                logger.info("[Full Daily Chain -> Auto-Farm] %s (%s)", new_name, r_txt)
                if self.on_mission_switched is not None:
                    try:
                        self.on_mission_switched(new_mode, new_name)
                    except Exception:
                        pass
                return True
        if nxt is not None:
            self._trigger_browser_reload(
                self.clock(),
                reason=f"Full Daily Chain pindah tahap -> {nxt}",
                is_recovery=False,
            )
            return True
        return False

    def _current_tp_routine_key(self) -> str | None:
        if self._effective_mission_mode() != "daily_tp_routine":
            return None
        if 0 <= self._tp_routine_index < len(DAILY_TP_ROUTINE_KEYS):
            return DAILY_TP_ROUTINE_KEYS[self._tp_routine_index]
        return None

    def _advance_daily_tp_routine(self, reason: str = "completed") -> bool:
        """Advance Daily TP Routine queue to the next TP mission; return True if all 5 are finished."""
        if self._effective_mission_mode() != "daily_tp_routine":
            return False
        cur_key = self._current_tp_routine_key()
        prev_m = get_catalog_mission_by_key(self.base_dir, cur_key) if cur_key else None
        if cur_key is not None and cur_key not in self._tp_routine_completed:
            self._tp_routine_completed.append(cur_key)
        self._tp_routine_index += 1
        self._tp_routine_row_select_attempts = 0
        if reason == "already_done_or_locked" and prev_m is not None:
            self._custom_page_flips = max(0, int(prev_m.page) - 1)
        else:
            self._custom_page_flips = 0
            self._mission_other_tab_clicked = False
            self._last_grade_a_box = None
        self._reset_minigame_solvers()
        if self._tp_routine_index >= len(DAILY_TP_ROUTINE_KEYS):
            self.autopilot.mark_daily_tp_done()
            if self.fleet_scheduler.is_enabled():
                next_slot = self.fleet_scheduler.advance_to_next_slot(self.config.character_slot)
                if next_slot is not None:
                    self.config.character_slot = next_slot
                    self._tp_routine_index = 0
                    self._tp_routine_completed.clear()
                    logger.info(
                        "Fleet Mode: Daily TP selesai -> pindah ke Slot Char #%d dan reload ke Select Character.",
                        next_slot,
                    )
                    self._trigger_browser_reload(
                        self.clock(),
                        reason=f"Fleet Mode: ganti karakter ke Slot #{next_slot}",
                        is_recovery=False,
                    )
                    return False
            if self.config.career_autopilot_enabled:
                choice = self.autopilot.choose_optimal_mission(
                    self.progress.current_level,
                    self.config.target_level,
                    self.base_dir,
                    self.brain,
                    daily_tp_done_today=True,
                )
                if choice is not None:
                    new_mode, reason_txt = choice
                    new_cat = get_catalog_mission_by_key(self.base_dir, new_mode)
                    new_name = (
                        new_cat.dropdown_label
                        if new_cat is not None
                        else MISSION_MODE_LABELS.get(new_mode, new_mode)
                    )
                    self.config.mission_mode = new_mode
                    self.config.mission_name = new_name
                    self.progress.mission_mode = new_mode
                    logger.info("[Career Auto-Pilot] %s -> %s", reason_txt, new_name)
                    if self.on_mission_switched is not None:
                        try:
                            self.on_mission_switched(new_mode, new_name)
                        except Exception:
                            pass
                    return False
            if self._advance_full_daily_chain("daily_tp_done"):
                return False
            logger.info(
                "Daily TP Routine selesai (%d/%d misi TP harian)! Bot berhenti otomatis.",
                len(self._tp_routine_completed),
                len(DAILY_TP_ROUTINE_KEYS),
            )
            self.stop_reason = StopReason.MAX_RUNS_REACHED
            return True
        next_key = DAILY_TP_ROUTINE_KEYS[self._tp_routine_index]
        next_m = get_catalog_mission_by_key(self.base_dir, next_key)
        next_label = next_m.dropdown_label if next_m is not None else next_key
        logger.info(
            "Daily TP Routine (%s) -> lanjut misi TP %d/%d: %s",
            reason,
            self._tp_routine_index + 1,
            len(DAILY_TP_ROUTINE_KEYS),
            next_label,
        )
        return False

    def _active_custom_mission(self) -> CustomMissionSpec | None:
        eff_mode = self._effective_mission_mode()
        if eff_mode == "daily_tp_routine":
            if 0 <= self._tp_routine_index < len(DAILY_TP_ROUTINE_KEYS):
                idx = self._tp_routine_index + 1
                return CustomMissionSpec(
                    key=f"tp_routine_{idx}",
                    label=f"Daily TP Routine ({idx}/{len(DAILY_TP_ROUTINE_KEYS)} · Hal 1·B1)",
                    category="tp",
                    page=1,
                    row=1,
                    has_forest_walk=True,
                )
            return None
        mode = eff_mode
        if mode.startswith("cat_"):
            cat_m = get_catalog_mission_by_key(self.base_dir, mode)
            if cat_m is None:
                return None
            spec = cat_m.to_custom_mission_spec()
            bp = get_mission_blueprint(self.base_dir, cat_m.msn_id)
            learned_prof = self.shadow_teacher.get_profile(mode)
            has_walk = (bp.kind != "minigame_quiz") if bp is not None else True
            if learned_prof is not None and learned_prof.has_forest_walk:
                has_walk = True
            if bp is not None or learned_prof is not None:
                spec = CustomMissionSpec(
                    key=spec.key,
                    label=spec.label,
                    category=spec.category,
                    page=spec.page,
                    row=spec.row,
                    has_forest_walk=has_walk,
                    combat_script_file=spec.combat_script_file,
                )
            return spec
        if not mode.startswith("custom_"):
            return None
        spec = self.custom_missions.get(mode)
        if spec is None:
            self.reload_custom_missions()
            spec = self.custom_missions.get(mode)
        if spec is not None:
            learned_prof = self.shadow_teacher.get_profile(mode)
            if learned_prof is not None and learned_prof.has_forest_walk and not spec.has_forest_walk:
                spec = CustomMissionSpec(
                    key=spec.key,
                    label=spec.label,
                    category=spec.category,
                    page=spec.page,
                    row=spec.row,
                    has_forest_walk=True,
                    combat_script_file=spec.combat_script_file,
                )
        return spec

    def _is_non_card_event_mission(self) -> bool:
        """Return True for custom Event missions whose minigame is NOT a card/kekkai board."""
        custom_spec = self._active_custom_mission()
        if custom_spec is None or custom_spec.category != "event":
            return False
        learned_prof = self.shadow_teacher.get_profile(custom_spec.key)
        if learned_prof is not None and learned_prof.detected_minigame in (
            "card_matching",
            "pair_cards",
            "scroll_cards",
            "speed_match",
            "kekkai_seal",
        ):
            return False
        return True

    def _is_grade_a_flow(self) -> bool:
        eff_mode = self._effective_mission_mode()
        if eff_mode in GRADE_A_MISSION_MODES or eff_mode == "daily_tp_routine":
            return True
        spec = self._active_custom_mission()
        return spec is not None and spec.category in ("grade_a", "grade_b", "grade_c", "special", "tp", "daily")

    def _reset_step_caches(self, frame_id: int = 0) -> None:
        self._step_frame_id = frame_id
        self._step_inspect_cache.clear()
        self._step_canvas_roi = None
        self._step_stage_rect = None
        self._step_minigame_active = None

    def _get_live_cdp_stage_rect(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """Return validated DOM stage rect from CDP screen backend when smaller than full capture."""
        fn = getattr(self.screen, "get_stage_rect_in_frame", None)
        if not callable(fn):
            return None
        try:
            raw = fn()
        except Exception:
            return None
        if not raw or len(raw) != 4:
            return None
        fh, fw = frame.shape[:2]
        sx0, sy0, sw, sh = (int(v) for v in raw)
        if sw < 300 or sh < 200 or sx0 >= fw - 60 or sy0 >= fh - 60:
            return None
        cx0 = max(0, min(fw - 100, sx0))
        cy0 = max(0, min(fh - 100, sy0))
        cw = min(fw - cx0, sw)
        ch = min(fh - cy0, sh)
        if cw < 300 or ch < 200:
            return None
        return (cx0, cy0, cw, ch)

    def _get_stage_rect(self, frame: np.ndarray) -> tuple[int, int, int, int]:
        """Resolve exact 960px-equivalent Flash stage rect (cached per frame)."""
        if self._step_stage_rect is not None:
            return self._step_stage_rect
        cdp_rect = self._get_live_cdp_stage_rect(frame)
        rect = estimate_village_canvas_bounds(frame, stage_rect=cdp_rect)
        self._step_stage_rect = rect
        self.scene_engine.update_pc_calibration(stage_w=rect[2], stage_h=rect[3])
        return rect

    def _mission_ui_scale(
        self,
        frame: np.ndarray,
        anchor_box: tuple[int, int, int, int] | None = None,
        anchor_name: str = "",
    ) -> float:
        """Compute Mission Room UI scale from matched anchor button width or live stage width (never raw monitor width)."""
        if anchor_box is not None and anchor_name:
            tmpl = self.templates.get(anchor_name)
            if tmpl is not None and tmpl.width >= 16:
                return max(0.55, min(2.2, float(anchor_box[2]) / float(tmpl.width)))
        sx0, _sy0, sw, _sh = self._get_stage_rect(frame)
        _ = sx0
        if sw >= 300:
            return max(0.55, min(2.2, float(sw) / 960.0))
        return 1.0

    def _inspect_cross_pc_fallback(
        self,
        name: str,
        frame: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> MatchResult | None:
        """Auto-calibrate DPI/stage scale across monitors & GPUs when 1.0x key nav template misses."""
        tmpl = self.templates.get(name)
        if tmpl is None:
            return None
        if self._verified_native_1x and (
            self._cross_pc_scale is None or abs(self._cross_pc_scale - 1.0) <= 0.02
        ):
            return None
        if self._cross_pc_scale is not None and abs(self._cross_pc_scale - 1.0) > 0.02:
            probe_scales: tuple[float, ...] = (self._cross_pc_scale,)
        else:
            now_t = self.clock()
            if (now_t - self._last_scale_probe_at) < 1.2:
                return None
            self._last_scale_probe_at = now_t
            candidates: list[float] = []
            try:
                _, _, sw, _ = self._get_stage_rect(frame)
                est = round(float(sw) / 960.0, 2)
                if 0.58 <= est <= 1.80 and abs(est - 1.0) > 0.03:
                    candidates.append(est)
            except Exception:
                pass
            for s_item in (0.95, 1.05, 0.90, 1.10, 0.85, 1.15, 0.80, 1.25, 0.75, 1.33, 0.70, 1.40, 0.65, 1.50):
                if all(abs(s_item - prev) > 0.015 for prev in candidates):
                    candidates.append(s_item)
            probe_scales = tuple(candidates)

        probing_new_scale = self._cross_pc_scale is None or abs(self._cross_pc_scale - 1.0) <= 0.02
        min_hit = max(0.84, tmpl.spec.threshold) if probing_new_scale else max(0.78, tmpl.spec.threshold - 0.03)
        best_sc: float | None = None
        best_cand: MatchResult | None = None
        for sc in probe_scales:
            cand = self._inspect_multiscale(name, frame, offset_x, offset_y, scales=(sc,))
            if (
                cand is not None
                and cand.matched
                and cand.score >= min_hit
                and cand.box is not None
                and (not probing_new_scale or cand.reason == "ok")
            ):
                if best_cand is None or cand.score > best_cand.score:
                    best_sc = sc
                    best_cand = cand
                if cand.score >= 0.93:
                    break
        if best_cand is not None and best_sc is not None and best_cand.box is not None:
            if self._cross_pc_scale != best_sc:
                self._cross_pc_scale = best_sc
                self.scene_engine.update_pc_calibration(detected_scale=best_sc)
                logger.info(
                    "Auto-kalibrasi skala lintas PC: memakai skala %.2fx (terdeteksi dari %s skor=%.2f)",
                    best_sc,
                    name,
                    best_cand.score,
                )
            bx, by, bw, bh = best_cand.box
            lx0 = max(0, bx - offset_x)
            ly0 = max(0, by - offset_y)
            lx1 = min(frame.shape[1], lx0 + bw)
            ly1 = min(frame.shape[0], ly0 + bh)
            if (lx1 - lx0) >= 12 and (ly1 - ly0) >= 12:
                crop = frame[ly0:ly1, lx0:lx1]
                if float(crop.std()) >= 16.0:
                    self._last_scale_matched[name] = (best_sc, crop.copy())
            return best_cand
        return None

    def _inspect(
        self,
        name: str,
        frame: np.ndarray,
        offset_x: int,
        offset_y: int,
        *,
        allow_scale_probe: bool = True,
    ) -> MatchResult | None:
        frame_id = id(frame)
        if frame_id != self._step_frame_id:
            self._reset_step_caches(frame_id)
        key = (name, offset_x, offset_y)
        if key in self._step_inspect_cache:
            return self._step_inspect_cache[key]

        tmpl = self._runtime_row_templates.get(name) or self.templates.get(name)
        if tmpl is None:
            self._step_inspect_cache[key] = None
            return None

        has_known_scale = self._cross_pc_scale is not None and abs(self._cross_pc_scale - 1.0) > 0.02

        def _store_if_safe(result: MatchResult) -> None:
            if (
                result.matched
                or allow_scale_probe
                or name not in _CROSS_PC_NAV_TEMPLATES
                or has_known_scale
            ):
                self._step_inspect_cache[key] = result

        fh, fw = frame.shape[:2]
        if (
            (fh >= int(round(min(fw, 960) * 1.15)) or fw >= 1150)
            and name not in ("popup_captcha", "popup_defeat")
        ):
            if self._step_canvas_roi is None:
                cdp_rect = self._get_live_cdp_stage_rect(frame)
                cx0, cy0, cw, ch = estimate_village_canvas_bounds(frame, stage_rect=cdp_rect)
                rx0 = max(0, cx0 - 28)
                rx1 = min(fw, cx0 + cw + 28)
                ry0 = max(0, cy0 - 80)
                ry1 = min(fh, cy0 + ch + 120)
                self._step_canvas_roi = (frame[ry0:ry1, rx0:rx1], rx0, ry0)
            sub_frame, sub_ox, sub_oy = self._step_canvas_roi
            if tmpl.width <= sub_frame.shape[1] and tmpl.height <= sub_frame.shape[0]:
                res = self.matcher.inspect(
                    sub_frame,
                    tmpl,
                    offset_x=offset_x + sub_ox,
                    offset_y=offset_y + sub_oy,
                )
                if res.matched and res.score >= 0.90 and name in _CROSS_PC_NAV_TEMPLATES:
                    self._verified_native_1x = True
                    if self._cross_pc_scale is not None:
                        self._cross_pc_scale = None
                        self.scene_engine.update_pc_calibration(detected_scale=1.0)
                if not res.matched and not self._is_visually_disabled(res):
                    if (
                        self._verified_native_1x
                        and name in (
                            "btn_attack",
                            "btn_charge",
                            "btn_dodge",
                            "btn_jutsu_purple",
                            "btn_mission_victory_ok",
                            "btn_mission_success_ok",
                            "npc_cat_blue",
                            "npc_cat_orange",
                            "npc_rock_red",
                            "npc_rock_brown",
                            "npc_battle_dog",
                            "npc_temple_white",
                            "npc_temple_black",
                            "npc_temple_scout",
                            "arrow_go_right",
                        )
                        and (sub_frame.shape[0] < frame.shape[0] - 20 or sub_frame.shape[1] < frame.shape[1] - 20)
                        and tmpl.width <= frame.shape[1]
                        and tmpl.height <= frame.shape[0]
                    ):
                        full_res = self.matcher.inspect(frame, tmpl, offset_x=offset_x, offset_y=offset_y)
                        if full_res.matched:
                            res = full_res
                if not res.matched and not self._is_visually_disabled(res):
                    if has_known_scale and self._cross_pc_scale is not None:
                        fb = self._inspect_multiscale(
                            name,
                            frame,
                            offset_x,
                            offset_y,
                            scales=(self._cross_pc_scale,),
                        )
                        if fb is not None and fb.matched:
                            res = fb
                    elif allow_scale_probe and name in _CROSS_PC_NAV_TEMPLATES:
                        fb = self._inspect_cross_pc_fallback(name, frame, offset_x, offset_y)
                        if fb is not None and fb.matched:
                            res = fb
                _store_if_safe(res)
                return res

        res = self.matcher.inspect(frame, tmpl, offset_x=offset_x, offset_y=offset_y)
        if res.matched and res.score >= 0.90 and name in _CROSS_PC_NAV_TEMPLATES:
            self._verified_native_1x = True
            if self._cross_pc_scale is not None:
                self._cross_pc_scale = None
                self.scene_engine.update_pc_calibration(detected_scale=1.0)
        if not res.matched and not self._is_visually_disabled(res):
            if has_known_scale and self._cross_pc_scale is not None:
                fb = self._inspect_multiscale(
                    name,
                    frame,
                    offset_x,
                    offset_y,
                    scales=(self._cross_pc_scale,),
                )
                if fb is not None and fb.matched:
                    res = fb
            elif allow_scale_probe and name in _CROSS_PC_NAV_TEMPLATES:
                fb = self._inspect_cross_pc_fallback(name, frame, offset_x, offset_y)
                if fb is not None and fb.matched:
                    res = fb
        _store_if_safe(res)
        return res

    def _inspect_multiscale(
        self,
        name: str,
        frame: np.ndarray,
        offset_x: int,
        offset_y: int,
        scales: tuple[float, ...] = (1.0, 0.85, 1.15, 1.30),
    ) -> MatchResult | None:
        """Inspect a template across scale factors with per-step caching."""
        frame_id = id(frame)
        if frame_id != self._step_frame_id:
            self._reset_step_caches(frame_id)
        ms_key = (f"{name}__ms", offset_x, offset_y, tuple(scales))
        if ms_key in self._step_inspect_cache:
            return self._step_inspect_cache[ms_key]

        base_tmpl = self.templates.get(name)
        if base_tmpl is None:
            self._step_inspect_cache[ms_key] = None
            return None

        if (
            scales == (1.0, 0.85, 1.15, 1.30)
            and self._verified_native_1x
            and (self._cross_pc_scale is None or abs(self._cross_pc_scale - 1.0) <= 0.02)
        ):
            scales = (1.0,)

        best_res: MatchResult | None = None
        for sc in scales:
            if abs(sc - 1.0) <= 0.02:
                cand = self._inspect(name, frame, offset_x, offset_y)
            else:
                scaled_tmpl = self._multiscale_tmpl_cache.get((name, sc))
                if scaled_tmpl is None:
                    nw = max(12, int(round(base_tmpl.width * sc)))
                    nh = max(12, int(round(base_tmpl.height * sc)))
                    resized = cv2.resize(
                        base_tmpl.bgr,
                        (nw, nh),
                        interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR,
                    )
                    spec = TemplateSpec(
                        name=base_tmpl.spec.name,
                        filename=base_tmpl.spec.filename,
                        threshold=base_tmpl.spec.threshold,
                        brightness_tolerance=base_tmpl.spec.brightness_tolerance,
                        check_color=base_tmpl.spec.check_color,
                    )
                    scaled_tmpl = load_template_from_array(spec, resized)
                    self._multiscale_tmpl_cache[(name, sc)] = scaled_tmpl
                fh, fw = frame.shape[:2]
                if fh >= int(round(min(fw, 960) * 1.15)) and self._step_canvas_roi is not None:
                    sub_frame, sub_ox, sub_oy = self._step_canvas_roi
                    cand = self.matcher.inspect(
                        sub_frame,
                        scaled_tmpl,
                        offset_x=offset_x + sub_ox,
                        offset_y=offset_y + sub_oy,
                    )
                else:
                    cand = self.matcher.inspect(frame, scaled_tmpl, offset_x=offset_x, offset_y=offset_y)

            if cand is None:
                continue
            if best_res is None or cand.score > best_res.score:
                best_res = cand
            if cand.matched or self._is_visually_disabled(cand):
                best_res = cand
                break

        self._step_inspect_cache[ms_key] = best_res
        return best_res

    def _pick_click_point(self, match: MatchResult) -> tuple[int, int]:
        assert match.box is not None and match.center is not None
        x, y, w, h = match.box
        if w < 8 or h < 8:
            return match.center
        px = x + int(w * self.rng.uniform(0.28, 0.72))
        py = y + int(h * self.rng.uniform(0.28, 0.72))
        return (px, py)

    def _perform_click(
        self,
        match: MatchResult,
        description: str,
        *,
        unhover: bool = False,
        allow_self_heal: bool = True,
    ) -> tuple[int, int]:
        px, py = self._pick_click_point(match)
        if self.dry_run:
            logger.info(
                "[DRY-RUN] Akan klik %s (%s) di (%d, %d) skor=%.2f",
                match.name,
                description,
                px,
                py,
                match.score,
            )
            return (px, py)

        pre_delay = self.rng.uniform(*self.config.click_delay_range) * 0.25
        self.inputs.sleep(pre_delay)
        self.inputs.click(px, py)
        if unhover:
            # Move cursor clear of action buttons so hover glow doesn't distort next turn's icon.
            park_y = max(40, py - 95)
            self.inputs.move(px, park_y, duration=0.0)
        now_clicked = self.clock()
        self._consecutive_idle_steps = 0
        if self._pending_latency_kind is not None and match.name != self.last_nav_click_name:
            self.brain.record_transition_latency(self._pending_latency_kind, now_clicked - self._pending_latency_at)
            self._pending_latency_kind = None
        if self._last_marginal_match is not None and match.name != self._last_marginal_match[0]:
            m_name, m_crop, m_score = self._last_marginal_match
            m_tmpl = self.templates.get(m_name)
            m_thr = m_tmpl.spec.threshold if m_tmpl is not None else 0.80
            m_shape = (m_tmpl.height, m_tmpl.width) if m_tmpl is not None else None
            healed = self.brain.record_marginal_template_match(
                m_name,
                m_crop,
                m_score,
                threshold=m_thr,
                expected_shape=m_shape,
            )
            if healed is not None:
                logger.info("Self-Healing Template disimpan lokal untuk '%s': %s", m_name, healed.name)
            self._last_marginal_match = None
        tmpl = self.templates.get(match.name)
        if (
            allow_self_heal
            and tmpl is not None
            and not match.name.startswith(("npc_", "enemy_", "slot_", "char_slot_", "btn_grade_"))
            and match.box is not None
            and self._last_frame_ctx is not None
            and tmpl.spec.threshold <= match.score < min(0.92, tmpl.spec.threshold + 0.08)
        ):
            ctx_frame, ctx_ox, ctx_oy = self._last_frame_ctx
            bx, by, bw, bh = match.box
            if bw == tmpl.width and bh == tmpl.height:
                lx0 = max(0, bx - ctx_ox)
                ly0 = max(0, by - ctx_oy)
                lx1 = min(ctx_frame.shape[1], lx0 + bw)
                ly1 = min(ctx_frame.shape[0], ly0 + bh)
                if (lx1 - lx0) == tmpl.width and (ly1 - ly0) == tmpl.height:
                    crop = ctx_frame[ly0:ly1, lx0:lx1]
                    if float(crop.std()) >= 18.0:
                        self._last_marginal_match = (match.name, crop.copy(), float(match.score))
        self.last_activity_at = now_clicked
        self.last_activity_desc = f"{match.name} ({description})"
        self.last_discord_alert_at = 0.0
        if self._current_scene_fp is not None and self._last_frame_ctx is not None:
            ctx_frame, ctx_ox, ctx_oy = self._last_frame_ctx
            stage_rect = self._get_stage_rect(ctx_frame)
            heal_cand: tuple[str, np.ndarray] | tuple[str, np.ndarray, tuple[int, int]] | None = None
            orig_tmpl = self.templates.get(match.name)
            can_size = (orig_tmpl.width, orig_tmpl.height) if orig_tmpl is not None else None
            scaled_entry = self._last_scale_matched.pop(match.name, None)
            if scaled_entry is not None and allow_self_heal and match.name in _CROSS_PC_NAV_TEMPLATES:
                heal_cand = (match.name, scaled_entry[1], can_size) if can_size is not None else (match.name, scaled_entry[1])
            elif self._last_marginal_match is not None and self._last_marginal_match[0] == match.name:
                heal_cand = (
                    (match.name, self._last_marginal_match[1], can_size)
                    if can_size is not None
                    else (match.name, self._last_marginal_match[1])
                )
            self.scene_engine.record_click(
                self._current_scene_fp,
                match.name,
                (px - ctx_ox, py - ctx_oy),
                stage_rect=stage_rect,
                mission_mode=self.config.mission_mode,
                now=now_clicked,
                heal_candidate=heal_cand,
            )
        self._recent_click_history.append((now_clicked, match.name))
        while self._recent_click_history and (now_clicked - self._recent_click_history[0][0]) > 90.0:
            self._recent_click_history.popleft()
        non_story_recent = [
            (ts, nm)
            for ts, nm in self._recent_click_history
            if nm != "banner_click_continue"
        ]
        recent_uniq = {nm for _, nm in non_story_recent}
        is_pingpong_cycle = (
            len(non_story_recent) >= 6
            and len(recent_uniq) <= 2
            and match.name in recent_uniq
        )
        is_repeated_char_select = (
            self._char_select_attempts > 1
            and (
                match.name.startswith("character_slot_")
                or match.name in ("char_edgaar", "char_slot_level", "btn_char_play", "btn_play_character")
            )
        )
        if match.name == self._repeat_click_name:
            self._repeat_click_count += 1
        else:
            self._repeat_click_name = match.name
            self._repeat_click_count = 1
            self._repeat_click_since = now_clicked
            if not is_pingpong_cycle and not is_repeated_char_select:
                self.last_real_progress_at = now_clicked
        logger.info("Klik %s (%s) di (%d, %d) skor=%.2f", match.name, description, px, py, match.score)
        return (px, py)

    def _note_walk_activity(self, now: float) -> None:
        if self._run_walk_started_at is None:
            self._run_walk_started_at = now

    def _mark_in_battle(self, now: float) -> None:
        if not self.in_battle:
            self.in_battle = True
            self.left_main_menu = True
            self.run_counted_this_cycle = False
            self._consecutive_idle_steps = 0
            self._pending_latency_kind = None
            if self._run_walk_started_at is not None:
                self._run_walk_seconds += max(0.0, min(60.0, now - self._run_walk_started_at))
                self._run_walk_started_at = None
            self._run_wave_count += 1
            if self._last_forest_npc_and_offset is not None:
                npc_nm, off_idx = self._last_forest_npc_and_offset
                self.brain.record_forest_offset_success(npc_nm, off_idx)
                self._last_forest_npc_and_offset = None
            if self._last_walk_coord is not None:
                m_key, walk_xf, walk_yf, walk_at = self._last_walk_coord
                if (now - walk_at) <= 10.0:
                    self.brain.record_mission_walk_hotspot(m_key, walk_xf, walk_yf)
                    logger.info(
                        "Brain mempelajari posisi musuh %s: (%.2f, %.2f) agar run berikutnya langsung mendekat.",
                        m_key,
                        walk_xf,
                        walk_yf,
                    )
                self._last_walk_coord = None
            self._forest_walk_attempts = 0
            self._sticky_forest_npc = None
            self._sticky_generic_walk = None
            self._exhausted_walk_spots.clear()
            self._repeat_click_name = None
            self._repeat_click_count = 0
            self._recent_click_history.clear()
            self._char_select_since = None
            self._char_select_attempts = 0
            self._last_playbook_step_idx = 0
            self._recent_playbook_steps.clear()
            self.last_real_progress_at = now
            if self.current_run_started_at is None:
                self.current_run_started_at = now
            self.battle_started_at = now
            self.last_battle_activity_at = now
        self._story_nudge_count = 0
        self._last_story_continue_at = 0.0
        if self.current_run_started_at is None:
            self.current_run_started_at = now
            self.pumpkin_selected_this_round = False
            logger.info("Masuk fase pertarungan vs Labu (Misi #%d).", self.runs_completed + 1)

    def _adaptive_idle_sleep_seconds(self, *, in_turn_wait: bool = False) -> float:
        """Throttle polling gently during prolonged idle/animation waits to relieve CPU & Chromium compositor."""
        base = float(self.config.poll_interval_seconds)
        if base >= 0.05:
            return base
        self._consecutive_idle_steps += 1
        n = self._consecutive_idle_steps
        is_live_cdp = hasattr(self.screen, "session")
        if in_turn_wait:
            if n <= 3:
                return base
            cap = 0.035 if is_live_cdp else 0.10
            return min(cap, max(base * 2.5 if is_live_cdp else base * 3.5, 0.030 if is_live_cdp else 0.085))
        if self.in_battle:
            if n <= 4:
                return base
            if n <= 8:
                return min(0.035 if is_live_cdp else 0.09, max(base * 2.2 if is_live_cdp else base * 3.0, 0.030 if is_live_cdp else 0.08))
            return min(0.045 if is_live_cdp else 0.18, max(base * 3.0 if is_live_cdp else base * 4.5, 0.040 if is_live_cdp else 0.16))
        if n <= 4:
            return base
        if n <= 10:
            return min(0.025 if is_live_cdp else 0.065, max(base * 1.8 if is_live_cdp else base * 2.5, 0.022 if is_live_cdp else 0.055))
        return min(0.032 if is_live_cdp else 0.12, max(base * 2.2 if is_live_cdp else base * 3.0, 0.028 if is_live_cdp else 0.10))

    def _active_roi_profile_label(self) -> str:
        """Return descriptive benchmark label combining active mission and attack mode."""
        if self.config.manual_attack_override:
            if not self.config.manual_attack_order:
                atk = "Manual(Auto)"
            else:
                shown = [format_manual_attack_item(x) for x in self.config.manual_attack_order[:3]]
                extra = len(self.config.manual_attack_order) - 3
                atk = "Manual(" + ",".join(shown) + (f"+{extra}" if extra > 0 else "") + ")"
        elif self.config.combat_skill_mode == "smart_ai":
            atk = f"SmartAI({self.config.ai_target_priority})"
        elif self.config.combat_skill_mode == "universal":
            atk = "Universal"
        else:
            atk = self.config.combat_script_file or "default.md"
        return f"{self.config.mission_name} | {atk}"

    def _on_mission_cycle_completed(self, dur: float | None) -> None:
        """Record completed mission progress, all-time ROI, friend combo speed & run GC."""
        prof = self._active_roi_profile_label()
        self.progress.record_mission_completed(
            self.config.mission_mode,
            dur,
            profile_label=prof,
        )
        xp_gain = self.progress.xp_gains[-1] if self.progress.xp_gains else 0
        from bot.progress import DEFAULT_MISSION_GOLD, DEFAULT_MISSION_XP

        eff_xp = xp_gain if xp_gain > 0 else int(DEFAULT_MISSION_XP.get(self.config.mission_mode, 15000))
        eff_gold = int(DEFAULT_MISSION_GOLD.get(self.config.mission_mode, 0))
        self.brain.finalize_battle_outcome(enemy_defeated=True)
        self.brain.record_roi_run(self.config.mission_mode, prof, dur, eff_xp, eff_gold)
        self.brain.record_mission_run_analytics(
            self.config.mission_mode,
            total_sec=dur,
            walk_sec=self._run_walk_seconds,
            combat_sec=self._run_combat_seconds,
            turns=self._run_total_turns,
            waves=self._run_wave_count,
            charges=self._run_charge_count,
            xp_gain=eff_xp,
            gold_gain=eff_gold,
        )
        self.perf_watchdog.record_mission_duration(self.config.mission_mode, dur)
        if dur is not None and dur > 0.5:
            self._recent_run_durations.append(round(float(dur), 2))
            if self._current_run_opener_slot is not None:
                self.brain.record_mission_opener(
                    self._effective_mission_mode(),
                    self._current_run_opener_slot,
                    dur,
                )
        self._current_run_opener_slot = None
        summary = self.brain.get_live_learning_summary(self.config.mission_mode)
        bp_kind = ""
        cat_m = get_catalog_mission_by_key(self.base_dir, str(self.config.mission_mode or ""))
        if cat_m is not None:
            bp_obj = get_mission_blueprint(self.base_dir, cat_m.msn_id)
            if bp_obj is not None:
                bp_kind = bp_obj.kind
        self.scene_engine.note_mission_completed(self.config.mission_mode, blueprint_kind=bp_kind)
        scene_sum = self.scene_engine.format_scene_summary(self.config.mission_mode)
        perf_badge = self.perf_watchdog.format_perf_badge()
        extra_sum = f"{scene_sum} · {perf_badge}" if perf_badge != "PC: --" else scene_sum
        combined_summary = f"{summary} · {extra_sum}" if summary else extra_sum
        if combined_summary:
            self._last_learning_summary = combined_summary
            logger.info("[Auto-Learn] %s", combined_summary)
        if (
            not self.dry_run
            and self.config.career_autopilot_enabled
            and self.config.mission_mode != "daily_tp_routine"
            and self.runs_completed >= 2
        ):
            choice = self.autopilot.choose_optimal_mission(
                self.progress.current_level,
                self.config.target_level,
                self.base_dir,
                self.brain,
            )
            if choice is not None and choice[0] != self.config.mission_mode:
                new_mode, reason_txt = choice
                new_cat = get_catalog_mission_by_key(self.base_dir, new_mode)
                new_name = (
                    new_cat.dropdown_label
                    if new_cat is not None
                    else MISSION_MODE_LABELS.get(new_mode, new_mode)
                )
                self.config.mission_mode = new_mode
                self.config.mission_name = new_name
                self.progress.mission_mode = new_mode
                logger.info("[Career Auto-Pilot] %s -> %s", reason_txt, new_name)
                if self.on_mission_switched is not None:
                    try:
                        self.on_mission_switched(new_mode, new_name)
                    except Exception:
                        pass
        self._run_walk_seconds = 0.0
        self._run_walk_started_at = None
        self._run_combat_seconds = 0.0
        self._run_total_turns = 0
        self._run_wave_count = 0
        self._run_charge_count = 0
        friends_used = sorted(self.recruited_friends_this_round) or list(getattr(self, "_last_round_recruited_friends", ()))
        if friends_used:
            self.brain.record_friend_combo_run(friends_used, dur, eff_xp)
        self._last_round_recruited_friends: list[str] = []
        self._last_hud_scan_at = 0.0
        if self.runs_completed % 5 == 0:
            gc.collect()

    def start_mission_recording(self, mission_mode: str = "", label: str = "", *, append: bool = False) -> str:
        """Start Record & Learn demonstration mode for teaching NSHUB a mission manually."""
        m_key = str(mission_mode or self._effective_mission_mode() or "custom_mission")
        m_lbl = str(label or self.config.mission_name or m_key)
        sess = getattr(self.screen, "session", None)
        if sess is not None and hasattr(sess, "drain_manual_clicks"):
            try:
                sess.drain_manual_clicks()
            except Exception:
                pass
        self.config.shadow_teach_enabled = True
        return self.shadow_teacher.start_session(m_key, m_lbl, append=append)

    def stop_and_learn_mission(self):
        """Stop Record & Learn session, compile mission logic/playbook, and save to disk."""
        self.config.shadow_teach_enabled = False
        return self.shadow_teacher.stop_and_compile()

    def export_debug_bundle(self) -> Path:
        """Export privacy-safe debug ZIP containing logs, diagnostics, and recent captures."""
        root = Path(self.base_dir) if self.base_dir is not None else Path.cwd()
        diag: dict[str, object] = {
            "mission_mode": self.config.mission_mode,
            "effective_mode": self._effective_mission_mode(),
            "runs_completed": self.runs_completed,
            "in_battle": self.in_battle,
            "last_activity": self.last_activity_desc,
        }
        sess = getattr(self.screen, "session", None)
        if sess is not None and hasattr(sess, "get_diagnostics_snapshot"):
            try:
                diag["cdp"] = sess.get_diagnostics_snapshot()
            except Exception:
                pass
        return build_debug_zip_bundle(
            root,
            frames=list(self._recent_debug_frames),
            diagnostics=diag,
            scene_summary=self.scene_engine.format_scene_report(),
        )

    def get_analytics_snapshot(self) -> dict[str, object]:
        """Return compact metrics payload for cloud/mobile web dashboard."""
        snap = self.progress.snapshot()
        best_dur = min(self._recent_run_durations) if self._recent_run_durations else snap.last_run_seconds
        return {
            "mission_name": self.config.mission_name,
            "current_level": snap.current_level,
            "xp_per_hour": snap.xp_per_hour,
            "avg_duration": snap.avg_run_seconds,
            "best_duration": best_dur,
            "recent_durations": list(self._recent_run_durations),
            "shadow_active": bool(self.shadow_teacher.enabled),
            "shadow_clicks": int(self.shadow_teacher.total_clicks_learned),
            "shadow_missions": len(self.shadow_teacher.learned_profiles),
            "keep_awake": bool(self.keep_awake.active),
        }

    def notify_external_reload(self) -> None:
        """Reset refresh/stuck state after an external reload (e.g. Discord !refresh)."""
        now = self.clock()
        self._reset_battle_state()
        self._reset_recruit_state()
        self.in_assassins_boss_wave = False
        self.left_main_menu = False
        self._event_was_outside_village = False
        self.unknown_since = None
        self.last_nav_click_name = None
        self.last_nav_click_at = 0.0
        self._last_page_flip_thumb = None
        self._custom_page_flips = 0
        self._mission_other_tab_clicked = False
        self._mission_other_tab_clicked_at = 0.0
        self._mission_other_tab_retries = 0
        self._last_grade_a_box = None
        self.scroll_card_solver.reset()
        self.pair_card_solver.reset()
        self.seal_solver.reset()
        self.village_popup_handler.reset()
        self._mission_grade_anchor_box = None
        self._tp_routine_row_select_attempts = 0
        self._consecutive_idle_steps = 0
        self._forest_walk_attempts = 0
        self._sticky_forest_npc = None
        self._sticky_generic_walk = None
        self._exhausted_walk_spots.clear()
        self._run_walk_seconds = 0.0
        self._run_walk_started_at = None
        self._run_combat_seconds = 0.0
        self._run_total_turns = 0
        self._run_wave_count = 0
        self._run_charge_count = 0
        self._repeat_click_name = None
        self._repeat_click_count = 0
        self._repeat_click_since = now
        self._recent_click_history.clear()
        self._char_slot_clicked_at = None
        self._char_select_since = None
        self._char_select_attempts = 0
        self._last_playbook_step_idx = 0
        self._recent_playbook_steps.clear()
        self._verified_native_1x = False
        self._runtime_row_templates.clear()
        self.last_browser_refresh_at = now
        self.last_activity_at = now
        self.last_real_progress_at = now

    def _reset_turn_flags(self) -> None:
        if (
            self.action_taken_this_turn
            and self.last_turn_action_kind
            and self.last_turn_action_kind.startswith(("B", "T"))
        ):
            self._battle_slot_last_cast_turn[self.last_turn_action_kind] = max(1, self.battle_turn_count)
        if self.action_taken_this_turn and self.last_turn_action_kind == "class_offense":
            self._offense_class_used_this_battle = True
        self.action_taken_this_turn = False
        self.last_turn_action_kind = None
        self.blocked_actions_this_turn.clear()
        self.restriction_seen_this_turn = False
        self.jutsu_menu_opened_this_turn = False
        self.drawer_close_attempted = False
        self._turn_counted_this_turn = False

    def _reset_battle_state(self) -> None:
        if (
            self.in_battle
            and self._temple_white_engaged
            and (
                self.battle_turn_count >= 1
                or (self.battle_started_at is not None and (self.clock() - self.battle_started_at) >= 1.5)
            )
        ):
            self._temple_white_defeated = True
            self._temple_white_engaged = False
        if (
            self.in_battle
            and self._lw_brown_engaged
            and (
                self.battle_turn_count >= 1
                or (self.battle_started_at is not None and (self.clock() - self.battle_started_at) >= 1.5)
            )
        ):
            self._lw_brown_defeated = True
            self._lw_brown_engaged = False
        self._lw_jounin_defeated = False
        if self.in_battle and self.battle_started_at is not None:
            self._run_combat_seconds += max(0.0, self.clock() - self.battle_started_at)
        if self.in_battle and self.battle_turn_count > 0:
            self._run_total_turns += self.battle_turn_count
        self.in_battle = False
        self.battle_started_at = None
        self.last_battle_activity_at = None
        self.pumpkin_selected_this_round = False
        self.monster_selected_this_round = False
        self._disabled_battle_since = None
        self._last_universal_kind = None
        self._forest_walk_attempts = 0
        self._custom_page_flips = 0
        self.battle_turn_count = 0
        self._battle_turn_ui_seen = False
        self._offense_class_used_this_battle = False
        self._last_page_flip_thumb = None
        self._consecutive_idle_steps = 0
        self.last_enemy_summary = ""
        self._battle_enemy_hints.clear()
        self._enemy_hints_wave_count = 0
        self._last_walk_coord = None
        self._sticky_forest_npc = None
        self._sticky_generic_walk = None
        self._exhausted_walk_spots.clear()
        self._reset_turn_flags()
        self._battle_slot_last_cast_turn.clear()

    def _detect_enriched_enemies(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        *,
        allow_ocr: bool = True,
        anchor_box: tuple[int, int, int, int] | None = None,
    ) -> list[DetectedEnemyTarget]:
        """Detect battle enemy HP/CP bars and enrich at most once per wave (optional WinRT OCR)."""
        enemies = detect_battle_enemies_with_hp(
            frame,
            offset_x=ox,
            offset_y=oy,
            enemy_hints=self._battle_enemy_hints or None,
            anchor_box=anchor_box,
        )
        if not enemies:
            self.last_enemy_summary = ""
            return enemies

        need_refresh = not self._battle_enemy_hints
        if need_refresh:
            self._enemy_hints_wave_count = len(enemies)
            fh, fw = frame.shape[:2]
            fallback_lv: int | None = None
            try:
                cm = get_catalog_mission_by_key(self.base_dir, str(self.config.mission_mode or ""))
                if cm is not None and cm.level > 0:
                    fallback_lv = int(cm.level)
            except Exception:
                fallback_lv = None

            parsed_map: dict[int, tuple[str, int | None]] = {}
            if allow_ocr and sys.platform == "win32":
                label_crops: list[np.ndarray] = []
                crop_indices: list[int] = []
                for e in enemies:
                    bx, by, bw, _bh = e.bar_box
                    lx0 = max(0, (bx - ox) - 14)
                    lx1 = min(fw, (bx - ox) + max(bw, 130) + 40)
                    ly0 = max(0, (by - oy) - 26)
                    ly1 = max(ly0 + 1, (by - oy) - 2)
                    if lx1 > lx0 + 20 and ly1 > ly0 + 8:
                        crop = frame[ly0:ly1, lx0:lx1]
                        if crop.size > 0 and float(crop.std()) >= 12.0:
                            big = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                            label_crops.append(big)
                            crop_indices.append(e.index)

                ocr_texts: list[str] = []
                if label_crops:
                    try:
                        ocr_texts = _batch_ocr_windows_winrt(label_crops)
                    except Exception:
                        ocr_texts = []

                for e_idx, raw_txt in zip(crop_indices, ocr_texts):
                    txt = (raw_txt or "").strip()
                    if not txt:
                        continue
                    m = re.search(r"L[v\.]?\s*(\d{1,3})\s*(.*)", txt, re.I)
                    if m:
                        lv_val = int(m.group(1))
                        nm_val = re.sub(r"[^A-Za-z0-9 '&-]", "", m.group(2)).strip()
                        if 1 <= lv_val <= 120:
                            parsed_map[e_idx] = (nm_val, lv_val)
                    elif len(txt) >= 3:
                        nm_val = re.sub(r"[^A-Za-z0-9 '&-]", "", txt).strip()
                        if nm_val:
                            parsed_map[e_idx] = (nm_val, fallback_lv)

            new_hints: dict[int, tuple[str, int | None, int | None]] = {}
            for e in enemies:
                prev_cal = self._battle_enemy_hints.get(e.index, ("", None, None))[2]
                nm, lv = parsed_map.get(e.index, ("", fallback_lv))
                new_hints[e.index] = (nm, lv, prev_cal)
            self._battle_enemy_hints = new_hints
            enemies = detect_battle_enemies_with_hp(
                frame,
                offset_x=ox,
                offset_y=oy,
                enemy_hints=self._battle_enemy_hints,
            )

        summary = format_enemy_status_line(enemies)
        if summary and summary != self.last_enemy_summary:
            logger.info("Info Musuh: %s", summary)
        self.last_enemy_summary = summary
        return enemies

    def reset_run_counter(self) -> None:
        """Reset completed run counter (e.g. from HUD Reset button)."""
        self.runs_completed = 0
        self.run_counted_this_cycle = False
        self._tp_routine_index = 0
        self._tp_routine_completed.clear()
        self._tp_routine_row_select_attempts = 0

    def _reset_recruit_state(self) -> None:
        if self.recruited_friends_this_round:
            self._last_round_recruited_friends = sorted(self.recruited_friends_this_round)
        self.recruit_done_this_round = False
        self.recruited_friends_this_round.clear()
        self.recruit_attempts_this_round.clear()
        self.pending_recruit_friend = None
        self.pending_recruit_at = 0.0
        self._team_count_before_recruit = None
        self._cannot_recruit_dismiss_count = 0
        self._recruited_x_this_round.clear()
        self._pending_recruit_box = None
        self._last_clicked_recruit_friend = None
        self._last_clicked_recruit_box = None
        self._last_clicked_recruit_at = 0.0
        self._last_known_team_count = None
        self._smart_retry_count = 0

    def _is_recruit_box_already_clicked(self, box: tuple[int, int, int, int] | None) -> bool:
        if box is None:
            return False
        cx = box[0] + box[2] // 2
        return any(abs(cx - rx) <= 28 for rx in self._recruited_x_this_round)

    def _mark_recruit_box_clicked(self, box: tuple[int, int, int, int] | None) -> None:
        if box is None:
            return
        cx = box[0] + box[2] // 2
        if not any(abs(cx - rx) <= 28 for rx in self._recruited_x_this_round):
            self._recruited_x_this_round.append(cx)

    def _maybe_click_enemy_target(self) -> None:
        if self.config.target_select_mode != "click_enemy" or self.dry_run:
            return

        self.inputs.sleep(0.28)
        new_frame, ox, oy = self.screen.grab(self.config.game_region)
        target_res = self._inspect("enemy_target", new_frame, ox, oy)
        if target_res and target_res.matched:
            self._perform_click(target_res, "target bos Labu")
            return

        if self.config.enemy_click_point is not None:
            ex, ey = self.config.enemy_click_point
            self.inputs.click(ex, ey)
            logger.info("Klik titik fallback target musuh di (%d, %d)", ex, ey)

    def _click_ai_enemy_target(
        self,
        enemy: DetectedEnemyTarget,
        strategy: str,
        total_enemies: int,
    ) -> None:
        tx, ty = enemy.click_point
        # Hard guard: NEVER click inside the bottom Jutsu bar or the Sage Mode toggle button!
        anchor = self._last_battle_hud_anchor
        sage_box = self._last_sage_toggle_box
        hit_sage = False
        if sage_box is not None:
            sx, sy, sw, sh = sage_box
            if (sx - 14) <= tx <= (sx + sw + 14) and (sy - 14) <= ty <= (sy + sh + 14):
                hit_sage = True
        hit_bar = anchor is not None and ty >= (anchor[1] + 30)
        if hit_sage or hit_bar:
            safe_ceiling = (anchor[1] + 22) if anchor is not None else (ty - 64)
            bar_top = enemy.bar_box[1]
            ty = max(40, min(safe_ceiling, bar_top - 42))
            logger.debug(
                "Target musuh #%d digeser ke torso atas (%d, %d) agar tidak menyentuh bar Jutsu/Sage Mode.",
                enemy.index,
                tx,
                ty,
            )
        if self.dry_run:
            logger.info(
                "[DRY-RUN] Smart AI memilih target Musuh #%d (HP %.0f%%, %d musuh, mode=%s) di (%d, %d)",
                enemy.index,
                enemy.hp_ratio * 100.0,
                total_enemies,
                strategy,
                tx,
                ty,
            )
            return
        self.inputs.click(tx, ty)
        self.inputs.sleep(0.06)
        logger.info(
            "Smart AI memilih target Musuh #%d (HP %.0f%%, %d musuh, mode=%s) di (%d, %d)",
            enemy.index,
            enemy.hp_ratio * 100.0,
            total_enemies,
            strategy,
            tx,
            ty,
        )

    def _maybe_save_debug(
        self,
        frame: np.ndarray,
        offset_x: int,
        offset_y: int,
        filename: str,
    ) -> None:
        if not self.debug_dir:
            return
        all_results = [
            self.matcher.inspect(frame, tmpl, offset_x=offset_x, offset_y=offset_y)
            for tmpl in self.templates.values()
        ]
        save_debug_frame(
            frame,
            all_results,
            self.debug_dir / filename,
            offset_x=offset_x,
            offset_y=offset_y,
        )

    @staticmethod
    def _is_visually_disabled(res: MatchResult | None) -> bool:
        return bool(
            res is not None
            and res.reason.startswith(("brightness_mismatch", "desaturated", "color_shift"))
        )

    def _resolve_slot_action(
        self,
        action_kind: str,
        frame: np.ndarray,
        ox: int,
        oy: int,
        atk_res: MatchResult | None,
        chg_res: MatchResult | None,
    ) -> MatchResult | None:
        """Resolve left-to-right skill bar Slot 1..8 position and check whether active or dimmed."""
        try:
            slot_num = int(action_kind.split("_")[1])
        except (IndexError, ValueError):
            return None
        if slot_num < 1 or slot_num > len(SLOT_DX_FROM_ATTACK):
            return None

        dx = SLOT_DX_FROM_ATTACK[slot_num - 1]
        if atk_res and atk_res.matched and atk_res.center is not None:
            sx = atk_res.center[0] + dx
            sy = atk_res.center[1] + SLOT_DY_FROM_ATTACK
        elif chg_res and chg_res.matched and chg_res.center is not None:
            sx = chg_res.center[0] + dx
            sy = chg_res.center[1] + SLOT_DY_FROM_CHARGE
        else:
            return None

        lx = sx - ox
        ly = sy - oy
        half = 18
        if (
            lx - half < 0
            or lx + half > frame.shape[1]
            or ly - half < 0
            or ly + half > frame.shape[0]
        ):
            return None

        roi = frame[ly - half : ly + half, lx - half : lx + half]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        p80_v = float(np.percentile(hsv[:, :, 2], 80))
        mean_s = float(hsv[:, :, 1].mean())
        box = (sx - half, sy - half, half * 2, half * 2)
        if mean_v < 85.0 or p80_v < 125.0 or mean_s < 45.0:
            return MatchResult(
                name=action_kind,
                matched=False,
                score=0.0,
                box=box,
                center=(sx, sy),
                reason=f"brightness_mismatch (slot {slot_num} redup/cooldown v={mean_v:.0f},s={mean_s:.0f})",
            )
        return MatchResult(
            name=action_kind,
            matched=True,
            score=1.0,
            box=box,
            center=(sx, sy),
            reason="ok",
        )

    def _estimate_cp_fill_ratio(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> float | None:
        """Estimate blue Mana/CP bar fill ratio (0.0..1.0) next to hud_cp_icon in top-left HUD."""
        cp_tmpl = self.templates.get("hud_cp_icon")
        if cp_tmpl is None:
            return None
        roi_h = max(cp_tmpl.height + 20, int(frame.shape[0] * 0.35))
        roi_w = max(cp_tmpl.width + 190, int(frame.shape[1] * 0.45))
        hud_roi = frame[: min(frame.shape[0], roi_h), : min(frame.shape[1], roi_w)]
        if hud_roi.shape[0] < cp_tmpl.height or hud_roi.shape[1] < cp_tmpl.width:
            return None
        res = self.matcher.inspect(hud_roi, cp_tmpl, offset_x=ox, offset_y=oy)
        if not (res.matched and res.box is not None):
            return None
        fx, fy, fw, fh = res.box
        lx = fx - ox
        ly = fy - oy
        bx0 = lx + fw + 4
        bx1 = min(frame.shape[1], bx0 + 168)
        by0 = max(0, ly + 1)
        by1 = min(frame.shape[0], ly + max(4, fh - 2))
        if (bx1 - bx0) < 40 or (by1 - by0) < 3:
            return None
        bar = frame[by0:by1, bx0:bx1]
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        blue = (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 110)
        col_blue = blue.mean(axis=0) > 0.25
        blue_cols = np.where(col_blue)[0]
        if len(blue_cols) == 0:
            return 0.0
        return float(blue_cols[-1] + 1) / float(bar.shape[1])

    def _load_active_combat_script(self) -> ParsedCombatScript | None:
        """Load & mtime-cache the active Markdown combat script so HUD edits apply live."""
        fname = (self.config.combat_script_file or "").strip()
        if not fname:
            return None
        scripts_dir = self.config.resolve_combat_scripts_dir(self.base_dir)
        target = scripts_dir / Path(fname).name
        if not target.is_file():
            return None
        try:
            mtime = target.stat().st_mtime
        except OSError:
            return None
        if (
            self._cached_combat_script is not None
            and self._cached_combat_script[0] == str(target)
            and self._cached_combat_script[1] == mtime
        ):
            return self._cached_combat_script[2]
        parsed = load_combat_script_file(scripts_dir, target.name)
        if parsed is not None:
            self._cached_combat_script = (str(target), mtime, parsed)
        return parsed

    def _detect_battle_enemies(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        script: ParsedCombatScript,
        *,
        enemies: Sequence[DetectedEnemyTarget] = (),
    ) -> set[str]:
        """Detect enemies referenced by active combat script rules."""
        referenced = {r.condition.enemy for r in script.rules if r.condition.enemy}
        if not referenced:
            return set()

        detected: set[str] = set()
        if "fierce_evil_cat" in referenced or "fierce_cat" in referenced:
            evil_res = self._inspect("enemy_fierce_evil_cat", frame, ox, oy)
            cat_res = self._inspect("enemy_fierce_cat", frame, ox, oy)
            if evil_res and evil_res.matched:
                detected.add("fierce_evil_cat")
            if cat_res and cat_res.matched:
                overlaps_evil = bool(
                    evil_res
                    and evil_res.matched
                    and evil_res.box is not None
                    and cat_res.box is not None
                    and abs(cat_res.box[0] - evil_res.box[0]) <= 24
                    and abs(cat_res.box[1] - evil_res.box[1]) <= 12
                )
                if not overlaps_evil:
                    detected.add("fierce_cat")
            if not detected:
                blue_res = self._inspect("npc_cat_blue", frame, ox, oy)
                orange_res = self._inspect("npc_cat_orange", frame, ox, oy)
                if blue_res and blue_res.matched:
                    detected.add("fierce_evil_cat")
                if orange_res and orange_res.matched:
                    detected.add("fierce_cat")

        if "assassin_leader" in referenced:
            res = self._inspect("enemy_assassin_leader", frame, ox, oy)
            if res and res.matched:
                detected.add("assassin_leader")
        if "ninja_assassin" in referenced:
            res = self._inspect("enemy_ninja_assassin", frame, ox, oy)
            if res and res.matched:
                detected.add("ninja_assassin")

        if referenced & {"toxic_village_jounin", "toxic_village_chunin", "toxic_village_genin"}:
            allow_struct = self._current_mission_battle_number() >= 3
            jounin = self._find_legendary_weapon_jounin_target(enemies, allow_structural_fallback=allow_struct)
            if jounin is not None:
                detected.add("toxic_village_jounin")
            for e in enemies:
                low_nm = str(e.name or "").lower()
                if "jounin" in low_nm or "jonin" in low_nm:
                    detected.add("toxic_village_jounin")
                elif "chunin" in low_nm:
                    detected.add("toxic_village_chunin")
                elif "genin" in low_nm:
                    detected.add("toxic_village_genin")
        return detected

    def _execute_hud_decision(
        self,
        decision: CombatDecision,
        *,
        action_prefix: str,
        log_label: str,
    ) -> StepOutcome:
        is_charge = decision.action_key == "charge"
        if is_charge:
            self._run_charge_count += 1
        pt = self._perform_click(
            decision.slot.to_match_result(),
            log_label,
            unhover=(is_charge or self.config.target_select_mode == "auto"),
        )
        if not is_charge:
            self._maybe_click_enemy_target()
        self.action_taken_this_turn = True
        self.last_turn_action_kind = decision.action_key
        self.last_turn_action_at = self.clock()
        self.last_battle_activity_at = self.last_turn_action_at
        if decision.skill_kind in ("basic", "talent"):
            self._last_universal_kind = decision.skill_kind
        self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
        return StepOutcome(
            action=f"{action_prefix}_{decision.action_key}",
            clicked_template=decision.slot.slot_id,
            click_point=pt,
        )

    def _handle_manual_attack_turn(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        *,
        _get: Callable[[str], MatchResult | None],
        hud: object | None,
        enemies: Sequence[DetectedEnemyTarget],
        primary_enemy_hp: float | None,
        equipped_skill_ids: tuple[str, ...],
        bloodline_skill_ids: tuple[str, ...],
        senjutsu_skill_ids: tuple[str, ...],
    ) -> StepOutcome | None:
        """Execute 1..8 user-ordered manual steps (By Slot or By Name) then Smart AI Auto remainder."""
        atk_res_now = _get("btn_attack")
        chg_res_now = _get("btn_charge")
        cp_val = hud.cp_ratio if hud is not None else self._last_battle_cp_ratio
        turn_idx = max(1, self.battle_turn_count)

        def _try_slot(slot_key: str, label: str, track_block: str) -> StepOutcome | None:
            try:
                slot_num = int(slot_key.split("_")[1])
            except (IndexError, ValueError):
                return None
            b_key = f"B{slot_num}"
            if (
                track_block in self.blocked_actions_this_turn
                or slot_key in self.blocked_actions_this_turn
                or b_key in self.blocked_actions_this_turn
            ):
                return None
            if hud is not None:
                s_obj = hud.basic_slots.get(b_key)
                if s_obj is not None and s_obj.status in ("cooldown", "empty"):
                    self.blocked_actions_this_turn.add(slot_key)
                    return None
            res = self._resolve_slot_action(slot_key, frame, ox, oy, atk_res_now, chg_res_now)
            if res and res.matched:
                pt = self._perform_click(
                    res,
                    label,
                    unhover=(self.config.target_select_mode == "auto"),
                )
                self._maybe_click_enemy_target()
                self.action_taken_this_turn = True
                self.last_turn_action_kind = slot_key
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.brain.record_skill_cast(b_key, turn_idx, primary_enemy_hp, cp_val)
                self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                return StepOutcome(
                    action=f"cast_{slot_key}",
                    clicked_template=slot_key,
                    click_point=pt,
                )
            if self._is_visually_disabled(res):
                self.blocked_actions_this_turn.add(slot_key)
            return None

        def _try_talent(tid: str, label: str, track_block: str) -> StepOutcome | None:
            if track_block in self.blocked_actions_this_turn or tid in self.blocked_actions_this_turn:
                return None
            if hud is None:
                return None
            t_slot = hud.talent_slots.get(tid)
            if t_slot is None or t_slot.status != "ready":
                return None
            self.brain.record_skill_cast(tid, turn_idx, primary_enemy_hp, cp_val)
            return self._execute_hud_decision(
                CombatDecision(action_key=tid, slot=t_slot, reason=f"manual_{tid}", skill_kind="talent"),
                action_prefix="cast",
                log_label=label,
            )

        for raw_entry in self.config.manual_attack_order[:8]:
            entry = str(raw_entry or "").strip()
            if not entry or entry == "auto":
                break
            if entry == "class_skill":
                if "class_skill" in self.blocked_actions_this_turn:
                    continue
                if "class_sensor" not in self.blocked_actions_this_turn:
                    sensor_res = self._inspect_multiscale("btn_class_sensor", frame, ox, oy)
                    if sensor_res and sensor_res.matched:
                        pt = self._perform_click(sensor_res, "Manual Special Class (Sensor)", unhover=True)
                        self.action_taken_this_turn = True
                        self.last_turn_action_kind = "class_sensor"
                        self.last_turn_action_at = self.clock()
                        self.last_battle_activity_at = self.last_turn_action_at
                        self.brain.record_skill_cast("class_sensor", turn_idx, primary_enemy_hp, cp_val)
                        self.inputs.sleep(min(0.18, self.config.post_action_wait_seconds * 0.6))
                        return StepOutcome(
                            action="cast_class_sensor",
                            clicked_template="btn_class_sensor",
                            click_point=pt,
                        )
                if not self._offense_class_used_this_battle and "class_offense" not in self.blocked_actions_this_turn:
                    offense_res = self._inspect_multiscale("btn_class_offense", frame, ox, oy)
                    if offense_res and offense_res.matched:
                        pt = self._perform_click(
                            offense_res,
                            "Manual Special Class (Offense +150% Damage)",
                            unhover=True,
                        )
                        self.action_taken_this_turn = True
                        self.last_turn_action_kind = "class_offense"
                        self.last_turn_action_at = self.clock()
                        self.last_battle_activity_at = self.last_turn_action_at
                        self.brain.record_skill_cast("class_offense", turn_idx, primary_enemy_hp, cp_val)
                        self.inputs.sleep(min(0.22, self.config.post_action_wait_seconds * 0.7))
                        return StepOutcome(
                            action="cast_class_offense",
                            clicked_template="btn_class_offense",
                            click_point=pt,
                        )
                continue

            if entry in SLOT_ACTIONS:
                out = _try_slot(entry, f"Manual {MANUAL_ATTACK_LABELS.get(entry, entry)}", entry)
                if out is not None:
                    return out
                continue

            if entry.startswith("talent_") and entry[7:].isdigit():
                tid = f"T{entry[7:]}"
                out = _try_talent(tid, f"Manual Talent {entry[7:]} ({tid})", entry)
                if out is not None:
                    return out
                continue

            if entry.startswith("name:"):
                q = entry[5:].strip()
                if self.restriction_seen_this_turn or entry in self.blocked_actions_this_turn:
                    continue
                slot_num = resolve_skill_name_to_slot(q, equipped_skill_ids, self.base_dir)
                if slot_num is not None and 1 <= slot_num <= 8:
                    out = _try_slot(f"slot_{slot_num}", f"Manual [{q} -> Slot {slot_num}]", entry)
                    if out is not None:
                        return out
                continue

            if entry.startswith("talent_name:"):
                q = entry[12:].strip()
                if self.restriction_seen_this_turn or entry in self.blocked_actions_this_turn:
                    continue
                t_num = resolve_talent_name_to_slot(q, bloodline_skill_ids, senjutsu_skill_ids, self.base_dir)
                if t_num is not None and 1 <= t_num <= 8:
                    out = _try_talent(f"T{t_num}", f"Manual Talent [{q} -> T{t_num}]", entry)
                    if out is not None:
                        return out
                elif hud is not None and not bloodline_skill_ids and not senjutsu_skill_ids:
                    for tid, t_slot in hud.talent_slots.items():
                        if t_slot.status == "ready" and tid not in self.blocked_actions_this_turn:
                            out = _try_talent(tid, f"Manual Talent [{q} -> {tid}]", entry)
                            if out is not None:
                                return out
                continue

            if entry == "attack":
                if "attack" in self.blocked_actions_this_turn:
                    continue
                if atk_res_now and atk_res_now.matched:
                    pt = self._perform_click(
                        atk_res_now,
                        "Manual Attack Biasa (Senjata)",
                        unhover=(self.config.target_select_mode == "auto"),
                    )
                    self._maybe_click_enemy_target()
                    self.action_taken_this_turn = True
                    self.last_turn_action_kind = "attack"
                    self.last_turn_action_at = self.clock()
                    self.last_battle_activity_at = self.last_turn_action_at
                    self.brain.record_skill_cast("attack", turn_idx, primary_enemy_hp, cp_val)
                    self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                    return StepOutcome(action="basic_attack", clicked_template="btn_attack", click_point=pt)
                if hud is not None and hud.attack_slot.status == "ready":
                    self.brain.record_skill_cast("attack", turn_idx, primary_enemy_hp, cp_val)
                    return self._execute_hud_decision(
                        CombatDecision(action_key="attack", slot=hud.attack_slot, reason="manual_attack", skill_kind="attack"),
                        action_prefix="basic",
                        log_label="Manual Attack Biasa (Senjata)",
                    )
                continue

            if entry == "charge":
                if "charge" in self.blocked_actions_this_turn:
                    continue
                if chg_res_now and chg_res_now.matched:
                    pt = self._perform_click(chg_res_now, "Manual Charge Chakra", unhover=True)
                    self.action_taken_this_turn = True
                    self.last_turn_action_kind = "charge"
                    self.last_turn_action_at = self.clock()
                    self.last_battle_activity_at = self.last_turn_action_at
                    self._run_charge_count += 1
                    self.brain.record_skill_cast("charge", turn_idx, primary_enemy_hp, cp_val)
                    self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                    return StepOutcome(action="charge_chakra", clicked_template="btn_charge", click_point=pt)
                if hud is not None and hud.charge_slot.status == "ready":
                    self.brain.record_skill_cast("charge", turn_idx, primary_enemy_hp, cp_val)
                    return self._execute_hud_decision(
                        CombatDecision(action_key="charge", slot=hud.charge_slot, reason="manual_charge", skill_kind="charge"),
                        action_prefix="charge",
                        log_label="Manual Charge Chakra",
                    )

        # Auto Remainder -> delegate remaining unset/cooldown slots to Smart AI!
        if hud is not None:
            exact_hps = (
                [int(e.est_cur_hp) for e in enemies if e.est_cur_hp is not None]
                if enemies and all(e.est_cur_hp is not None for e in enemies)
                else None
            )
            decision, skill_eff, ai_reason = self.brain.choose_smart_ai_decision(
                hud,
                equipped_skill_ids=equipped_skill_ids,
                enemies=enemies,
                enemy_hp_ratio=primary_enemy_hp,
                turn_number=turn_idx,
                restriction_active=self.restriction_seen_this_turn,
                blocked_actions=self.blocked_actions_this_turn,
                use_talent=True,
                smart_hp_cp_awareness=self.config.smart_hp_cp_awareness,
                low_cp_threshold=self.config.low_cp_threshold,
                low_hp_threshold=self.config.low_hp_threshold,
                base_dir=self.base_dir,
                mission_mode=self._effective_mission_mode(),
                exact_enemy_hp=exact_hps,
            )
            if decision is not None:
                if turn_idx == 1 and self._current_run_opener_slot is None:
                    self._current_run_opener_slot = decision.action_key
                chosen_enemy: DetectedEnemyTarget | None = None
                is_self_only = (
                    decision.action_key == "charge"
                    or any(k in skill_eff for k in ("heal", "purify", "add_hp", "add_all_hp", "guard", "dodge"))
                )
                if not is_self_only and len(enemies) >= 2:
                    chosen_enemy = choose_ai_enemy_target(
                        enemies,
                        strategy=self.config.ai_target_priority,
                        skill_effect=skill_eff,
                        prefer_finisher=(decision.action_key == "attack"),
                    )
                    if chosen_enemy is not None:
                        self._click_ai_enemy_target(
                            chosen_enemy,
                            self.config.ai_target_priority,
                            len(enemies),
                        )
                self.brain.record_skill_cast(
                    decision.action_key,
                    turn_idx,
                    chosen_enemy.hp_ratio if chosen_enemy is not None else primary_enemy_hp,
                    hud.cp_ratio,
                )
                return self._execute_hud_decision(
                    decision,
                    action_prefix="manual_auto",
                    log_label=f"Manual→Auto Smart AI: {ai_reason}",
                )

        # Anchor-only fallback if HUD wasn't available
        for fb_act in ("attack", "charge"):
            if fb_act in self.blocked_actions_this_turn:
                continue
            tmpl_nm, desc, out_act = ACTION_DEFINITIONS[fb_act]
            fb_res = _get(tmpl_nm)
            if fb_res and fb_res.matched:
                is_chg = fb_act == "charge"
                pt = self._perform_click(
                    fb_res,
                    desc,
                    unhover=(is_chg or self.config.target_select_mode == "auto"),
                )
                if not is_chg:
                    self._maybe_click_enemy_target()
                else:
                    self._run_charge_count += 1
                self.action_taken_this_turn = True
                self.last_turn_action_kind = fb_act
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.brain.record_skill_cast(fb_act, turn_idx, primary_enemy_hp, cp_val)
                self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                return StepOutcome(action=out_act, clicked_template=tmpl_nm, click_point=pt)
        return None

    def _handle_combat_turn(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        inspected: dict[str, MatchResult | None] = {}

        def _get(tmpl_name: str) -> MatchResult | None:
            if tmpl_name not in inspected:
                inspected[tmpl_name] = self._inspect(tmpl_name, frame, ox, oy)
            return inspected[tmpl_name]

        # Fast-check core turn bar anchors first; check remaining jutsus / Stun Dodge only if anchors absent.
        core_anchors = ("btn_attack", "btn_charge", "btn_jutsu_purple", "btn_jutsu_menu", "btn_jutsu_close")
        turn_ui_visible = any(
            (res := _get(name)) is not None and res.matched
            for name in core_anchors
        )
        dodge_res: MatchResult | None = None
        if not turn_ui_visible:
            if self._verified_native_1x and self._cross_pc_scale is None:
                dodge_res = self._inspect("btn_dodge", frame, ox, oy, allow_scale_probe=False)
            else:
                dodge_res = self._inspect_multiscale("btn_dodge", frame, ox, oy)
            if dodge_res is not None and dodge_res.matched:
                turn_ui_visible = True
        if not turn_ui_visible and (
            self.in_battle or not any(name in self.templates for name in core_anchors)
        ):
            for j_act in JUTSU_ACTIONS[1:]:
                res = _get(f"btn_{j_act}")
                if res is not None and res.matched:
                    turn_ui_visible = True
                    break
            if not turn_ui_visible:
                if self._verified_native_1x and self._cross_pc_scale is None:
                    s_chk = self._inspect("btn_class_sensor", frame, ox, oy, allow_scale_probe=False)
                else:
                    s_chk = self._inspect_multiscale("btn_class_sensor", frame, ox, oy)
                if s_chk is not None and s_chk.matched:
                    turn_ui_visible = True

        if not turn_ui_visible and (self.in_battle or "btn_attack" in self.templates):
            hud_fb = inspect_battle_hud(
                frame,
                self.matcher,
                self.templates,
                offset_x=ox,
                offset_y=oy,
                hint_scale=self._cross_pc_scale,
                allow_multiscale=not (self._verified_native_1x and self._cross_pc_scale is None),
            )
            if hud_fb is not None and (
                hud_fb.attack_slot.status == "ready"
                or hud_fb.charge_slot.status == "ready"
                or any(s.status == "ready" for s in hud_fb.basic_slots.values())
            ):
                if hud_fb.attack_slot.status == "ready":
                    inspected["btn_attack"] = hud_fb.attack_slot.to_match_result()
                if hud_fb.charge_slot.status == "ready":
                    inspected["btn_charge"] = hud_fb.charge_slot.to_match_result()
                turn_ui_visible = True

        if not turn_ui_visible:
            if self.in_battle:
                self._reset_turn_flags()
                if (
                    not self._battle_turn_ui_seen
                    and self.battle_turn_count == 0
                    and self.battle_started_at is not None
                    and (now - self.battle_started_at) >= 3.5
                ):
                    self._reset_battle_state()
                    return None
                if self.last_battle_activity_at is not None and (now - self.last_battle_activity_at) < 15.0:
                    self.unknown_since = None
                if (
                    self.last_battle_activity_at is not None
                    and (now - self.last_battle_activity_at) >= 22.0
                    and (
                        not self._has_active_battle_enemy_hud(frame, ox, oy)
                        or locate_battle_anchor_with_scale(
                            frame,
                            self.matcher,
                            self.templates,
                            hint_scale=self._cross_pc_scale,
                        )
                        is None
                    )
                ):
                    self._reset_battle_state()
            return None

        self.unknown_since = None
        self._battle_turn_ui_seen = True
        self._mark_in_battle(now)
        if not self._turn_counted_this_turn:
            self._turn_counted_this_turn = True
            self.battle_turn_count += 1

        atk_res_now = _get("btn_attack")
        chg_res_now = _get("btn_charge")
        atk_ready = bool(atk_res_now and atk_res_now.matched)
        chg_ready = bool(chg_res_now and chg_res_now.matched)
        # Same-turn immediate attack after Sensor Class Dispel successfully removes Stun/Restriction!
        if self.action_taken_this_turn and self.last_turn_action_kind == "class_sensor" and (atk_ready or chg_ready):
            self.action_taken_this_turn = False
            self.restriction_seen_this_turn = False
        # Same-turn immediate attack after Offense Class Jutsu (+150% Damage) activates & consumes its icon!
        if self.action_taken_this_turn and self.last_turn_action_kind == "class_offense" and (atk_ready or chg_ready):
            offense_still = self._inspect_multiscale("btn_class_offense", frame, ox, oy)
            if offense_still is None or not offense_still.matched:
                self._offense_class_used_this_battle = True
                self.action_taken_this_turn = False
                self.blocked_actions_this_turn.add("class_offense")

        # Check Restriction / "You cannot..." banner: immediately block all Jutsus and try Attack;
        # if Attack still fails / cannot-act banner remains, fall back to Charge.
        restriction_res = _get("banner_restriction")
        cannot_res = _get("banner_cannot_act")
        restriction_hit = bool(restriction_res and restriction_res.matched)
        cannot_hit = bool(cannot_res and cannot_res.matched)

        if restriction_hit and not self.restriction_seen_this_turn:
            logger.info(
                "Tanda Restriction terdeteksi ('You cannot use skills when afflicted by Restriction') "
                "— semua Jutsu dilewati, coba Sensor Class Dispel / Attack biasa."
            )
            self.restriction_seen_this_turn = True
            self.blocked_actions_this_turn.update(JUTSU_ACTIONS)
            self.blocked_actions_this_turn.update(SLOT_ACTIONS)
            if self.action_taken_this_turn and self.last_turn_action_kind and (
                self.last_turn_action_kind in (*JUTSU_ACTIONS, *SLOT_ACTIONS)
                or self.last_turn_action_kind.startswith(("B", "T"))
            ):
                self.action_taken_this_turn = False

        # Wait briefly for animation after a click; if UI remains unchanged past retry timeout
        # (or cannot-act banner persists after trying Attack), escalate down priority chain.
        if self.action_taken_this_turn:
            elapsed = now - self.last_turn_action_at
            retry_limit = self.config.turn_action_retry_seconds
            if self.last_turn_action_kind == "attack" and (restriction_hit or cannot_hit):
                # Allow brief ~0.50s window for Attack animation to take over if old toast is fading;
                # if Attack was also rejected (non-skill "You cannot" or banner remains), go straight to Charge!
                if cannot_hit and not restriction_hit and elapsed >= 0.15:
                    retry_limit = 0.0
                else:
                    retry_limit = min(retry_limit, 0.50)
            elif self.last_turn_action_kind == "class_offense":
                retry_limit = min(retry_limit, 0.45)

            if elapsed < retry_limit:
                self.inputs.sleep(self._adaptive_idle_sleep_seconds(in_turn_wait=True))
                return StepOutcome(action="wait_animation_start")

            if self.last_turn_action_kind:
                logger.info(
                    "%s tidak memicu serangan (masih ada tulisan tidak bisa / cooldown); lanjut prioritas berikutnya.",
                    self.last_turn_action_kind,
                )
                self.blocked_actions_this_turn.add(self.last_turn_action_kind)
                if (
                    not self.restriction_seen_this_turn
                    and self.last_turn_action_kind in self._battle_slot_last_cast_turn
                ):
                    cur_turn = max(1, self.battle_turn_count)
                    prev_cast_turn = self._battle_slot_last_cast_turn[self.last_turn_action_kind]
                    delta = cur_turn - prev_cast_turn
                    if 1 <= delta <= 4:
                        prev_cd = self._learned_slot_min_cooldown.get(self.last_turn_action_kind, 0)
                        new_cd = max(prev_cd, delta + 1)
                        if new_cd > prev_cd:
                            self._learned_slot_min_cooldown[self.last_turn_action_kind] = new_cd
                            logger.info(
                                "Auto-Cooldown: %s masih cooldown %d turn setelah dipakai — otomatis dilewati selama %d turn ke depan.",
                                self.last_turn_action_kind,
                                delta,
                                new_cd,
                            )
                if (
                    not self.restriction_seen_this_turn
                    and self.last_turn_action_kind not in ("attack", "charge", "dodge", "class_sensor", "class_offense")
                    and self._last_battle_cp_ratio is not None
                ):
                    self.brain.record_cp_skill_outcome(self._last_battle_cp_ratio, succeeded=False)
            self.action_taken_this_turn = False

        # Tactical Stun / Restriction Sensor Class Dispel vs Dodge
        if not atk_ready and not chg_ready:
            if dodge_res is None:
                dodge_res = self._inspect_multiscale("btn_dodge", frame, ox, oy)
            sensor_res = self._inspect_multiscale("btn_class_sensor", frame, ox, oy)
            dodge_ready = bool(dodge_res and dodge_res.matched)
            sensor_ready = bool(sensor_res and sensor_res.matched)
        else:
            sensor_res = None
            dodge_ready = False
            sensor_ready = False
        if (dodge_ready or sensor_ready) and not atk_ready and not chg_ready:
            enemies_stun = self._detect_enriched_enemies(frame, ox, oy, allow_ocr=False)
            enemy_hp_stun = enemies_stun[0].hp_ratio if enemies_stun else estimate_enemy_hp_ratio(frame)
            player_hp_stun: float | None = None
            hud_stun = inspect_battle_hud(
                frame,
                self.matcher,
                self.templates,
                offset_x=ox,
                offset_y=oy,
                hint_scale=self._cross_pc_scale,
            )
            if hud_stun is not None:
                player_hp_stun = hud_stun.hp_ratio
            save_cd_with_dodge = (
                dodge_ready
                and len(enemies_stun) == 1
                and enemy_hp_stun is not None
                and enemy_hp_stun <= 0.25
                and (player_hp_stun is None or player_hp_stun >= 0.72)
            )
            if (
                sensor_ready
                and sensor_res is not None
                and "class_sensor" not in self.blocked_actions_this_turn
                and not save_cd_with_dodge
            ):
                pt = self._perform_click(
                    sensor_res,
                    "aktifkan Sensor Class Dispel (hapus Stun/Debuff negatif)",
                    unhover=True,
                )
                self.action_taken_this_turn = True
                self.last_turn_action_kind = "class_sensor"
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.inputs.sleep(min(0.18, self.config.post_action_wait_seconds * 0.6))
                return StepOutcome(
                    action="cast_class_sensor",
                    clicked_template="btn_class_sensor",
                    click_point=pt,
                )
            if dodge_ready and dodge_res is not None and "dodge" not in self.blocked_actions_this_turn:
                dodge_reason = (
                    f"hemat Cooldown Sensor (1 musuh sekarat HP {enemy_hp_stun:.0%}) -> pilih Dodge"
                    if save_cd_with_dodge and enemy_hp_stun is not None
                    else "sedang Stun / Sensor Class cooldown -> tekan Dodge"
                )
                pt = self._perform_click(dodge_res, dodge_reason, unhover=True)
                self.action_taken_this_turn = True
                self.last_turn_action_kind = "dodge"
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                return StepOutcome(
                    action="cast_dodge",
                    clicked_template="btn_dodge",
                    click_point=pt,
                )

        if restriction_hit and "class_sensor" not in self.blocked_actions_this_turn:
            sensor_res = self._inspect_multiscale("btn_class_sensor", frame, ox, oy)
            if sensor_res and sensor_res.matched:
                pt = self._perform_click(
                    sensor_res,
                    "aktifkan Sensor Class Dispel (hapus Restriction)",
                    unhover=True,
                )
                self.action_taken_this_turn = True
                self.last_turn_action_kind = "class_sensor"
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.inputs.sleep(min(0.18, self.config.post_action_wait_seconds * 0.6))
                return StepOutcome(
                    action="cast_class_sensor",
                    clicked_template="btn_class_sensor",
                    click_point=pt,
                )

        jutsu_menu = _get("btn_jutsu_menu")
        jutsu_close = _get("btn_jutsu_close")

        effective_priority = self.config.combat_priority
        early_attack_only = False
        if not self.config.manual_attack_override:
            if self.config.mission_mode == "assassins_plot":
                boss_lbl = _get("enemy_assassin_leader")
                if boss_lbl and boss_lbl.matched:
                    self.in_assassins_boss_wave = True
                else:
                    ninja_lbl = _get("enemy_ninja_assassin")
                    if ninja_lbl and ninja_lbl.matched and not self.in_assassins_boss_wave:
                        effective_priority = ("attack", "charge")
                        early_attack_only = True
            elif self.config.mission_mode == "blacksmith_trouble":
                effective_priority = ("jutsu_2",) + tuple(
                    act for act in effective_priority if act != "jutsu_2"
                )

        # Always collect enemy telemetry, AMF loadout, and HUD stats so Auto-Learn works in EVERY mode!
        is_lw_mode = self._effective_mission_mode() == "the_legendary_weapon"
        lw_battle_num = self._current_mission_battle_number() if is_lw_mode else 0
        active_script = (
            self._load_active_combat_script()
            if (self.config.combat_skill_mode not in ("universal", "smart_ai") and not self.config.manual_attack_override)
            else None
        )
        script_uses_toxic = bool(
            active_script is not None
            and any(
                r.condition.enemy in ("toxic_village_jounin", "toxic_village_chunin", "toxic_village_genin")
                for r in active_script.rules
            )
        )
        need_enemy_ocr = (
            (
                self.config.combat_skill_mode == "smart_ai"
                or (is_lw_mode and lw_battle_num >= 3)
                or script_uses_toxic
            )
            and not self.config.manual_attack_override
        )
        hud = inspect_battle_hud(
            frame,
            self.matcher,
            self.templates,
            offset_x=ox,
            offset_y=oy,
            hint_scale=self._cross_pc_scale,
            allow_multiscale=not (self._verified_native_1x and self._cross_pc_scale is None),
        )
        local_anchor: tuple[int, int, int, int] | None = None
        if hud is not None:
            self._last_battle_cp_ratio = hud.cp_ratio
            self._last_battle_sp_ratio = hud.sp_ratio
            self._last_battle_hud_anchor = hud.anchor_box
            self._last_sage_toggle_box = hud.sage_toggle_box
            local_anchor = (
                hud.anchor_box[0] - ox,
                hud.anchor_box[1] - oy,
                hud.anchor_box[2],
                hud.anchor_box[3],
            )
            # Auto-Sage Mode / Senjutsu Burst + Accidental-Entry Guard:
            # 1) Check if active Markdown script or auto_sage_mode_enabled intentionally requests Sage Mode right now.
            want_sage_slots: tuple[str, ...] | None = None
            if not self.restriction_seen_this_turn and not self.config.manual_attack_override:
                script_for_sage = active_script if active_script is not None else self._load_active_combat_script()
                cur_bnum = self._current_mission_battle_number()
                if script_for_sage is not None and script_for_sage.rules:
                    want_sage_slots = script_requested_senjutsu_slots(
                        script_for_sage,
                        turn_number=max(1, self.battle_turn_count),
                        battle_number=cur_bnum,
                        hp_ratio=hud.hp_ratio,
                        cp_ratio=hud.cp_ratio,
                        sp_ratio=hud.sp_ratio,
                        restriction_active=self.restriction_seen_this_turn,
                        active_enemies=(),
                        enemy_hp_ratio=None,
                    )
                if (
                    want_sage_slots is None
                    and self.config.auto_sage_mode_enabled
                    and hud.sp_ratio is not None
                    and hud.sp_ratio >= float(self.config.auto_sage_min_sp)
                    and (cur_bnum >= 3 or not is_lw_mode)
                ):
                    want_sage_slots = ("B3", "B4", "B5", "B6")

            # 2) If currently inside Sage Mode bar: cast ready Senjutsu when requested, otherwise exit cleanly!
            if hud.sage_mode_active:
                if want_sage_slots:
                    for s_idx, sid in enumerate(want_sage_slots, start=1):
                        slot = hud.basic_slots.get(sid)
                        if (
                            slot is not None
                            and slot.status == "ready"
                            and f"sage_{sid}" not in self.blocked_actions_this_turn
                        ):
                            sp_tag = f" (SP {hud.sp_ratio * 100:.0f}%)" if hud.sp_ratio is not None else ""
                            sen_res = MatchResult(
                                name=f"senjutsu_{s_idx}",
                                matched=True,
                                score=1.0,
                                box=slot.box,
                                center=slot.center,
                                reason="auto_sage_senjutsu",
                            )
                            pt = self._perform_click(
                                sen_res,
                                f"pakai Senjutsu {s_idx} ({sid}) dalam Sage Mode{sp_tag}",
                                unhover=True,
                                allow_self_heal=False,
                            )
                            self.action_taken_this_turn = True
                            self.last_turn_action_kind = f"sage_{sid}"
                            self.last_turn_action_at = self.clock()
                            self.last_battle_activity_at = self.last_turn_action_at
                            self.inputs.sleep(min(0.22, self.config.post_action_wait_seconds * 0.7))
                            return StepOutcome(
                                action=f"cast_senjutsu_{s_idx}",
                                clicked_template=f"senjutsu_{s_idx}",
                                click_point=pt,
                            )
                # Exit Sage Mode if accidental OR if no Senjutsu slot is ready/available
                if hud.sage_toggle_box is not None:
                    if (now - self._last_sage_exit_click_at) >= 0.85:
                        sx, sy, sw, sh = hud.sage_toggle_box
                        toggle_res = MatchResult(
                            name="btn_sage_exit",
                            matched=True,
                            score=1.0,
                            box=hud.sage_toggle_box,
                            center=(sx + sw // 2, sy + sh // 2),
                            reason="sage_mode_exit_toggle",
                        )
                        sp_tag = (
                            f" (SP {hud.sp_ratio * 100:.0f}%)"
                            if hud.sp_ratio is not None
                            else ""
                        )
                        pt = self._perform_click(
                            toggle_res,
                            f"keluar dari bar Sage Mode / Senjutsu{sp_tag} kembali ke slot Jutsu normal",
                            unhover=True,
                            allow_self_heal=False,
                        )
                        self._last_sage_exit_click_at = self.clock()
                        self.last_battle_activity_at = self._last_sage_exit_click_at
                        self.inputs.sleep(0.22)
                        return StepOutcome(
                            action="exit_sage_mode",
                            clicked_template="btn_sage_exit",
                            click_point=pt,
                        )
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="wait_sage_exit")
            elif (
                want_sage_slots
                and hud.sage_toggle_box is not None
                and (now - self._last_sage_exit_click_at) >= 1.2
            ):
                sx, sy, sw, sh = hud.sage_toggle_box
                toggle_res = MatchResult(
                    name="btn_sage_enter",
                    matched=True,
                    score=1.0,
                    box=hud.sage_toggle_box,
                    center=(sx + sw // 2, sy + sh // 2),
                    reason="sage_mode_enter_toggle",
                )
                sp_tag = f" (SP {hud.sp_ratio * 100:.0f}%)" if hud.sp_ratio is not None else ""
                pt = self._perform_click(
                    toggle_res,
                    f"aktifkan bar Sage Mode / Senjutsu{sp_tag}",
                    unhover=True,
                    allow_self_heal=False,
                )
                self._last_sage_exit_click_at = self.clock()
                self.last_battle_activity_at = self._last_sage_exit_click_at
                self.inputs.sleep(0.22)
                return StepOutcome(
                    action="enter_sage_mode",
                    clicked_template="btn_sage_enter",
                    click_point=pt,
                )

        enemies = self._detect_enriched_enemies(
            frame,
            ox,
            oy,
            allow_ocr=need_enemy_ocr,
            anchor_box=local_anchor,
        )
        enemy_hp_ratio = enemies[0].hp_ratio if enemies else estimate_enemy_hp_ratio(frame)
        primary_enemy_hp = enemies[0].hp_ratio if enemies else enemy_hp_ratio
        equipped_skill_ids: tuple[str, ...] = ()
        bloodline_skill_ids: tuple[str, ...] = ()
        senjutsu_skill_ids: tuple[str, ...] = ()
        snap_fn = getattr(self.screen, "get_amf_snapshot", None)
        if callable(snap_fn):
            try:
                amf_snap = snap_fn()
                if amf_snap and amf_snap.skill_loadout:
                    sl = amf_snap.skill_loadout
                    equipped_skill_ids = tuple(sl.equipped_skill_ids or ())
                    bloodline_skill_ids = tuple(sl.bloodline_skill_ids or ())
                    senjutsu_skill_ids = tuple(sl.senjutsu_skill_ids or ())
            except Exception:
                equipped_skill_ids = ()

        if hud is not None:
            self.brain.observe_turn_hud(hud, max(1, self.battle_turn_count), enemy_hp_ratio=primary_enemy_hp)

        if (
            is_lw_mode
            and not self.config.manual_attack_override
            and lw_battle_num < 3
            and not (active_script is not None and active_script.rules)
        ):
            # Combat 1 & 2 (Toxic Village Chunin & Genin): skip Offense Class buff & all CP skills -> pure Basic Attack!
            early_attack_only = True
            effective_priority = ("attack", "charge")

        if (
            not self.config.manual_attack_override
            and not early_attack_only
            and (atk_ready or chg_ready)
            and not self.restriction_seen_this_turn
            and not self._offense_class_used_this_battle
            and "class_offense" not in self.blocked_actions_this_turn
        ):
            save_offense_cd = (
                len(enemies) == 1
                and primary_enemy_hp is not None
                and primary_enemy_hp <= 0.18
            )
            if not save_offense_cd:
                offense_res = self._inspect_multiscale("btn_class_offense", frame, ox, oy)
                if offense_res and offense_res.matched:
                    pt = self._perform_click(
                        offense_res,
                        "aktifkan Offense Class Jutsu (+150% Attack Damage, 7 Chakra Ball)",
                        unhover=True,
                    )
                    self.action_taken_this_turn = True
                    self.last_turn_action_kind = "class_offense"
                    self.last_turn_action_at = self.clock()
                    self.last_battle_activity_at = self.last_turn_action_at
                    self.brain.record_skill_cast(
                        "class_offense",
                        max(1, self.battle_turn_count),
                        primary_enemy_hp,
                        hud.cp_ratio if hud is not None else self._last_battle_cp_ratio,
                    )
                    self.inputs.sleep(min(0.22, self.config.post_action_wait_seconds * 0.7))
                    return StepOutcome(
                        action="cast_class_offense",
                        clicked_template="btn_class_offense",
                        click_point=pt,
                    )

        if self.config.manual_attack_override:
            manual_out = self._handle_manual_attack_turn(
                frame,
                ox,
                oy,
                _get=_get,
                hud=hud,
                enemies=enemies,
                primary_enemy_hp=primary_enemy_hp,
                equipped_skill_ids=equipped_skill_ids,
                bloodline_skill_ids=bloodline_skill_ids,
                senjutsu_skill_ids=senjutsu_skill_ids,
            )
            if manual_out is not None:
                return manual_out

        if equipped_skill_ids and equipped_skill_ids != self._learned_slot_loadout_sig:
            self._learned_slot_min_cooldown.clear()
            self._learned_slot_loadout_sig = equipped_skill_ids

        effective_blocked: set[str] = set(self.blocked_actions_this_turn)
        if not self.restriction_seen_this_turn and self._learned_slot_min_cooldown:
            cur_turn_num = max(1, self.battle_turn_count)
            for slot_key, min_cd in self._learned_slot_min_cooldown.items():
                last_cast_t = self._battle_slot_last_cast_turn.get(slot_key)
                if last_cast_t is not None and (cur_turn_num - last_cast_t) < min_cd:
                    effective_blocked.add(slot_key)

        # Dedicated High-ROI Combat AI for Grade A Lv 78 'The Legendary Weapon' when NOT using a custom Markdown script
        # (When user selects 'Attack: SESUAI SCRIPT' with e.g. 'Level 80 ala Edgar.md', the Markdown Script Engine below executes!)
        if (
            is_lw_mode
            and not self.config.manual_attack_override
            and not (active_script is not None and active_script.rules)
        ):
            lw_out = self._handle_legendary_weapon_combat_turn(
                battle_num=lw_battle_num,
                hud=hud,
                _get=_get,
                enemies=enemies,
                primary_enemy_hp=primary_enemy_hp,
                equipped_skill_ids=equipped_skill_ids,
                bloodline_skill_ids=bloodline_skill_ids,
                senjutsu_skill_ids=senjutsu_skill_ids,
                effective_blocked=effective_blocked,
            )
            if lw_out is not None:
                return lw_out

        # Smart AI Combat Engine (Evaluates HP, CP, Cooldown, Damage, Effect, ML & Multi-Enemy Target)
        if (
            self.config.combat_skill_mode == "smart_ai"
            and not self.config.manual_attack_override
            and not early_attack_only
        ):
            if hud is not None:
                exact_hps = (
                    [int(e.est_cur_hp) for e in enemies if e.est_cur_hp is not None]
                    if enemies and all(e.est_cur_hp is not None for e in enemies)
                    else None
                )
                decision, skill_eff, ai_reason = self.brain.choose_smart_ai_decision(
                    hud,
                    equipped_skill_ids=equipped_skill_ids,
                    enemies=enemies,
                    enemy_hp_ratio=primary_enemy_hp,
                    turn_number=max(1, self.battle_turn_count),
                    restriction_active=self.restriction_seen_this_turn,
                    blocked_actions=effective_blocked,
                    use_talent=self.config.universal_use_talent,
                    smart_hp_cp_awareness=self.config.smart_hp_cp_awareness,
                    low_cp_threshold=self.config.low_cp_threshold,
                    low_hp_threshold=self.config.low_hp_threshold,
                    base_dir=self.base_dir,
                    mission_mode=self._effective_mission_mode(),
                    exact_enemy_hp=exact_hps,
                )
                if decision is not None:
                    if (
                        self.config.smart_finisher_enabled
                        and len(enemies) == 1
                        and primary_enemy_hp is not None
                        and 0.0 < primary_enemy_hp <= float(self.config.smart_finisher_hp_threshold)
                        and decision.skill_kind in ("basic", "talent")
                        and hud.attack_slot.status == "ready"
                        and "attack" not in effective_blocked
                    ):
                        decision = CombatDecision(
                            action_key="attack",
                            slot=hud.attack_slot,
                            reason=f"smart_finisher:hp={primary_enemy_hp * 100:.0f}%",
                            skill_kind="attack",
                        )
                        ai_reason = f"Smart Finisher (HP musuh {primary_enemy_hp * 100:.0f}% -> Attack hemat CP)"
                    if self.battle_turn_count <= 1 and self._current_run_opener_slot is None:
                        self._current_run_opener_slot = decision.action_key
                    chosen_enemy: DetectedEnemyTarget | None = None
                    is_self_only = (
                        decision.action_key == "charge"
                        or any(k in skill_eff for k in ("heal", "purify", "add_hp", "add_all_hp", "guard", "dodge"))
                    )
                    if not is_self_only and len(enemies) >= 2:
                        chosen_enemy = choose_ai_enemy_target(
                            enemies,
                            strategy=self.config.ai_target_priority,
                            skill_effect=skill_eff,
                            prefer_finisher=(decision.action_key == "attack"),
                        )
                        if chosen_enemy is not None:
                            self._click_ai_enemy_target(
                                chosen_enemy,
                                self.config.ai_target_priority,
                                len(enemies),
                            )
                    self.brain.record_skill_cast(
                        decision.action_key,
                        max(1, self.battle_turn_count),
                        chosen_enemy.hp_ratio if chosen_enemy is not None else primary_enemy_hp,
                        hud.cp_ratio,
                    )
                    return self._execute_hud_decision(
                        decision,
                        action_prefix="smart_ai",
                        log_label=f"Smart AI: {ai_reason}",
                    )

        # Natural-Language Markdown Script Engine ('Attack: SESUAI SCRIPT' when .md preset exists)
        if (
            self.config.combat_skill_mode not in ("universal", "smart_ai")
            and not self.config.manual_attack_override
            and not early_attack_only
        ):
            script = active_script if active_script is not None else self._load_active_combat_script()
            if script is not None and script.rules:
                if hud is not None:
                    active_enemies = self._detect_battle_enemies(frame, ox, oy, script, enemies=enemies)
                    cur_battle_num = self._current_mission_battle_number()
                    decision = evaluate_combat_script(
                        script,
                        hud,
                        turn_number=max(1, self.battle_turn_count),
                        battle_number=cur_battle_num,
                        restriction_active=self.restriction_seen_this_turn,
                        blocked_actions=effective_blocked,
                        active_enemies=active_enemies,
                        equipped_skill_ids=equipped_skill_ids,
                        enemy_hp_ratio=enemy_hp_ratio,
                        base_dir=self.base_dir,
                        rng=self.rng,
                    )
                    if decision is not None:
                        if (
                            self.config.smart_finisher_enabled
                            and len(enemies) == 1
                            and primary_enemy_hp is not None
                            and 0.0 < primary_enemy_hp <= float(self.config.smart_finisher_hp_threshold)
                            and decision.skill_kind in ("basic", "talent")
                            and hud.attack_slot.status == "ready"
                            and "attack" not in effective_blocked
                            and "attack" not in script.excluded_actions
                        ):
                            decision = CombatDecision(
                                action_key="attack",
                                slot=hud.attack_slot,
                                reason=f"smart_finisher:hp={primary_enemy_hp * 100:.0f}%",
                                skill_kind="attack",
                            )
                        if decision.action_key != "charge" and len(enemies) >= 2:
                            jounin_tgt = (
                                self._find_legendary_weapon_jounin_target(enemies)
                                if "toxic_village_jounin" in active_enemies
                                else None
                            )
                            if jounin_tgt is not None:
                                self._click_ai_enemy_target(jounin_tgt, "highest_hp", len(enemies))
                            elif decision.action_key == "attack":
                                fin_tgt = choose_ai_enemy_target(
                                    list(enemies), strategy="lowest_hp", prefer_finisher=True
                                )
                                if fin_tgt is not None:
                                    self._click_ai_enemy_target(fin_tgt, "lowest_hp", len(enemies))
                        if decision.skill_kind in ("basic", "talent"):
                            self._battle_slot_last_cast_turn[decision.action_key] = max(1, self.battle_turn_count)
                        self.brain.record_skill_cast(
                            decision.action_key,
                            max(1, self.battle_turn_count),
                            enemy_hp_ratio,
                            hud.cp_ratio,
                        )
                        return self._execute_hud_decision(
                            decision,
                            action_prefix="script",
                            log_label=f"Script [{script.name}] {decision.action_key} (C{cur_battle_num}·T{max(1, self.battle_turn_count)}: {decision.reason})",
                        )

        # Universal Combat Engine (8 Basic + 3 Talent + HP/CP Smart + Interleaving)
        if (
            self.config.combat_skill_mode == "universal"
            and not self.config.manual_attack_override
            and not early_attack_only
        ):
            if hud is not None:
                if (
                    self.brain.should_use_low_hp_finisher(enemy_hp_ratio)
                    and hud.attack_slot.status == "ready"
                    and "attack" not in effective_blocked
                ):
                    fin_dec = CombatDecision(
                        action_key="attack",
                        slot=hud.attack_slot,
                        reason=f"low_enemy_hp_finisher({enemy_hp_ratio:.0%})",
                        skill_kind="attack",
                    )
                    self.brain.record_skill_cast("attack", max(1, self.battle_turn_count), enemy_hp_ratio, hud.cp_ratio)
                    return self._execute_hud_decision(
                        fin_dec,
                        action_prefix="universal",
                        log_label=f"Finisher attack (HP musuh {enemy_hp_ratio:.0%})",
                    )
                eff_low_cp = self.brain.get_effective_low_cp_threshold(self.config.low_cp_threshold)
                eff_jutsu_priority = self.config.universal_jutsu_priority
                if (
                    equipped_skill_ids
                    and self.config.smart_hp_cp_awareness
                    and all(
                        normalize_priority_skill(x) in ("NONE", "B_ANY", "AUTO", "T_ANY")
                        for x in self.config.universal_jutsu_priority
                    )
                ):
                    ready_basic_ids = [
                        sid
                        for sid, s in hud.basic_slots.items()
                        if s.status == "ready" and sid not in effective_blocked
                    ]
                    ranked = self.brain.rank_skills_by_tactical_score(
                        ready_basic_ids,
                        equipped_skill_ids=equipped_skill_ids,
                        hp_ratio=hud.hp_ratio,
                        cp_ratio=hud.cp_ratio,
                        enemy_hp_ratio=enemy_hp_ratio,
                        base_dir=self.base_dir,
                    )
                    if ranked:
                        eff_jutsu_priority = tuple((ranked + ["NONE", "NONE", "NONE"])[:3])  # type: ignore[assignment]
                decision = choose_combat_action(
                    hud,
                    priority_skills=self.config.priority_skills,
                    use_jutsu=self.config.universal_use_jutsu,
                    use_talent=self.config.universal_use_talent,
                    jutsu_priority=eff_jutsu_priority,
                    talent_priority=None,
                    remaining_skills_random=self.config.remaining_skills_random,
                    interleave_talent_basic=self.config.interleave_talent_basic,
                    smart_hp_cp_awareness=self.config.smart_hp_cp_awareness,
                    low_cp_threshold=eff_low_cp,
                    low_hp_threshold=self.config.low_hp_threshold,
                    restriction_active=self.restriction_seen_this_turn,
                    blocked_actions=effective_blocked,
                    last_skill_kind=self._last_universal_kind,
                    rng=self.rng,
                )
                if decision is not None:
                    self.brain.record_skill_cast(
                        decision.action_key,
                        max(1, self.battle_turn_count),
                        enemy_hp_ratio,
                        hud.cp_ratio,
                    )
                    return self._execute_hud_decision(
                        decision,
                        action_prefix="universal",
                        log_label=f"Universal {decision.action_key} ({decision.reason})",
                    )

        # Auto-Charge when blue Mana/CP bar is nearly empty (< ~200 CP / low_cp_charge_ratio)
        if not early_attack_only and self.config.low_cp_charge_ratio > 0.0:
            cp_ratio = self._estimate_cp_fill_ratio(frame, ox, oy)
            self._last_battle_cp_ratio = cp_ratio
            if cp_ratio is not None and cp_ratio < self.config.low_cp_charge_ratio:
                logger.info(
                    "Mana/CP rendah (%.0f%% < %.0f%%) — pilih Charge dulu pada turn ini.",
                    cp_ratio * 100.0,
                    self.config.low_cp_charge_ratio * 100.0,
                )
                effective_priority = ("charge", "attack")

        if (
            self.battle_turn_count >= 2
            and not self.config.manual_attack_override
            and self.brain.should_use_low_hp_finisher(enemy_hp_ratio)
            and "attack" not in self.blocked_actions_this_turn
        ):
            effective_priority = ("attack", "charge")

        for action_kind in effective_priority:
            if action_kind in effective_blocked:
                continue
            if action_kind in SLOT_ACTIONS:
                tmpl_name = action_kind
                desc = f"Manual {MANUAL_ATTACK_LABELS.get(action_kind, action_kind)}"
                outcome_action = f"cast_{action_kind}"
                res = self._resolve_slot_action(
                    action_kind,
                    frame,
                    ox,
                    oy,
                    _get("btn_attack"),
                    _get("btn_charge"),
                )
            else:
                entry = ACTION_DEFINITIONS.get(action_kind)
                if entry is None:
                    continue
                tmpl_name, desc, outcome_action = entry
                res = _get(tmpl_name)

            if res and res.matched:
                is_charge = action_kind == "charge"
                pt = self._perform_click(
                    res,
                    desc,
                    unhover=(is_charge or self.config.target_select_mode == "auto"),
                )
                if not is_charge:
                    self._maybe_click_enemy_target()
                else:
                    self._run_charge_count += 1
                self.action_taken_this_turn = True
                self.last_turn_action_kind = action_kind
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.brain.record_skill_cast(
                    action_kind,
                    max(1, self.battle_turn_count),
                    enemy_hp_ratio,
                    self._last_battle_cp_ratio,
                )
                self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                return StepOutcome(
                    action=outcome_action,
                    clicked_template=tmpl_name,
                    click_point=pt,
                )

            if self._is_visually_disabled(res):
                assert res is not None
                logger.info("%s redup/cooldown/restricted (%s); cek opsi berikutnya.", tmpl_name, res.reason)
                self.blocked_actions_this_turn.add(action_kind)
            elif (
                action_kind == "jutsu_purple"
                and jutsu_menu
                and jutsu_menu.matched
                and not self.jutsu_menu_opened_this_turn
            ):
                self.jutsu_menu_opened_this_turn = True
                pt = self._perform_click(jutsu_menu, "buka panel Jutsu")
                self.inputs.sleep(0.22)
                return StepOutcome(
                    action="open_jutsu_menu",
                    clicked_template="btn_jutsu_menu",
                    click_point=pt,
                )

        # If Jutsu drawer covers Attack/Charge while Jutsus are restricted, close it once.
        if not self.drawer_close_attempted:
            for closer_name, closer_res in (
                ("btn_jutsu_close", jutsu_close),
                ("btn_jutsu_menu", jutsu_menu),
            ):
                if closer_res and closer_res.matched:
                    self.drawer_close_attempted = True
                    pt = self._perform_click(closer_res, "tutup panel Jutsu")
                    self.inputs.sleep(0.20)
                    return StepOutcome(
                        action="close_jutsu_menu",
                        clicked_template=closer_name,
                        click_point=pt,
                    )

        self.inputs.sleep(self.config.poll_interval_seconds)
        return StepOutcome(action="wait_turn_recovery")

    def _has_filled_heart_near_plus(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        plus_btn: MatchResult,
    ) -> bool | None:
        """Return True if a filled red heart exists left of '+', False if empty, None if template missing."""
        hf_tmpl = self.templates.get("heart_filled")
        if hf_tmpl is None:
            return None
        assert plus_btn.box is not None
        px, py, pw, ph = plus_btn.box
        lx = max(0, (px - ox) - max(520, pw * 9))
        rx = max(0, px - ox)
        ty = max(0, (py - oy) - 30)
        by = min(frame.shape[0], (py - oy) + ph + 30)
        if (rx - lx) >= hf_tmpl.width and (by - ty) >= hf_tmpl.height:
            roi = frame[ty:by, lx:rx]
            res = self.matcher.inspect(roi, hf_tmpl, offset_x=ox + lx, offset_y=oy + ty)
            return res.matched
        full_res = self.matcher.inspect(frame, hf_tmpl, offset_x=ox, offset_y=oy)
        return full_res.matched

    def _handle_heart_refill(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        token_ok = self._inspect("btn_token_ok", frame, ox, oy)
        token_popup = self._inspect("popup_token_confirm", frame, ox, oy)
        token_popup_ready = bool(
            token_ok
            and token_ok.matched
            and (token_popup is None or token_popup.matched)
        )
        if token_popup_ready:
            assert token_ok is not None
            self.unknown_since = None
            refill_cap_reached = (
                self.config.max_token_refills is not None
                and self.token_refills_used >= self.config.max_token_refills
            )
            if not self.config.allow_token_refill or (not self.dry_run and refill_cap_reached):
                logger.error(
                    "Popup beli Heart (30 Token) muncul tetapi refill dinonaktifkan atau mencapai batas (%s).",
                    self.config.max_token_refills,
                )
                self.stop_reason = StopReason.OUT_OF_HEARTS
                return StepOutcome(action="stop", stop_reason=self.stop_reason)

            if self.last_nav_click_name == "btn_token_ok" and (now - self.last_nav_click_at) < 0.9:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")

            pt = self._perform_click(token_ok, "konfirmasi beli Heart (30 Token)")
            if not self.dry_run:
                self.token_refills_used += 1
                cap_str = str(self.config.max_token_refills) if self.config.max_token_refills is not None else "∞"
                logger.info(
                    "Isi ulang Heart pakai 30 Token selesai (%d/%s).",
                    self.token_refills_used,
                    cap_str,
                )
            self.last_nav_click_name = "btn_token_ok"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(self.config.post_action_wait_seconds * 1.2)
            return StepOutcome(
                action="confirm_token_refill",
                clicked_template="btn_token_ok",
                click_point=pt,
            )

        plus_btn = self._inspect("btn_heart_plus", frame, ox, oy)
        heart_empty = self._inspect("heart_empty", frame, ox, oy)

        # Determine whether hearts are empty (prefer checking absence of bright red heart_filled
        # next to '+' on the Boss Selection screen, falling back to explicit heart_empty template).
        hearts_are_empty = False
        if plus_btn and plus_btn.matched:
            on_boss_screen = any(
                (r is not None and r.matched)
                for r in (
                    self._inspect("enemy_pumpkin", frame, ox, oy),
                    self._inspect("btn_battle_green", frame, ox, oy),
                    heart_empty,
                )
            )
            if on_boss_screen:
                has_filled = self._has_filled_heart_near_plus(frame, ox, oy, plus_btn)
                if has_filled is False:
                    hearts_are_empty = True
                elif has_filled is None and heart_empty and heart_empty.matched:
                    hearts_are_empty = True
        elif heart_empty and heart_empty.matched:
            hearts_are_empty = True

        if not hearts_are_empty:
            return None

        self.unknown_since = None
        refill_cap_reached = (
            self.config.max_token_refills is not None
            and self.token_refills_used >= self.config.max_token_refills
        )
        if not self.config.allow_token_refill or (not self.dry_run and refill_cap_reached):
            logger.error(
                "Heart kosong, dan refill token dinonaktifkan atau mencapai batas (%s).",
                self.config.max_token_refills,
            )
            self.stop_reason = StopReason.OUT_OF_HEARTS
            return StepOutcome(action="stop", stop_reason=self.stop_reason)

        if "btn_token_ok" not in self.templates and not self.dry_run:
            logger.error(
                "Heart kosong (0), tetapi template tombol OK hijau 30 Token (btn_token_ok.png) belum dicapture! "
                "Capture dulu lewat setup_wizard.py."
            )
            self.stop_reason = StopReason.OUT_OF_HEARTS
            return StepOutcome(action="stop", stop_reason=self.stop_reason)

        if plus_btn and plus_btn.matched:
            if self.last_nav_click_name == "btn_heart_plus" and (now - self.last_nav_click_at) < 1.0:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")

            pt = self._perform_click(plus_btn, "tombol '+' tambah Heart")
            self.last_nav_click_name = "btn_heart_plus"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(self.config.post_action_wait_seconds * 1.1)
            return StepOutcome(
                action="click_heart_plus",
                clicked_template="btn_heart_plus",
                click_point=pt,
            )

        logger.warning("Heart kosong terdeteksi, tetapi template btn_heart_plus belum ditemukan.")
        return None

    def _target_recruit_count(self) -> int:
        if not self.config.auto_recruit_friends:
            return 0
        if self.config.recruit_mode == "smart":
            return 2
        return min(2, len(self.config.recruit_friends))

    def _handle_cannot_recruit_popup(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Dismiss recruit-limit / already-in-team popups; keep recruiting if Team < target."""
        popup_in_team = self._inspect("popup_cannot_recruit", frame, ox, oy)
        popup_max = self._inspect("popup_max_friends", frame, ox, oy)
        is_in_team = bool(popup_in_team and popup_in_team.matched)
        is_max_friends = bool(popup_max and popup_max.matched)
        if not is_in_team and not is_max_friends:
            return None

        self.unknown_since = None
        offending_friend = self.pending_recruit_friend
        offending_box = self._pending_recruit_box
        if (
            offending_friend is None
            and self._last_clicked_recruit_friend is not None
            and (now - self._last_clicked_recruit_at) <= 6.0
        ):
            offending_friend = self._last_clicked_recruit_friend
            offending_box = self._last_clicked_recruit_box
        if offending_friend is not None:
            self.recruited_friends_this_round.add(offending_friend)
            self.recruit_attempts_this_round[offending_friend] = 4
            self._mark_recruit_box_clicked(offending_box)
        self.pending_recruit_friend = None
        self._pending_recruit_box = None
        self._team_count_before_recruit = None

        if self.last_nav_click_name == "btn_recruit_error_ok" and (now - self.last_nav_click_at) < 0.35:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        target_count = self._target_recruit_count()
        team_status = detect_team_party_status(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy)
        if team_status is not None:
            self._last_known_team_count = team_status.current_count
        effective_team_count = (
            team_status.current_count if team_status is not None else self._last_known_team_count
        )
        if is_max_friends or (team_status is not None and target_count > 0 and team_status.current_count >= target_count):
            self.recruit_done_this_round = True
        elif (
            target_count > 0
            and self._cannot_recruit_dismiss_count < 3
            and (
                (team_status is not None and team_status.current_count < target_count)
                or (
                    team_status is None
                    and offending_friend is not None
                    and (effective_team_count is None or effective_team_count < target_count)
                    and len(self.recruited_friends_this_round) < target_count
                )
            )
        ):
            self.recruit_done_this_round = False
            self._cannot_recruit_dismiss_count += 1
        else:
            self.recruit_done_this_round = True

        for ok_name in ("btn_recruit_error_ok", "btn_token_ok", "btn_level_up_ok"):
            ok_btn = self._inspect(ok_name, frame, ox, oy)
            if ok_btn and ok_btn.matched:
                pt = self._perform_click(
                    ok_btn,
                    "tutup popup recruit (centang hijau)",
                )
                self.last_nav_click_name = "btn_recruit_error_ok"
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                if self.recruit_done_this_round:
                    logger.info("Party sudah penuh/aktif; lanjut langsung memilih misi.")
                else:
                    team_str = str(effective_team_count) if effective_team_count is not None else "?"
                    logger.info(
                        "Popup recruit ditutup; Team masih %s/%d — lanjut invite teman berikutnya.",
                        team_str,
                        target_count,
                    )
                return StepOutcome(
                    action="dismiss_cannot_recruit",
                    clicked_template=ok_name,
                    click_point=pt,
                )

        self.inputs.sleep(self.config.poll_interval_seconds)
        return StepOutcome(action="wait_cannot_recruit_ok")

    def _find_recruit_button_for_friend(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        friend_match: MatchResult,
    ) -> MatchResult | None:
        """Find the orange 'Recruit' button strictly below a specific friend's name label."""
        rec_tmpl = self.templates.get("btn_recruit")
        if rec_tmpl is None or friend_match.box is None:
            return None
        fx, fy, fw, fh = friend_match.box
        lx = fx - ox
        ly = fy - oy
        rx0 = max(0, lx - 16)
        rx1 = min(frame.shape[1], lx + fw + 16)
        ry0 = max(0, ly + fh - 4)
        ry1 = min(frame.shape[0], ly + fh + 48)
        if (rx1 - rx0) < rec_tmpl.width or (ry1 - ry0) < rec_tmpl.height:
            return None
        roi = frame[ry0:ry1, rx0:rx1]
        res = self.matcher.inspect(roi, rec_tmpl, offset_x=ox + rx0, offset_y=oy + ry0)
        return res if res.matched else None

    def _handle_friend_recruit(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Recruit configured friends (Smart or Manual) on Main Menu until Team reaches target."""
        if not self.config.auto_recruit_friends or self.recruit_done_this_round or self.in_battle:
            return None

        target_count = self._target_recruit_count()
        team_status = detect_team_party_status(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy)
        if team_status is not None:
            self._last_known_team_count = team_status.current_count

        # Check if previous recruit click succeeded via '... joined your party!' banner or Team X/2 counter rise.
        if self.pending_recruit_friend is not None:
            joined = self._inspect("banner_joined_party", frame, ox, oy)
            team_increased = bool(
                team_status is not None
                and self._team_count_before_recruit is not None
                and team_status.current_count > self._team_count_before_recruit
            )
            if (joined and joined.matched) or team_increased:
                fname = self.pending_recruit_friend
                self.brain.record_transition_latency("recruit", now - self.pending_recruit_at)
                self.recruited_friends_this_round.add(fname)
                self._mark_recruit_box_clicked(self._pending_recruit_box)
                self.pending_recruit_friend = None
                self._pending_recruit_box = None
                self._team_count_before_recruit = None
                logger.info("Teman '%s' berhasil di-recruit.", fname)
            elif (now - self.pending_recruit_at) < self.brain.get_tuned_debounce("recruit", 1.15, 0.70, 1.50):
                self.unknown_since = None
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="wait_recruit_confirm")
            else:
                self.pending_recruit_friend = None
                self._pending_recruit_box = None
                self._team_count_before_recruit = None

        if team_status is not None and target_count > 0 and team_status.current_count >= target_count:
            self.recruit_done_this_round = True
            logger.info(
                "Team sudah %d/%d — lanjut memilih misi.",
                team_status.current_count,
                team_status.max_count,
            )
            return None

        amf_friends = (
            self.screen.get_amf_friends()
            if hasattr(self.screen, "get_amf_friends")
            else []
        )
        amf_stats = (
            self.screen.get_amf_player_stats()
            if hasattr(self.screen, "get_amf_player_stats")
            else None
        )
        cooldown_keys: set[str] = set()
        for af in amf_friends:
            if is_friend_on_recruit_cooldown(af):
                nk = _normalize_ocr_fuzzy(af.name) or "".join(ch for ch in af.name.lower() if ch.isalnum())
                if nk:
                    cooldown_keys.add(nk)

        if self.config.recruit_mode == "smart":
            btn_tmpl = self.templates.get("btn_recruit")
            if btn_tmpl is None:
                self.recruit_done_this_round = True
                return None

            my_level = self.progress.current_level
            if my_level is None:
                hud_stats = read_hud_xp_and_level(
                    frame, ox, oy, self.matcher, self.templates.get("hud_cp_icon")
                )
                if hud_stats is not None:
                    self.progress.update_hud_stats(hud_stats)
                    my_level = hud_stats.level
            if my_level is None and amf_stats is not None and amf_stats.level is not None:
                my_level = amf_stats.level

            cards = scan_friendlist_cards(frame, ox, oy, btn_tmpl, self.templates, read_names=False)
            cards = resolve_friend_cards_with_amf(cards, amf_friends)
            eligible = self.brain.rank_friends_by_performance(
                pick_smart_recruit_cards(cards, my_level, limit=max(2, len(cards))),
                my_level,
            )
            ordered_smart = sorted(
                enumerate(eligible),
                key=lambda item: (
                    self.recruit_attempts_this_round.get(
                        "".join(ch for ch in item[1].name.strip().lower() if ch.isalnum()) or f"smart{item[0]}",
                        0,
                    ),
                    item[0],
                ),
            )
            for idx, card in ordered_smart:
                fkey = "".join(ch for ch in card.name.strip().lower() if ch.isalnum()) or f"smart{idx}"
                fk_norm = _normalize_ocr_fuzzy(card.name) or fkey
                if fk_norm in cooldown_keys or fkey in cooldown_keys:
                    logger.info("Skip Smart Recruit '%s' — masih cooldown di AMF.", card.name)
                    continue
                if fkey in self.recruited_friends_this_round or self._is_recruit_box_already_clicked(card.recruit_box):
                    continue
                attempts = self.recruit_attempts_this_round.get(fkey, 0)
                if attempts >= 2:
                    continue
                bx, by, bw, bh = card.recruit_box
                rec_btn = MatchResult(
                    name="btn_recruit",
                    matched=True,
                    score=1.0,
                    box=card.recruit_box,
                    center=(bx + bw // 2, by + bh // 2),
                    reason="ok",
                )
                self.unknown_since = None
                lv_desc = f"Lv {card.level}" if card.level is not None else "Lv?"
                my_desc = f"Lv {my_level}" if my_level is not None else "Lv?"
                self._team_count_before_recruit = team_status.current_count if team_status is not None else None
                pt = self._perform_click(
                    rec_btn,
                    f"Smart Recruit '{card.name}' ({lv_desc} <= {my_desc})",
                )
                clicked_at = self.clock()
                self.pending_recruit_friend = fkey
                self._pending_recruit_box = card.recruit_box
                self.pending_recruit_at = clicked_at
                self._last_clicked_recruit_friend = fkey
                self._last_clicked_recruit_box = card.recruit_box
                self._last_clicked_recruit_at = clicked_at
                self.recruit_attempts_this_round[fkey] = attempts + 1
                self.inputs.sleep(self.config.post_action_wait_seconds * 1.1)
                return StepOutcome(
                    action=f"recruit_{fkey}",
                    clicked_template="btn_recruit",
                    click_point=pt,
                )

            if (
                team_status is not None
                and target_count > 0
                and team_status.current_count < target_count
                and len(cards) == 0
                and self._smart_retry_count < 3
            ):
                self._smart_retry_count += 1
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="wait_recruit_retry")

            self.recruit_done_this_round = True
            if self.recruited_friends_this_round:
                logger.info(
                    "Smart Recruit selesai (%s); lanjut memilih misi.",
                    ", ".join(sorted(self.recruited_friends_this_round)),
                )
            return None

        target_friends = self.config.recruit_friends
        if not target_friends:
            self.recruit_done_this_round = True
            return None

        max_attempts = 4
        pending_retry_left = False
        ordered_manual = sorted(
            enumerate(target_friends),
            key=lambda item: (
                self.recruit_attempts_this_round.get(
                    "".join(ch for ch in item[1].strip().lower() if ch.isalnum()),
                    0,
                ),
                item[0],
            ),
        )
        for _orig_idx, fname in ordered_manual:
            fkey = "".join(ch for ch in fname.strip().lower() if ch.isalnum())
            target_norm = _normalize_ocr_fuzzy(fname) or fkey
            if not fkey or fkey in self.recruited_friends_this_round:
                continue
            if target_norm in cooldown_keys or fkey in cooldown_keys:
                logger.info("Skip Manual Recruit '%s' — masih cooldown di AMF.", fname)
                self.recruit_attempts_this_round[fkey] = max_attempts
                continue
            attempts = self.recruit_attempts_this_round.get(fkey, 0)
            if attempts >= max_attempts:
                continue

            if "btn_recruit" not in self.templates:
                self.recruit_attempts_this_round[fkey] = max_attempts
                continue

            tmpl_name = f"friend_{fkey}"
            rec_btn: MatchResult | None = None
            if tmpl_name in self.templates:
                f_res = self._inspect(tmpl_name, frame, ox, oy)
                if f_res and f_res.matched:
                    rec_btn = self._find_recruit_button_for_friend(frame, ox, oy, f_res)
            if rec_btn is None:
                # Dynamic search in bottom friendlist (bottom yellow & top white strips + WinRT OCR)
                rec_btn = find_recruit_button_by_custom_name(
                    frame,
                    ox,
                    oy,
                    fname,
                    self.templates.get("btn_recruit"),
                )
            if rec_btn is None and amf_friends:
                amf_cards = resolve_friend_cards_with_amf(
                    scan_friendlist_cards(frame, ox, oy, self.templates.get("btn_recruit"), self.templates, read_names=False),
                    amf_friends,
                )
                target_norm = _normalize_ocr_fuzzy(fname) or fkey
                for ac in amf_cards:
                    ac_norm = _normalize_ocr_fuzzy(ac.name) or "".join(ch for ch in ac.name.lower() if ch.isalnum())
                    if target_norm and ac_norm and (target_norm == ac_norm or target_norm in ac_norm):
                        bx, by, bw, bh = ac.recruit_box
                        rec_btn = MatchResult(
                            name="btn_recruit",
                            matched=True,
                            score=1.0,
                            box=ac.recruit_box,
                            center=(bx + bw // 2, by + bh // 2),
                            reason="amf_match",
                        )
                        break

            if rec_btn is None or self._is_recruit_box_already_clicked(rec_btn.box):
                self.recruit_attempts_this_round[fkey] = attempts + 1
                if (attempts + 1) < max_attempts:
                    pending_retry_left = True
                continue

            self.unknown_since = None
            self._team_count_before_recruit = team_status.current_count if team_status is not None else None
            pt = self._perform_click(rec_btn, f"Recruit teman '{fname}'")
            clicked_at = self.clock()
            self.pending_recruit_friend = fkey
            self._pending_recruit_box = rec_btn.box
            self.pending_recruit_at = clicked_at
            self._last_clicked_recruit_friend = fkey
            self._last_clicked_recruit_box = rec_btn.box
            self._last_clicked_recruit_at = clicked_at
            self.recruit_attempts_this_round[fkey] = attempts + 1
            self.inputs.sleep(self.config.post_action_wait_seconds * 1.1)
            return StepOutcome(
                action=f"recruit_{fkey}",
                clicked_template="btn_recruit",
                click_point=pt,
            )

        team_incomplete = bool(
            target_count > len(self.recruited_friends_this_round)
            or (team_status is not None and team_status.current_count < target_count)
        )
        if team_incomplete and pending_retry_left:
            self.unknown_since = None
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="wait_recruit_retry")

        if team_status is not None and team_status.current_count < target_count:
            logger.warning(
                "Recruit belum penuh (Team %d/%d setelah percobaan maksimum); lanjut memilih misi.",
                team_status.current_count,
                target_count,
            )
        self.recruit_done_this_round = True
        if self.recruited_friends_this_round:
            logger.info(
                "Recruit teman selesai (%s); lanjut memilih misi.",
                ", ".join(sorted(self.recruited_friends_this_round)),
            )
        return None

    def _has_active_battle_enemy_hud(self, frame: np.ndarray, ox: int, oy: int) -> bool:
        """Return True when real enemy HP bars (+ optional CP/HUD) confirm battle started."""
        for non_battle in ("btn_mission_room", "btn_grade_a_mission", "btn_mission_next_page"):
            chk = self._inspect(non_battle, frame, ox, oy, allow_scale_probe=False)
            if chk and chk.matched:
                return False
        cont_chk = self._inspect("banner_click_continue", frame, ox, oy, allow_scale_probe=False)
        if cont_chk and cont_chk.matched and cont_chk.score >= 0.85:
            return False
        stage_rect = self._get_stage_rect(frame)
        if (
            is_wolf_defense_arena(frame, stage_rect=stage_rect)
            or is_christmas_santa_arena(frame, stage_rect=stage_rect)
            or detect_wolf_stage_clear_ok(frame, stage_rect=stage_rect) is not None
        ):
            return False
        atk_chk = self._inspect("btn_attack", frame, ox, oy)
        chg_chk = self._inspect("btn_charge", frame, ox, oy)
        combat_btn_visible = bool((atk_chk and atk_chk.matched) or (chg_chk and chg_chk.matched))
        if not combat_btn_visible and self._effective_mission_mode() == "save_the_temple":
            for actor_tmpl in ("npc_temple_white", "npc_temple_black", "npc_temple_scout", "arrow_go_right"):
                actor_res = self._inspect(actor_tmpl, frame, ox, oy, allow_scale_probe=False)
                if actor_res and actor_res.matched:
                    return False
        if not combat_btn_visible and self._effective_mission_mode() == "the_legendary_weapon":
            for actor_tmpl in ("npc_toxic_cave_brown", "npc_toxic_jounin", "npc_toxic_loc1", "arrow_toxic_go", "arrow_go_right"):
                actor_res = self._inspect(actor_tmpl, frame, ox, oy, allow_scale_probe=False)
                if actor_res and actor_res.matched:
                    return False
        enemies = detect_battle_enemies_with_hp(frame, offset_x=ox, offset_y=oy)
        if not enemies:
            return False
        sx0, sy0, sw, sh = stage_rect
        valid_bars: list[tuple[DetectedEnemyTarget, int, float]] = []
        for e in enemies:
            _bx, _by, bw, bh = e.bar_box
            rel_bx = float(_bx - ox - sx0) / float(max(1, sw))
            _rel_by = float(_by - oy - sy0) / float(max(1, sh))
            if rel_bx >= 0.90:
                continue
            aspect = float(bw) / float(max(1, bh))
            if bh > 12 or aspect < 6.5:
                continue
            valid_bars.append((e, bw, aspect))

        if not valid_bars:
            return False
        if any(e.cp_ratio is not None for e, _bw, _aspect in valid_bars):
            return True

        # Without an enemy CP bar, require actual battle controls (prevents Forest Map red decorations from locking into battle!)
        if combat_btn_visible:
            return True
        for combat_tmpl in ("btn_dodge", "btn_class_sensor", "btn_jutsu_purple"):
            c_res = self._inspect(combat_tmpl, frame, ox, oy, allow_scale_probe=False)
            if c_res and c_res.matched:
                return True
        if (
            locate_battle_anchor_with_scale(
                frame,
                self.matcher,
                self.templates,
                hint_scale=self._cross_pc_scale,
            )
            is not None
        ):
            return True
        if (
            self.in_battle
            and (self._battle_turn_ui_seen or self.battle_turn_count > 0)
            and frame.shape[1] >= 600
            and any(bw >= 75 and aspect >= 10.0 for _e, bw, aspect in valid_bars)
        ):
            return True
        return False

    def _handle_forest_walk_right(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
        tmpl_name: str,
        desc: str,
        action_label: str,
        *,
        allow_multiscale: bool = False,
        pre_matched: MatchResult | None = None,
        check_battle_fallback: bool = True,
    ) -> StepOutcome | None:
        """Click directly onto the detected forest NPC smoothly without zig-zagging."""
        if self.in_battle:
            return None
        is_tight_npc = tmpl_name.startswith(("npc_temple_", "npc_toxic_"))
        npc = pre_matched if (pre_matched is not None and pre_matched.matched) else self._inspect(tmpl_name, frame, ox, oy)
        if not (npc and npc.matched) and allow_multiscale:
            npc = self._inspect_multiscale(
                tmpl_name,
                frame,
                ox,
                oy,
                scales=(0.90, 1.10, 0.85, 1.15),
            )
        if not (npc and npc.matched):
            if check_battle_fallback:
                recent_post_battle_ok = (
                    self.last_nav_click_name in ("btn_mission_victory_ok", "btn_mission_success_ok")
                    and (now - self.last_nav_click_at) < 0.85
                )
                if not recent_post_battle_ok and self._has_active_battle_enemy_hud(frame, ox, oy):
                    self._mark_in_battle(now)
            return None
        self.unknown_since = None
        walk_debounce = 0.08 if is_tight_npc else 0.18
        if self.last_nav_click_name == tmpl_name and (now - self.last_nav_click_at) < walk_debounce:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        assert npc.center is not None
        cx, cy = npc.center
        if self._sticky_forest_npc is not None:
            l_name, lx, _ly, l_at = self._sticky_forest_npc
            if l_name == tmpl_name and (now - l_at) < 2.2 and abs(cx - lx) > 180 and npc.score < 0.84:
                return None
        if self._last_forest_npc_and_offset is None or self._last_forest_npc_and_offset[0] != tmpl_name:
            self._forest_walk_attempts = 0
        attempt = self._forest_walk_attempts % 3
        self._forest_walk_attempts += 1
        if is_tight_npc:
            # Always aim straight at NPC center first, then tight +-14..16px adjustments (never +-65px wall zig-zag!)
            offset_idx = (0, 1, 2)[attempt]
        else:
            offset_idx = self.brain.get_preferred_forest_offset_order(tmpl_name)[attempt]
        if offset_idx == 0:
            # Click directly on the enemy/dog first (works even if character is to its right/bottom-right)
            walk_x = cx
            walk_y = cy + 4
        elif offset_idx == 1:
            dx = 16 if is_tight_npc else 65
            walk_x = min(ox + frame.shape[1] - 60, cx + dx)
            walk_y = cy + 4
        else:
            dx = 14 if is_tight_npc else 65
            walk_x = max(ox + 60, cx - dx)
            walk_y = cy + 4
        self._last_forest_npc_and_offset = (tmpl_name, offset_idx)
        self._sticky_forest_npc = (tmpl_name, cx, cy, now)
        walk_y = max(oy + 80, min(oy + frame.shape[0] - 90, walk_y))
        walk_target = MatchResult(
            name=npc.name,
            matched=True,
            score=npc.score,
            box=(walk_x - 8, walk_y - 8, 16, 16),
            center=(walk_x, walk_y),
            reason=npc.reason,
        )
        pt = self._perform_click(walk_target, desc, unhover=(not is_tight_npc), allow_self_heal=False)
        self._note_walk_activity(now)
        self._story_nudge_count = 0
        self.last_nav_click_name = tmpl_name
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(min(0.012, self.config.post_action_wait_seconds) if is_tight_npc else self.config.post_action_wait_seconds)
        return StepOutcome(action=action_label, clicked_template=tmpl_name, click_point=pt)

    def _handle_forest_npc_group(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
        candidates: Sequence[tuple[str, str, str]],
    ) -> StepOutcome | None:
        """Select and lock onto one forest NPC smoothly, with multiscale & forest-road fallback."""
        was_in_battle = self.in_battle
        sticky = self._sticky_forest_npc
        if sticky is not None and (now - sticky[3]) < 2.5:
            locked_name = sticky[0]
            locked_entry = next((c for c in candidates if c[0] == locked_name), None)
            if locked_entry is not None:
                res = self._handle_forest_walk_right(
                    now,
                    frame,
                    ox,
                    oy,
                    locked_entry[0],
                    locked_entry[1],
                    locked_entry[2],
                )
                if res is not None:
                    return res
                if not was_in_battle and self.in_battle:
                    return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")
                if self._sticky_forest_npc is not None and (now - sticky[3]) < 0.55:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="wait_sticky_npc_walk")
                self._sticky_forest_npc = None
        for allow_ms in (False, True):
            for tmpl_name, desc, action_label in candidates:
                outcome = self._handle_forest_walk_right(
                    now,
                    frame,
                    ox,
                    oy,
                    tmpl_name,
                    desc,
                    action_label,
                    allow_multiscale=allow_ms,
                )
                if outcome is not None:
                    return outcome
                if not was_in_battle and self.in_battle:
                    return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")
        if (
            not self.in_battle
            and self.left_main_menu
            and self.last_nav_click_name not in ("btn_grade_a_mission", "btn_mission_next_page", "btn_mission_room")
            and (now - self.last_nav_click_at) >= 2.2
        ):
            nxt_chk = self._inspect("btn_mission_next_page", frame, ox, oy, allow_scale_probe=False)
            ok_chk = self._inspect("btn_mission_confirm_ok", frame, ox, oy, allow_scale_probe=False)
            mroom_chk = self._inspect("btn_mission_room", frame, ox, oy, allow_scale_probe=False)
            if not ((nxt_chk and nxt_chk.matched) or (ok_chk and ok_chk.matched) or (mroom_chk and mroom_chk.matched)):
                return self._handle_generic_forest_walk(now, frame, ox, oy)
        return None

    def _handle_save_the_temple_map(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Two-location state machine for Grade A Lv 70 'Save the temple!' (Scout -> Go! -> White -> Black)."""
        if self.in_battle:
            return None
        recent_post_battle_ok = (
            self.last_nav_click_name in ("btn_mission_victory_ok", "btn_mission_success_ok", "dismiss_temple_defeat_ok")
            and (now - self.last_nav_click_at) < 0.85
        )

        # Priority 1: Location 2 White-and-Blue Monk MUST ALWAYS be approached before Black Monk
        white_res = self._inspect("npc_temple_white", frame, ox, oy)
        if white_res and white_res.matched:
            self._temple_white_absent_streak = 0
            self._temple_go_seen_at = 0.0
            self._temple_white_engaged = True
            white_out = self._handle_forest_walk_right(
                now,
                frame,
                ox,
                oy,
                "npc_temple_white",
                "jalan mendekati musuh baju putih dulu (WAJIB - Save the temple!)",
                "click_npc_temple_white",
            )
            if white_out is not None:
                return white_out
            if self.in_battle:
                return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")

        # Priority 2: Location 1 Lone Scout Ninja
        scout_out = self._handle_forest_walk_right(
            now,
            frame,
            ox,
            oy,
            "npc_temple_scout",
            "jalan mendekati musuh lokasi 1 (Save the temple!)",
            "click_npc_temple_scout",
        )
        if scout_out is not None:
            self._temple_go_seen_at = 0.0
            return scout_out
        if self.in_battle:
            return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")

        black_res = self._inspect("npc_temple_black", frame, ox, oy)

        # Priority 3: Blinking orange 'Go!' arrow -> walk to right edge to enter Location 2
        go_res = self._inspect("arrow_go_right", frame, ox, oy)
        if go_res and go_res.matched and go_res.center is not None:
            self._temple_go_seen_at = now
            self._temple_go_y = go_res.center[1]
        go_active = (
            not (black_res and black_res.matched)
            and (
                bool(go_res and go_res.matched)
                or (self._temple_go_seen_at > 0.0 and (now - self._temple_go_seen_at) < 5.5)
            )
        )
        if go_active:
            self.unknown_since = None
            if self.last_nav_click_name == "arrow_go_right" and (now - self.last_nav_click_at) < 0.16:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            sx0, sy0, sw, sh = self._get_stage_rect(frame)
            walk_x = ox + sx0 + int(round(sw * 0.96))
            raw_y = self._temple_go_y if self._temple_go_y is not None else (oy + sy0 + int(round(sh * 0.48)))
            walk_y = max(oy + sy0 + int(round(sh * 0.30)), min(oy + sy0 + int(round(sh * 0.72)), raw_y))
            go_target = MatchResult(
                name="arrow_go_right",
                matched=True,
                score=float(go_res.score) if (go_res and go_res.matched) else 1.0,
                box=(walk_x - 14, walk_y - 14, 28, 28),
                center=(walk_x, walk_y),
                reason="temple_go_right",
            )
            pt = self._perform_click(
                go_target,
                "ikuti panah Go! ke kanan menuju lokasi 2 (Save the temple!)",
                unhover=True,
                allow_self_heal=False,
            )
            self._note_walk_activity(now)
            self.last_nav_click_name = "arrow_go_right"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(self.config.post_action_wait_seconds)
            return StepOutcome(action="click_temple_go_right", clicked_template="arrow_go_right", click_point=pt)

        # Priority 4: Location 2 Black Monk (ONLY after White Monk is defeated or absent for >= 3 consecutive frames)
        if black_res and black_res.matched:
            self._temple_go_seen_at = 0.0
            if not self._temple_white_defeated:
                self._temple_white_absent_streak += 1
                if self._temple_white_absent_streak < 3:
                    self.unknown_since = None
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="wait_temple_white_check")
            black_out = self._handle_forest_walk_right(
                now,
                frame,
                ox,
                oy,
                "npc_temple_black",
                "jalan mendekati musuh baju hitam (Save the temple!)",
                "click_npc_temple_black",
            )
            if black_out is not None:
                return black_out
            if self.in_battle:
                return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")

        # Fallback only if NO map NPC / Go! arrow matched: detect battle transition during attack animations
        if not recent_post_battle_ok and self._has_active_battle_enemy_hud(frame, ox, oy):
            self._mark_in_battle(now)
            return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")

        return None

    def _find_legendary_weapon_jounin_target(
        self,
        enemies: Sequence[DetectedEnemyTarget],
        *,
        allow_structural_fallback: bool = True,
    ) -> DetectedEnemyTarget | None:
        """Identify the Toxic Village Jounin boss among alive Combat 3 enemies, or None if only minions remain."""
        if not enemies:
            return None
        # 1. Exact OCR / hint name match ('Toxic Village Jounin')
        for e in enemies:
            low_name = str(e.name or "").lower()
            if "jounin" in low_name or "jonin" in low_name:
                self._lw_jounin_defeated = False
                return e

        # 2. If all visible enemy names clearly read as Chunin/Genin (no Jounin), Jounin is defeated!
        named_minions = [
            e for e in enemies
            if ("chunin" in str(e.name or "").lower() or "genin" in str(e.name or "").lower())
        ]
        if named_minions and len(named_minions) == len(enemies):
            self._lw_jounin_defeated = True
            return None

        if not allow_structural_fallback:
            return None

        # 3. Structural fallback when OCR didn't read names cleanly:
        #    - 3 enemies alive => Boss is guaranteed alive (pick highest est_max_hp / est_cur_hp, or top-most slot)
        #    - 1-2 enemies alive => Boss only if not yet confirmed defeated AND clearly high max HP (>= 4800 or >= 1.45x other)
        if len(enemies) >= 3:
            self._lw_jounin_defeated = False
            return max(
                enemies,
                key=lambda e: (
                    int(e.est_max_hp or 0),
                    int(e.est_cur_hp or 0),
                    round(float(e.hp_ratio or 0.0), 3),
                    -int(e.click_point[1]),
                ),
            )
        if self._lw_jounin_defeated:
            return None
        max_hps = [int(e.est_max_hp or 0) for e in enemies]
        top_hp = max(max_hps) if max_hps else 0
        min_hp = min(max_hps) if max_hps else 0
        if top_hp >= 4800 or (len(enemies) == 2 and min_hp > 0 and top_hp >= int(min_hp * 1.45)):
            return max(enemies, key=lambda e: (int(e.est_max_hp or 0), int(e.est_cur_hp or 0)))
        return None

    def _handle_legendary_weapon_combat_turn(
        self,
        *,
        battle_num: int,
        hud: object | None,
        _get: Callable[[str], MatchResult | None],
        enemies: Sequence[DetectedEnemyTarget],
        primary_enemy_hp: float | None,
        equipped_skill_ids: tuple[str, ...],
        bloodline_skill_ids: tuple[str, ...],
        senjutsu_skill_ids: tuple[str, ...],
        effective_blocked: set[str],
    ) -> StepOutcome | None:
        """Ultra-fast high-ROI combat AI for Grade A Lv 78 'The Legendary Weapon'."""
        turn_idx = max(1, self.battle_turn_count)

        def _click_basic_attack(reason_txt: str, focus_enemy: DetectedEnemyTarget | None) -> StepOutcome | None:
            if focus_enemy is not None and len(enemies) >= 2:
                self._click_ai_enemy_target(focus_enemy, "lowest_hp", len(enemies))
            if hud is not None and hud.attack_slot.status == "ready" and "attack" not in effective_blocked:
                dec = CombatDecision(
                    action_key="attack",
                    skill_kind="attack",
                    slot=hud.attack_slot,
                    reason=reason_txt,
                )
                self.brain.record_skill_cast(
                    "attack",
                    turn_idx,
                    focus_enemy.hp_ratio if focus_enemy is not None else primary_enemy_hp,
                    hud.cp_ratio,
                )
                return self._execute_hud_decision(
                    dec,
                    action_prefix="lw78",
                    log_label=reason_txt,
                )
            atk_res = _get("btn_attack")
            if atk_res and atk_res.matched and "attack" not in effective_blocked:
                pt = self._perform_click(atk_res, reason_txt)
                self.action_taken_this_turn = True
                self.last_turn_action_kind = "attack"
                self.last_turn_action_at = self.clock()
                self.last_battle_activity_at = self.last_turn_action_at
                self.inputs.sleep(self.config.post_action_wait_seconds * 0.6)
                return StepOutcome(action="lw78_attack", clicked_template="btn_attack", click_point=pt)
            return None

        # Combat 1 & 2 (Toxic Village Chunin & Genin): pure fast Basic Attack (zero CP / animation waste!)
        if battle_num < 3:
            target_minion = (
                choose_ai_enemy_target(list(enemies), strategy="lowest_hp", prefer_finisher=True)
                if len(enemies) >= 2
                else (enemies[0] if enemies else None)
            )
            return _click_basic_attack(
                f"Lv78 Combat {battle_num} (Chunin/Genin darah tipis -> Attack biasa cepat)",
                target_minion,
            )

        # Combat 3: Check if Toxic Village Jounin boss is still alive!
        jounin = self._find_legendary_weapon_jounin_target(enemies)
        if jounin is None:
            # Only the 2 low-HP minions remain -> fast Basic Attack!
            target_minion = (
                choose_ai_enemy_target(list(enemies), strategy="lowest_hp", prefer_finisher=True)
                if len(enemies) >= 2
                else (enemies[0] if enemies else None)
            )
            return _click_basic_attack(
                "Lv78 Combat 3 (Jounin tumbang, 2 sisa darah tipis -> Attack biasa cepat)",
                target_minion,
            )

        # Toxic Village Jounin is ALIVE -> lock target onto Jounin and burst:
        # Priority: Hell Fire -> Extreme Starfire -> Flame Ghost -> random other ready jutsu -> fallback Attack!
        if len(enemies) >= 2:
            self._click_ai_enemy_target(jounin, "highest_hp", len(enemies))

        if hud is not None and not self.restriction_seen_this_turn:
            priority_queries = ("hell fire", "extreme starfire", "flame ghost")
            priority_slot_keys: list[tuple[str, str]] = []
            for q in priority_queries:
                b_idx = resolve_skill_name_to_slot(q, equipped_skill_ids, self.base_dir)
                if b_idx is not None:
                    b_key = f"B{b_idx}"
                    if b_key in hud.basic_slots and b_key not in effective_blocked:
                        st = hud.basic_slots[b_key]
                        if st.status == "ready":
                            priority_slot_keys.append((b_key, q))
                            continue
                t_idx = resolve_talent_name_to_slot(q, bloodline_skill_ids, senjutsu_skill_ids, self.base_dir)
                if t_idx is not None:
                    t_key = f"T{t_idx}"
                    if t_key in hud.talent_slots and t_key not in effective_blocked:
                        st_t = hud.talent_slots[t_key]
                        if st_t.status == "ready":
                            priority_slot_keys.append((t_key, q))

            chosen_key: str | None = None
            chosen_slot = None
            chosen_kind = "basic"
            chosen_label = ""
            if priority_slot_keys:
                chosen_key, q_label = priority_slot_keys[0]
                if chosen_key.startswith("B"):
                    chosen_slot = hud.basic_slots[chosen_key]
                    chosen_kind = "basic"
                else:
                    chosen_slot = hud.talent_slots[chosen_key]
                    chosen_kind = "talent"
                chosen_label = f"Lv78 Boss Jounin -> Burst '{q_label.title()}' [{chosen_key}]"
            else:
                # Random among remaining ready basic jutsu (then ready talents if basics are on CD)
                other_basic = [
                    (k, s)
                    for k, s in hud.basic_slots.items()
                    if s.status == "ready" and k not in effective_blocked
                ]
                if other_basic:
                    chosen_key, chosen_slot = self.rng.choice(other_basic)
                    chosen_kind = "basic"
                    chosen_label = f"Lv78 Boss Jounin -> Jutsu lain acak [{chosen_key}]"
                else:
                    other_talent = [
                        (k, s)
                        for k, s in hud.talent_slots.items()
                        if s.status == "ready" and k not in effective_blocked
                    ]
                    if other_talent:
                        chosen_key, chosen_slot = self.rng.choice(other_talent)
                        chosen_kind = "talent"
                        chosen_label = f"Lv78 Boss Jounin -> Talent lain acak [{chosen_key}]"

            if chosen_key is not None and chosen_slot is not None:
                dec = CombatDecision(
                    action_key=chosen_key,
                    skill_kind=chosen_kind,
                    slot=chosen_slot,
                    reason=chosen_label,
                )
                self._battle_slot_last_cast_turn[chosen_key] = turn_idx
                self.brain.record_skill_cast(
                    chosen_key,
                    turn_idx,
                    jounin.hp_ratio,
                    hud.cp_ratio,
                )
                return self._execute_hud_decision(
                    dec,
                    action_prefix="lw78_boss",
                    log_label=chosen_label,
                )

        # Fallback if restricted / all skills on CD / low CP -> Basic Attack on Jounin
        return _click_basic_attack("Lv78 Boss Jounin (skill CD/CP habis -> Attack biasa)", jounin)

    def _handle_legendary_weapon_map(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Ultra-fast 2-location state machine for Grade A Lv 78 'The Legendary Weapon'.

        Flow: Loc1 Ninja -> Go! Cave Doorway -> Loc2 Lower Brown Ninja FIRST -> Loc2 Upper Jounin Boss.
        """
        if self.in_battle:
            return None
        recent_post_battle_ok = (
            self.last_nav_click_name in ("btn_mission_victory_ok", "btn_mission_success_ok")
            and (now - self.last_nav_click_at) < 0.85
        )

        in_loc2 = bool(self._lw_brown_engaged or self._lw_brown_defeated or self._lw_boss_engaged)

        # Priority 1: Location 1 Canyon Ninja (Combat 1) — skip scanning Loc1 once confirmed inside Location 2 cave!
        if not in_loc2:
            loc1_out = self._handle_forest_walk_right(
                now,
                frame,
                ox,
                oy,
                "npc_toxic_loc1",
                "jalan mendekati musuh lokasi 1 (The Legendary Weapon)",
                "click_npc_toxic_loc1",
                check_battle_fallback=False,
            )
            if loc1_out is not None:
                self._lw_go_seen_at = 0.0
                return loc1_out

        # Priority 2: Location 2 Lower Brown Ninja MUST ALWAYS be engaged before Upper Jounin Boss
        # (Skip once already defeated so dark cave rocks can never pull character away from Jounin!)
        brown_res = (
            None
            if self._lw_brown_defeated
            else self._inspect("npc_toxic_cave_brown", frame, ox, oy)
        )
        if brown_res and brown_res.matched:
            self._lw_brown_absent_streak = 0
            self._lw_go_seen_at = 0.0
            self._lw_brown_engaged = True
            self._lw_boss_engaged = False
            brown_out = self._handle_forest_walk_right(
                now,
                frame,
                ox,
                oy,
                "npc_toxic_cave_brown",
                "jalan mendekati musuh baju coklat bawah dulu (WAJIB - The Legendary Weapon)",
                "click_npc_toxic_cave_brown",
                pre_matched=brown_res,
                check_battle_fallback=False,
            )
            if brown_out is not None:
                return brown_out

        jounin_res = self._inspect("npc_toxic_jounin", frame, ox, oy)

        # Priority 3: Blinking orange 'Go!' arrow -> walk INTO THE DARK CAVE DOORWAY (below-left of arrow, NOT onto right pillar!)
        go_res = None
        if not in_loc2 and not (jounin_res and jounin_res.matched):
            go_res = self._inspect("arrow_toxic_go", frame, ox, oy)
            if not (go_res and go_res.matched):
                go_res = self._inspect("arrow_go_right", frame, ox, oy)
            if go_res and go_res.matched and go_res.center is not None:
                self._lw_go_seen_at = now
                self._lw_go_x = go_res.center[0]
                self._lw_go_y = go_res.center[1]
        go_active = (
            not in_loc2
            and not (brown_res and brown_res.matched)
            and not (jounin_res and jounin_res.matched)
            and (
                bool(go_res and go_res.matched)
                or (self._lw_go_seen_at > 0.0 and (now - self._lw_go_seen_at) < 5.5)
            )
        )
        if go_active:
            self.unknown_since = None
            if self.last_nav_click_name == "arrow_toxic_go" and (now - self.last_nav_click_at) < 0.10:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            sx0, sy0, sw, sh = self._get_stage_rect(frame)
            sc = max(0.60, float(sw) / 960.0)
            # Cave doorway floor is directly below-left of the 'Go!' arrow (between the two stone pillars)
            raw_x = (
                self._lw_go_x - int(round(45.0 * sc))
                if self._lw_go_x is not None
                else (ox + sx0 + int(round(sw * 0.84)))
            )
            raw_y = (
                self._lw_go_y + int(round(78.0 * sc))
                if self._lw_go_y is not None
                else (oy + sy0 + int(round(sh * 0.52)))
            )
            walk_x = max(ox + sx0 + int(round(sw * 0.74)), min(ox + sx0 + int(round(sw * 0.88)), raw_x))
            walk_y = max(oy + sy0 + int(round(sh * 0.42)), min(oy + sy0 + int(round(sh * 0.66)), raw_y))
            go_target = MatchResult(
                name="arrow_toxic_go",
                matched=True,
                score=float(go_res.score) if (go_res and go_res.matched) else 1.0,
                box=(walk_x - 14, walk_y - 14, 28, 28),
                center=(walk_x, walk_y),
                reason="legendary_weapon_cave_doorway",
            )
            pt = self._perform_click(
                go_target,
                "masuk ke pintu gua lokasi 2 (bawah-kiri panah Go! - The Legendary Weapon)",
                unhover=False,
                allow_self_heal=False,
            )
            self._note_walk_activity(now)
            self._story_nudge_count = 0
            self.last_nav_click_name = "arrow_toxic_go"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(min(0.012, self.config.post_action_wait_seconds))
            return StepOutcome(action="click_lw_go_right", clicked_template="arrow_toxic_go", click_point=pt)

        # Priority 4: Location 2 Upper Toxic Village Jounin Boss (ONLY after Lower Brown Ninja is defeated or absent >= 2 frames)
        if jounin_res and jounin_res.matched:
            self._lw_go_seen_at = 0.0
            if not self._lw_brown_defeated:
                self._lw_brown_absent_streak += 1
                if self._lw_brown_absent_streak < 2:
                    self.unknown_since = None
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="wait_lw_brown_check")
            self._lw_boss_engaged = True
            jounin_out = self._handle_forest_walk_right(
                now,
                frame,
                ox,
                oy,
                "npc_toxic_jounin",
                "jalan mendekati bos Toxic Village Jounin di atas (The Legendary Weapon)",
                "click_npc_toxic_jounin",
                pre_matched=jounin_res,
                check_battle_fallback=False,
            )
            if jounin_out is not None:
                return jounin_out

        if not recent_post_battle_ok and self._has_active_battle_enemy_hud(frame, ox, oy):
            self._mark_in_battle(now)
            return self._handle_combat_turn(now, frame, ox, oy) or StepOutcome(action="wait_battle_turn")

        return None

    def _handle_character_select_grid(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Select character slot 1..6 on popup_select_character and click Play."""
        char_hdr = locate_select_character_banner(
            frame, self.matcher, self.templates, offset_x=ox, offset_y=oy
        )
        if char_hdr is None or char_hdr.box is None:
            self._char_select_since = None
            self._char_select_attempts = 0
            return None
        if self.in_battle:
            self._reset_battle_state()
        self.unknown_since = None
        if self._char_select_since is None:
            self._char_select_since = now

        if (
            not self.dry_run
            and self._char_select_attempts >= 8
            and (now - self._char_select_since) >= 60.0
            and (self.last_recovery_at == 0.0 or (now - self.last_recovery_at) >= 120.0)
        ):
            self.last_recovery_at = now
            reason_txt = (
                f"Auto-Recovery stuck di Select Character "
                f"({self._char_select_attempts}x percobaan, {int(now - self._char_select_since)} detik)"
            )
            if self._trigger_browser_reload(
                now,
                reason=reason_txt,
                is_recovery=True,
                frame=frame,
            ):
                return StepOutcome(action="auto_recover_reload")

        slot = min(6, max(1, int(self.config.character_slot)))
        if (
            self._char_slot_clicked_at is None
            or self._char_slot_clicked_num != slot
            or (now - self._char_slot_clicked_at) > 3.0
        ):
            slot_box = compute_character_slot_box(char_hdr.box, slot)
            slot_match = MatchResult(
                name=f"character_slot_{slot}",
                matched=True,
                score=1.0,
                box=slot_box,
                center=(slot_box[0] + slot_box[2] // 2, slot_box[1] + slot_box[3] // 2),
                reason="select_character_grid",
            )
            self._char_select_attempts += 1
            if self._char_select_attempts >= 3 and (now - self._char_select_recalibrated_at) >= 15.0:
                recal = getattr(self.screen, "force_recalibrate", None)
                if callable(recal):
                    recal()
                    self._char_select_recalibrated_at = now
                    logger.info(
                        "Recalibrasi crop/skala browser dipicu setelah %dx percobaan Select Character.",
                        self._char_select_attempts,
                    )
            pt = self._perform_click(slot_match, f"pilih Karakter Slot #{slot}")
            self._char_slot_clicked_at = self.clock()
            self._char_slot_clicked_num = slot
            self.inputs.sleep(max(0.25, self.config.post_action_wait_seconds))
            return StepOutcome(
                action=f"select_character_{slot}",
                clicked_template=slot_match.name,
                click_point=pt,
            )

        play_btn = detect_character_play_button(
            frame,
            self.matcher,
            self.templates,
            header_box=char_hdr.box,
            offset_x=ox,
            offset_y=oy,
            prefer_anchor_fallback=(
                self._char_select_attempts >= 4 and self._char_select_attempts % 2 == 0
            ),
        )
        if play_btn is not None:
            if self.last_nav_click_name == "btn_play_character" and (now - self.last_nav_click_at) < 2.2:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_play_character")
            self.left_main_menu = False
            self._reset_recruit_state()
            self._char_slot_clicked_at = None
            self._char_select_attempts += 1
            if self._char_select_attempts >= 3 and (now - self._char_select_recalibrated_at) >= 15.0:
                recal = getattr(self.screen, "force_recalibrate", None)
                if callable(recal):
                    recal()
                    self._char_select_recalibrated_at = now
                    logger.info(
                        "Recalibrasi crop/skala browser dipicu setelah %dx percobaan Select Character.",
                        self._char_select_attempts,
                    )
            pt = self._perform_click(play_btn, f"klik Play untuk Slot #{slot}")
            self.last_nav_click_name = "btn_play_character"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.35, self.config.post_action_wait_seconds))
            return StepOutcome(
                action="click_play_character",
                clicked_template="btn_play_character",
                click_point=pt,
            )
        self.inputs.sleep(self.config.poll_interval_seconds)
        return StepOutcome(action="wait_character_play")

    def _handle_eudemon_navigation(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Navigate Village -> Hunting House -> Eudemon Garden -> Monster -> Green Battle."""
        hdr_local = locate_eudemon_header(frame, self.matcher, self.templates, offset_x=0, offset_y=0)
        if hdr_local is not None and hdr_local.box is not None:
            self.unknown_since = None
            monster_key = normalize_eudemon_monster(self.config.eudemon_monster)
            _mk, monster_label, monster_tmpl, target_page, target_row = EUDEMON_MONSTER_BY_KEY[monster_key]

            current_page = detect_eudemon_page(frame, self.matcher, self.templates, header_box=hdr_local.box)
            if current_page is not None and current_page != target_page:
                direction = "next" if target_page > current_page else "prev"
                arrow = locate_eudemon_page_arrow(
                    frame,
                    self.matcher,
                    self.templates,
                    direction,
                    header_box=hdr_local.box,
                    offset_x=ox,
                    offset_y=oy,
                )
                if arrow is not None:
                    nav_key = f"eudemon_page_{direction}"
                    if self.last_nav_click_name == nav_key and (now - self.last_nav_click_at) < 0.75:
                        self.inputs.sleep(self.config.poll_interval_seconds)
                        return StepOutcome(action="debounce_nav")
                    pt = self._perform_click(
                        arrow,
                        f"pindah ke halaman {target_page}/2 Eudemon Garden",
                    )
                    self.monster_selected_this_round = False
                    self._disabled_battle_since = None
                    self.last_nav_click_name = nav_key
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action=nav_key,
                        clicked_template=arrow.name,
                        click_point=pt,
                    )

            selected_row = detect_eudemon_selected_row(frame, hdr_local.box)
            battle_res = self._inspect("btn_eudemon_battle", frame, ox, oy)
            need_select = (
                (selected_row is not None and selected_row != target_row)
                or (selected_row is None and not self.monster_selected_this_round)
            )
            if need_select:
                mon_res = detect_eudemon_monster_row(
                    frame,
                    self.matcher,
                    self.templates,
                    monster_key,
                    header_box=hdr_local.box,
                    offset_x=ox,
                    offset_y=oy,
                )
                if mon_res.matched:
                    if self.last_nav_click_name == monster_tmpl and (now - self.last_nav_click_at) < 0.70:
                        self.inputs.sleep(self.config.poll_interval_seconds)
                        return StepOutcome(action="debounce_nav")
                    pt = self._perform_click(mon_res, f"pilih monster {monster_label}")
                    self.monster_selected_this_round = True
                    self._disabled_battle_since = None
                    self.last_nav_click_name = monster_tmpl
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action=f"select_monster_{monster_key}",
                        clicked_template=monster_tmpl,
                        click_point=pt,
                    )
            else:
                self.monster_selected_this_round = True

            if battle_res and battle_res.matched:
                if self.last_nav_click_name == "btn_eudemon_battle" and (now - self.last_nav_click_at) < 0.45:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                self._disabled_battle_since = None
                self.recruit_done_this_round = True
                self.left_main_menu = True
                pt = self._perform_click(battle_res, f"mulai Battle vs {monster_label}")
                self.last_nav_click_name = "btn_eudemon_battle"
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(
                    action="click_eudemon_battle",
                    clicked_template="btn_eudemon_battle",
                    click_point=pt,
                )

            if is_eudemon_battle_disabled(frame, self.matcher, self.templates, header_box=hdr_local.box):
                if self._disabled_battle_since is None:
                    self._disabled_battle_since = now
                elif (now - self._disabled_battle_since) >= 2.5:
                    if self._advance_full_daily_chain("eudemon_done"):
                        return StepOutcome(action="daily_chain_advance")
                    logger.warning(
                        "Kesempatan battle untuk %s habis (x0 / tombol Battle abu-abu).",
                        monster_label,
                    )
                    self.stop_reason = StopReason.OUT_OF_ATTEMPTS
                    return StepOutcome(action="stop", stop_reason=self.stop_reason)
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="wait_battle_button_ready")

        for nav_name, desc, action_label in (
            ("btn_eudemon_garden", "pilih Eudemon Garden", "click_eudemon_garden"),
            ("btn_hunting_house", "pilih Hunting House", "click_hunting_house"),
        ):
            res = self._inspect(nav_name, frame, ox, oy)
            if not (res and res.matched):
                continue

            if nav_name == "btn_hunting_house":
                if self.left_main_menu:
                    self.left_main_menu = False
                    self._reset_recruit_state()
                    if not self.dry_run and not self.run_counted_this_cycle and self.current_run_started_at is not None:
                        self.runs_completed += 1
                        self.run_counted_this_cycle = True
                        dur = now - self.current_run_started_at
                        self.current_run_started_at = None
                        self._on_mission_cycle_completed(dur)
                        self._last_hud_scan_at = 0.0
                        logger.info("Misi #%d selesai (kembali ke desa).", self.runs_completed)
                if self._maybe_periodic_or_proactive_refresh(now, frame):
                    return StepOutcome(action="auto_refresh_reload")
                recruit_outcome = self._handle_friend_recruit(now, frame, ox, oy)
                if recruit_outcome is not None:
                    return recruit_outcome
                self.run_counted_this_cycle = False
                if self.current_run_started_at is None:
                    self.current_run_started_at = now
            else:
                self.recruit_done_this_round = True

            self.unknown_since = None
            if self.last_nav_click_name == nav_name and (now - self.last_nav_click_at) < 0.40:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            self.monster_selected_this_round = False
            self._disabled_battle_since = None
            pt = self._perform_click(res, desc)
            self.last_nav_click_name = nav_name
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(self.config.post_action_wait_seconds)
            return StepOutcome(action=action_label, clicked_template=nav_name, click_point=pt)

        return None

    def _handle_story_continue(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Click story cutscene 'click anywhere to continue' banner rapidly — even mid-fade/blink!"""
        tmpl = self.templates.get("banner_click_continue")
        if tmpl is None:
            return None
        fh, fw = frame.shape[:2]
        cont: MatchResult | None = None
        roi_box: tuple[int, int, int, int] | None = None
        if fh >= int(round(min(fw, 960) * 1.15)) or fw >= 1150:
            sx0, sy0, sw, sh = self._get_stage_rect(frame)
            if sw >= 400 and sh >= 300:
                rx0 = max(0, sx0 + int(round(sw * 0.14)))
                rx1 = min(fw, sx0 + int(round(sw * 0.86)))
                ry0 = max(0, sy0 + int(round(sh * 0.54)))
                ry1 = min(fh, sy0 + sh + 40)
                if (rx1 - rx0) >= tmpl.width and (ry1 - ry0) >= tmpl.height:
                    roi_box = (rx0, ry0, rx1, ry1)
                    cont = self.matcher.inspect(
                        frame[ry0:ry1, rx0:rx1],
                        tmpl,
                        offset_x=ox + rx0,
                        offset_y=oy + ry0,
                    )
        elif fh >= 240 and tmpl.height < (fh - fh // 2):
            rx0 = max(0, int(round(fw * 0.10)))
            rx1 = min(fw, int(round(fw * 0.90)))
            ry0 = fh // 2
            ry1 = fh
            if (rx1 - rx0) >= tmpl.width and (ry1 - ry0) >= tmpl.height:
                roi_box = (rx0, ry0, rx1, ry1)
                cont = self.matcher.inspect(
                    frame[ry0:ry1, rx0:rx1],
                    tmpl,
                    offset_x=ox + rx0,
                    offset_y=oy + ry0,
                )

        # Fade-tolerant grayscale shape NCC fallback: catches Ninja Saga's blinking 'click anywhere to continue'
        # immediately even at 30%-60% alpha fade (zero wait for full brightness peak!).
        if not (cont and cont.matched) and roi_box is not None:
            rx0, ry0, rx1, ry1 = roi_box
            roi_gray = cv2.cvtColor(frame[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
            t_gray = (
                tmpl.full_gray
                if tmpl.full_gray is not None
                else cv2.cvtColor(tmpl.bgr, cv2.COLOR_BGR2GRAY)
            )
            if roi_gray.shape[0] >= t_gray.shape[0] and roi_gray.shape[1] >= t_gray.shape[1]:
                res_ncc = cv2.matchTemplate(roi_gray, t_gray, cv2.TM_CCOEFF_NORMED)
                _, max_ncc, _, max_loc = cv2.minMaxLoc(res_ncc)
                if np.isfinite(max_ncc) and float(max_ncc) >= 0.76:
                    lx, ly = int(max_loc[0]), int(max_loc[1])
                    patch_g = roi_gray[ly : ly + t_gray.shape[0], lx : lx + t_gray.shape[1]]
                    if float(patch_g.std()) >= 8.0:
                        bx = ox + rx0 + lx
                        by = oy + ry0 + ly
                        cont = MatchResult(
                            name="banner_click_continue",
                            matched=True,
                            score=float(max_ncc),
                            box=(bx, by, int(t_gray.shape[1]), int(t_gray.shape[0])),
                            center=(bx + int(t_gray.shape[1]) // 2, by + int(t_gray.shape[0]) // 2),
                            reason="fade_ncc_story_continue",
                        )

        if not (cont and cont.matched):
            cont = self._inspect("banner_click_continue", frame, ox, oy, allow_scale_probe=False)
        if not (cont and cont.matched):
            return None
        self.unknown_since = None
        if self.in_battle:
            self._reset_battle_state()
        fast_story = self._effective_mission_mode() in ("blacksmith_trouble", "rock_village", "fierce_cats", "save_the_temple", "the_legendary_weapon")
        cont_debounce = 0.012 if fast_story else 0.03
        if self.last_nav_click_name == "banner_click_continue" and (now - self.last_nav_click_at) < cont_debounce:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        pt = self._perform_click(cont, "klik layar cerita ('click anywhere to continue')")
        self.last_nav_click_name = "banner_click_continue"
        self.last_nav_click_at = self.clock()
        self._last_story_continue_at = self.last_nav_click_at
        self._story_nudge_count = 0
        self._sticky_forest_npc = None
        self._sticky_generic_walk = None
        self._exhausted_walk_spots.clear()
        self.inputs.sleep(min(0.010, self.config.post_action_wait_seconds * 0.15))
        return StepOutcome(
            action="click_story_continue",
            clicked_template="banner_click_continue",
            click_point=pt,
        )

    def _capture_page_flip_thumb(
        self,
        frame: np.ndarray,
        next_res: MatchResult | None = None,
        ox: int = 0,
        oy: int = 0,
    ) -> np.ndarray | None:
        """Capture a crisp grayscale thumbnail of Mission Scroll rows + page counter (ignoring static wood)."""
        if frame.ndim < 2 or frame.shape[0] < 36 or frame.shape[1] < 48:
            return None
        h, w = frame.shape[:2]
        roi = None
        if (
            next_res is not None
            and next_res.matched
            and next_res.center is not None
            and next_res.box is not None
        ):
            sc = self._mission_ui_scale(frame, next_res.box, "btn_mission_next_page")
            nx, ny = next_res.center
            rx0 = max(0, nx - ox - int(round(415.0 * sc)))
            rx1 = min(w, nx - ox - int(round(25.0 * sc)))
            ry0 = max(0, ny - oy - int(round(295.0 * sc)))
            ry1 = min(h, ny - oy + int(round(18.0 * sc)))
            if (rx1 - rx0) >= 80 and (ry1 - ry0) >= 60:
                roi = frame[ry0:ry1, rx0:rx1]
        if roi is None and (h >= int(round(min(w, 960) * 1.15)) or w >= 1150):
            sx0, sy0, sw, sh = self._get_stage_rect(frame)
            if sw >= 400 and sh >= 300:
                rx0 = max(0, sx0 + int(sw * 0.46))
                rx1 = min(w, sx0 + int(sw * 0.88))
                ry0 = max(0, sy0 + int(sh * 0.18))
                ry1 = min(h, sy0 + int(sh * 0.62))
                if rx1 > rx0 + 16 and ry1 > ry0 + 16:
                    roi = frame[ry0:ry1, rx0:rx1]
        if roi is None or roi.size == 0:
            roi = frame[int(h * 0.20) : int(h * 0.65), int(w * 0.46) : int(w * 0.88)]
        if roi.size == 0:
            roi = frame[h // 6 : (5 * h) // 6, w // 6 : (5 * w) // 6]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        return np.ascontiguousarray(cv2.resize(gray, (144, 108), interpolation=cv2.INTER_AREA))

    @staticmethod
    def _is_same_scroll_page(
        prev_thumb: np.ndarray | None,
        cur_thumb: np.ndarray | None,
    ) -> bool:
        """Compare two Mission Scroll thumbnails without misclassifying distinct brown-banner pages as identical."""
        if prev_thumb is None or cur_thumb is None:
            return False
        if cur_thumb.shape != prev_thumb.shape:
            return False
        abs_diff = np.abs(cur_thumb.astype(np.int16) - prev_thumb.astype(np.int16))
        mean_diff = float(abs_diff.mean())
        changed_ratio = float((abs_diff >= 16).mean())
        return bool(mean_diff < 1.8 and changed_ratio < 0.008)

    def _page_flip_debounce_seconds(
        self,
        frame: np.ndarray,
        next_res: MatchResult | None = None,
        ox: int = 0,
        oy: int = 0,
    ) -> float:
        """Wait calmly for real Ruffle page renders when content changed, else use latency-tuned lag guard."""
        is_live_cdp = hasattr(self.screen, "session")
        cur = self._capture_page_flip_thumb(frame, next_res=next_res, ox=ox, oy=oy)
        if (
            cur is not None
            and self._last_page_flip_thumb is not None
            and cur.shape == self._last_page_flip_thumb.shape
            and not self._is_same_scroll_page(self._last_page_flip_thumb, cur)
        ):
            if self.last_nav_click_name == "btn_mission_next_page" and self.last_nav_click_at > 0.0:
                self.brain.record_transition_latency("page_flip", self.clock() - self.last_nav_click_at)
            if is_live_cdp:
                return 0.02
            return 0.22 if self.config.post_action_wait_seconds >= 0.10 else 0.025
        if is_live_cdp:
            return 0.16
        if self.config.post_action_wait_seconds >= 0.10:
            return max(0.38, self.brain.get_tuned_debounce("page_flip", 0.38, 0.32, 0.50))
        return self.brain.get_tuned_debounce("page_flip", 0.15, 0.08, 0.22)

    def _handle_grade_a_confirm(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Confirm selected Grade A Mission popup via green checkmark OK."""
        if self.in_battle:
            return None
        eff_mode = self._effective_mission_mode()
        confirm_ready = False
        row_tmpl_map = {
            "rock_village": "mission_rock_village",
            "fierce_cats": "mission_fierce_cats",
            "save_the_temple": "mission_save_the_temple",
            "the_legendary_weapon": "mission_legendary_weapon",
            "blacksmith_trouble": "mission_blacksmith_trouble",
        }
        target_row_tmpl = row_tmpl_map.get(eff_mode)
        if eff_mode == "assassins_plot":
            confirm_txt = self._inspect("mission_assassins_confirm", frame, ox, oy)
            confirm_ready = bool(confirm_txt and confirm_txt.matched)
        else:
            ok_cand = self._inspect("btn_mission_confirm_ok", frame, ox, oy)
            if ok_cand and ok_cand.matched:
                next_arrow = self._inspect("btn_mission_next_page", frame, ox, oy)
                target_row = self._inspect(target_row_tmpl, frame, ox, oy) if target_row_tmpl else None
                grade_btn = self._inspect("btn_grade_a_mission", frame, ox, oy)
                confirm_ready = not (
                    (next_arrow and next_arrow.matched)
                    or (target_row and target_row.matched)
                    or (grade_btn and grade_btn.matched)
                )

        if not confirm_ready:
            return None

        self.unknown_since = None
        if self.last_nav_click_name == "btn_mission_confirm_ok" and (now - self.last_nav_click_at) < 0.12:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        confirm_meta = {
            "blacksmith_trouble": ("mulai misi 'Blacksmith's Trouble' (centang hijau)", "confirm_blacksmith_trouble"),
            "rock_village": ("mulai misi 'Request from the Rock Village' (centang hijau)", "confirm_rock_village"),
            "fierce_cats": ("mulai misi 'Fierce Cats Gone Wild' (centang hijau)", "confirm_fierce_cats"),
            "save_the_temple": ("mulai misi 'Save the temple!' (centang hijau)", "confirm_save_the_temple"),
            "the_legendary_weapon": ("mulai misi 'The Legendary Weapon' (centang hijau)", "confirm_the_legendary_weapon"),
            "assassins_plot": ("mulai misi 'The Assassins' Plot' (centang hijau)", "confirm_assassins_plot"),
        }
        c_spec = self._active_custom_mission()
        if eff_mode in confirm_meta:
            confirm_desc, confirm_action = confirm_meta[eff_mode]
        elif c_spec is not None:
            confirm_desc = f"mulai misi '{c_spec.label}' (centang hijau)"
            confirm_action = f"confirm_{c_spec.key}"
        else:
            confirm_desc = f"mulai misi '{self.config.mission_name}' (centang hijau)"
            confirm_action = "confirm_custom_mission"
        builtin_confirm_titles = {
            "blacksmith_trouble": "Blacksmith's Trouble",
            "rock_village": "Request from the Rock Village",
            "fierce_cats": "Fierce Cats Gone Wild",
            "save_the_temple": "Save the temple!",
            "the_legendary_weapon": "The Legendary Weapon",
            "assassins_plot": "The Assassins' Plot",
        }
        expected_confirm_title = (
            extract_clean_mission_title_name(c_spec.label)
            if c_spec is not None
            else builtin_confirm_titles.get(eff_mode, "")
        )
        for ok_name in ("btn_mission_confirm_ok", "btn_mission_victory_ok", "btn_level_up_ok"):
            ok_btn = self._inspect(ok_name, frame, ox, oy)
            if ok_btn and ok_btn.matched:
                just_clicked_dedicated_row = bool(
                    target_row_tmpl
                    and self.last_nav_click_name == target_row_tmpl
                    and (now - self.last_nav_click_at) < 2.5
                )
                if (
                    ok_name == "btn_mission_confirm_ok"
                    and ok_btn.box is not None
                    and expected_confirm_title
                    and not just_clicked_dedicated_row
                    and self.config.mission_mode != "daily_tp_routine"
                    and self._confirm_wrong_title_backs < 3
                ):
                    scale = self._mission_ui_scale(frame, ok_btn.box, "btn_mission_confirm_ok")
                    tx0, ty0, tx1, ty1 = compute_confirm_modal_title_box(
                        ok_btn.box, frame.shape, scale, ox=ox, oy=oy
                    )
                    title_crop = frame[ty0:ty1, tx0:tx1]
                    if preprocess_outlined_title_crop(title_crop) is not None:
                        ocr_list = ocr_title_crops_batch([title_crop])
                        ocr_txt = ocr_list[0].strip() if ocr_list else ""
                        if (
                            len(normalize_mission_title(ocr_txt)) >= 4
                            and not is_mission_title_match(ocr_txt, expected_confirm_title)
                        ):
                            logger.warning(
                                "Judul detail misi '%s' tidak cocok target '%s' — klik Back untuk pilih ulang.",
                                ocr_txt,
                                expected_confirm_title,
                            )
                            ocx = ok_btn.center[0] if ok_btn.center is not None else (ok_btn.box[0] + ok_btn.box[2] // 2)
                            ocy = ok_btn.center[1] if ok_btn.center is not None else (ok_btn.box[1] + ok_btn.box[3] // 2)
                            back_x = max(ox + 16, ocx - int(round(383.0 * scale)))
                            back_target = MatchResult(
                                name="btn_mission_confirm_back",
                                matched=True,
                                score=1.0,
                                box=(back_x - 16, ocy - 16, 32, 32),
                                center=(back_x, ocy),
                                reason="wrong_confirm_title_back",
                            )
                            pt_back = self._perform_click(
                                back_target,
                                f"kembali karena judul misi bukan '{expected_confirm_title}'",
                                allow_self_heal=False,
                            )
                            self._confirm_wrong_title_backs += 1
                            self._title_scan_cached_texts = None
                            self._last_page_flip_thumb = None
                            self.last_nav_click_name = "reject_wrong_mission_confirm"
                            self.last_nav_click_at = self.clock()
                            self.inputs.sleep(max(0.15, self.config.post_action_wait_seconds))
                            return StepOutcome(
                                action="reject_wrong_mission_confirm",
                                clicked_template="btn_mission_confirm_back",
                                click_point=pt_back,
                            )
                pt = self._perform_click(ok_btn, confirm_desc)
                self.left_main_menu = True
                if self.current_run_started_at is None:
                    self.current_run_started_at = now
                self.in_assassins_boss_wave = False
                self._mission_other_tab_clicked = False
                self._last_grade_a_box = None
                self._mission_grade_anchor_box = None
                self._last_page_flip_thumb = None
                self._tp_routine_row_select_attempts = 0
                self._reset_title_scan_state(reset_backs=True)
                self.last_nav_click_name = "btn_mission_confirm_ok"
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(min(0.02, self.config.post_action_wait_seconds))
                return StepOutcome(
                    action=confirm_action,
                    clicked_template=ok_name,
                    click_point=pt,
                )
        return None

    def _handle_builtin_grade_a_scroll_list(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Select built-in Grade A mission by template or WinRT OCR fallback, or flip/reset scroll pages safely."""
        eff_mode = self._effective_mission_mode()
        target_mission_map = {
            "blacksmith_trouble": ("mission_blacksmith_trouble", "pilih misi 'Blacksmith's Trouble'", "select_blacksmith_trouble"),
            "rock_village": ("mission_rock_village", "pilih misi 'Request from the Rock Village'", "select_rock_village"),
            "fierce_cats": ("mission_fierce_cats", "pilih misi 'Fierce Cats Gone Wild'", "select_fierce_cats"),
            "save_the_temple": ("mission_save_the_temple", "pilih misi 'Save the temple!'", "select_save_the_temple"),
            "the_legendary_weapon": ("mission_legendary_weapon", "pilih misi 'The Legendary Weapon'", "select_the_legendary_weapon"),
            "assassins_plot": ("mission_assassins_plot", "pilih misi 'The Assassins' Plot'", "select_assassins_plot"),
        }
        builtin_titles = {
            "blacksmith_trouble": "Blacksmith's Trouble",
            "rock_village": "Request from the Rock Village",
            "fierce_cats": "Fierce Cats Gone Wild",
            "save_the_temple": "Save the temple!",
            "the_legendary_weapon": "The Legendary Weapon",
            "assassins_plot": "The Assassins' Plot",
        }
        if eff_mode not in target_mission_map:
            return None
        target_tmpl_name, target_desc, target_act = target_mission_map[eff_mode]
        builtin_title = builtin_titles.get(eff_mode, "")

        nxt_chk = self._inspect("btn_mission_next_page", frame, ox, oy)
        if nxt_chk and nxt_chk.matched:
            wrong_grade_out = self._maybe_exit_wrong_grade_scroll("grade_a", now, frame, ox, oy, nxt_chk)
            if wrong_grade_out is not None:
                return wrong_grade_out

        row_res = self._inspect(target_tmpl_name, frame, ox, oy)
        if row_res and row_res.matched:
            self.unknown_since = None
            if self.in_battle:
                self._reset_battle_state()
            if self.last_nav_click_name == target_tmpl_name and (now - self.last_nav_click_at) < 0.12:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            self.recruit_done_this_round = True
            self.left_main_menu = True
            self._last_page_flip_thumb = None
            self._custom_page_flips = 0
            self._title_scan_same_page_flips = 0
            pt = self._perform_click(row_res, target_desc)
            self.last_nav_click_name = target_tmpl_name
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(
                min(0.015, self.config.post_action_wait_seconds)
                if self.config.post_action_wait_seconds < 0.10
                else self.config.post_action_wait_seconds
            )
            return StepOutcome(action=target_act, clicked_template=target_tmpl_name, click_point=pt)

        if not (nxt_chk and nxt_chk.matched):
            return None

        self.unknown_since = None
        if self.in_battle:
            saved_flips = self._custom_page_flips
            self._reset_battle_state()
            self._custom_page_flips = saved_flips

        assert nxt_chk.box is not None and nxt_chk.center is not None
        builtin_target_flips = {
            "rock_village": 0,
            "blacksmith_trouble": 1,
            "fierce_cats": 3,
            "assassins_plot": 4,
            "save_the_temple": 4,
            "the_legendary_weapon": 6,
        }
        min_ocr_flips = builtin_target_flips.get(eff_mode, 0)
        allow_ocr_here = (self._custom_page_flips >= min_ocr_flips) or (self.last_nav_click_name is None)
        if allow_ocr_here and builtin_title:
            sc_row = self._mission_ui_scale(frame, nxt_chk.box, "btn_mission_next_page")
            row_boxes = compute_mission_list_row_title_boxes(
                frame.shape,
                next_center=nxt_chk.center,
                grade_anchor_box=self._mission_grade_anchor_box,
                scale=sc_row,
                ox=ox,
                oy=oy,
            )
            raw_crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in row_boxes]
            if any(preprocess_outlined_title_crop(c) is not None for c in raw_crops):
                cur_thumb = self._capture_page_flip_thumb(frame, next_res=nxt_chk, ox=ox, oy=oy)
                same_ocr_thumb = self._is_same_scroll_page(self._title_scan_last_thumb, cur_thumb)
                if (
                    same_ocr_thumb
                    and self._title_scan_cached_texts
                    and any(t.strip() for t in self._title_scan_cached_texts)
                ):
                    row_texts = list(self._title_scan_cached_texts)
                else:
                    row_texts = ocr_title_crops_batch(raw_crops)
                    self._title_scan_last_thumb = cur_thumb
                    self._title_scan_cached_texts = tuple(row_texts) if any(t.strip() for t in row_texts) else None
                if any(t.strip() for t in row_texts):
                    ocr_hit = match_mission_row_by_title(row_texts, builtin_title)
                    if ocr_hit is not None:
                        hit_row, hit_score, hit_txt = ocr_hit
                        nx, ny = nxt_chk.center
                        fh, fw = frame.shape[:2]
                        if hit_score >= 0.88 and target_tmpl_name not in self._runtime_row_templates:
                            cx_t = nx - ox - int(round(302.0 * sc_row))
                            cy_t = ny - oy - int(round((255.0 - hit_row * 89.0) * sc_row))
                            half_w = max(30, int(round(104.0 * sc_row)))
                            half_h = max(8, int(round(14.0 * sc_row)))
                            tx0 = max(0, cx_t - half_w)
                            tx1 = min(fw, cx_t + half_w)
                            ty0 = max(0, cy_t - half_h)
                            ty1 = min(fh, cy_t + half_h)
                            row_patch = frame[ty0:ty1, tx0:tx1]
                            if (
                                row_patch.shape[1] >= 60
                                and row_patch.shape[0] >= 16
                                and float(row_patch.std()) >= 16.0
                            ):
                                self._runtime_row_templates[target_tmpl_name] = load_template_from_array(
                                    TemplateSpec(
                                        name=target_tmpl_name,
                                        filename=f"{target_tmpl_name}.png",
                                        threshold=0.84,
                                        check_color=False,
                                    ),
                                    row_patch.copy(),
                                )
                        rx_c = max(ox + 20, min(ox + fw - 20, nx - int(round(195.0 * sc_row))))
                        ry_c = max(oy + 20, min(oy + fh - 20, ny - int(round((251.0 - hit_row * 89.0) * sc_row))))
                        logger.info(
                            "Judul misi '%s' cocok di Baris %d via OCR fallback (OCR='%s', skor=%.2f)",
                            builtin_title,
                            hit_row + 1,
                            hit_txt,
                            hit_score,
                        )
                        row_tgt = MatchResult(
                            name=target_tmpl_name,
                            matched=True,
                            score=hit_score,
                            box=(rx_c - 24, ry_c - 12, 48, 24),
                            center=(rx_c, ry_c),
                            reason="builtin_ocr_title_row",
                        )
                        self.recruit_done_this_round = True
                        self.left_main_menu = True
                        self._last_page_flip_thumb = None
                        self._custom_page_flips = 0
                        self._title_scan_same_page_flips = 0
                        pt = self._perform_click(row_tgt, target_desc, allow_self_heal=False)
                        self.last_nav_click_name = target_tmpl_name
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(
                            min(0.015, self.config.post_action_wait_seconds)
                            if self.config.post_action_wait_seconds < 0.10
                            else self.config.post_action_wait_seconds
                        )
                        return StepOutcome(action=target_act, clicked_template=target_tmpl_name, click_point=pt)

        if self._is_mission_scroll_last_page_toast(frame, nxt_chk, ox, oy) or self._custom_page_flips >= 8:
            return self._click_mission_scroll_back_reset(
                f"Terjebak di halaman akhir saat mencari '{builtin_title}'",
                frame,
                ox,
                oy,
                nxt_chk,
            )

        if self.config.mission_mode == "rock_village" or eff_mode == "rock_village":
            return None

        debounce_sec = self._page_flip_debounce_seconds(frame, next_res=nxt_chk, ox=ox, oy=oy)
        if self.last_nav_click_name == "btn_mission_next_page" and (now - self.last_nav_click_at) < debounce_sec:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        cur_flip_thumb = self._capture_page_flip_thumb(frame, next_res=nxt_chk, ox=ox, oy=oy)
        same_flip_thumb = self._is_same_scroll_page(self._last_page_flip_thumb, cur_flip_thumb)
        if (
            same_flip_thumb
            and self.last_nav_click_name == "btn_mission_next_page"
            and self._title_scan_same_page_flips >= 2
        ):
            return self._click_mission_scroll_back_reset(
                f"Halaman tidak berubah (mentok halaman akhir) saat mencari '{builtin_title}'",
                frame,
                ox,
                oy,
                nxt_chk,
            )

        if same_flip_thumb and self.last_nav_click_name == "btn_mission_next_page":
            self._title_scan_same_page_flips += 1
        else:
            self._title_scan_same_page_flips = 0
        self._custom_page_flips += 1
        self._last_page_flip_thumb = cur_flip_thumb
        self._title_scan_cached_texts = None

        pt = self._perform_click(
            nxt_chk,
            "panah kanan daftar misi (halaman berikutnya)",
            unhover=True,
        )
        self.last_nav_click_name = "btn_mission_next_page"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(
            0.05
            if hasattr(self.screen, "session")
            else (
                max(0.20, self.config.post_action_wait_seconds * 0.75)
                if self.config.post_action_wait_seconds >= 0.10
                else min(0.012, self.config.post_action_wait_seconds * 0.6)
            )
        )
        return StepOutcome(
            action="mission_next_page",
            clicked_template="btn_mission_next_page",
            click_point=pt,
        )

    def _handle_grade_a_menu_fast_path(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Ultra-fast Grade A menu path: skip heavy combat/popup scans during consecutive page flips."""
        if (
            self.last_nav_click_name in (
                "mission_assassins_plot",
                "mission_blacksmith_trouble",
                "mission_rock_village",
                "mission_fierce_cats",
                "mission_save_the_temple",
                "mission_legendary_weapon",
            )
            or str(self.last_nav_click_name or "").startswith("select_")
        ):
            confirm_out = self._handle_grade_a_confirm(now, frame, ox, oy)
            if confirm_out is not None:
                return confirm_out

        c_spec = self._active_custom_mission()
        if c_spec is not None and c_spec.category in ("grade_a", "grade_b", "grade_c", "special", "tp", "daily"):
            c_out = self._handle_custom_grade_a_menu(c_spec, now, frame, ox, oy)
            if c_out is not None:
                return c_out
            other_out = self._resolve_pending_other_tab_click(c_spec, now, frame, ox, oy)
            if other_out is not None:
                return other_out

        builtin_scroll_out = self._handle_builtin_grade_a_scroll_list(now, frame, ox, oy)
        if builtin_scroll_out is not None:
            return builtin_scroll_out

        if self.last_nav_click_name in ("btn_mission_room", "btn_mission_back", "exit_wrong_grade_scroll"):
            grade_res = self._inspect("btn_grade_a_mission", frame, ox, oy)
            if grade_res and grade_res.matched:
                self.unknown_since = None
                if self.last_nav_click_name == "btn_grade_a_mission" and (now - self.last_nav_click_at) < 0.12:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                self.recruit_done_this_round = True
                self.left_main_menu = True
                self._last_page_flip_thumb = None
                self._custom_page_flips = 0
                self._reset_title_scan_state()
                cat = c_spec.category if c_spec is not None else "grade_a"
                was_other_pending = cat in OTHER_TAB_MISSION_CATEGORIES and not self._mission_other_tab_clicked
                pt, _desc = self._click_mission_grade_button(grade_res, cat, frame)
                self.last_nav_click_name = "btn_mission_other_tab" if was_other_pending else "btn_grade_a_mission"
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(min(0.015, self.config.post_action_wait_seconds))
                return StepOutcome(
                    action="click_mission_other_tab" if was_other_pending else "click_grade_a_mission",
                    clicked_template="btn_grade_a_mission",
                    click_point=pt,
                )

        return None

    def _resolve_pending_other_tab_click(
        self,
        spec: CustomMissionSpec,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Wait for Story->Other tab transition and verify Story button cleared before clicking TP/Special/Daily."""
        if not (
            self._mission_other_tab_clicked
            and self._last_grade_a_box is not None
            and spec.category in OTHER_TAB_MISSION_CATEGORIES
        ):
            return None
        elapsed = now - max(self.last_nav_click_at, self._mission_other_tab_clicked_at)
        if self.last_nav_click_name == "btn_mission_other_tab" and elapsed < 0.30:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        story_still = self._inspect("btn_grade_a_mission", frame, ox, oy)
        if story_still and story_still.matched:
            if elapsed < 0.85:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            if self._mission_other_tab_retries < 2:
                self._mission_other_tab_retries += 1
                self._mission_other_tab_clicked = False
                pt, _desc = self._click_mission_grade_button(story_still, spec.category, frame)
                self.last_nav_click_name = "btn_mission_other_tab"
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(min(0.02, self.config.post_action_wait_seconds))
                return StepOutcome(
                    action="click_mission_other_tab",
                    clicked_template="btn_grade_a_mission",
                    click_point=pt,
                )
        anchor = MatchResult(
            name="btn_grade_a_mission",
            matched=True,
            score=1.0,
            box=self._last_grade_a_box,
            center=(
                self._last_grade_a_box[0] + self._last_grade_a_box[2] // 2,
                self._last_grade_a_box[1] + self._last_grade_a_box[3] // 2,
            ),
            reason="cached_grade_a_anchor",
        )
        pt, _desc = self._click_mission_grade_button(anchor, spec.category, frame)
        self.last_nav_click_name = "btn_grade_a_mission"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(min(0.015, self.config.post_action_wait_seconds))
        return StepOutcome(
            action="click_grade_a_mission",
            clicked_template="btn_grade_a_mission",
            click_point=pt,
        )

    def _reset_title_scan_state(self, *, reset_backs: bool = False) -> None:
        self._title_scan_last_thumb = None
        self._title_scan_same_page_flips = 0
        self._title_scan_cached_texts = None
        self._title_scan_single_page_misses = 0
        if reset_backs:
            self._confirm_wrong_title_backs = 0

    def _click_mission_grade_button(
        self,
        grade_res: MatchResult,
        category: str,
        frame: np.ndarray,
    ) -> tuple[tuple[int, int], str]:
        """Click Story Grade A/B/C or Other-tab Special Event (-90), Daily (-2), TP Training (+89)."""
        cat = str(category or "grade_a").strip().lower()
        self._custom_page_flips = 0
        self._reset_title_scan_state()
        assert grade_res.box is not None
        scale = self._mission_ui_scale(frame, grade_res.box, "btn_grade_a_mission")
        bx, by, bw, bh = grade_res.box
        self._mission_grade_anchor_box = grade_res.box

        if cat in OTHER_TAB_MISSION_CATEGORIES:
            if not self._mission_other_tab_clicked:
                self._last_grade_a_box = grade_res.box
                self._mission_other_tab_clicked = True
                self._mission_other_tab_clicked_at = self.clock()
                self._mission_other_tab_retries = 0
                dx = int(round(87.0 * scale))
                dy = -int(round(192.0 * scale))
                target = MatchResult(
                    name="btn_mission_other_tab",
                    matched=True,
                    score=1.0,
                    box=(bx + dx, max(4, by + dy), bw, bh),
                    center=(bx + dx + bw // 2, max(12, by + dy + bh // 2)),
                    reason="offset_other_tab_from_grade_a",
                )
                desc = "buka tab misi Special/Other (Special Event / Daily / TP)"
                return self._perform_click(target, desc, allow_self_heal=False), desc
            self._mission_other_tab_clicked = False
            self._mission_other_tab_retries = 0
            self._last_grade_a_box = None
            other_offsets = {
                "special": (-90.0, "buka daftar Special Event"),
                "daily": (-2.0, "buka daftar Daily Mission"),
                "tp": (89.0, "buka daftar TP Training"),
            }
            dy_960, desc = other_offsets[cat]
            dy = int(round(dy_960 * scale))
            target = MatchResult(
                name=f"btn_{cat}_mission",
                matched=True,
                score=1.0,
                box=(bx, max(4, by + dy), bw, bh),
                center=(bx + bw // 2, max(12, by + dy + bh // 2)),
                reason=f"offset_{cat}_from_grade_a",
            )
            return self._perform_click(target, desc, allow_self_heal=False), desc

        if cat == "grade_b":
            dy_960, desc = 89.0, "buka daftar Grade B Mission"
        elif cat == "grade_c":
            dy_960, desc = 178.0, "buka daftar Grade C Mission"
        else:
            desc = "buka daftar Grade A Mission"
            return self._perform_click(grade_res, desc, allow_self_heal=False), desc

        dy = int(round(dy_960 * scale))
        target = MatchResult(
            name=f"btn_{cat}_mission",
            matched=True,
            score=1.0,
            box=(bx, by + dy, bw, bh),
            center=(bx + bw // 2, by + dy + bh // 2),
            reason=f"offset_{cat}_from_grade_a",
        )
        return self._perform_click(target, desc, allow_self_heal=False), desc

    def _select_mission_row_at(
        self,
        spec: CustomMissionSpec,
        *,
        row_idx: int,
        frame: np.ndarray,
        ox: int,
        oy: int,
        next_res: MatchResult | None,
        scale: float,
        reason_tag: str,
    ) -> StepOutcome:
        """Click mission row 0..2 cleanly in Mission Room using next_arrow or grade anchor geometry."""
        fh, fw = frame.shape[:2]
        clamped_row = max(0, min(2, int(row_idx)))
        if next_res and next_res.matched and next_res.center is not None:
            nx, ny = next_res.center
            click_x = max(ox + 20, min(ox + fw - 20, nx - int(round(195.0 * scale))))
            click_y = max(oy + 20, min(oy + fh - 20, ny - int(round((251.0 - clamped_row * 89.0) * scale))))
        else:
            assert self._mission_grade_anchor_box is not None
            abx, aby, abw, abh = self._mission_grade_anchor_box
            acx = int(round(abx + abw * 0.5))
            acy = int(round(aby + abh * 0.5))
            click_x = max(ox + 20, min(ox + fw - 20, acx - int(round(110.0 * scale))))
            click_y = max(oy + 20, min(oy + fh - 20, acy + int(round((-115.0 + clamped_row * 89.0) * scale))))
        row_target = MatchResult(
            name=f"custom_row_{clamped_row + 1}",
            matched=True,
            score=1.0,
            box=(click_x - 24, click_y - 12, 48, 24),
            center=(click_x, click_y),
            reason="custom_grade_a_row",
        )
        self.recruit_done_this_round = True
        self._last_page_flip_thumb = None
        pt = self._perform_click(row_target, f"pilih misi '{spec.label}' ({reason_tag})", allow_self_heal=False)
        self.last_nav_click_name = f"select_{spec.key}"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(min(0.02, self.config.post_action_wait_seconds))
        return StepOutcome(action=f"select_{spec.key}", clicked_template=row_target.name, click_point=pt)

    def _detect_open_scroll_grade(
        self,
        frame: np.ndarray,
        next_res: MatchResult,
        ox: int,
        oy: int,
    ) -> str | None:
        """Identify whether the currently open Mission Room scroll is grade_a (blue), grade_b (green), or grade_c (purple)."""
        if not (next_res.matched and next_res.center is not None and next_res.box is not None):
            return None
        scale = self._mission_ui_scale(frame, next_res.box, "btn_mission_next_page")
        nx, ny = next_res.center
        fh, fw = frame.shape[:2]
        ry0 = max(0, ny - oy + int(round(40.0 * scale)))
        ry1 = min(fh, ny - oy + int(round(68.0 * scale)))
        rx0 = max(0, nx - ox - int(round(220.0 * scale)))
        rx1 = min(fw, nx - ox - int(round(60.0 * scale)))
        if (ry1 - ry0) < 6 or (rx1 - rx0) < 20:
            return None
        strip = frame[ry0:ry1, rx0:rx1]
        mb, mg, mr = (float(v) for v in strip.mean(axis=(0, 1)))
        if mb >= 135.0 and (mb - mr) >= 65.0 and (mb - mg) >= 20.0:
            return "grade_a"
        if mg >= 105.0 and (mg - mr) >= 40.0 and (mg - mb) >= 40.0:
            return "grade_b"
        if mb >= 105.0 and mr >= 75.0 and (mb - mg) >= 55.0 and (mr - mg) >= 40.0:
            return "grade_c"
        return None

    def _maybe_exit_wrong_grade_scroll(
        self,
        expected_cat: str,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
        next_res: MatchResult | None,
    ) -> StepOutcome | None:
        """Exit immediately if a wrong-color Grade scroll (e.g. Purple Grade C vs Blue Grade A) is open."""
        cat = str(expected_cat or "").strip().lower()
        if cat not in ("grade_a", "grade_b", "grade_c"):
            return None
        if not (next_res is not None and next_res.matched and next_res.center is not None and next_res.box is not None):
            return None
        if self.last_nav_click_name == "btn_mission_back" and (now - self.last_nav_click_at) < 0.45:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        open_grade = self._detect_open_scroll_grade(frame, next_res, ox, oy)
        if open_grade is None or open_grade == cat:
            return None
        scale = self._mission_ui_scale(frame, next_res.box, "btn_mission_next_page")
        nx, ny = next_res.center
        back_x = max(ox + 16, nx - int(round(376.0 * scale)))
        logger.warning(
            "Scroll misi terbuka '%s' padahal target '%s' — klik tombol Back otomatis.",
            open_grade,
            cat,
        )
        back_target = MatchResult(
            name="btn_mission_back",
            matched=True,
            score=1.0,
            box=(back_x - 16, ny - 16, 32, 32),
            center=(back_x, ny),
            reason="wrong_grade_scroll_back",
        )
        pt_back = self._perform_click(
            back_target,
            f"kembali karena scroll terbuka {open_grade} bukan {cat}",
            allow_self_heal=False,
        )
        self._custom_page_flips = 0
        self._reset_title_scan_state()
        self._last_page_flip_thumb = None
        self.last_nav_click_name = "btn_mission_back"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(max(0.20, self.config.post_action_wait_seconds))
        return StepOutcome(
            action="exit_wrong_grade_scroll",
            clicked_template="btn_mission_back",
            click_point=pt_back,
        )

    def _is_mission_scroll_last_page_toast(
        self,
        frame: np.ndarray,
        next_res: MatchResult | None,
        ox: int,
        oy: int,
    ) -> bool:
        """Detect the top white 'This is the last page.' toast banner above Mission Room."""
        if not (next_res is not None and next_res.matched and next_res.center is not None and next_res.box is not None):
            return False
        sc = self._mission_ui_scale(frame, next_res.box, "btn_mission_next_page")
        nx, ny = next_res.center
        fh, fw = frame.shape[:2]
        ty0 = max(0, ny - oy - int(round(405.0 * sc)))
        ty1 = max(ty0 + 1, min(fh, ny - oy - int(round(355.0 * sc))))
        tx0 = max(0, nx - ox - int(round(650.0 * sc)))
        tx1 = max(tx0 + 1, min(fw, nx - ox - int(round(150.0 * sc))))
        if (ty1 - ty0) < 10 or (tx1 - tx0) < 80:
            return False
        toast = frame[ty0:ty1, tx0:tx1]
        white_r = float(((toast[:, :, 0] >= 232) & (toast[:, :, 1] >= 232) & (toast[:, :, 2] >= 232)).mean())
        dark_r = float(((toast[:, :, 0] <= 85) & (toast[:, :, 1] <= 85) & (toast[:, :, 2] <= 85)).mean())
        return bool(white_r >= 0.50 and dark_r >= 0.008)

    def _click_mission_scroll_back_reset(
        self,
        reason_desc: str,
        frame: np.ndarray,
        ox: int,
        oy: int,
        next_res: MatchResult,
    ) -> StepOutcome:
        """Click Back on an overshot last-page Mission Room scroll to reset cleanly to Page 1."""
        assert next_res.center is not None and next_res.box is not None
        sc = self._mission_ui_scale(frame, next_res.box, "btn_mission_next_page")
        nx, ny = next_res.center
        back_x = max(ox + 16, nx - int(round(382.0 * sc)))
        back_y = max(oy + 16, ny - int(round(4.0 * sc)))
        logger.warning("%s — klik tombol Back untuk reset ke halaman 1.", reason_desc)
        back_target = MatchResult(
            name="btn_mission_back",
            matched=True,
            score=1.0,
            box=(back_x - 16, back_y - 16, 32, 32),
            center=(back_x, back_y),
            reason="overshoot_scroll_back_reset",
        )
        pt_back = self._perform_click(
            back_target,
            reason_desc,
            allow_self_heal=False,
        )
        self._custom_page_flips = 0
        self._reset_title_scan_state()
        self._last_page_flip_thumb = None
        self.last_nav_click_name = "btn_mission_back"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(max(0.20, self.config.post_action_wait_seconds))
        return StepOutcome(
            action="reset_overshoot_mission_scroll",
            clicked_template="btn_mission_back",
            click_point=pt_back,
        )

    def _handle_custom_grade_a_menu(
        self,
        spec: CustomMissionSpec,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Select a user-defined Grade A mission row by title OCR or page + row fallback."""
        if self.last_nav_click_name == f"select_{spec.key}":
            confirm_out = self._handle_grade_a_confirm(now, frame, ox, oy)
            if confirm_out is not None:
                return confirm_out

        next_res = self._inspect("btn_mission_next_page", frame, ox, oy)
        anchor_fallback = False
        if not (next_res and next_res.matched):
            if (
                (int(spec.page) <= 1 or spec.category in ("tp", "daily", "special"))
                and self._mission_grade_anchor_box is not None
                and self.last_nav_click_name in ("btn_grade_a_mission", f"select_{spec.key}", "reject_wrong_mission_confirm")
            ):
                blocked_by_other = False
                for chk_name in ("btn_mission_room", "btn_grade_a_mission", "btn_mission_confirm_ok", "btn_char_play"):
                    chk_res = self._inspect(chk_name, frame, ox, oy)
                    if chk_res and chk_res.matched:
                        blocked_by_other = True
                        break
                if (
                    not blocked_by_other
                    and locate_select_character_banner(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy) is None
                ):
                    anchor_fallback = True

        if (next_res and next_res.matched) or anchor_fallback:
            if self.in_battle:
                saved_flips = self._custom_page_flips
                self._reset_battle_state()
                self._custom_page_flips = saved_flips
            self.unknown_since = None

            if next_res and next_res.matched and next_res.box is not None:
                wrong_grade_out = self._maybe_exit_wrong_grade_scroll(spec.category, now, frame, ox, oy, next_res)
                if wrong_grade_out is not None:
                    return wrong_grade_out
                scale = self._mission_ui_scale(frame, next_res.box, "btn_mission_next_page")
            else:
                scale = self._mission_ui_scale(frame, self._mission_grade_anchor_box, "btn_grade_a_mission")

            if self.config.mission_mode != "daily_tp_routine":
                target_title = extract_clean_mission_title_name(spec.label)
                next_center_arg = next_res.center if (next_res and next_res.matched) else None
                row_title_boxes = compute_mission_list_row_title_boxes(
                    frame.shape,
                    next_center=next_center_arg,
                    grade_anchor_box=self._mission_grade_anchor_box,
                    scale=scale,
                    ox=ox,
                    oy=oy,
                )
                raw_row_crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in row_title_boxes]
                has_readable_crop = any(preprocess_outlined_title_crop(c) is not None for c in raw_row_crops)
                if target_title and has_readable_crop:
                    cur_thumb = self._capture_page_flip_thumb(frame, next_res=next_res, ox=ox, oy=oy)
                    same_thumb = self._is_same_scroll_page(self._title_scan_last_thumb, cur_thumb)
                    if (
                        same_thumb
                        and self._title_scan_cached_texts
                        and any(t.strip() for t in self._title_scan_cached_texts)
                    ):
                        row_texts = list(self._title_scan_cached_texts)
                    else:
                        row_texts = ocr_title_crops_batch(raw_row_crops)
                        self._title_scan_last_thumb = cur_thumb
                        self._title_scan_cached_texts = tuple(row_texts) if any(t.strip() for t in row_texts) else None

                    if any(t.strip() for t in row_texts):
                        hit = match_mission_row_by_title(row_texts, target_title)
                        if hit is not None:
                            hit_row, hit_score, hit_txt = hit
                            self._title_scan_single_page_misses = 0
                            self._title_scan_same_page_flips = 0
                            logger.info(
                                "Judul misi cocok '%s' di Baris %d (OCR='%s', skor=%.2f)",
                                target_title,
                                hit_row + 1,
                                hit_txt,
                                hit_score,
                            )
                            return self._select_mission_row_at(
                                spec,
                                row_idx=hit_row,
                                frame=frame,
                                ox=ox,
                                oy=oy,
                                next_res=next_res,
                                scale=scale,
                                reason_tag=f"Hal ~{self._custom_page_flips + 1} · Baris {hit_row + 1} (OCR)",
                            )

                        if next_res and next_res.matched:
                            debounce_sec = self._page_flip_debounce_seconds(frame, next_res=next_res, ox=ox, oy=oy)
                            if (
                                self.last_nav_click_name == "btn_mission_next_page"
                                and (now - self.last_nav_click_at) < debounce_sec
                            ):
                                self.inputs.sleep(self.config.poll_interval_seconds)
                                return StepOutcome(action="debounce_nav")
                            if same_thumb and self.last_nav_click_name == "btn_mission_next_page":
                                self._title_scan_same_page_flips += 1
                            else:
                                self._title_scan_same_page_flips = 0
                            if self._title_scan_same_page_flips >= 2 or self._custom_page_flips >= 8 or self._is_mission_scroll_last_page_toast(frame, next_res, ox, oy):
                                if spec.category in ("tp", "daily"):
                                    logger.info(
                                        "Misi %s '%s' tidak ditemukan di semua halaman (sudah dikerjakan hari ini). Bot berhenti otomatis.",
                                        spec.category.upper(),
                                        target_title,
                                    )
                                    self.stop_reason = StopReason.MAX_RUNS_REACHED
                                    return StepOutcome(
                                        action="mission_not_found_completed_stop",
                                        stop_reason=self.stop_reason,
                                    )
                                return self._click_mission_scroll_back_reset(
                                    f"Halaman terakhir tercapai saat cari '{target_title}'",
                                    frame,
                                    ox,
                                    oy,
                                    next_res,
                                )
                            else:
                                self._last_page_flip_thumb = cur_thumb
                                self._title_scan_last_thumb = cur_thumb
                                self._title_scan_cached_texts = None
                                pt = self._perform_click(
                                    next_res,
                                    f"cari judul '{target_title}' ke halaman berikutnya (hal {self._custom_page_flips + 2})",
                                    unhover=True,
                                )
                                self._custom_page_flips += 1
                                self.last_nav_click_name = "btn_mission_next_page"
                                self.last_nav_click_at = self.clock()
                                self.inputs.sleep(
                                    0.05
                                    if hasattr(self.screen, "session")
                                    else (
                                        max(0.20, self.config.post_action_wait_seconds * 0.75)
                                        if self.config.post_action_wait_seconds >= 0.10
                                        else min(0.015, self.config.post_action_wait_seconds * 0.7)
                                    )
                                )
                                return StepOutcome(
                                    action="mission_next_page",
                                    clicked_template="btn_mission_next_page",
                                    click_point=pt,
                                )
                        elif spec.category in ("tp", "daily"):
                            self._title_scan_single_page_misses += 1
                            if self._title_scan_single_page_misses >= 2:
                                logger.info(
                                    "Misi %s '%s' tidak ditemukan di halaman aktif (sudah dikerjakan hari ini). Bot berhenti otomatis.",
                                    spec.category.upper(),
                                    target_title,
                                )
                                self.stop_reason = StopReason.MAX_RUNS_REACHED
                                return StepOutcome(
                                    action="mission_not_found_completed_stop",
                                    stop_reason=self.stop_reason,
                                )
                            self._title_scan_cached_texts = None
                            self.inputs.sleep(max(0.08, self.config.poll_interval_seconds))
                            return StepOutcome(action="debounce_nav")

            target_flips = max(0, int(spec.page) - 1)
            if next_res and next_res.matched and self._custom_page_flips < target_flips:
                if self._is_mission_scroll_last_page_toast(frame, next_res, ox, oy):
                    return self._click_mission_scroll_back_reset(
                        f"Halaman terakhir tercapai saat menuju '{spec.label}'",
                        frame,
                        ox,
                        oy,
                        next_res,
                    )
                debounce_sec = self._page_flip_debounce_seconds(frame, next_res=next_res, ox=ox, oy=oy)
                if self.last_nav_click_name == "btn_mission_next_page" and (now - self.last_nav_click_at) < debounce_sec:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                self._last_page_flip_thumb = self._capture_page_flip_thumb(frame, next_res=next_res, ox=ox, oy=oy)
                pt = self._perform_click(
                    next_res,
                    f"panah kanan misi custom hal {self._custom_page_flips + 2}/{spec.page}",
                    unhover=True,
                )
                self._custom_page_flips += 1
                self.last_nav_click_name = "btn_mission_next_page"
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(
                    0.05
                    if hasattr(self.screen, "session")
                    else (
                        max(0.20, self.config.post_action_wait_seconds * 0.75)
                        if self.config.post_action_wait_seconds >= 0.10
                        else min(0.015, self.config.post_action_wait_seconds * 0.7)
                    )
                )
                return StepOutcome(
                    action="mission_next_page",
                    clicked_template="btn_mission_next_page",
                    click_point=pt,
                )

            if self.last_nav_click_name == f"select_{spec.key}" and (now - self.last_nav_click_at) < 0.25:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            if self.config.mission_mode == "daily_tp_routine":
                self._tp_routine_row_select_attempts += 1
                if self._tp_routine_row_select_attempts > 3:
                    logger.info(
                        "Daftar misi TP Training kosong / semua misi TP harian hari ini sudah selesai (%d misi selesai sesi ini). Bot berhenti otomatis.",
                        len(self._tp_routine_completed),
                    )
                    self.stop_reason = StopReason.MAX_RUNS_REACHED
                    return StepOutcome(
                        action="tp_routine_finished_stop",
                        stop_reason=self.stop_reason,
                    )
            row_idx = max(0, min(2, int(spec.row) - 1))
            return self._select_mission_row_at(
                spec,
                row_idx=row_idx,
                frame=frame,
                ox=ox,
                oy=oy,
                next_res=next_res,
                scale=scale,
                reason_tag=f"Hal {spec.page}, Baris {spec.row}",
            )

        return None

    def _handle_generic_forest_walk(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Walk safely inside active Special/Grade missions (incl. post-wave & manual start), far above Friend bar."""
        if self.in_battle:
            return None
        fh, fw = frame.shape[:2]
        if fh < 200 or fw < 320:
            return None
        for non_forest_tmpl in (
            "btn_mission_room",
            "btn_grade_a_mission",
            "btn_mission_next_page",
            "btn_char_play",
            "btn_play_character",
            "btn_eudemon_garden",
            "btn_event_turkey",
            "btn_hunting_house",
            "btn_battle_orange",
            "btn_battle_green",
            "btn_attack",
            "btn_charge",
            "btn_mission_confirm_ok",
            "btn_mission_success_ok",
            "btn_mission_victory_ok",
        ):
            chk = self._inspect(non_forest_tmpl, frame, ox, oy)
            if chk and chk.matched:
                return None
        if self._has_active_battle_enemy_hud(frame, ox, oy):
            self._mark_in_battle(now)
            return None
        sx0, sy0, sw, sh = estimate_kekkai_stage_bounds(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        stage_gray = gray[sy0 : sy0 + sh, sx0 : sx0 + sw]
        gray_mean = float(stage_gray.mean()) if stage_gray.size > 0 else float(gray.mean())
        gray_std = float(stage_gray.std()) if stage_gray.size > 0 else float(gray.std())
        if gray_mean < 12.0:
            return None
        rec_chk = self._inspect("btn_recruit", frame, ox, oy)
        if rec_chk and rec_chk.matched and (gray_mean < 24.0 or gray_std < 12.0):
            return None
        if (
            self.last_nav_click_name in (
                "btn_mission_room",
                "btn_grade_a_mission",
                "btn_mission_other_tab",
                "btn_mission_next_page",
                "btn_char_play",
                "btn_mission_success_ok",
            )
            and (now - self.last_nav_click_at) < 4.0
        ):
            return None
        nav_nm = self.last_nav_click_name or ""
        confirmed_in_mission = self.left_main_menu and (
            nav_nm in (
                "btn_mission_confirm_ok",
                "banner_click_continue",
                "btn_mission_victory_ok",
                "btn_level_up_ok",
                "generic_forest_walk",
            )
            or nav_nm.startswith("select_")
            or nav_nm.startswith("seal_")
            or nav_nm.startswith("kekkai_walk")
        )
        manual_in_mission = (
            not self.left_main_menu
            and self.last_nav_click_name in (None, "btn_mission_victory_ok", "btn_level_up_ok", "banner_click_continue", "generic_forest_walk")
            and self.unknown_since is not None
            and (now - self.unknown_since) >= 1.2
            and gray_mean >= 24.0
            and gray_std >= 10.0
        )
        if not (confirmed_in_mission or manual_in_mission):
            return None
        mission_key = self._current_tp_routine_key() or str(self.config.mission_mode or "")
        sprites = detect_map_enemy_sprites(frame, (sx0, sy0, sw, sh))
        has_left = any(c[0] < 0.42 for c in sprites)
        has_right = any(c[0] >= 0.45 for c in sprites)
        if has_left and has_right:
            left_sorted = sorted((c for c in sprites if c[0] < 0.40), key=lambda c: c[0])
            player_anchor = (left_sorted[0][0], left_sorted[0][1]) if left_sorted else (0.20, 0.50)
            enemy_candidates = [c for c in sprites if c[0] >= 0.40]
        else:
            player_anchor = (0.20, 0.50)
            enemy_candidates = list(sprites)
        enemy_candidates = [
            c
            for c in enemy_candidates
            if not any(((c[0] - ex) ** 2 + (c[1] - ey) ** 2) ** 0.5 <= 0.10 for ex, ey in self._exhausted_walk_spots)
        ]

        using_sprite_target = False
        if enemy_candidates:
            using_sprite_target = True
            matched_sticky: tuple[float, float, int, int] | None = None
            if self._sticky_generic_walk is not None:
                lxf, lyf, locked_at, clicks_on_target = self._sticky_generic_walk
                if clicks_on_target >= 3 and (now - locked_at) >= 2.6:
                    self._exhausted_walk_spots.append((lxf, lyf))
                    self._sticky_generic_walk = None
                    enemy_candidates = [
                        c
                        for c in enemy_candidates
                        if ((c[0] - lxf) ** 2 + (c[1] - lyf) ** 2) ** 0.5 > 0.10
                    ]
                else:
                    if self.last_nav_click_name == "generic_forest_walk" and (now - self.last_nav_click_at) < 0.85:
                        self.inputs.sleep(self.config.poll_interval_seconds)
                        return StepOutcome(action="debounce_nav")
                    near = [
                        c
                        for c in enemy_candidates
                        if ((c[0] - lxf) ** 2 + (c[1] - lyf) ** 2) ** 0.5 <= 0.12
                    ]
                    if near:
                        matched_sticky = min(
                            near,
                            key=lambda c: (c[0] - lxf) ** 2 + (c[1] - lyf) ** 2,
                        )
                        xf, yf = matched_sticky[0], matched_sticky[1]
                        self._sticky_generic_walk = (xf, yf, locked_at, clicks_on_target + 1)
                    else:
                        self._sticky_generic_walk = None

            if matched_sticky is None:
                if self.last_nav_click_name == "generic_forest_walk" and (now - self.last_nav_click_at) < 0.85:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                if not enemy_candidates:
                    using_sprite_target = False
                else:
                    px, py = player_anchor
                    best = min(
                        enemy_candidates,
                        key=lambda c: (
                            0 if c[0] >= 0.45 else 1,
                            (c[0] - px) ** 2 + (c[1] - py) ** 2,
                        ),
                    )
                    xf, yf = best[0], best[1]
                    self._sticky_generic_walk = (xf, yf, now, 1)

        if not using_sprite_target:
            if self.last_nav_click_name == "generic_forest_walk" and (now - self.last_nav_click_at) < 0.45:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            default_waypoints: tuple[tuple[float, float], ...] = (
                (0.84, 0.56),
                (0.84, 0.68),
                (0.95, 0.30),
                (0.58, 0.64),
                (0.28, 0.54),
                (0.10, 0.34),
            )
            learned_hotspots = self.brain.get_mission_walk_hotspots(mission_key)
            waypoints: list[tuple[float, float]] = list(learned_hotspots)
            for dx, dy in default_waypoints:
                if not any(((lx - dx) ** 2 + (ly - dy) ** 2) ** 0.5 <= 0.06 for lx, ly in learned_hotspots):
                    waypoints.append((dx, dy))

            attempt = self._forest_walk_attempts % len(waypoints)
            self._forest_walk_attempts += 1
            xf, yf = waypoints[attempt]

        wx = ox + sx0 + int(round(sw * xf))
        wy = oy + sy0 + int(round(sh * yf))
        self._last_walk_coord = (mission_key, float(xf), float(yf), now)
        target = MatchResult(
            name="generic_forest_walk",
            matched=True,
            score=1.0,
            box=(wx - 8, wy - 8, 16, 16),
            center=(wx, wy),
            reason="generic_forest_walk",
        )
        direction = "kanan" if xf >= 0.65 else ("kiri" if xf <= 0.40 else "tengah")
        walk_desc = (
            f"deteksi musuh di map -> langsung mendekat ({direction})"
            if using_sprite_target
            else f"jalan ke {direction} mendekati musuh di map misi"
        )
        self.unknown_since = None
        pt = self._perform_click(
            target,
            walk_desc,
            unhover=True,
            allow_self_heal=False,
        )
        self._note_walk_activity(now)
        self.last_nav_click_name = "generic_forest_walk"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(self.config.post_action_wait_seconds)
        return StepOutcome(action="generic_forest_walk", clicked_template="generic_forest_walk", click_point=pt)

    _KEKKAI_GREEN_OK_TEMPLATES: tuple[str, ...] = (
        "btn_mission_confirm_ok",
        "btn_mission_success_ok",
        "btn_mission_victory_ok",
    )

    _KEKKAI_NON_MAP_TEMPLATES: tuple[str, ...] = (
        "btn_mission_room",
        "btn_grade_a_mission",
        "btn_mission_next_page",
        "btn_mission_confirm_ok",
        "btn_mission_success_ok",
        "btn_mission_victory_ok",
        "btn_char_play",
        "btn_play_character",
        "btn_hunting_house",
        "btn_eudemon_garden",
        "btn_eudemon_page_next",
        "btn_eudemon_battle",
        "mission_assassins_confirm",
        "btn_battle_orange",
        "btn_battle_green",
        "btn_attack",
        "btn_charge",
        "mission_success_banner",
        "mission_victory_banner",
    )

    def _is_non_kekkai_menu_visible(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
        *,
        allow_green_ok: bool = False,
    ) -> bool:
        if locate_select_character_banner(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy) is not None:
            return True
        if locate_eudemon_header(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy) is not None:
            return True
        for non_map_tmpl in self._KEKKAI_NON_MAP_TEMPLATES:
            if allow_green_ok and non_map_tmpl in self._KEKKAI_GREEN_OK_TEMPLATES:
                continue
            chk = self._inspect(non_map_tmpl, frame, ox, oy, allow_scale_probe=False)
            if chk and chk.matched:
                return True
        return False

    def _handle_battle_revive_cancel(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Decline 'Do you want to revive by using 50 token?' by clicking its Red X button (never green OK)."""
        if (not self._is_grade_a_flow()) and self.config.allow_token_refill:
            tok_popup = self._inspect("popup_token_confirm", frame, ox, oy, allow_scale_probe=False)
            tok_ok = self._inspect("btn_token_ok", frame, ox, oy, allow_scale_probe=False)
            if (tok_popup and tok_popup.matched) or (tok_ok and tok_ok.matched):
                return None

        cancel_btn = detect_battle_revive_cancel(frame, offset_x=ox, offset_y=oy)
        if cancel_btn is None:
            return None
        if self.last_nav_click_name == "btn_revive_cancel" and (now - self.last_nav_click_at) < 0.65:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        cx, cy, cbox = cancel_btn
        self._reset_battle_state()
        self.left_main_menu = True
        self.unknown_since = None
        self.last_real_progress_at = now
        logger.info("Popup revive 50 token terdeteksi — klik tombol X merah untuk menolak revive (hemat token).")
        target = MatchResult(
            name="btn_revive_cancel",
            matched=True,
            score=1.0,
            box=cbox,
            center=(cx, cy),
            reason="battle_revive_cancel_vision",
        )
        pt = self._perform_click(
            target,
            "tolak revive 50 token (klik X merah)",
            unhover=True,
            allow_self_heal=False,
        )
        self.last_nav_click_name = "btn_revive_cancel"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(min(0.08, max(0.03, self.config.post_action_wait_seconds)))
        return StepOutcome(
            action="cancel_token_revive",
            clicked_template="btn_revive_cancel",
            click_point=pt,
        )

    def _handle_kekkai_popup(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Dismiss centered wooden Kekkai modal alerts (e.g. 'You break the seal!' or 'You can only select ...')."""
        if self.in_battle or self._is_non_card_event_mission():
            return None
        kekkai_context = (
            self.left_main_menu
            or self._effective_mission_mode() in ("cat_msn171", "daily_tp_routine")
            or self._current_tp_routine_key() == "cat_msn171"
            or self.seal_solver.last_board_seen_at > 0.0
            or (self.last_nav_click_name or "").startswith(("seal_", "kekkai_", "card_"))
        )
        if not kekkai_context:
            return None
        popup_ok = detect_kekkai_popup_ok(frame, offset_x=ox, offset_y=oy)
        if popup_ok is None:
            return None
        if self._is_non_kekkai_menu_visible(frame, ox, oy, allow_green_ok=True):
            return None
        if self.last_nav_click_name == "kekkai_popup_ok" and (now - self.last_nav_click_at) < 0.45:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        px, py, _pbox = popup_ok
        if self.seal_solver.solved:
            self.seal_solver.reset()
        elif self.seal_solver.last_board_seen_at > 0.0:
            self.seal_solver.mark_popup_dismissed(now)
        self._kekkai_last_floor_seal_at = 0.0
        self._kekkai_last_floor_seal_pos = None
        self._kekkai_no_seal_since = None
        self._kekkai_signpost_attempts = 0
        self.unknown_since = None
        self.last_real_progress_at = now
        self.left_main_menu = True
        target = MatchResult(
            name="kekkai_popup_ok",
            matched=True,
            score=1.0,
            box=(px - 10, py - 10, 20, 20),
            center=(px, py),
            reason="kekkai_popup_ok_vision",
        )
        pt = self._perform_click(
            target,
            "tutup popup peringatan Segel Kekkai (centang hijau OK)",
            unhover=True,
            allow_self_heal=False,
        )
        self.last_nav_click_name = "kekkai_popup_ok"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(max(0.20, self.config.post_action_wait_seconds))
        return StepOutcome(
            action="kekkai_popup_ok",
            clicked_template="kekkai_popup_ok",
            click_point=pt,
        )

    def _handle_kekkai_map_navigation(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Navigate Kekkai Seal forest maps: walk onto visible floor seal or follow wooden signpost."""
        if self.in_battle or self._is_non_card_event_mission():
            return None
        if is_pair_card_board_visible(frame):
            return None
        has_kekkai_hud = is_kekkai_seals_hud_visible(frame)
        floor_seal: tuple[int, int, tuple[int, int, int, int]] | None = None
        if not has_kekkai_hud:
            in_kekkai_context = (
                self._effective_mission_mode() in ("cat_msn171", "daily_tp_routine")
                or self._current_tp_routine_key() == "cat_msn171"
                or self.seal_solver.last_board_seen_at > 0.0
            )
            if not in_kekkai_context:
                return None
            floor_seal = detect_kekkai_floor_seal(frame, offset_x=ox, offset_y=oy)
            if floor_seal is None:
                return None
        if self._is_non_kekkai_menu_visible(frame, ox, oy):
            return None

        if floor_seal is None:
            floor_seal = detect_kekkai_floor_seal(frame, offset_x=ox, offset_y=oy)
        if floor_seal is not None:
            cx, cy, _fbox = floor_seal
            self._kekkai_last_floor_seal_at = now
            self._kekkai_last_floor_seal_pos = (cx, cy)
            self._kekkai_no_seal_since = None
            if self.last_nav_click_name == "kekkai_walk_seal" and (now - self.last_nav_click_at) < 1.1:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            self._kekkai_signpost_attempts = 0
            self.unknown_since = None
            self.last_real_progress_at = now
            self.left_main_menu = True
            target = MatchResult(
                name="kekkai_floor_seal",
                matched=True,
                score=1.0,
                box=(cx - 16, cy - 12, 32, 24),
                center=(cx, cy),
                reason="kekkai_floor_seal_vision",
            )
            pt = self._perform_click(target, "jalan mendekati Segel Kekkai di map", unhover=True, allow_self_heal=False)
            self._note_walk_activity(now)
            self.last_nav_click_name = "kekkai_walk_seal"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.18, self.config.post_action_wait_seconds))
            return StepOutcome(
                action="kekkai_walk_seal",
                clicked_template="kekkai_floor_seal",
                click_point=pt,
            )

        # Anti-ping-pong: if we recently spotted a floor seal, finish walking to it instead of abandoning on a dim pulse frame
        if self._kekkai_last_floor_seal_pos is not None and (now - self._kekkai_last_floor_seal_at) < 4.5:
            if self.last_nav_click_name == "kekkai_walk_seal" and (now - self.last_nav_click_at) < 1.3:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            fx, fy = self._kekkai_last_floor_seal_pos
            self.unknown_since = None
            self.last_real_progress_at = now
            self.left_main_menu = True
            target = MatchResult(
                name="kekkai_floor_seal",
                matched=True,
                score=1.0,
                box=(fx - 16, fy - 12, 32, 24),
                center=(fx, fy),
                reason="kekkai_floor_seal_sticky",
            )
            pt = self._perform_click(target, "lanjut mendekati posisi Segel Kekkai di map", unhover=True, allow_self_heal=False)
            self.last_nav_click_name = "kekkai_walk_seal"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.18, self.config.post_action_wait_seconds))
            return StepOutcome(
                action="kekkai_walk_seal",
                clicked_template="kekkai_floor_seal",
                click_point=pt,
            )

        if self._kekkai_no_seal_since is None:
            self._kekkai_no_seal_since = now
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        if (now - self._kekkai_no_seal_since) < 0.6:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        signpost = detect_kekkai_map_signpost(
            frame,
            offset_x=ox,
            offset_y=oy,
            attempt=self._kekkai_signpost_attempts,
            prefer_side=self._kekkai_last_signpost_side,
        )
        if signpost is not None:
            if self.last_nav_click_name == "kekkai_walk_signpost" and (now - self.last_nav_click_at) < 2.0:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            self._kekkai_signpost_attempts += 1
            self._kekkai_last_signpost_side = signpost.side
            self.unknown_since = None
            self.last_real_progress_at = now
            self.left_main_menu = True
            spx, spy = signpost.click_point
            target = MatchResult(
                name="kekkai_signpost",
                matched=True,
                score=1.0,
                box=(spx - 8, spy - 8, 16, 16),
                center=(spx, spy),
                reason="kekkai_signpost_vision",
            )
            pt = self._perform_click(
                target,
                f"jalan mengikuti papan panah kayu ({signpost.side}) mencari Segel Kekkai berikutnya",
                unhover=True,
                allow_self_heal=False,
            )
            self._note_walk_activity(now)
            self.last_nav_click_name = "kekkai_walk_signpost"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.22, self.config.post_action_wait_seconds))
            return StepOutcome(
                action="kekkai_walk_signpost",
                clicked_template="kekkai_signpost",
                click_point=pt,
            )

        if self.last_nav_click_name == "kekkai_walk_search" and (now - self.last_nav_click_at) < 2.4:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")
        sx0, sy0, sw, sh = estimate_kekkai_stage_bounds(frame)
        x_fracs = (0.92, 0.08, 0.72, 0.28)
        y_fracs = (0.35, 0.35, 0.52, 0.52)
        idx = self._kekkai_signpost_attempts % len(x_fracs)
        self._kekkai_signpost_attempts += 1
        wx = ox + sx0 + int(round(sw * x_fracs[idx]))
        wy = oy + sy0 + int(round(sh * y_fracs[idx]))
        self.unknown_since = None
        self.last_real_progress_at = now
        self.left_main_menu = True
        target = MatchResult(
            name="kekkai_walk_search",
            matched=True,
            score=1.0,
            box=(wx - 10, wy - 10, 20, 20),
            center=(wx, wy),
            reason="kekkai_walk_search_vision",
        )
        pt = self._perform_click(
            target,
            "cari papan panah / Segel Kekkai berikutnya di map",
            unhover=True,
            allow_self_heal=False,
        )
        self.last_nav_click_name = "kekkai_walk_search"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(max(0.22, self.config.post_action_wait_seconds))
        return StepOutcome(
            action="kekkai_walk_search",
            clicked_template="kekkai_walk_search",
            click_point=pt,
        )

    def _slice_stage_frame(
        self,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> tuple[np.ndarray, int, int, tuple[int, int, int, int]]:
        """Slice the exact Flash stage sub-frame when uncropped captures have wide/tall margins."""
        cdp_rect = self._get_live_cdp_stage_rect(frame)
        stage_rect = estimate_village_canvas_bounds(frame, stage_rect=cdp_rect)
        fh, fw = frame.shape[:2]
        sx0, sy0, sw, sh = stage_rect
        if (sw < fw - 40 or sh < fh - 40) and sx0 + sw <= fw and sy0 + sh <= fh:
            sub = frame[sy0 : sy0 + sh, sx0 : sx0 + sw]
            return sub, ox + sx0, oy + sy0, (0, 0, sw, sh)
        return frame, ox, oy, stage_rect

    def _handle_target_minigame(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
        *,
        fast_burst: bool = False,
    ) -> StepOutcome | None:
        """Auto-solve visible Turkey Wolf-Defense and Christmas Purple-Santa minigames."""
        if self.in_battle:
            return None
        stage_rect = self._get_stage_rect(frame)
        target_act = self.target_solver.step(
            frame,
            now,
            offset_x=ox,
            offset_y=oy,
            stage_rect=stage_rect,
        )
        if target_act is None:
            self._set_target_fast_capture(False)
            return None
        self._set_target_fast_capture(target_act.kind in ("shoot_wolf", "whack_santa", "wait_wave"))
        self._step_minigame_active = True
        self.unknown_since = None
        self.last_real_progress_at = now
        self.left_main_menu = True
        self._event_was_outside_village = True

        if target_act.click_point is not None:
            tx, ty = target_act.click_point
            if target_act.kind in ("shoot_wolf", "whack_santa"):
                # Ultra-fast direct burst delivery (bypasses random click delay & scene clustering)
                burst_pts = [(tx, ty), *target_act.extra_click_points]
                if not self.dry_run:
                    for idx, (bx, by) in enumerate(burst_pts):
                        if idx > 0:
                            self.inputs.sleep(0.018)
                        self.inputs.click(bx, by)
                now_c = self.clock()
                self._consecutive_idle_steps = 0
                self.last_activity_at = now_c
                self.last_real_progress_at = now_c
                self.last_discord_alert_at = 0.0
                burst_tag = f" [burst x{len(burst_pts)}]" if len(burst_pts) > 1 else ""
                act_desc = f"{target_act.description}{burst_tag}"
                self.last_activity_desc = f"target_{target_act.kind} ({act_desc})"
                self.last_nav_click_name = f"target_{target_act.kind}"
                self.last_nav_click_at = now_c
                prefix = "[DRY-RUN] Akan klik" if self.dry_run else "Klik"
                logger.info("%s target_%s (%s) di (%d, %d) fast=%s", prefix, target_act.kind, act_desc, tx, ty, fast_burst)
                if target_act.wait_seconds > 0.0:
                    self.inputs.sleep(target_act.wait_seconds)
                return StepOutcome(
                    action=f"target_{target_act.kind}",
                    clicked_template=f"target_{target_act.kind}",
                    click_point=(tx, ty),
                )

            tgt = MatchResult(
                name=f"target_{target_act.kind}",
                matched=True,
                score=1.0,
                box=(tx - 14, ty - 14, 28, 28),
                center=(tx, ty),
                reason="target_minigame_solver",
            )
            pt = self._perform_click(
                tgt,
                target_act.description,
                unhover=False,
                allow_self_heal=False,
            )
            self.last_nav_click_name = f"target_{target_act.kind}"
            self.last_nav_click_at = self.clock()
            stop_reason: StopReason | None = None
            if target_act.kind == "click_mission_success":
                self._last_playbook_step_idx = 0
                self._recent_playbook_steps.clear()
                self.target_solver.reset()
                if not self.dry_run and not self.run_counted_this_cycle:
                    self.runs_completed += 1
                    self.run_counted_this_cycle = True
                    dur = (now - self.current_run_started_at) if self.current_run_started_at is not None else None
                    self.current_run_started_at = None
                    self._on_mission_cycle_completed(dur)
                    self._last_hud_scan_at = 0.0
                    logger.info("Minigame Event #%d selesai (%s).", self.runs_completed, self.config.mission_name)
                    if self.config.max_runs is not None and self.runs_completed >= self.config.max_runs:
                        self.stop_reason = StopReason.MAX_RUNS_REACHED
                        stop_reason = self.stop_reason
            elif target_act.kind == "click_mission_fail_ok":
                self._last_playbook_step_idx = 0
                self._recent_playbook_steps.clear()
                self.current_run_started_at = None
                self.target_solver.reset()
                logger.info("Minigame Event gagal (Mission Fail) — klik OK untuk ulang.")
            elif target_act.kind == "click_xmas_package_back":
                self._last_playbook_step_idx = 0
                self._recent_playbook_steps.clear()
                logger.warning("Popup Christmas Package terdeteksi — tutup lewat tombol Back agar aman.")
            elif target_act.kind == "click_rewards_get_ok":
                self._last_playbook_step_idx = 0
                self._recent_playbook_steps.clear()
                self._event_was_outside_village = False
                self.left_main_menu = False
                self.target_solver.reset()
                logger.info("Popup Rewards Get hadiah minigame ditutup (klik OK).")
            if target_act.wait_seconds > 0.0:
                self.inputs.sleep(target_act.wait_seconds)
            return StepOutcome(
                action=f"target_{target_act.kind}",
                clicked_template=f"target_{target_act.kind}",
                click_point=pt,
                stop_reason=stop_reason,
            )

        if target_act.wait_seconds > 0.0:
            self.inputs.sleep(target_act.wait_seconds)
        return StepOutcome(action=f"target_{target_act.kind}")

    def _handle_card_minigame(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Auto-solve visible Kekkai Seal and scroll/memory card minigames using pure computer vision."""
        if self.in_battle or self._is_non_card_event_mission():
            return None

        st_frame, st_ox, st_oy, st_rect = self._slice_stage_frame(frame, ox, oy)
        if is_target_minigame_arena(st_frame, stage_rect=st_rect):
            return None
        act = self.scroll_card_solver.step(st_frame, now, offset_x=st_ox, offset_y=st_oy)
        if act is None:
            kekkai_popup_out = self._handle_kekkai_popup(now, st_frame, st_ox, st_oy)
            if kekkai_popup_out is not None:
                return kekkai_popup_out

            seal_act = self.seal_solver.step(st_frame, now, offset_x=st_ox, offset_y=st_oy)
            if seal_act is not None:
                self._kekkai_signpost_attempts = 0
                self._kekkai_last_floor_seal_at = 0.0
                self._kekkai_last_floor_seal_pos = None
                self._kekkai_no_seal_since = None
                self.unknown_since = None
                self.last_real_progress_at = now
                self.left_main_menu = True
                if seal_act.click_point is not None:
                    cx, cy = seal_act.click_point
                    target = MatchResult(
                        name=f"seal_{seal_act.kind}",
                        matched=True,
                        score=1.0,
                        box=(cx - 10, cy - 10, 20, 20),
                        center=(cx, cy),
                        reason="kekkai_seal_vision",
                    )
                    pt = self._perform_click(target, seal_act.description, unhover=True, allow_self_heal=False)
                    self.last_nav_click_name = f"seal_{seal_act.kind}"
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(max(0.01, float(seal_act.wait_seconds)))
                    return StepOutcome(
                        action=f"seal_{seal_act.kind}",
                        clicked_template=seal_act.kind,
                        click_point=pt,
                    )
                self.inputs.sleep(max(0.01, float(seal_act.wait_seconds)))
                return StepOutcome(action=f"seal_{seal_act.kind}")

        active_mode_key = self._current_tp_routine_key() or self._effective_mission_mode()
        learned_mg_prof = self.shadow_teacher.get_profile(active_mode_key)
        pair_eligible = (
            self._effective_mission_mode() == "daily_tp_routine"
            or active_mode_key in (
                "cat_msn170",
                "cat_msn173",
                "cat_msn225",
            )
            or (
                learned_mg_prof is not None
                and learned_mg_prof.detected_minigame in ("card_matching", "pair_cards", "scroll_cards", "speed_match")
            )
        )
        pair_board_visible = is_pair_card_board_visible(st_frame, stage_rect=st_rect)
        if act is None:
            in_lobby_or_menu = (
                locate_select_character_banner(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy) is not None
            )
            if not in_lobby_or_menu:
                for guard_tmpl in (
                    "btn_play_character",
                    "btn_char_play",
                    "btn_mission_room",
                    "btn_grade_a_mission",
                    "btn_mission_next_page",
                    "btn_mission_confirm_ok",
                ):
                    gr = self._inspect(guard_tmpl, frame, ox, oy, allow_scale_probe=False)
                    if gr and (gr.matched or gr.score >= 0.85):
                        in_lobby_or_menu = True
                        break
            if not in_lobby_or_menu:
                act = self.speed_match_solver.step(
                    st_frame,
                    now,
                    offset_x=st_ox,
                    offset_y=st_oy,
                    stage_rect=st_rect,
                )
                if act is None and (
                    pair_eligible
                    or pair_board_visible
                    or _detect_pair_grid_origin(st_frame, stage_rect=st_rect)[3]
                ):
                    act = self.pair_card_solver.step(
                        st_frame,
                        now,
                        offset_x=st_ox,
                        offset_y=st_oy,
                        stage_rect=st_rect,
                    )
        if act is None:
            if not pair_board_visible:
                kekkai_map_out = self._handle_kekkai_map_navigation(now, st_frame, st_ox, st_oy)
                if kekkai_map_out is not None:
                    return kekkai_map_out
            return None

        self.unknown_since = None
        self.last_real_progress_at = now
        self.left_main_menu = True
        if act.click_point is not None:
            cx, cy = act.click_point
            target = MatchResult(
                name=f"card_{act.kind}",
                matched=True,
                score=1.0,
                box=(cx - 10, cy - 10, 20, 20),
                center=(cx, cy),
                reason="card_minigame_vision",
            )
            pt = self._perform_click(target, act.description, unhover=True, allow_self_heal=False)
            self.last_nav_click_name = f"card_{act.kind}"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.01, float(act.wait_seconds)))
            return StepOutcome(
                action=f"card_{act.kind}",
                clicked_template=act.kind,
                click_point=pt,
            )

        self.inputs.sleep(max(0.01, float(act.wait_seconds)))
        return StepOutcome(action=f"card_{act.kind}")

    def _handle_weight_minigame(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Pure-vision solver for Senior Ninja Tutor Stage 1-1 ('Weight' Scale minigame)."""
        st_frame, st_ox, st_oy, _st_rect = self._slice_stage_frame(frame, ox, oy)
        act = self.weight_solver.step(st_frame, now, offset_x=st_ox, offset_y=st_oy)
        if act is None:
            return None

        self.unknown_since = None
        self.left_main_menu = True
        self.last_real_progress_at = now
        if act.point is not None:
            cx, cy = act.point
            box = act.box or (cx - 40, cy - 16, 80, 32)
            target = MatchResult(
                name=f"weight_{act.kind}",
                matched=True,
                score=1.0,
                box=(box[0] + st_ox, box[1] + st_oy, box[2], box[3]),
                center=(cx, cy),
                reason="weight_scale_solver",
            )
            pt = self._perform_click(
                target,
                act.description or f"Weight Scale ({act.kind})",
                unhover=True,
                allow_self_heal=False,
            )
            self.last_nav_click_name = f"weight_{act.kind}"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.02, float(act.wait_seconds)))
            return StepOutcome(
                action=f"weight_{act.kind}",
                clicked_template=f"weight_{act.kind}",
                click_point=pt,
            )

        self.inputs.sleep(max(0.02, float(act.wait_seconds)))
        return StepOutcome(action=f"weight_{act.kind}")

    def _handle_red_orb_minigame(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Pure-vision ultra-fast solver for 'Ujian Klik YinYang Merah' (ignores blue orbs 100%)."""
        st_frame, st_ox, st_oy, _st_rect = self._slice_stage_frame(frame, ox, oy)
        act = self.red_orb_solver.step(st_frame, now, offset_x=st_ox, offset_y=st_oy)
        if act is None:
            self._set_target_fast_capture(False)
            return None

        self._set_target_fast_capture(act.kind in ("click_orb", "wait_orb"))
        self._step_minigame_active = True
        self.unknown_since = None
        self.left_main_menu = True
        self.last_real_progress_at = now

        if act.point is not None:
            cx, cy = act.point
            if act.kind == "click_orb":
                if not self.dry_run:
                    self.inputs.click(cx, cy)
                now_c = self.clock()
                self._consecutive_idle_steps = 0
                self.last_activity_at = now_c
                self.last_real_progress_at = now_c
                self.last_discord_alert_at = 0.0
                self.last_activity_desc = f"orb_{act.kind} ({act.description})"
                self.last_nav_click_name = f"orb_{act.kind}"
                self.last_nav_click_at = now_c
                prefix = "[DRY-RUN] Akan klik" if self.dry_run else "Klik"
                logger.info("%s orb_%s (%s) di (%d, %d)", prefix, act.kind, act.description, cx, cy)
                if act.wait_seconds > 0.0:
                    self.inputs.sleep(float(act.wait_seconds))
                return StepOutcome(
                    action=f"orb_{act.kind}",
                    clicked_template=f"orb_{act.kind}",
                    click_point=(cx, cy),
                )

            box = act.box or (cx - 40, cy - 16, 80, 32)
            target = MatchResult(
                name=f"orb_{act.kind}",
                matched=True,
                score=1.0,
                box=(box[0] + st_ox, box[1] + st_oy, box[2], box[3]),
                center=(cx, cy),
                reason="red_orb_solver",
            )
            pt = self._perform_click(
                target,
                act.description or f"YinYang Merah ({act.kind})",
                unhover=True,
                allow_self_heal=False,
            )
            self.last_nav_click_name = f"orb_{act.kind}"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.02, float(act.wait_seconds)))
            return StepOutcome(
                action=f"orb_{act.kind}",
                clicked_template=f"orb_{act.kind}",
                click_point=pt,
            )

        self.inputs.sleep(max(0.015, float(act.wait_seconds)))
        return StepOutcome(action=f"orb_{act.kind}")

    def _handle_pipe_minigame(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Pure-vision solver for 'Ujian Sambung Ujung' (Pipe Puzzle Solver)."""
        st_frame, st_ox, st_oy, _st_rect = self._slice_stage_frame(frame, ox, oy)
        act = self.pipe_solver.step(st_frame, now, offset_x=st_ox, offset_y=st_oy)
        if act is None:
            return None

        self._step_minigame_active = True
        self.unknown_since = None
        self.left_main_menu = True
        self.last_real_progress_at = now
        if act.point is not None:
            cx, cy = act.point
            box = act.box or (cx - 24, cy - 24, 48, 48)
            target = MatchResult(
                name=f"pipe_{act.kind}",
                matched=True,
                score=1.0,
                box=(box[0] + st_ox, box[1] + st_oy, box[2], box[3]),
                center=(cx, cy),
                reason="pipe_puzzle_solver",
            )
            pt = self._perform_click(
                target,
                act.description or f"Sambung Ujung ({act.kind})",
                unhover=(act.kind == "click_play"),
                allow_self_heal=False,
            )
            self.last_nav_click_name = f"pipe_{act.kind}"
            self.last_nav_click_at = self.clock()
            self.inputs.sleep(max(0.02, float(act.wait_seconds)))
            return StepOutcome(
                action=f"pipe_{act.kind}",
                clicked_template=f"pipe_{act.kind}",
                click_point=pt,
            )

        self.inputs.sleep(max(0.02, float(act.wait_seconds)))
        return StepOutcome(action=f"pipe_{act.kind}")

    def _is_active_minigame_or_kekkai_screen(self, frame: np.ndarray) -> bool:
        """Return True if frame displays a card/recipe scroll minigame, Exam solver, or Kekkai Seal puzzle/map."""
        frame_id = id(frame)
        if frame_id != self._step_frame_id:
            self._reset_step_caches(frame_id)
        if self._step_minigame_active is not None:
            return self._step_minigame_active
        st_frame, _st_ox, _st_oy, st_rect = self._slice_stage_frame(frame, 0, 0)
        eff_mode = self._effective_mission_mode()
        active = bool(
            _detect_pair_grid_origin(st_frame, stage_rect=st_rect)[3]
            or detect_scroll_card_board(st_frame) is not None
            or detect_kekkai_seal_board(st_frame) is not None
            or detect_kekkai_popup_ok(st_frame) is not None
            or detect_kekkai_floor_seal(st_frame) is not None
            or is_kekkai_seals_hud_visible(st_frame)
            or is_weight_scale_screen(st_frame)
            or (eff_mode == "senior_tutor_red_orb" and is_red_orb_screen(st_frame))
            or (eff_mode == "senior_tutor_pipe" and is_pipe_puzzle_screen(st_frame))
        )
        self._step_minigame_active = active
        return active

    _ACTIVE_NAVIGATION_MENU_TEMPLATES: tuple[str, ...] = (
        "btn_char_play",
        "btn_play_character",
        "char_slot_level",
        "char_edgaar",
        "btn_mission_room",
        "btn_hunting_house",
        "btn_event_turkey",
        "btn_exam_senior_tutor",
        "btn_exam_stage_start",
        "btn_weight_play",
        "btn_eudemon_garden",
        "eudemon_garden_header",
        "btn_eudemon_page_next",
        "btn_eudemon_battle",
        "eudemon_kamaitachi",
        "eudemon_hell_horse",
        "eudemon_kabutomushi_musha",
        "eudemon_kinkaku_ginkaku",
        "eudemon_thunder_eagle",
        "btn_grade_a_mission",
        "btn_mission_next_page",
        "btn_mission_confirm_ok",
        "mission_assassins_confirm",
        "mission_assassins_plot",
        "mission_blacksmith_trouble",
        "mission_rock_village",
        "mission_fierce_cats",
        "btn_battle_orange",
        "btn_battle_green",
        "enemy_pumpkin",
        "enemy_turkey",
        "enemy_fairy",
        "enemy_yam",
        "enemy_corn",
        "heart_filled",
        "heart_empty",
        "btn_heart_plus",
        "popup_token_confirm",
        "btn_token_ok",
        "btn_attack",
        "btn_charge",
    )

    def _is_active_navigation_menu_screen(self, frame: np.ndarray, ox: int, oy: int) -> bool:
        """Return True when any active Village, Mission, Hunting/Eudemon, Event, Select-Char, Combat, or Minigame UI is visible."""
        if self.in_battle or self._is_active_minigame_or_kekkai_screen(frame):
            return True
        if locate_select_character_banner(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy) is not None:
            return True
        if locate_eudemon_header(frame, self.matcher, self.templates, offset_x=0, offset_y=0) is not None:
            return True
        for menu_tmpl in self._ACTIVE_NAVIGATION_MENU_TEMPLATES:
            chk = self._inspect(menu_tmpl, frame, ox, oy, allow_scale_probe=False)
            if chk and chk.matched:
                return True
        return False

    def _handle_post_mission_share_close(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Close post-mission 'Share with teammates' / reward popup cleanly via red 'X'."""
        if self.in_battle:
            return None
        # Never fire inside card/recipe minigames or Kekkai Seal maps/puzzles
        if self._is_active_minigame_or_kekkai_screen(frame):
            return None

        suc_popup = self._inspect("popup_mission_success", frame, ox, oy, allow_scale_probe=False)
        suc_banner = self._inspect("mission_success_banner", frame, ox, oy, allow_scale_probe=False)
        has_success_banner = bool((suc_popup and suc_popup.matched) or (suc_banner and suc_banner.matched))
        recently_finished = (
            self.last_nav_click_name in ("btn_mission_success_ok", "btn_mission_victory_ok", "post_mission_share_close")
            and (now - self.last_nav_click_at) <= 20.0
        )
        if not (self.left_main_menu or recently_finished or has_success_banner):
            return None

        # Never close active Village, Mission Room, Hunting/Eudemon, Event, Select-Character, or Combat screens
        if not has_success_banner:
            if self._is_active_navigation_menu_screen(frame, ox, oy):
                return None
        else:
            for menu_tmpl in ("btn_mission_room", "btn_hunting_house", "btn_char_play", "btn_play_character"):
                chk = self._inspect(menu_tmpl, frame, ox, oy, allow_scale_probe=False)
                if chk and chk.matched:
                    return None

        canvas_rect = estimate_village_canvas_bounds(frame, stage_rect=self._get_live_cdp_stage_rect(frame))
        win_close = self._inspect("btn_win_close", frame, ox, oy, allow_scale_probe=False)
        if win_close and win_close.matched and not (has_success_banner or recently_finished):
            # Reject outer window-exit 'X' in top-right corner of un-templated menu modals
            # (e.g., Material Market, Shop, Gear, Profile, Settings at rel_x >= 0.90, rel_y <= 0.18).
            cx0, cy0, cw, ch = canvas_rect
            lx = int(win_close.center[0]) - ox
            ly = int(win_close.center[1]) - oy
            rel_x = (lx - cx0) / float(max(1, cw))
            rel_y = (ly - cy0) / float(max(1, ch))
            if rel_x >= 0.90 and rel_y <= 0.18:
                return None

        if not (win_close and win_close.matched):
            # Pure-vision red 'X' fallback requires explicit post-mission evidence (banner or Victory OK)
            recent_ok_click = (
                self.last_nav_click_name in ("btn_mission_success_ok", "btn_mission_victory_ok")
                and (now - self.last_nav_click_at) <= 10.0
            )
            if not (has_success_banner or recent_ok_click):
                return None
            x_act = detect_village_popup_close_x(
                frame,
                canvas_rect,
                zy1_frac=0.72,
                offset_x=ox,
                offset_y=oy,
            )
            if x_act is None:
                return None
            win_close = MatchResult(
                name="btn_win_close",
                matched=True,
                score=0.95,
                box=x_act.box,
                center=x_act.click_point,
                reason="share_close_x_vision",
            )

        self.unknown_since = None
        if self.last_nav_click_name == "post_mission_share_close" and (now - self.last_nav_click_at) < 0.35:
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        pt = self._perform_click(
            win_close,
            "tutup popup Share with teammates / akhir misi (tanda silang X)",
            unhover=True,
        )
        self.last_nav_click_name = "post_mission_share_close"
        self.last_nav_click_at = self.clock()

        if self.left_main_menu:
            self._reset_battle_state()
            self._reset_recruit_state()
            self._reset_minigame_solvers()
            self.in_assassins_boss_wave = False
            self.left_main_menu = False
            self._custom_page_flips = 0
            self._mission_other_tab_clicked = False
            self._last_grade_a_box = None
            if not self.dry_run and not self.run_counted_this_cycle:
                self.runs_completed += 1
                self.run_counted_this_cycle = True
                dur = (now - self.current_run_started_at) if self.current_run_started_at is not None else None
                self.current_run_started_at = None
                self._on_mission_cycle_completed(dur)
                self._last_hud_scan_at = 0.0
                logger.info(
                    "Misi #%d selesai via tutup Share X (%s).",
                    self.runs_completed,
                    self.config.mission_name,
                )
                if self._advance_daily_tp_routine("completed"):
                    return StepOutcome(
                        action="click_share_close_x",
                        clicked_template="btn_win_close",
                        click_point=pt,
                        stop_reason=self.stop_reason,
                    )
            if (
                not self.dry_run
                and self.config.max_runs is not None
                and self.runs_completed >= self.config.max_runs
            ):
                self.stop_reason = StopReason.MAX_RUNS_REACHED
                logger.info("Target %d putaran tercapai. Bot selesai.", self.config.max_runs)
                return StepOutcome(
                    action="click_share_close_x",
                    clicked_template="btn_win_close",
                    click_point=pt,
                    stop_reason=self.stop_reason,
                )

        self.inputs.sleep(self.config.post_action_wait_seconds)
        return StepOutcome(
            action="click_share_close_x",
            clicked_template="btn_win_close",
            click_point=pt,
        )

    def _handle_village_login_popup(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """Auto-claim/spin and close blocking Village daily/gift popups (Kage's Gift, Daily Spin, etc.)."""
        if self.in_battle:
            return None
        # Never fire inside card/recipe minigames or Kekkai Seal maps/puzzles
        if self._is_active_minigame_or_kekkai_screen(frame):
            return None
        allow_after_login = self.last_nav_click_name in ("btn_play_character", "btn_char_play")
        if self.left_main_menu and not allow_after_login:
            return None
        allow_no_hud = self.last_nav_click_name in (
            "btn_play_character",
            "btn_char_play",
            "village_popup_claim",
            "village_popup_close_x",
        )

        # Never trigger on Select Character, open Village buildings/Mission Room, Eudemon/Hunting House, Event, or Battle screens
        if self._is_active_navigation_menu_screen(frame, ox, oy):
            return None

        # Confirm darkened or normal Village HUD / friend bar anchor via shape score
        hud_cp_box: tuple[int, int, int, int] | None = None
        team_badge_box: tuple[int, int, int, int] | None = None
        recruit_box: tuple[int, int, int, int] | None = None

        cp_res = self._inspect("hud_cp_icon", frame, ox, oy)
        if cp_res and cp_res.score >= 0.85 and cp_res.box is not None:
            hud_cp_box = cp_res.box
        tb_res = self._inspect("team_badge", frame, ox, oy)
        if tb_res and tb_res.score >= 0.78 and tb_res.box is not None:
            team_badge_box = tb_res.box
        rc_res = self._inspect("btn_recruit", frame, ox, oy)
        if rc_res and rc_res.score >= 0.85 and rc_res.box is not None:
            recruit_box = rc_res.box

        if hud_cp_box is None and team_badge_box is None and recruit_box is None:
            if not (allow_no_hud and not self.left_main_menu):
                return None
            for end_tmpl in ("mission_success_banner", "popup_mission_success"):
                end_chk = self._inspect(end_tmpl, frame, ox, oy)
                if end_chk and end_chk.matched:
                    return None

        # Adjust anchor boxes from screen coords back to frame coords
        def _to_frame(b: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
            if b is None:
                return None
            return (b[0] - ox, b[1] - oy, b[2], b[3])

        act = self.village_popup_handler.decide(
            frame,
            now,
            hud_cp_box=_to_frame(hud_cp_box),
            team_badge_box=_to_frame(team_badge_box),
            recruit_box=_to_frame(recruit_box),
            stage_rect=self._get_live_cdp_stage_rect(frame),
            offset_x=ox,
            offset_y=oy,
        )
        if act is None:
            return None

        if (
            self.last_nav_click_name == f"village_popup_{act.kind}"
            and (now - self.last_nav_click_at) < 0.45
        ):
            self.inputs.sleep(self.config.poll_interval_seconds)
            return StepOutcome(action="debounce_nav")

        self.unknown_since = None
        cx, cy = act.click_point
        target = MatchResult(
            name=f"village_popup_{act.kind}",
            matched=True,
            score=1.0,
            box=act.box,
            center=(cx, cy),
            reason="village_daily_popup_vision",
        )
        pt = self._perform_click(target, act.description, unhover=True, allow_self_heal=False)
        self.last_nav_click_name = f"village_popup_{act.kind}"
        self.last_nav_click_at = self.clock()
        self.inputs.sleep(max(0.25, self.config.post_action_wait_seconds))
        return StepOutcome(
            action=f"village_popup_{act.kind}",
            clicked_template=f"village_popup_{act.kind}",
            click_point=pt,
        )

    def _handle_hunting_house_mode(
        self,
        now: float,
        frame: np.ndarray,
        ox: int,
        oy: int,
    ) -> StepOutcome | None:
        """AMF-aware Hunting House Auto-Sweep: farms active bosses and stops when AMF shows 0x left."""
        snap_fn = getattr(self.screen, "get_amf_snapshot", None)
        if callable(snap_fn) and not self.in_battle:
            amf_snap = snap_fn()
            if amf_snap.hunting_bosses and all(b.remaining <= 0 for b in amf_snap.hunting_bosses):
                if self._advance_full_daily_chain("hunting_house_done"):
                    return StepOutcome(action="daily_chain_advance")
                logger.info("Semua %d boss Hunting House sudah 0x (habis di AMF)! Bot berhenti otomatis.", len(amf_snap.hunting_bosses))
                self.stop_reason = StopReason.MAX_RUNS_REACHED
                return StepOutcome(action="hunting_house_exhausted_stop", stop_reason=self.stop_reason)

        eud_win = self._inspect("popup_mission_success", frame, ox, oy)
        if eud_win and eud_win.matched:
            self.unknown_since = None
            for ok_name in ("btn_win_close", "btn_mission_success_ok", "btn_level_up_ok"):
                ok_btn = self._inspect(ok_name, frame, ox, oy)
                if ok_btn and ok_btn.matched:
                    self._reset_battle_state()
                    self._reset_recruit_state()
                    pt = self._perform_click(ok_btn, "tutup popup 'Mission Success!' Hunting House")
                    self.last_nav_click_name = "hunting_win_close"
                    self.last_nav_click_at = self.clock()
                    if not self.dry_run and not self.run_counted_this_cycle:
                        self.runs_completed += 1
                        self.run_counted_this_cycle = True
                        dur = (now - self.current_run_started_at) if self.current_run_started_at is not None else None
                        self.current_run_started_at = None
                        self._on_mission_cycle_completed(dur)
                        logger.info("Hunting House Sweep #%d selesai.", self.runs_completed)
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(action="click_hunting_win_close", clicked_template=ok_name, click_point=pt)

        eud_out = self._handle_eudemon_navigation(now, frame, ox, oy)
        if eud_out is not None:
            return eud_out
        return self._handle_character_select_grid(now, frame, ox, oy)

    def _maybe_periodic_or_proactive_refresh(self, now: float, frame: np.ndarray) -> bool:
        """Reload tab cleanly between missions on timer or proactive anti-lag drift."""
        if self.dry_run:
            return False
        if (
            self.config.auto_refresh_minutes > 0
            and (now - self.last_browser_refresh_at) >= self.config.auto_refresh_minutes * 60.0
        ):
            ok = self._trigger_browser_reload(
                now,
                reason=f"Auto-Refresh berkala ({self.config.auto_refresh_minutes:g} menit) di sela misi",
                is_recovery=False,
                frame=frame,
            )
            if ok:
                self.perf_watchdog.mark_refreshed(now)
            return ok
        if self.config.proactive_antilag_refresh:
            should_ref, reason_txt = self.perf_watchdog.should_proactive_refresh(
                self._effective_mission_mode(),
                now,
            )
            if should_ref:
                ok = self._trigger_browser_reload(
                    now,
                    reason=reason_txt,
                    is_recovery=False,
                    frame=frame,
                )
                if ok:
                    self.perf_watchdog.mark_refreshed(now)
                return ok
        return False

    def _classify_passive_frame_scene(self, frame: np.ndarray, ox: int, oy: int) -> str:
        """Classify live frame scene visually in strict priority order during passive/manual recording."""
        mroom = self._inspect("btn_mission_room", frame, ox, oy, allow_scale_probe=False)
        if mroom and mroom.matched:
            return "village"
        if locate_select_character_banner(frame, self.matcher, self.templates, offset_x=ox, offset_y=oy) is not None:
            return "select_character"
        for tname in (
            "btn_mission_success_ok",
            "btn_mission_victory_ok",
            "mission_success_banner",
            "mission_victory_banner",
        ):
            res = self._inspect(tname, frame, ox, oy, allow_scale_probe=False)
            if res and res.matched:
                return "victory"
        if locate_eudemon_header(frame, self.matcher, self.templates, offset_x=0, offset_y=0) is not None:
            return "hunting_menu"
        for h_tmpl in ("btn_eudemon_garden", "btn_eudemon_page_next", "btn_eudemon_battle"):
            h_res = self._inspect(h_tmpl, frame, ox, oy, allow_scale_probe=False)
            if h_res and h_res.matched:
                return "hunting_menu"
        stage_rect = self._get_stage_rect(frame)
        if is_wolf_defense_arena(frame, stage_rect=stage_rect) or is_christmas_santa_arena(frame, stage_rect=stage_rect):
            return "minigame_target"
        if detect_wolf_stage_clear_ok(frame, stage_rect=stage_rect) is not None:
            return "event_menu"
        atk_chk = self._inspect("btn_attack", frame, ox, oy, allow_scale_probe=False)
        chg_chk = self._inspect("btn_charge", frame, ox, oy, allow_scale_probe=False)
        if (
            self._has_active_battle_enemy_hud(frame, ox, oy)
            or (atk_chk and atk_chk.matched)
            or (chg_chk and chg_chk.matched)
            or inspect_battle_hud(
                frame,
                self.matcher,
                self.templates,
                offset_x=ox,
                offset_y=oy,
                hint_scale=self._cross_pc_scale,
            )
            is not None
        ):
            return "battle"
        cut = self._inspect("banner_click_continue", frame, ox, oy, allow_scale_probe=False)
        if cut and cut.matched and cut.score >= 0.85:
            return "cutscene"
        conf = self._inspect("btn_mission_confirm_ok", frame, ox, oy, allow_scale_probe=False)
        if conf and conf.matched:
            return "mission_confirm"
        nxt = self._inspect("btn_mission_next_page", frame, ox, oy, allow_scale_probe=False)
        grd = self._inspect("btn_grade_a_mission", frame, ox, oy, allow_scale_probe=False)
        if (nxt and nxt.matched) or (grd and grd.matched):
            return "mission_room"
        cp_hud = self._inspect("hud_cp_icon", frame, ox, oy, allow_scale_probe=False)
        if cp_hud and cp_hud.matched:
            return "map_walk"
        return "event_menu"

    def observe_passive_frame(self) -> None:
        """Passively fingerprint CDP screens & record manual clicks while macro is paused (Shadow Learning)."""
        teach_on = bool(self.shadow_teacher.enabled or self.config.shadow_teach_enabled)
        if self.dry_run or (not self.config.passive_shadow_learn and not teach_on):
            return
        if not hasattr(self.screen, "session"):
            return
        now = self.clock()
        interval = 0.35 if teach_on else 1.5
        if (now - self._last_passive_observe_at) < interval:
            return
        self._last_passive_observe_at = now
        try:
            frame, ox, oy = self.screen.grab(self.config.game_region)
            self._reset_step_caches(id(frame))
            if teach_on:
                if not self.shadow_teacher.enabled:
                    self.shadow_teacher.start_session(self._effective_mission_mode(), self.config.mission_name)
                sc_type = self._classify_passive_frame_scene(frame, ox, oy)
                self._observe_current_scene(now, frame, scene_type_override=sc_type)
                steps = self.shadow_teacher.observe_tick(
                    self.screen.session,
                    frame,
                    ox,
                    oy,
                    mission_mode=self._effective_mission_mode(),
                    stage_rect=self._get_stage_rect(frame),
                    detected_scene_type=sc_type,
                    now=now,
                )
                for st in steps:
                    logger.info(
                        "[Belajar Manual #%d] Klik (%.2f, %.2f) di layar '%s' tercatat.",
                        st["step_idx"],
                        st["xf"],
                        st["yf"],
                        st["scene_type"],
                    )
            else:
                self._observe_current_scene(now, frame)
        except Exception as exc:
            logger.debug("observe_passive_frame dilewati: %s", exc)

    def _trigger_browser_reload(
        self,
        now: float,
        *,
        reason: str,
        is_recovery: bool = False,
        frame: np.ndarray | None = None,
    ) -> bool:
        """Safely reload browser tab via CDP backend and reset per-round states."""
        reload_fn = getattr(self.screen, "reload", None)
        if not callable(reload_fn):
            logger.debug("Reload dilewati karena backend layar tidak mendukung Page.reload.")
            return False
        if not bool(reload_fn()):
            return False

        self._reset_battle_state()
        self._reset_recruit_state()
        self.in_assassins_boss_wave = False
        self.left_main_menu = False
        self._event_was_outside_village = False
        self.unknown_since = None
        self.last_nav_click_name = None
        self.last_nav_click_at = 0.0
        self._last_page_flip_thumb = None
        self._custom_page_flips = 0
        self._mission_other_tab_clicked = False
        self._mission_other_tab_clicked_at = 0.0
        self._mission_other_tab_retries = 0
        self._last_grade_a_box = None
        self.scroll_card_solver.reset()
        self.pair_card_solver.reset()
        self.seal_solver.reset()
        self.village_popup_handler.reset()
        self._mission_grade_anchor_box = None
        self._tp_routine_row_select_attempts = 0
        self._consecutive_idle_steps = 0
        self._forest_walk_attempts = 0
        self._sticky_forest_npc = None
        self._sticky_generic_walk = None
        self._exhausted_walk_spots.clear()
        self._run_walk_seconds = 0.0
        self._run_walk_started_at = None
        self._run_combat_seconds = 0.0
        self._run_total_turns = 0
        self._run_wave_count = 0
        self._run_charge_count = 0
        self._repeat_click_name = None
        self._repeat_click_count = 0
        self._repeat_click_since = now
        self._recent_click_history.clear()
        self._char_slot_clicked_at = None
        self._char_select_since = None
        self._char_select_attempts = 0
        self._last_playbook_step_idx = 0
        self._recent_playbook_steps.clear()
        self._verified_native_1x = False
        self._runtime_row_templates.clear()
        self.last_browser_refresh_at = now
        self.last_activity_at = now
        self.last_real_progress_at = now
        self.last_discord_alert_at = 0.0
        self.last_activity_desc = reason
        if is_recovery:
            self.auto_recoveries_count += 1
        else:
            self.browser_refreshes_count += 1

        logger.info("%s — menunggu game termuat ulang...", reason)
        if not self.dry_run and self.config.discord_webhook_url:
            title = "🛠️ Auto-Recovery Browser" if is_recovery else "🔄 Auto-Refresh Browser"
            color = 0xF97316 if is_recovery else 0x06B6D4
            send_discord_webhook_async(
                self.config.discord_webhook_url,
                title=title,
                description=(
                    f"**Misi:** {self.config.mission_name}\n"
                    f"**Misi Selesai:** {self.runs_completed}\n"
                    f"**Detail:** {reason}\n"
                    "**Tindakan:** Tab browser di-refresh otomatis, memilih karakter lalu melanjutkan misi."
                ),
                color=color,
                frame_bgr=frame if is_recovery else None,
            )
        self.inputs.sleep(1.5)
        return True

    def step(self) -> StepOutcome:
        """Evaluate the current screen once and execute at most one state transition."""
        if self.controller is not None:
            if self.controller.stop_requested:
                self.stop_reason = StopReason.USER_INTERRUPTED
                return StepOutcome(action="stop", stop_reason=self.stop_reason)
            if self.controller.is_paused:
                return StepOutcome(action="paused")
        elif self.emergency_stop_fn and self.emergency_stop_fn():
            self.stop_reason = StopReason.USER_INTERRUPTED
            return StepOutcome(action="stop", stop_reason=self.stop_reason)

        now = self.clock()
        if (
            not self.dry_run
            and self.config.max_session_minutes is not None
            and self.config.max_session_minutes > 0
            and (now - self.session_started_at) >= self.config.max_session_minutes * 60.0
        ):
            logger.info(
                "Batas durasi sesi %.0f menit tercapai. Bot berhenti otomatis.",
                self.config.max_session_minutes,
            )
            self.stop_reason = StopReason.SESSION_TIME_REACHED
            return StepOutcome(action="stop", stop_reason=self.stop_reason)

        t_grab0 = time.monotonic()
        frame, ox, oy = self.screen.grab(self.config.game_region)
        self.perf_watchdog.record_capture_ms((time.monotonic() - t_grab0) * 1000.0)
        self._last_frame_ctx = (frame, ox, oy)
        self._reset_step_caches(id(frame))

        # 0-target-fast. Ultra-fast active Target Minigame loop (skips debug JPEG encoding, scene clustering, HUD & menu scans)
        if not self.in_battle and self.target_solver.is_in_active_arena(now, window_seconds=8.0):
            target_fast_out = self._handle_target_minigame(now, frame, ox, oy, fast_burst=True)
            if target_fast_out is not None:
                return target_fast_out

        # 0-weight-fast. Ultra-fast active Weight Scale loop (Ujian Hitung Berat Senjata)
        if not self.in_battle and self.weight_solver.is_recently_active(now, window_seconds=8.0):
            weight_fast_out = self._handle_weight_minigame(now, frame, ox, oy)
            if weight_fast_out is not None:
                return weight_fast_out

        # 0-red-orb-fast. Ultra-fast active YinYang Merah loop (Ujian Klik YinYang Merah)
        if not self.in_battle and (
            self._effective_mission_mode() == "senior_tutor_red_orb"
            and self.red_orb_solver.is_recently_active(now, window_seconds=8.0)
        ):
            orb_fast_out = self._handle_red_orb_minigame(now, frame, ox, oy)
            if orb_fast_out is not None:
                return orb_fast_out

        # 0-pipe-fast. Ultra-fast active Pipe Puzzle loop (Ujian Sambung Ujung)
        if not self.in_battle and (
            self._effective_mission_mode() == "senior_tutor_pipe"
            and self.pipe_solver.is_recently_active(now, window_seconds=8.0)
        ):
            pipe_fast_out = self._handle_pipe_minigame(now, frame, ox, oy)
            if pipe_fast_out is not None:
                return pipe_fast_out

        if not self.dry_run and (now - self._last_debug_frame_at) >= 12.0:
            self._last_debug_frame_at = now
            try:
                ok_jpg, jpg_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                if ok_jpg:
                    self._recent_debug_frames.append(("capture.jpg", jpg_buf.tobytes()))
            except Exception:
                pass
        in_fast_nav_burst = (
            not self.in_battle
            and self.last_nav_click_name in ("banner_click_continue", *GRADE_A_FAST_NAV_NAMES)
            and (now - self.last_nav_click_at) < 2.5
        )
        if not in_fast_nav_burst and not (self.in_battle and self._consecutive_idle_steps >= 1):
            self._observe_current_scene(now, frame)

        # 0. Periodic HUD Level/XP scan + Auto-Switch Mission + Auto-Stop at Target Level
        self.progress.mission_mode = self.config.mission_mode
        self.progress.target_level = self.config.target_level
        # Live exact AMF level sync (zero-OCR accuracy when CDP AMF listener has active stats)
        snap_fn = getattr(self.screen, "get_amf_snapshot", None)
        if callable(snap_fn):
            amf_snap = snap_fn()
            if amf_snap.player_stats is not None and amf_snap.player_stats.level is not None:
                amf_lv = int(amf_snap.player_stats.level)
                if self.progress.current_level != amf_lv:
                    self.progress.current_level = amf_lv
                if self.progress.start_level is None:
                    self.progress.start_level = amf_lv

        need_initial_hud = self.progress.current_xp is None
        hud_scan_interval = 3.0 if need_initial_hud else 6.0
        allow_hud_scan = (
            (not self.in_battle and not in_fast_nav_burst and (now - self._last_hud_scan_at) >= hud_scan_interval)
            or (need_initial_hud and (now - self._last_hud_scan_at) >= 4.0)
        )
        if allow_hud_scan:
            self._last_hud_scan_at = now
            hud_stats = read_hud_xp_and_level(
                frame,
                ox,
                oy,
                self.matcher,
                self.templates.get("hud_cp_icon"),
            )
            if hud_stats is not None:
                if (
                    self.progress.current_level is not None
                    and abs(hud_stats.level - self.progress.current_level) > 2
                ):
                    logger.warning(
                        "Pembacaan level anomali diabaikan: Lv %d (sebelumnya Lv %d).",
                        hud_stats.level,
                        self.progress.current_level,
                    )
                    hud_stats = None
            if hud_stats is not None:
                self.progress.update_hud_stats(hud_stats)
                if (
                    self.config.auto_switch_mission_enabled
                    and not self.in_battle
                    and hud_stats.level >= self.config.auto_switch_at_level
                    and self.config.mission_mode != self.config.auto_switch_to_mission
                ):
                    new_mode = self.config.auto_switch_to_mission
                    new_name = MISSION_MODE_LABELS.get(new_mode, new_mode)
                    self.config.mission_mode = new_mode
                    self.config.mission_name = new_name
                    self.progress.mission_mode = new_mode
                    logger.info(
                        "Level %d tercapai — otomatis pindah misi ke %s (%s).",
                        hud_stats.level,
                        new_name,
                        new_mode,
                    )
                    if self.on_mission_switched is not None:
                        try:
                            self.on_mission_switched(new_mode, new_name)
                        except Exception:
                            pass
                    if not self.dry_run and self.config.discord_webhook_url:
                        send_discord_webhook_async(
                            self.config.discord_webhook_url,
                            title=f"🎯 Auto-Switch Misi (Lv {hud_stats.level})",
                            description=(
                                f"**Username:** `{self.config.character_name}`\n"
                                f"**Misi Baru:** {new_name}\n"
                                f"**Syarat:** Level >= {self.config.auto_switch_at_level}"
                            ),
                            color=0xA855F7,
                        )
                if (
                    not self.dry_run
                    and self.config.target_level is not None
                    and hud_stats.level >= self.config.target_level
                ):
                    logger.info(
                        "Target Level %d tercapai (Level saat ini: %d)! Bot berhenti otomatis.",
                        self.config.target_level,
                        hud_stats.level,
                    )
                    self.stop_reason = StopReason.TARGET_LEVEL_REACHED
                    return StepOutcome(action="stop", stop_reason=self.stop_reason)

        # 0b. Discord inactivity watchdog (alert if no new click/activity for >= discord_inactivity_seconds)
        if (
            not self.dry_run
            and self.config.discord_webhook_url
            and (now - self.last_activity_at) >= self.config.discord_inactivity_seconds
            and (self.last_discord_alert_at == 0.0 or (now - self.last_discord_alert_at) >= 120.0)
        ):
            idle_sec = int(now - self.last_activity_at)
            self.last_discord_alert_at = now
            logger.warning(
                "Tidak ada aktivitas baru selama %ds (terakhir: %s). Mengirim notifikasi Discord...",
                idle_sec,
                self.last_activity_desc,
            )
            send_discord_webhook_async(
                self.config.discord_webhook_url,
                title=f"⚠️ Macro Stuck ({idle_sec} detik tanpa aktivitas)",
                description=(
                    f"**Misi:** {self.config.mission_name}\n"
                    f"**Misi Selesai:** {self.runs_completed}\n"
                    f"**Aksi Terakhir:** `{self.last_activity_desc}`\n"
                    f"**Status:** Tidak ada klik/log baru selama {idle_sec} detik. Cek layar game!"
                ),
                color=0xF59E0B,
                frame_bgr=frame,
            )

        # 0c. Periodic Discord character status report (Username, Level, XP, XP/jam, Target & ETA)
        if (
            not self.dry_run
            and self.config.discord_webhook_url
            and self.config.discord_report_interval_seconds > 0.0
            and (now - self.last_discord_report_at) >= self.config.discord_report_interval_seconds
        ):
            self.last_discord_report_at = now
            snap = self.progress.snapshot()
            lv_str = f"Lv {snap.current_level}" if snap.current_level is not None else "Belum terbaca"
            if snap.current_xp is not None and snap.max_xp is not None and snap.max_xp > 0:
                pct = (snap.current_xp / float(snap.max_xp)) * 100.0
                xp_str = f"{snap.current_xp:,} / {snap.max_xp:,} ({pct:.1f}%)"
            else:
                xp_str = "Belum terbaca"
            if snap.target_level is not None:
                if snap.missions_to_target is not None:
                    eta_str = format_duration_short(snap.eta_seconds)
                    target_str = f"Lv {snap.target_level} — ~{snap.missions_to_target} misi lagi (ETA: {eta_str})"
                else:
                    target_str = f"Lv {snap.target_level} (menghitung...)"
            else:
                target_str = "Tidak diset"
            avg_str = format_duration_short(snap.avg_run_seconds)
            xp_hr_str = f"{int(round(snap.xp_per_hour)):,}" if snap.xp_per_hour is not None else "--"
            gold_hr_str = f"{int(round(snap.gold_per_hour)):,}" if snap.gold_per_hour is not None else "--"
            interval_min = max(1, int(round(self.config.discord_report_interval_seconds / 60.0)))
            send_discord_webhook_async(
                self.config.discord_webhook_url,
                title=f"📊 Laporan Karakter (Tiap {interval_min} Menit)",
                description=(
                    f"**Username:** `{self.config.character_name}`\n"
                    f"**Level:** {lv_str}\n"
                    f"**EXP:** {xp_str}\n"
                    f"**Kecepatan:** ~{xp_hr_str} XP/jam | ~{gold_hr_str} Gold/jam\n"
                    f"**Total Sesi:** +{snap.total_xp_gained:,} XP | +{snap.total_gold_gained:,} Gold ({format_duration_short(snap.session_elapsed_seconds)})\n"
                    f"**Target Level:** {target_str}\n"
                    f"**Misi:** {self.config.mission_name} (Selesai: {self.runs_completed} | Rata-rata: {avg_str})"
                ),
                color=0x38BDF8,
            )

        # 1. Hard safety checks
        captcha = self._inspect("popup_captcha", frame, ox, oy)
        if captcha and captcha.matched:
            logger.error("Verifikasi manusia / CAPTCHA terdeteksi! Bot berhenti demi keamanan.")
            self.stop_reason = StopReason.CAPTCHA_DETECTED
            return StepOutcome(action="stop", stop_reason=self.stop_reason)

        defeat = self._inspect("popup_defeat", frame, ox, oy)
        if defeat and defeat.matched:
            if self._effective_mission_mode() == "save_the_temple":
                self.unknown_since = None
                self._reset_battle_state()
                logger.info("Kalah pada Save the temple! tetap dapat EXP — klik OK & lanjutkan misi.")
                for ok_name in ("btn_mission_victory_ok", "btn_mission_success_ok", "btn_mission_confirm_ok", "btn_win_close"):
                    ok_btn = self._inspect(ok_name, frame, ox, oy)
                    if ok_btn and ok_btn.matched:
                        pt = self._perform_click(ok_btn, "tutup popup kalah (tetap dapat EXP)")
                        self.last_nav_click_name = "dismiss_temple_defeat_ok"
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(action="dismiss_temple_defeat_ok", clicked_template=ok_name, click_point=pt)
                fail_ok_pt = detect_target_mission_fail_ok(
                    frame,
                    stage_rect=self._get_stage_rect(frame),
                    offset_x=ox,
                    offset_y=oy,
                )
                if fail_ok_pt is not None:
                    fk_target = MatchResult(
                        name="btn_temple_fail_ok",
                        matched=True,
                        score=1.0,
                        box=(fail_ok_pt[0] - 18, fail_ok_pt[1] - 10, 36, 20),
                        center=fail_ok_pt,
                        reason="temple_defeat_fail_ok",
                    )
                    pt = self._perform_click(fk_target, "tutup popup kalah/fail (tetap dapat EXP)", allow_self_heal=False)
                    self.last_nav_click_name = "dismiss_temple_defeat_ok"
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(action="dismiss_temple_defeat_ok", clicked_template="btn_temple_fail_ok", click_point=pt)
            else:
                logger.error("Layar kekalahan (Defeat) terdeteksi. Bot berhenti.")
                self.stop_reason = StopReason.DEFEAT_DETECTED
                return StepOutcome(action="stop", stop_reason=self.stop_reason)

        revive_cancel_out = self._handle_battle_revive_cancel(now, frame, ox, oy)
        if revive_cancel_out is not None:
            return revive_cancel_out

        # 1-combat-fast. In-battle fast-path: handle combat turns right away before scanning out-of-battle menus/popups
        battle_ref = (
            self.last_battle_activity_at
            if self.last_battle_activity_at is not None
            else self.battle_started_at
        )
        if (
            self.in_battle
            and self.config.max_battle_seconds is not None
            and battle_ref is not None
            and (now - battle_ref) > self.config.max_battle_seconds
        ):
            logger.error(
                "Pertarungan tidak ada progres selama %.0fs. Menghentikan bot.",
                self.config.max_battle_seconds,
            )
            self._maybe_save_debug(frame, ox, oy, "debug_battle_timeout.png")
            self.stop_reason = StopReason.BATTLE_TIMEOUT
            return StepOutcome(action="stop", stop_reason=self.stop_reason)

        checked_combat_early = False
        if self.in_battle:
            checked_combat_early = True
            combat_outcome = self._handle_combat_turn(now, frame, ox, oy)
            if combat_outcome is not None:
                return combat_outcome

        # 1-fast. Ultra-fast consecutive story cutscene path: skip heavy popup/victory scans while advancing cutscenes
        checked_story_early = False
        is_grade_a_flow = self._is_grade_a_flow()
        if (
            is_grade_a_flow
            and not self.in_battle
            and self.last_nav_click_name == "banner_click_continue"
            and (now - self.last_nav_click_at) < 2.5
        ):
            checked_story_early = True
            story_outcome = self._handle_story_continue(now, frame, ox, oy)
            if story_outcome is not None:
                return story_outcome

        # 1-fast2. Ultra-fast Grade A menu / page-flip path: skip heavy combat/popup scans
        if (
            is_grade_a_flow
            and not self.in_battle
            and (
                self.last_nav_click_name in GRADE_A_FAST_NAV_NAMES
                or str(self.last_nav_click_name or "").startswith("select_")
            )
            and (now - self.last_nav_click_at) < 2.5
        ):
            fast_menu_outcome = self._handle_grade_a_menu_fast_path(now, frame, ox, oy)
            if fast_menu_outcome is not None:
                return fast_menu_outcome

        # 1-fast3. Active Grade A mission fast-path: cutscenes, Victory OK, combat entry, and walking NPCs/Go!
        eff_grade_mode_fast = self._effective_mission_mode()
        if (
            eff_grade_mode_fast in GRADE_A_MISSION_MODES
            and not self.in_battle
            and self.left_main_menu
            and (
                self.last_nav_click_name in _GRADE_A_ACTIVE_MISSION_NAV_NAMES
                or (now - self.last_nav_click_at) < 12.0
            )
        ):
            if not checked_story_early:
                checked_story_early = True
                story_fast_out = self._handle_story_continue(now, frame, ox, oy)
                if story_fast_out is not None:
                    return story_fast_out
            vic_banner_fast = self._inspect("mission_victory_banner", frame, ox, oy, allow_scale_probe=False)
            if vic_banner_fast and vic_banner_fast.matched:
                self.unknown_since = None
                if self.last_nav_click_name == "btn_mission_victory_ok" and (now - self.last_nav_click_at) < 0.14:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                for ok_name in ("btn_mission_victory_ok", "btn_mission_confirm_ok", "btn_level_up_ok"):
                    ok_btn = self._inspect(ok_name, frame, ox, oy, allow_scale_probe=False)
                    if ok_btn and ok_btn.matched:
                        self._reset_battle_state()
                        pt = self._perform_click(ok_btn, "centang hijau kotak Victory!")
                        self.last_nav_click_name = "btn_mission_victory_ok"
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(
                            action="click_mission_victory_ok",
                            clicked_template=ok_name,
                            click_point=pt,
                        )
            atk_fast = self._inspect("btn_attack", frame, ox, oy, allow_scale_probe=False)
            chg_fast = self._inspect("btn_charge", frame, ox, oy, allow_scale_probe=False)
            if (atk_fast and atk_fast.matched) or (chg_fast and chg_fast.matched):
                checked_combat_early = True
                combat_fast_out = self._handle_combat_turn(now, frame, ox, oy)
                if combat_fast_out is not None:
                    return combat_fast_out
            if eff_grade_mode_fast == "save_the_temple":
                map_fast_out = self._handle_save_the_temple_map(now, frame, ox, oy)
            elif eff_grade_mode_fast == "the_legendary_weapon":
                map_fast_out = self._handle_legendary_weapon_map(now, frame, ox, oy)
            elif eff_grade_mode_fast == "blacksmith_trouble":
                map_fast_out = self._handle_forest_walk_right(
                    now,
                    frame,
                    ox,
                    oy,
                    "npc_battle_dog",
                    "jalan ke kanan canvas arah anjing (Blacksmith's Trouble)",
                    "click_npc_battle_dog",
                )
            elif eff_grade_mode_fast == "rock_village":
                map_fast_out = self._handle_forest_npc_group(
                    now,
                    frame,
                    ox,
                    oy,
                    (
                        ("npc_rock_red", "jalan mendekati musuh merah (Request from the Rock Village)", "click_npc_rock_red"),
                        ("npc_rock_brown", "jalan mendekati musuh coklat (Request from the Rock Village)", "click_npc_rock_brown"),
                    ),
                )
            elif eff_grade_mode_fast == "fierce_cats":
                map_fast_out = self._handle_forest_npc_group(
                    now,
                    frame,
                    ox,
                    oy,
                    (
                        ("npc_cat_blue", "jalan mendekati kucing biru (Fierce Cats Gone Wild)", "click_npc_cat_blue"),
                        ("npc_cat_orange", "jalan mendekati kucing oranye (Fierce Cats Gone Wild)", "click_npc_cat_orange"),
                    ),
                )
            else:
                map_fast_out = self._handle_forest_walk_right(
                    now,
                    frame,
                    ox,
                    oy,
                    "npc_assassin_leader_purple",
                    "jalan ke kanan canvas (babak terakhir)",
                    "click_npc_assassin_leader",
                )
            if map_fast_out is not None:
                return map_fast_out
            # Fast story-dialog advance: eliminate the 6-second freeze after 'click anywhere to continue'
            # when the final dialog line awaits one more canvas tap to launch battle!
            if (
                self._last_story_continue_at > 0.0
                and 0.45 <= (now - self._last_story_continue_at) <= 4.5
                and self._story_nudge_count < 6
                and (now - self._last_story_nudge_at) >= 0.45
            ):
                suc_chk = self._inspect("mission_success_banner", frame, ox, oy, allow_scale_probe=False)
                suc_ok_chk = self._inspect("btn_mission_success_ok", frame, ox, oy, allow_scale_probe=False)
                if not ((suc_chk and suc_chk.matched) or (suc_ok_chk and suc_ok_chk.matched)):
                    sx0, sy0, sw, sh = self._get_stage_rect(frame)
                    tap_x = ox + sx0 + sw // 2
                    tap_y = oy + sy0 + int(round(sh * 0.84))
                    nudge_tgt = MatchResult(
                        name="banner_click_continue",
                        matched=True,
                        score=1.0,
                        box=(tap_x - 24, tap_y - 12, 48, 24),
                        center=(tap_x, tap_y),
                        reason="fast_story_dialog_advance",
                    )
                    pt_n = self._perform_click(
                        nudge_tgt,
                        "lanjutkan dialog cutscene akhir (fast advance ke battle)",
                        unhover=False,
                        allow_self_heal=False,
                    )
                    self._story_nudge_count += 1
                    self._last_story_nudge_at = self.clock()
                    self.last_nav_click_name = "banner_click_continue"
                    self.last_nav_click_at = self._last_story_nudge_at
                    self.inputs.sleep(min(0.02, self.config.post_action_wait_seconds))
                    return StepOutcome(
                        action="click_story_continue",
                        clicked_template="banner_click_continue",
                        click_point=pt_n,
                    )

        # 1a. Auto-Recovery on prolonged stuck / repeat-click / ping-pong loop (runs only AFTER CAPTCHA/Defeat safety checks)
        _minigame_exempt_prefixes = ("target_", "card_", "seal_", "weight_", "orb_", "pipe_")
        repeat_stuck = (
            not self.in_battle
            and self._repeat_click_name is not None
            and self._repeat_click_name != "banner_click_continue"
            and not str(self._repeat_click_name).startswith(_minigame_exempt_prefixes)
            and self._repeat_click_count >= 20
            and (now - self._repeat_click_since) >= min(45.0, self.config.auto_recover_stuck_seconds)
        )
        pingpong_names: list[str] = []
        pingpong_stuck = False
        if (
            not self.in_battle
            and self.config.auto_recover_stuck_seconds > 0
            and self._recent_click_history
        ):
            non_story_recent = [
                (ts, nm)
                for ts, nm in self._recent_click_history
                if nm != "banner_click_continue"
                and not str(nm).startswith(_minigame_exempt_prefixes)
            ]
            if len(non_story_recent) >= 12:
                uniq_names = sorted({nm for _, nm in non_story_recent})
                span = max(
                    non_story_recent[-1][0] - non_story_recent[0][0],
                    now - non_story_recent[0][0],
                )
                if len(uniq_names) <= 2 and span >= min(45.0, self.config.auto_recover_stuck_seconds):
                    pingpong_stuck = True
                    pingpong_names = uniq_names
        no_progress_stuck = (
            not self.in_battle
            and (now - self.last_real_progress_at) >= self.config.auto_recover_stuck_seconds
        )
        battle_freeze_stuck = (
            self.in_battle
            and (self.config.max_battle_seconds is None or self.config.max_battle_seconds > 60.0)
            and (now - self.last_activity_at) >= min(60.0, self.config.auto_recover_stuck_seconds)
        )
        idle_stuck = (now - self.last_activity_at) >= self.config.auto_recover_stuck_seconds
        if (
            not self.dry_run
            and self.config.auto_recover_stuck_seconds > 0
            and (idle_stuck or repeat_stuck or pingpong_stuck or no_progress_stuck or battle_freeze_stuck)
            and (self.last_recovery_at == 0.0 or (now - self.last_recovery_at) >= 120.0)
        ):
            self.last_recovery_at = now
            if repeat_stuck:
                stuck_sec = int(now - self._repeat_click_since)
                reason_txt = (
                    f"Auto-Recovery stuck klik berulang {self._repeat_click_count}x "
                    f"`{self._repeat_click_name}` selama {stuck_sec} detik"
                )
            elif pingpong_stuck:
                stuck_sec = int(now - non_story_recent[0][0])
                reason_txt = (
                    f"Auto-Recovery stuck loop bolak-balik {' <-> '.join(pingpong_names)} "
                    f"selama {stuck_sec} detik"
                )
            elif no_progress_stuck and not idle_stuck:
                stuck_sec = int(now - self.last_real_progress_at)
                reason_txt = f"Auto-Recovery tidak ada progres nyata selama {stuck_sec} detik (terakhir: {self.last_activity_desc})"
            else:
                stuck_sec = int(now - self.last_activity_at)
                reason_txt = f"Auto-Recovery stuck {stuck_sec} detik (terakhir: {self.last_activity_desc})"
            if self._trigger_browser_reload(
                now,
                reason=reason_txt,
                is_recovery=True,
                frame=frame,
            ):
                return StepOutcome(action="auto_recover_reload")

        # 1b. Dismiss 'You cannot recruit new teammate...' popup immediately if visible
        if not self.in_battle:
            cannot_recruit_outcome = self._handle_cannot_recruit_popup(now, frame, ox, oy)
            if cannot_recruit_outcome is not None:
                return cannot_recruit_outcome

        # 1c. 'Mission Success!' screen (always handled regardless of mission_mode) & Grade A 'Victory!' popup
        suc_banner = self._inspect("mission_success_banner", frame, ox, oy)
        suc_popup = self._inspect("popup_mission_success", frame, ox, oy)
        suc_ok_direct = self._inspect("btn_mission_success_ok", frame, ox, oy)
        mission_success_hit = bool(
            (suc_banner and suc_banner.matched)
            or (not self.in_battle and suc_popup and suc_popup.matched)
            or (not self.in_battle and suc_ok_direct and suc_ok_direct.matched and suc_ok_direct.score >= 0.85)
        )
        if mission_success_hit:
            self.unknown_since = None
            if self.last_nav_click_name == "btn_mission_success_ok" and (now - self.last_nav_click_at) < 0.20:
                self.inputs.sleep(self.config.poll_interval_seconds)
                return StepOutcome(action="debounce_nav")
            for ok_name in ("btn_mission_success_ok", "btn_mission_victory_ok", "btn_level_up_ok", "btn_win_close"):
                ok_btn = suc_ok_direct if ok_name == "btn_mission_success_ok" else self._inspect(ok_name, frame, ox, oy)
                if ok_btn and ok_btn.matched:
                    self._reset_battle_state()
                    self._reset_minigame_solvers()
                    self.in_assassins_boss_wave = False
                    self.left_main_menu = False
                    self._custom_page_flips = 0
                    self._mission_other_tab_clicked = False
                    self._last_grade_a_box = None
                    self._last_playbook_step_idx = 0
                    self._recent_playbook_steps.clear()
                    self._reset_recruit_state()
                    desc_txt = (
                        "tutup popup Share with teammates / akhir misi (tanda silang X)"
                        if ok_name == "btn_win_close"
                        else "centang hijau 'Mission Success!'"
                    )
                    pt = self._perform_click(
                        ok_btn,
                        desc_txt,
                        unhover=True,
                    )
                    self.last_nav_click_name = (
                        "post_mission_share_close" if ok_name == "btn_win_close" else "btn_mission_success_ok"
                    )
                    self.last_nav_click_at = self.clock()
                    if not self.dry_run and not self.run_counted_this_cycle:
                        self.runs_completed += 1
                        self.run_counted_this_cycle = True
                        dur = (now - self.current_run_started_at) if self.current_run_started_at is not None else None
                        self.current_run_started_at = None
                        self._on_mission_cycle_completed(dur)
                        self._last_hud_scan_at = 0.0
                        logger.info(
                            "Misi #%d selesai (%s).",
                            self.runs_completed,
                            self.config.mission_name,
                        )
                        if self._advance_daily_tp_routine("completed"):
                            return StepOutcome(
                                action="mission_success_and_stop",
                                clicked_template=ok_name,
                                click_point=pt,
                                stop_reason=self.stop_reason,
                            )
                    if (
                        not self.dry_run
                        and self.config.max_runs is not None
                        and self.runs_completed >= self.config.max_runs
                    ):
                        self.stop_reason = StopReason.MAX_RUNS_REACHED
                        logger.info("Target %d putaran tercapai. Bot selesai.", self.config.max_runs)
                        return StepOutcome(
                            action="mission_success_and_stop",
                            clicked_template=ok_name,
                            click_point=pt,
                            stop_reason=self.stop_reason,
                        )
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action="click_share_close_x" if ok_name == "btn_win_close" else "click_mission_success_ok",
                        clicked_template=ok_name,
                        click_point=pt,
                    )

        # 1c-1b. Fast early dispatch for active Target-Shooter / Whack-a-Santa event minigames
        if not self.in_battle and self._effective_mission_mode() not in GRADE_A_MISSION_MODES:
            target_early_out = self._handle_target_minigame(now, frame, ox, oy)
            if target_early_out is not None:
                return target_early_out

        # 1c-2. Dismiss post-mission 'Share with teammates' / reward popup cleanly via red 'X'
        if not self.in_battle:
            share_close_out = self._handle_post_mission_share_close(now, frame, ox, oy)
            if share_close_out is not None:
                return share_close_out

        if is_grade_a_flow:
            vic_banner = self._inspect("mission_victory_banner", frame, ox, oy)
            if vic_banner and vic_banner.matched:
                self.unknown_since = None
                if self.last_nav_click_name == "btn_mission_victory_ok" and (now - self.last_nav_click_at) < 0.16:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                for ok_name in ("btn_mission_victory_ok", "btn_mission_confirm_ok", "btn_level_up_ok"):
                    ok_btn = self._inspect(ok_name, frame, ox, oy)
                    if ok_btn and ok_btn.matched:
                        self._reset_battle_state()
                        pt = self._perform_click(ok_btn, "centang hijau kotak Victory!")
                        self.last_nav_click_name = "btn_mission_victory_ok"
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(
                            action="click_mission_victory_ok",
                            clicked_template=ok_name,
                            click_point=pt,
                        )
            if self._effective_mission_mode() == "save_the_temple" and (self.in_battle or self.left_main_menu):
                atk_g = self._inspect("btn_attack", frame, ox, oy)
                chg_g = self._inspect("btn_charge", frame, ox, oy)
                nxt_g = self._inspect("btn_mission_next_page", frame, ox, oy)
                if not ((atk_g and atk_g.matched) or (chg_g and chg_g.matched) or (nxt_g and nxt_g.matched)):
                    fail_ok_pt = detect_target_mission_fail_ok(
                        frame,
                        stage_rect=self._get_stage_rect(frame),
                        offset_x=ox,
                        offset_y=oy,
                    )
                    if fail_ok_pt is not None:
                        self.unknown_since = None
                        self._reset_battle_state()
                        fk_target = MatchResult(
                            name="btn_temple_fail_ok",
                            matched=True,
                            score=1.0,
                            box=(fail_ok_pt[0] - 18, fail_ok_pt[1] - 10, 36, 20),
                            center=fail_ok_pt,
                            reason="temple_fail_ok",
                        )
                        pt = self._perform_click(fk_target, "tutup popup Mission Fail Save the temple! (tetap dapat EXP)", allow_self_heal=False)
                        self.last_nav_click_name = "dismiss_temple_defeat_ok"
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(action="dismiss_temple_defeat_ok", clicked_template="btn_temple_fail_ok", click_point=pt)

        # 1d. Fast-path story cutscene ('click anywhere to continue') — also catches post-boss cutscenes right after battle!
        if not checked_story_early and is_grade_a_flow:
            checked_story_early = True
            story_outcome = self._handle_story_continue(now, frame, ox, oy)
            if story_outcome is not None:
                return story_outcome

        # 1e-weight. Pure-vision Ujian Hitung Berat Senjata — skip during Grade A farming & dedicated Red Orb/Pipe modes!
        if not self.in_battle and self._effective_mission_mode() not in (
            *GRADE_A_MISSION_MODES,
            "senior_tutor_red_orb",
            "senior_tutor_pipe",
        ):
            weight_outcome = self._handle_weight_minigame(now, frame, ox, oy)
            if weight_outcome is not None:
                return weight_outcome

        # 1e. Pure-vision card minigames (e.g. TP Training msn170..msn174)
        if not self.in_battle and self._effective_mission_mode() not in (
            *GRADE_A_MISSION_MODES,
            "senior_tutor_weight",
            "senior_tutor_red_orb",
            "senior_tutor_pipe",
        ):
            card_outcome = self._handle_card_minigame(now, frame, ox, oy)
            if card_outcome is not None:
                return card_outcome

        # 1f. Pure-vision Village daily/gift login popups (Kage's Gift, Daily Spin, Emblem Claim)
        if (
            not self.in_battle
            and not (
                self._effective_mission_mode() in GRADE_A_MISSION_MODES
                and self.left_main_menu
            )
        ):
            popup_outcome = self._handle_village_login_popup(now, frame, ox, oy)
            if popup_outcome is not None:
                return popup_outcome

        # 2. Post-battle popups, Level Up (click repeatedly until menu returns), & Step 9 Victory Red 'X'
        for post_name, desc, wait_scale in (
            ("btn_level_up_ok", "centang hijau Level Up", 0.65),
            ("level_up_banner", "notifikasi Level Up (klik sampai menu)", 0.65),
            ("btn_victory_claim", "klaim hadiah sebelum tutup", 1.0),
        ):
            res = self._inspect(post_name, frame, ox, oy)
            if res and res.matched:
                self.unknown_since = None
                pt = self._perform_click(res, desc)
                self.inputs.sleep(self.config.post_action_wait_seconds * wait_scale)
                return StepOutcome(action="click_post", clicked_template=post_name, click_point=pt)

        # Guard: only treat red 'X' as Victory Close when we actually entered battle!
        if self.in_battle:
            win_close = self._inspect("btn_win_close", frame, ox, oy)
            if win_close and win_close.matched:
                self.unknown_since = None
                self._reset_battle_state()
                self._reset_recruit_state()
                self._last_playbook_step_idx = 0
                self._recent_playbook_steps.clear()
                pt = self._perform_click(win_close, "tutup layar menang (X)")
                if not self.dry_run and not self.run_counted_this_cycle:
                    self.runs_completed += 1
                    self.run_counted_this_cycle = True
                    dur = (now - self.current_run_started_at) if self.current_run_started_at is not None else None
                    self.current_run_started_at = None
                    self._on_mission_cycle_completed(dur)
                    self._last_hud_scan_at = 0.0
                    logger.info(
                        "Misi #%d selesai (%s).",
                        self.runs_completed,
                        self.config.mission_name,
                    )
                if (
                    not self.dry_run
                    and self.config.max_runs is not None
                    and self.runs_completed >= self.config.max_runs
                ):
                    self.stop_reason = StopReason.MAX_RUNS_REACHED
                    logger.info("Target %d putaran tercapai. Bot selesai.", self.config.max_runs)
                    return StepOutcome(
                        action="win_close_and_stop",
                        clicked_template="btn_win_close",
                        click_point=pt,
                        stop_reason=self.stop_reason,
                    )
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(
                    action="click_win_close",
                    clicked_template="btn_win_close",
                    click_point=pt,
                )

        # 3. Combat turn handling (Steps 6, 7, 8)
        if not checked_combat_early:
            combat_outcome = self._handle_combat_turn(now, frame, ox, oy)
            if combat_outcome is not None:
                return combat_outcome
        wait_battle_limit = 10.0 if self._battle_turn_ui_seen else 2.2
        if (
            self.in_battle
            and self.last_battle_activity_at is not None
            and (now - self.last_battle_activity_at) < wait_battle_limit
        ):
            self.unknown_since = None
            self.inputs.sleep(self._adaptive_idle_sleep_seconds())
            return StepOutcome(action="wait_animation_or_load")

        # 4 & 5. Mission-specific pre-battle navigation
        custom_spec = self._active_custom_mission()
        if custom_spec is not None and custom_spec.category in ("grade_a", "grade_b", "grade_c", "special", "tp", "daily"):
            story_outcome = self._handle_story_continue(now, frame, ox, oy) if not checked_story_early else None
            if story_outcome is not None:
                return story_outcome
            confirm_outcome = self._handle_grade_a_confirm(now, frame, ox, oy)
            if confirm_outcome is not None:
                return confirm_outcome
            char_grid_outcome = self._handle_character_select_grid(now, frame, ox, oy)
            if char_grid_outcome is not None:
                return char_grid_outcome
            c_menu_out = self._handle_custom_grade_a_menu(custom_spec, now, frame, ox, oy)
            if c_menu_out is not None:
                return c_menu_out
            other_out = self._resolve_pending_other_tab_click(custom_spec, now, frame, ox, oy)
            if other_out is not None:
                return other_out
            for nav_name, desc, action_label in (
                ("btn_grade_a_mission", "buka daftar Grade A Mission", "click_grade_a_mission"),
                ("btn_mission_room", "buka gedung Mission Room di desa utama", "click_mission_room"),
                ("btn_char_play", "masuk desa dengan karakter (Play)", "click_char_play"),
                ("char_edgaar", "pilih karakter 'edgaar'", "select_char_edgaar"),
                ("char_slot_level", "pilih karakter pertama (Select Character)", "select_char_slot"),
            ):
                res = self._inspect(nav_name, frame, ox, oy)
                if not (res and res.matched):
                    continue
                if self.in_battle:
                    self._reset_battle_state()
                if nav_name == "btn_mission_room":
                    self._custom_page_flips = 0
                    self._mission_other_tab_clicked = False
                    self._last_grade_a_box = None
                    self._reset_title_scan_state(reset_backs=True)
                    if self.left_main_menu:
                        self.left_main_menu = False
                        self._reset_recruit_state()
                        if not self.dry_run and not self.run_counted_this_cycle and self.current_run_started_at is not None:
                            self.runs_completed += 1
                            self.run_counted_this_cycle = True
                            dur = now - self.current_run_started_at
                            self.current_run_started_at = None
                            self._on_mission_cycle_completed(dur)
                            if self._advance_daily_tp_routine("completed"):
                                return StepOutcome(
                                    action="tp_routine_finished_stop",
                                    stop_reason=self.stop_reason,
                                )
                    recruit_outcome = self._handle_friend_recruit(now, frame, ox, oy)
                    if recruit_outcome is not None:
                        return recruit_outcome
                    self.run_counted_this_cycle = False
                    if self.current_run_started_at is None:
                        self.current_run_started_at = now
                self.unknown_since = None
                if nav_name == "btn_grade_a_mission":
                    was_other_pending = custom_spec.category in OTHER_TAB_MISSION_CATEGORIES and not self._mission_other_tab_clicked
                    pt, _desc = self._click_mission_grade_button(res, custom_spec.category, frame)
                    self.last_nav_click_name = "btn_mission_other_tab" if was_other_pending else nav_name
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action="click_mission_other_tab" if was_other_pending else action_label,
                        clicked_template=nav_name,
                        click_point=pt,
                    )
                else:
                    pt = self._perform_click(res, desc)
                self.last_nav_click_name = nav_name
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(action=action_label, clicked_template=nav_name, click_point=pt)
            if custom_spec.has_forest_walk and not self.in_battle:
                walk_out = self._handle_generic_forest_walk(now, frame, ox, oy)
                if walk_out is not None:
                    return walk_out
        elif custom_spec is not None and custom_spec.category == "event":
            if not checked_story_early:
                story_outcome = self._handle_story_continue(now, frame, ox, oy)
                if story_outcome is not None:
                    return story_outcome
            char_grid_outcome = self._handle_character_select_grid(now, frame, ox, oy)
            if char_grid_outcome is not None:
                return char_grid_outcome
            village_anchor = self._inspect("btn_mission_room", frame, ox, oy)
            in_village = bool(village_anchor and village_anchor.matched)
            if in_village:
                if self.in_battle:
                    self._reset_battle_state()
                if self._event_was_outside_village:
                    self._event_was_outside_village = False
                    self._last_playbook_step_idx = 0
                    self._recent_playbook_steps.clear()
                    self.left_main_menu = False
                    self._reset_recruit_state()
                    if not self.dry_run and not self.run_counted_this_cycle and self.current_run_started_at is not None:
                        self.runs_completed += 1
                        self.run_counted_this_cycle = True
                        dur = now - self.current_run_started_at
                        self.current_run_started_at = None
                        self._on_mission_cycle_completed(dur)
                        self._last_hud_scan_at = 0.0
                        logger.info("Event #%d selesai (kembali ke desa).", self.runs_completed)
                else:
                    self.left_main_menu = False
                if self._maybe_periodic_or_proactive_refresh(now, frame):
                    return StepOutcome(action="auto_refresh_reload")
                recruit_outcome = self._handle_friend_recruit(now, frame, ox, oy)
                if recruit_outcome is not None:
                    return recruit_outcome
                self.run_counted_this_cycle = False
                if self.current_run_started_at is None:
                    self.current_run_started_at = now
            else:
                self._event_was_outside_village = True
                self.left_main_menu = True
                target_out = self._handle_target_minigame(now, frame, ox, oy)
                if target_out is not None:
                    return target_out
                learned_ev_prof = self.shadow_teacher.get_profile(custom_spec.key)
                is_wolf_event = "turk" in custom_spec.key.lower() or (
                    learned_ev_prof is not None and learned_ev_prof.detected_minigame == "wolf_defense"
                )
                if is_wolf_event and (
                    self.last_nav_click_name != "target_click_turkey_enter"
                    or (now - self.last_nav_click_at) >= 0.80
                ):
                    enter_pt = detect_turkey_lobby_enter(
                        frame,
                        stage_rect=self._get_stage_rect(frame),
                        offset_x=ox,
                        offset_y=oy,
                    )
                    if enter_pt is not None:
                        ex, ey = enter_pt
                        self.unknown_since = None
                        self._last_playbook_step_idx = max(self._last_playbook_step_idx, 3)
                        self._last_playbook_click_at = now
                        enter_tgt = MatchResult(
                            name="target_click_turkey_enter",
                            matched=True,
                            score=1.0,
                            box=(ex - 16, ey - 12, 32, 24),
                            center=(ex, ey),
                            reason="turkey_lobby_enter_vision",
                        )
                        pt = self._perform_click(
                            enter_tgt,
                            "klik tombol Enter (-1 Bullet) lobby Thanksgiving Mini Game",
                            unhover=True,
                            allow_self_heal=False,
                        )
                        self.last_nav_click_name = "target_click_turkey_enter"
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(
                            action="target_click_turkey_enter",
                            clicked_template="target_click_turkey_enter",
                            click_point=pt,
                        )
                if self._has_active_battle_enemy_hud(frame, ox, oy):
                    self._mark_in_battle(now)
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="wait_battle_turn")
            if (now - self._last_playbook_click_at) >= 0.65:
                stage_rect = self._get_stage_rect(frame)
                learned_hit = self.shadow_teacher.match_learned_playbook_click(
                    custom_spec.key,
                    frame,
                    stage_rect=stage_rect,
                    ox=ox,
                    oy=oy,
                    last_step_idx=self._last_playbook_step_idx,
                    recent_steps=self._recent_playbook_steps,
                    now=now,
                    current_scene_type="village" if in_village else "event_menu",
                )
                if learned_hit is not None:
                    lx, ly, l_label, l_score = learned_hit
                    step_idx = int(self.shadow_teacher.last_matched_step_idx or 0)
                    self._last_playbook_step_idx = step_idx
                    if step_idx > 0:
                        self._recent_playbook_steps[step_idx] = now
                    self._last_playbook_click_at = now
                    if not in_village:
                        self.left_main_menu = True
                    self.unknown_since = None
                    pb_target = MatchResult(
                        name=l_label,
                        matched=True,
                        score=l_score,
                        box=(lx - 14, ly - 14, 28, 28),
                        center=(lx, ly),
                        reason="shadow_teacher_event_playbook",
                    )
                    pt = self._perform_click(
                        pb_target,
                        f"Event '{custom_spec.label}' ({l_label})",
                        unhover=True,
                        allow_self_heal=False,
                    )
                    self.last_nav_click_name = l_label
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action="learned_event_click",
                        clicked_template=l_label,
                        click_point=pt,
                    )
            if custom_spec.has_forest_walk and not self.in_battle:
                walk_out = self._handle_generic_forest_walk(now, frame, ox, oy)
                if walk_out is not None:
                    return walk_out
        elif self._effective_mission_mode() in ("senior_tutor_weight", "senior_tutor_red_orb", "senior_tutor_pipe"):
            eff_exam_mode = self._effective_mission_mode()
            char_grid_outcome = self._handle_character_select_grid(now, frame, ox, oy)
            if char_grid_outcome is not None:
                return char_grid_outcome

            if eff_exam_mode == "senior_tutor_weight":
                exam_out = self._handle_weight_minigame(now, frame, ox, oy)
            elif eff_exam_mode == "senior_tutor_red_orb":
                exam_out = self._handle_red_orb_minigame(now, frame, ox, oy)
            else:
                exam_out = self._handle_pipe_minigame(now, frame, ox, oy)
            if exam_out is not None:
                return exam_out

            for nav_name, desc, action_label, debounce_sec in (
                ("btn_weight_play", "tombol merah 'Play' intro Ujian Special Tutor", "click_weight_play", 0.75),
                ("btn_exam_stage_start", "tombol hijau 'Start' Road to Ninja Tutor", "click_exam_start", 0.75),
                ("btn_exam_senior_tutor", "ikon 'Senior Ninja Tutor' di banner Take the exam now!", "click_exam_banner", 0.85),
                ("btn_char_play", "tombol Play masuk desa (pilih karakter)", "click_char_play", 0.50),
            ):
                res = self._inspect(nav_name, frame, ox, oy)
                if not (res and res.matched):
                    continue
                self.unknown_since = None
                if self.last_nav_click_name == nav_name and (now - self.last_nav_click_at) < debounce_sec:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                if nav_name == "btn_exam_senior_tutor":
                    self.run_counted_this_cycle = False
                    if self.current_run_started_at is None:
                        self.current_run_started_at = now
                if nav_name in ("btn_exam_stage_start", "btn_weight_play"):
                    self.left_main_menu = True
                pt = self._perform_click(res, desc, unhover=True)
                self.last_nav_click_name = nav_name
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(action=action_label, clicked_template=nav_name, click_point=pt)
        elif self._effective_mission_mode() in GRADE_A_MISSION_MODES:
            eff_grade_mode = self._effective_mission_mode()
            is_blacksmith = eff_grade_mode == "blacksmith_trouble"
            is_rock_village = eff_grade_mode == "rock_village"
            is_fierce_cats = eff_grade_mode == "fierce_cats"
            is_save_the_temple = eff_grade_mode == "save_the_temple"
            is_legendary_weapon = eff_grade_mode == "the_legendary_weapon"

            # 4a. Story cutscene ('click anywhere to continue') — fallback when in_battle was True
            if not checked_story_early:
                story_outcome = self._handle_story_continue(now, frame, ox, oy)
                if story_outcome is not None:
                    return story_outcome

            # 4b. Forest walk-right encounter
            if is_save_the_temple:
                temple_outcome = self._handle_save_the_temple_map(now, frame, ox, oy)
                if temple_outcome is not None:
                    return temple_outcome
            elif is_legendary_weapon:
                lw_outcome = self._handle_legendary_weapon_map(now, frame, ox, oy)
                if lw_outcome is not None:
                    return lw_outcome
            elif is_blacksmith:
                dog_outcome = self._handle_forest_npc_group(
                    now,
                    frame,
                    ox,
                    oy,
                    (
                        ("npc_battle_dog", "jalan ke kanan canvas arah anjing (Blacksmith's Trouble)", "click_npc_battle_dog"),
                    ),
                )
                if dog_outcome is not None:
                    return dog_outcome
            elif is_rock_village:
                rock_outcome = self._handle_forest_npc_group(
                    now,
                    frame,
                    ox,
                    oy,
                    (
                        ("npc_rock_red", "jalan mendekati musuh merah (Request from the Rock Village)", "click_npc_rock_red"),
                        ("npc_rock_brown", "jalan mendekati musuh coklat (Request from the Rock Village)", "click_npc_rock_brown"),
                    ),
                )
                if rock_outcome is not None:
                    return rock_outcome
            elif is_fierce_cats:
                cat_outcome = self._handle_forest_npc_group(
                    now,
                    frame,
                    ox,
                    oy,
                    (
                        ("npc_cat_blue", "jalan mendekati kucing biru (Fierce Cats Gone Wild)", "click_npc_cat_blue"),
                        ("npc_cat_orange", "jalan mendekati kucing oranye (Fierce Cats Gone Wild)", "click_npc_cat_orange"),
                    ),
                )
                if cat_outcome is not None:
                    return cat_outcome
            else:
                npc_outcome = self._handle_forest_walk_right(
                    now,
                    frame,
                    ox,
                    oy,
                    "npc_assassin_leader_purple",
                    "jalan ke kanan canvas (babak terakhir)",
                    "click_npc_assassin_leader",
                )
                if npc_outcome is not None:
                    self.in_assassins_boss_wave = True
                    return npc_outcome

            # 4c. Mission Detail confirmation popup -> click green checkmark OK
            confirm_outcome = self._handle_grade_a_confirm(now, frame, ox, oy)
            if confirm_outcome is not None:
                return confirm_outcome

            # 4d. Grade A Mission navigation + Main Menu + Select Character
            char_grid_outcome = self._handle_character_select_grid(now, frame, ox, oy)
            if char_grid_outcome is not None:
                return char_grid_outcome
            builtin_scroll_out = self._handle_builtin_grade_a_scroll_list(now, frame, ox, oy)
            if builtin_scroll_out is not None:
                return builtin_scroll_out
            nav_entries: list[tuple[str, str, str]] = [
                ("btn_grade_a_mission", "buka daftar Grade A Mission", "click_grade_a_mission"),
                ("btn_mission_room", "buka gedung Mission Room di desa utama", "click_mission_room"),
                ("btn_char_play", "masuk desa dengan karakter (Play)", "click_char_play"),
                ("char_edgaar", "pilih karakter 'edgaar'", "select_char_edgaar"),
                ("char_slot_level", "pilih karakter pertama (Select Character)", "select_char_slot"),
            ]
            for nav_name, desc, action_label in nav_entries:
                res = self._inspect(nav_name, frame, ox, oy)
                if not (res and res.matched):
                    continue
                if self.in_battle:
                    self._reset_battle_state()

                if nav_name == "btn_mission_room":
                    self._custom_page_flips = 0
                    self._reset_title_scan_state(reset_backs=True)
                    self._reset_temple_state()
                    if self.left_main_menu:
                        self.left_main_menu = False
                        self._reset_recruit_state()
                        if not self.dry_run and not self.run_counted_this_cycle and self.current_run_started_at is not None:
                            self.runs_completed += 1
                            self.run_counted_this_cycle = True
                            dur = now - self.current_run_started_at
                            self.current_run_started_at = None
                            self._on_mission_cycle_completed(dur)
                            self._last_hud_scan_at = 0.0
                            logger.info("Misi #%d selesai (kembali ke desa).", self.runs_completed)
                    if self._maybe_periodic_or_proactive_refresh(now, frame):
                        return StepOutcome(action="auto_refresh_reload")
                    recruit_outcome = self._handle_friend_recruit(now, frame, ox, oy)
                    if recruit_outcome is not None:
                        return recruit_outcome

                self.unknown_since = None
                if nav_name == "btn_char_play":
                    debounce_sec = 0.50
                elif nav_name == "btn_mission_next_page":
                    debounce_sec = self._page_flip_debounce_seconds(frame, next_res=res, ox=ox, oy=oy)
                else:
                    debounce_sec = 0.12
                if self.last_nav_click_name == nav_name and (now - self.last_nav_click_at) < debounce_sec:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")

                if nav_name == "btn_mission_room":
                    self.in_assassins_boss_wave = False
                    self.run_counted_this_cycle = False
                    if self.current_run_started_at is None:
                        self.current_run_started_at = now
                if nav_name in (
                    "btn_grade_a_mission",
                    "mission_assassins_plot",
                    "mission_blacksmith_trouble",
                    "mission_rock_village",
                    "mission_fierce_cats",
                    "mission_save_the_temple",
                    "mission_legendary_weapon",
                ):
                    if nav_name == "btn_grade_a_mission":
                        self._custom_page_flips = 0
                        self._reset_title_scan_state()
                        self._reset_temple_state()
                        self._mission_grade_anchor_box = res.box
                    self.recruit_done_this_round = True
                    self.left_main_menu = True
                    self._last_page_flip_thumb = None
                if nav_name == "btn_char_play":
                    self.left_main_menu = False
                    self._reset_recruit_state()
                if nav_name == "btn_mission_next_page":
                    next_thumb = self._capture_page_flip_thumb(frame, next_res=res, ox=ox, oy=oy)
                    if self._is_same_scroll_page(self._last_page_flip_thumb, next_thumb):
                        self._title_scan_same_page_flips += 1
                    else:
                        self._title_scan_same_page_flips = 0
                    self._custom_page_flips += 1
                    self._last_page_flip_thumb = next_thumb

                pt = self._perform_click(
                    res,
                    desc,
                    unhover=(nav_name == "btn_mission_next_page"),
                )
                self.last_nav_click_name = nav_name
                self.last_nav_click_at = self.clock()
                wait_after = (
                    (max(0.18, self.config.post_action_wait_seconds * 0.8) if self.config.post_action_wait_seconds >= 0.10 else min(0.012, self.config.post_action_wait_seconds * 0.6))
                    if nav_name == "btn_mission_next_page"
                    else self.config.post_action_wait_seconds
                )
                self.inputs.sleep(wait_after)
                return StepOutcome(action=action_label, clicked_template=nav_name, click_point=pt)
        elif self._effective_mission_mode() == "hunting_house" or (
            custom_spec is not None and custom_spec.category == "hunting_house"
        ):
            hh_out = self._handle_hunting_house_mode(now, frame, ox, oy)
            if hh_out is not None:
                return hh_out
        elif self._effective_mission_mode() == "eudemon_garden":
            eud_win = self._inspect("popup_mission_success", frame, ox, oy)
            if eud_win and eud_win.matched:
                self.unknown_since = None
                if self.last_nav_click_name == "eudemon_win_close" and (now - self.last_nav_click_at) < 0.25:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                for ok_name in ("btn_win_close", "btn_mission_success_ok", "btn_level_up_ok"):
                    ok_btn = self._inspect(ok_name, frame, ox, oy)
                    if ok_btn and ok_btn.matched:
                        self._reset_battle_state()
                        self._reset_recruit_state()
                        pt = self._perform_click(ok_btn, "tutup popup 'Mission Success!' Eudemon Garden")
                        self.last_nav_click_name = "eudemon_win_close"
                        self.last_nav_click_at = self.clock()
                        if not self.dry_run and not self.run_counted_this_cycle:
                            self.runs_completed += 1
                            self.run_counted_this_cycle = True
                            dur = (now - self.current_run_started_at) if self.current_run_started_at is not None else None
                            self.current_run_started_at = None
                            self._on_mission_cycle_completed(dur)
                            self._last_hud_scan_at = 0.0
                            logger.info(
                                "Misi #%d selesai (%s).",
                                self.runs_completed,
                                self.config.mission_name,
                            )
                        if (
                            not self.dry_run
                            and self.config.max_runs is not None
                            and self.runs_completed >= self.config.max_runs
                        ):
                            self.stop_reason = StopReason.MAX_RUNS_REACHED
                            logger.info("Target %d putaran tercapai. Bot selesai.", self.config.max_runs)
                            return StepOutcome(
                                action="eudemon_success_and_stop",
                                clicked_template=ok_name,
                                click_point=pt,
                                stop_reason=self.stop_reason,
                            )
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(
                            action="click_eudemon_win_close",
                            clicked_template=ok_name,
                            click_point=pt,
                        )

            eud_outcome = self._handle_eudemon_navigation(now, frame, ox, oy)
            if eud_outcome is not None:
                return eud_outcome

            char_grid_outcome = self._handle_character_select_grid(now, frame, ox, oy)
            if char_grid_outcome is not None:
                return char_grid_outcome

            for nav_name, desc, action_label in (
                ("btn_char_play", "masuk desa dengan karakter (Play)", "click_char_play"),
                ("char_edgaar", "pilih karakter 'edgaar'", "select_char_edgaar"),
                ("char_slot_level", "pilih karakter pertama (Select Character)", "select_char_slot"),
            ):
                res = self._inspect(nav_name, frame, ox, oy)
                if not (res and res.matched):
                    continue
                self.unknown_since = None
                debounce_sec = 0.50 if nav_name == "btn_char_play" else 0.12
                if self.last_nav_click_name == nav_name and (now - self.last_nav_click_at) < debounce_sec:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")
                if nav_name == "btn_char_play":
                    self.left_main_menu = False
                    self._reset_recruit_state()
                pt = self._perform_click(res, desc)
                self.last_nav_click_name = nav_name
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(action=action_label, clicked_template=nav_name, click_point=pt)
        else:
            # 4. Step 3: Heart check & 30-Token refill before entering battle
            heart_outcome = self._handle_heart_refill(now, frame, ox, oy)
            if heart_outcome is not None:
                return heart_outcome

            # 5. Pre-battle navigation (Steps 4, 5, 2, 1) — supports all 5 Thanksgiving bosses
            if not self.pumpkin_selected_this_round:
                boss_res = detect_thanksgiving_enemy_card(
                    frame,
                    self.matcher,
                    self.templates,
                    self.config.thanksgiving_enemy,
                    offset_x=ox,
                    offset_y=oy,
                )
                if boss_res.matched:
                    self.unknown_since = None
                    if self.last_nav_click_name == boss_res.name and (now - self.last_nav_click_at) < 0.22:
                        self.inputs.sleep(self.config.poll_interval_seconds)
                        return StepOutcome(action="debounce_nav")
                    boss_key = normalize_thanksgiving_enemy(self.config.thanksgiving_enemy)
                    pt = self._perform_click(boss_res, f"pilih bos Thanksgiving ({boss_key})")
                    self.pumpkin_selected_this_round = True
                    self.last_nav_click_name = boss_res.name
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action=f"select_{boss_key}",
                        clicked_template=boss_res.name,
                        click_point=pt,
                    )

            char_grid_outcome = self._handle_character_select_grid(now, frame, ox, oy)
            if char_grid_outcome is not None:
                return char_grid_outcome

            for nav_name, desc, action_label in (
                ("btn_battle_green", "mulai battle melawan Labu (Hijau)", "click_battle_green"),
                ("btn_battle_orange", "masuk halaman boss (Battle Oranye)", "click_battle_orange"),
                ("btn_event_turkey", "buka misi event Turkey di menu kiri", "click_event_turkey"),
                ("btn_char_play", "masuk desa dengan karakter (Play)", "click_char_play"),
                ("char_edgaar", "pilih karakter 'edgaar'", "select_char_edgaar"),
                ("char_slot_level", "pilih karakter pertama (Select Character)", "select_char_slot"),
            ):
                res = self._inspect(nav_name, frame, ox, oy)
                if not (res and res.matched):
                    continue

                if nav_name == "btn_event_turkey":
                    if self.left_main_menu:
                        self.left_main_menu = False
                        self._reset_recruit_state()
                        if not self.dry_run and not self.run_counted_this_cycle and self.current_run_started_at is not None:
                            self.runs_completed += 1
                            self.run_counted_this_cycle = True
                            dur = now - self.current_run_started_at
                            self.current_run_started_at = None
                            self._on_mission_cycle_completed(dur)
                            self._last_hud_scan_at = 0.0
                            logger.info("Misi #%d selesai (kembali ke desa).", self.runs_completed)
                    if self._maybe_periodic_or_proactive_refresh(now, frame):
                        return StepOutcome(action="auto_refresh_reload")
                    recruit_outcome = self._handle_friend_recruit(now, frame, ox, oy)
                    if recruit_outcome is not None:
                        return recruit_outcome

                self.unknown_since = None
                debounce_sec = 0.50 if nav_name == "btn_char_play" else 0.12
                if self.last_nav_click_name == nav_name and (now - self.last_nav_click_at) < debounce_sec:
                    self.inputs.sleep(self.config.poll_interval_seconds)
                    return StepOutcome(action="debounce_nav")

                if nav_name in ("btn_battle_orange", "btn_event_turkey"):
                    self.pumpkin_selected_this_round = False
                if nav_name == "btn_event_turkey":
                    self.run_counted_this_cycle = False
                    if self.current_run_started_at is None:
                        self.current_run_started_at = now
                if nav_name in ("btn_battle_orange", "btn_battle_green"):
                    self.recruit_done_this_round = True
                if nav_name == "btn_battle_green":
                    self.left_main_menu = True
                if nav_name == "btn_char_play":
                    self.left_main_menu = False
                    self._reset_recruit_state()

                pt = self._perform_click(
                    res,
                    desc,
                    unhover=(nav_name == "btn_mission_next_page"),
                )
                self.last_nav_click_name = nav_name
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(action=action_label, clicked_template=nav_name, click_point=pt)

        # 6. Auto-Login fallback (PLAY NOW! -> clear/fill username & password -> LOGIN) + unknown timeout
        if (
            not self.in_battle
            and not self.dry_run
            and self.config.auto_login_enabled
            and (now - self._last_login_check_at) >= 2.5
        ):
            self._last_login_check_at = now
            login_fn = getattr(self.screen, "try_auto_login", None)
            if callable(login_fn):
                login_res = str(login_fn(self.config.login_username, self.config.login_password) or "none")
                if login_res == "clicked_play_now":
                    self.unknown_since = None
                    self.last_activity_at = now
                    self.last_real_progress_at = now
                    self.last_activity_desc = "Auto-Login: klik PLAY NOW!"
                    logger.info("Halaman awal terdeteksi — klik tombol PLAY NOW! menuju menu Login.")
                    self.inputs.sleep(1.5)
                    return StepOutcome(action="click_play_now")
                if login_res == "submitted_login":
                    self.unknown_since = None
                    self.last_activity_at = now
                    self.last_real_progress_at = now
                    self.last_activity_desc = f"Auto-Login ({self.config.login_username})"
                    logger.info("Halaman Login terdeteksi — mengisi username '%s' & password lalu klik LOGIN.", self.config.login_username)
                    if self.config.discord_webhook_url:
                        send_discord_webhook_async(
                            self.config.discord_webhook_url,
                            title="🔐 Auto-Login Dikirim",
                            description=f"**Username:** `{self.config.login_username}`\nMengisi form login otomatis & masuk ke game...",
                            color=0x22C55E,
                        )
                    self.inputs.sleep(3.0)
                    return StepOutcome(action="auto_login_submitted")
                if login_res == "login_form_no_credentials" and (now - self._warned_missing_login_creds_at) >= 60.0:
                    self._warned_missing_login_creds_at = now
                    logger.warning(
                        "Halaman Login terdeteksi tetapi Username/Password belum diisi! Isi di HUD atau kirim '!login <user> <pass>' di Discord."
                    )

        if (
            not self.in_battle
            and self.left_main_menu
            and detect_mission_autorun_bar(frame)
        ):
            self.unknown_since = None
            self.last_real_progress_at = now
            self.inputs.sleep(0.25)
            return StepOutcome(action="autorun_dash_wait")

        if self.unknown_since is None:
            self.unknown_since = now
            learned_hit = None
            if (
                not self.in_battle
                and not self.dry_run
                and (now - self._last_playbook_click_at) >= 1.5
            ):
                stage_rect = self._get_stage_rect(frame)
                learned_hit = self.shadow_teacher.match_learned_playbook_click(
                    self._effective_mission_mode(),
                    frame,
                    stage_rect=stage_rect,
                    ox=ox,
                    oy=oy,
                )
            if learned_hit is not None:
                lx, ly, l_label, l_score = learned_hit
                self._last_playbook_click_at = now
                pb_target = MatchResult(
                    name=l_label,
                    matched=True,
                    score=l_score,
                    box=(lx - 14, ly - 14, 28, 28),
                    center=(lx, ly),
                    reason="shadow_teacher_playbook",
                )
                pt = self._perform_click(
                    pb_target,
                    f"Belajar Manual replay '{l_label}'",
                    unhover=True,
                    allow_self_heal=False,
                )
                self.unknown_since = None
                self.last_nav_click_name = l_label
                self.last_nav_click_at = self.clock()
                self.inputs.sleep(self.config.post_action_wait_seconds)
                return StepOutcome(
                    action="shadow_playbook_click",
                    clicked_template=l_label,
                    click_point=pt,
                )
        else:
            unk_elapsed = now - self.unknown_since
            if (
                not self.in_battle
                and not self.dry_run
                and (now - self._last_playbook_click_at) >= 1.8
            ):
                stage_rect = self._get_stage_rect(frame)
                learned_hit = self.shadow_teacher.match_learned_playbook_click(
                    self._effective_mission_mode(),
                    frame,
                    stage_rect=stage_rect,
                    ox=ox,
                    oy=oy,
                )
                if learned_hit is not None:
                    lx, ly, l_label, l_score = learned_hit
                    self._last_playbook_click_at = now
                    pb_target = MatchResult(
                        name=l_label,
                        matched=True,
                        score=l_score,
                        box=(lx - 14, ly - 14, 28, 28),
                        center=(lx, ly),
                        reason="shadow_teacher_playbook",
                    )
                    pt = self._perform_click(
                        pb_target,
                        f"Belajar Manual replay '{l_label}'",
                        unhover=True,
                        allow_self_heal=False,
                    )
                    self.unknown_since = None
                    self.last_nav_click_name = l_label
                    self.last_nav_click_at = self.clock()
                    self.inputs.sleep(self.config.post_action_wait_seconds)
                    return StepOutcome(
                        action="shadow_playbook_click",
                        clicked_template=l_label,
                        click_point=pt,
                    )
            if (
                not self.in_battle
                and not self.dry_run
                and self._current_scene_fp is not None
                and 4.5 <= unk_elapsed <= 30.0
                and (now - self._last_scene_recovery_at) >= 2.5
            ):
                stage_rect = self._get_stage_rect(frame)
                rec = self.scene_engine.suggest_recovery_action(
                    self._current_scene_fp,
                    stage_rect=stage_rect,
                    mission_mode=self.config.mission_mode,
                    ox=ox,
                    oy=oy,
                )
                if rec is not None:
                    sug, (rx, ry) = rec
                    if not self.scene_engine.is_action_dead(self._current_scene_fp.cluster_id, sug.action_name):
                        self._last_scene_recovery_at = now
                        rec_target = MatchResult(
                            name=sug.action_name,
                            matched=True,
                            score=sug.confidence,
                            box=(rx - 14, ry - 14, 28, 28),
                            center=(rx, ry),
                            reason="scene_engine_recovery",
                        )
                        pt = self._perform_click(
                            rec_target,
                            f"SceneEngine recovery '{sug.action_name}'",
                            unhover=True,
                            allow_self_heal=False,
                        )
                        logger.info(
                            "SceneEngine Recovery: klik learned '%s' pada scene %s (sukses %dx/%dx)",
                            sug.action_name,
                            sug.scene_id,
                            sug.successes,
                            sug.attempts,
                        )
                        self.last_nav_click_name = sug.action_name
                        self.last_nav_click_at = self.clock()
                        self.inputs.sleep(self.config.post_action_wait_seconds)
                        return StepOutcome(
                            action="scene_engine_recovery",
                            clicked_template=sug.action_name,
                            click_point=pt,
                        )
            if unk_elapsed >= 8.0 and (now - self._last_auto_recal_at) >= 25.0:
                self._last_auto_recal_at = now
                self._cross_pc_scale = None
                self._verified_native_1x = False
                self._runtime_row_templates.clear()
                self._last_scale_probe_at = -10.0
                self._multiscale_tmpl_cache.clear()
                self._reset_step_caches(0)
                recal_fn = getattr(self.screen, "force_recalibrate", None)
                if callable(recal_fn):
                    try:
                        recal_fn()
                    except Exception:
                        pass
                logger.info("Auto-rekalibrasi lintas PC dipicu (layar belum cocok >8d).")
            if (
                self.config.max_unknown_seconds is not None
                and unk_elapsed > self.config.max_unknown_seconds
            ):
                logger.error(
                    "Layar tidak dikenali selama %.0fs. Menghentikan bot agar aman.",
                    self.config.max_unknown_seconds,
                )
                self._maybe_save_debug(frame, ox, oy, "debug_unknown_timeout.png")
                self.stop_reason = StopReason.UNKNOWN_TIMEOUT
                return StepOutcome(action="stop", stop_reason=self.stop_reason)

        self.inputs.sleep(self._adaptive_idle_sleep_seconds())
        return StepOutcome(action="wait_animation_or_load")

    def run_forever(self, *, max_seconds: float | None = None) -> StopReason:
        """Run the state machine loop until completion, stop condition, or KeyboardInterrupt."""
        started_at = self.clock()
        target_str = f"{self.config.max_runs} putaran" if self.config.max_runs is not None else "Tanpa Batas"
        if self.dry_run:
            start_mode_str = "DRY-RUN"
        elif self.controller is not None and self.controller.is_paused:
            start_mode_str = "DIJEDA (klik ON untuk mulai)"
        else:
            start_mode_str = "AKTIF"
        logger.info(
            "Memulai Smart Macro '%s' (target=%s, mode=%s, prioritas=%s).",
            self.config.mission_name,
            target_str,
            start_mode_str,
            " -> ".join(self.config.combat_priority),
        )
        was_paused = False
        digest_sent = False
        if self.config.afk_keep_awake and not self.dry_run:
            self.keep_awake.acquire(keep_display=True)
        try:
            while self.stop_reason is None:
                if self.controller is not None:
                    if self.controller.is_paused:
                        was_paused = True
                        self.keep_awake.release()
                        if (
                            self.config.passive_shadow_learn
                            or self.config.shadow_teach_enabled
                            or self.shadow_teacher.enabled
                        ) and hasattr(self.screen, "session"):
                            while self.controller.is_paused and not self.controller.stop_requested:
                                self.observe_passive_frame()
                                time.sleep(0.20 if (self.shadow_teacher.enabled or self.config.shadow_teach_enabled) else 0.25)
                    if not self.controller.wait_until_active():
                        self.stop_reason = StopReason.USER_INTERRUPTED
                        break
                    if self.config.afk_keep_awake and not self.dry_run:
                        self.keep_awake.acquire(keep_display=True)
                    if was_paused:
                        was_paused = False
                        self.unknown_since = None
                        now_resumed = self.clock()
                        self.last_activity_at = now_resumed
                        self.last_real_progress_at = now_resumed
                        self._repeat_click_since = now_resumed
                        self.last_discord_alert_at = 0.0
                        if self.in_battle:
                            self.battle_started_at = now_resumed
                            self.last_battle_activity_at = now_resumed
                            self._story_nudge_count = 0
                            self._last_story_continue_at = 0.0
                            if self.current_run_started_at is None:
                                self.current_run_started_at = now_resumed

                if max_seconds is not None and (self.clock() - started_at) >= max_seconds:
                    logger.info("Batas waktu sesi %.0fs tercapai.", max_seconds)
                    self.stop_reason = StopReason.USER_INTERRUPTED
                    break

                try:
                    outcome = self.step()
                    self._cdp_reconnect_failures = 0
                except MacroPausedInterrupt:
                    was_paused = True
                    continue
                except (ConnectionError, OSError, TimeoutError, RuntimeError) as exc:
                    sess = getattr(self.screen, "session", None)
                    reconn_fn = getattr(sess, "reconnect_if_needed", None) if sess is not None else None
                    if not callable(reconn_fn) or self._cdp_reconnect_failures >= 3:
                        raise
                    self._cdp_reconnect_failures += 1
                    logger.warning(
                        "Koneksi browser CDP terputus (%s). Mencoba reconnect otomatis (%d/3)...",
                        exc,
                        self._cdp_reconnect_failures,
                    )
                    if reconn_fn():
                        time.sleep(2.5)
                        continue
                    raise

                if self.on_step is not None:
                    try:
                        self.on_step(outcome, self.runs_completed, self.token_refills_used, self.progress.snapshot())
                    except TypeError:
                        self.on_step(outcome, self.runs_completed, self.token_refills_used)
                if outcome.stop_reason is not None:
                    if not self.dry_run and self.config.discord_webhook_url and outcome.stop_reason != StopReason.USER_INTERRUPTED:
                        is_ok = outcome.stop_reason in (
                            StopReason.MAX_RUNS_REACHED,
                            StopReason.TARGET_LEVEL_REACHED,
                            StopReason.SESSION_TIME_REACHED,
                        )
                        snap = self.progress.snapshot()
                        best_dur = min(self._recent_run_durations) if self._recent_run_durations else snap.last_run_seconds
                        title, desc, color = build_overnight_digest(
                            username=self.config.character_name,
                            mission_name=self.config.mission_name,
                            runs_completed=self.runs_completed,
                            elapsed_seconds=snap.session_elapsed_seconds,
                            start_level=snap.start_level,
                            current_level=snap.current_level,
                            xp_gained=snap.total_xp_gained,
                            gold_gained=snap.total_gold_gained,
                            xp_per_hour=snap.xp_per_hour,
                            avg_run_seconds=snap.avg_run_seconds,
                            best_run_seconds=best_dur,
                            refreshes=self.browser_refreshes_count,
                            recoveries=self.auto_recoveries_count,
                            stop_reason=outcome.stop_reason.value,
                            last_action=self.last_activity_desc,
                            is_success=is_ok,
                        )
                        send_discord_webhook_async(
                            self.config.discord_webhook_url,
                            title=title,
                            description=desc,
                            color=color,
                        )
                        digest_sent = True
                    break
        except KeyboardInterrupt:
            logger.info("Dihentikan oleh pengguna (F10 / STOP / Ctrl+C).")
            self.stop_reason = StopReason.USER_INTERRUPTED
        finally:
            self.keep_awake.release()
            snap_end = self.progress.snapshot()
            best_end = min(self._recent_run_durations) if self._recent_run_durations else snap_end.last_run_seconds
            if (
                not digest_sent
                and not self.dry_run
                and self.config.discord_webhook_url
                and (snap_end.session_elapsed_seconds >= 300.0 or self.runs_completed >= 3)
            ):
                reason_val = (self.stop_reason or StopReason.USER_INTERRUPTED).value
                title, desc, color = build_overnight_digest(
                    username=self.config.character_name,
                    mission_name=self.config.mission_name,
                    runs_completed=self.runs_completed,
                    elapsed_seconds=snap_end.session_elapsed_seconds,
                    start_level=snap_end.start_level,
                    current_level=snap_end.current_level,
                    xp_gained=snap_end.total_xp_gained,
                    gold_gained=snap_end.total_gold_gained,
                    xp_per_hour=snap_end.xp_per_hour,
                    avg_run_seconds=snap_end.avg_run_seconds,
                    best_run_seconds=best_end,
                    refreshes=self.browser_refreshes_count,
                    recoveries=self.auto_recoveries_count,
                    stop_reason=reason_val,
                    last_action=self.last_activity_desc,
                    is_success=False,
                )
                send_discord_webhook_async(
                    self.config.discord_webhook_url,
                    title=title,
                    description=desc,
                    color=color,
                )
        return self.stop_reason or StopReason.USER_INTERRUPTED
