"""Career Auto-Pilot (XP/hr ROI optimizer) & Multi-Character Fleet Scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from bot.game_catalog import list_catalog_missions

if TYPE_CHECKING:
    from bot.self_learning import SelfLearningBrain


def parse_fleet_slots(raw: str | tuple[int, ...] | list[int] | None) -> tuple[int, ...]:
    """Parse character slots (1..6, deduplicated, preserving order)."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in raw.replace(";", ",").split(",")]
    else:
        tokens = [str(tok).strip() for tok in raw]
    out: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        if not tok:
            continue
        try:
            num = int(tok)
        except ValueError:
            continue
        if 1 <= num <= 6 and num not in seen:
            seen.add(num)
            out.append(num)
    return tuple(out)


@dataclass
class CareerAutopilot:
    """Chooses highest-ROI mission for the character's current level & Daily TP reset status."""

    last_tp_done_date: str = ""

    def mark_daily_tp_done(self, date_str: str | None = None) -> None:
        self.last_tp_done_date = date_str or datetime.date.today().isoformat()

    def is_daily_tp_done_today(self, date_str: str | None = None) -> bool:
        today = date_str or datetime.date.today().isoformat()
        return self.last_tp_done_date == today

    def choose_optimal_mission(
        self,
        current_level: int | None,
        target_level: int | None,
        base_dir: Path | None,
        brain: "SelfLearningBrain | None" = None,
        *,
        daily_tp_done_today: bool | None = None,
    ) -> tuple[str, str] | None:
        """Select optimal (mission_mode, reason) for current level using observed XP/hr + SWF catalog."""
        _ = target_level
        lv = max(1, int(current_level)) if current_level is not None and int(current_level) > 0 else 20
        tp_done = self.is_daily_tp_done_today() if daily_tp_done_today is None else bool(daily_tp_done_today)
        if not tp_done and lv >= 20:
            return ("daily_tp_routine", "Auto-Pilot: selesaikan Daily TP Routine dulu (reset harian)")

        observed_xp_hr: dict[str, float] = {}
        if brain is not None:
            for row in brain.get_all_time_roi_summary():
                m_mode = str(row.get("mission_mode") or "").strip()
                runs = int(row.get("runs") or 0)
                xph = float(row.get("xp_per_hour") or 0.0)
                if m_mode and runs >= 2 and xph > 0.0:
                    if m_mode not in observed_xp_hr or xph > observed_xp_hr[m_mode]:
                        observed_xp_hr[m_mode] = xph

        missions = list_catalog_missions(base_dir, include_builtins=True)
        eligible = [
            m
            for m in missions
            if m.category in ("grade_a", "grade_b", "grade_c", "special")
            and 1 <= m.level <= lv
            and m.xp > 0
        ]
        if not eligible:
            return None

        best_choice: tuple[float, str, str] | None = None
        for m in eligible:
            mode = m.builtin_mode or m.key
            obs = observed_xp_hr.get(mode)
            if obs is not None:
                score = obs
                src = f"{int(round(obs)):,} XP/j terukur"
            else:
                # Baseline SWF estimate: higher XP normalized by level difficulty penalty near player cap
                est_sec = 55.0 + max(0, m.level - 20) * 0.45
                score = (float(m.xp) / est_sec) * 3600.0
                if lv - m.level > 28:
                    score *= 0.85
                src = f"+{m.xp:,} XP/run (Lv {m.level})"
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, mode, f"Auto-Pilot pilih {m.name} ({src})")

        if best_choice is None:
            return None
        return best_choice[1], best_choice[2]


@dataclass
class FleetScheduler:
    """Rotates seamlessly across configured character slots (1..6) for Daily TP / farming batches."""

    slots: tuple[int, ...] = ()
    current_index: int = 0
    completed_slots: set[int] = field(default_factory=set)

    def configure(self, slots: tuple[int, ...], *, current_slot: int | None = None) -> None:
        self.slots = parse_fleet_slots(slots)
        self.completed_slots.clear()
        if current_slot is not None and current_slot in self.slots:
            self.current_index = self.slots.index(current_slot)
        else:
            self.current_index = 0

    def is_enabled(self) -> bool:
        return len(self.slots) >= 2

    def current_slot(self) -> int | None:
        if not self.slots:
            return None
        idx = max(0, min(self.current_index, len(self.slots) - 1))
        return self.slots[idx]

    def advance_to_next_slot(self, completed_slot: int | None = None) -> int | None:
        """Advance to the next character slot in fleet; returns None once full rotation completes."""
        if not self.is_enabled():
            return None
        cur = completed_slot if completed_slot is not None else self.current_slot()
        if cur is not None:
            self.completed_slots.add(cur)
        for offset in range(1, len(self.slots) + 1):
            nxt_idx = (self.current_index + offset) % len(self.slots)
            cand = self.slots[nxt_idx]
            if cand not in self.completed_slots:
                self.current_index = nxt_idx
                return cand
        return None

    def reset_cycle(self) -> None:
        self.completed_slots.clear()
        self.current_index = 0


DAILY_CHAIN_STAGES: tuple[str, ...] = (
    "hunting_house",
    "eudemon_garden",
    "daily_tp_routine",
    "auto_farm",
)


@dataclass
class DailyChainScheduler:
    """Orchestrates Full Daily Chain: Hunting House -> Eudemon Garden -> Daily TP -> Auto-Farm."""

    stages: tuple[str, ...] = DAILY_CHAIN_STAGES
    stage_index: int = 0
    finished_stages: list[str] = field(default_factory=list)

    def current_stage(self) -> str:
        if not self.stages:
            return "auto_farm"
        idx = max(0, min(self.stage_index, len(self.stages) - 1))
        return self.stages[idx]

    def is_finished(self) -> bool:
        return self.stage_index >= len(self.stages)

    def advance_stage(self, reason: str = "") -> str | None:
        """Advance to the next daily chain stage; return next stage name or None when all done."""
        _ = reason
        if self.stage_index < len(self.stages):
            cur = self.stages[self.stage_index]
            if cur not in self.finished_stages:
                self.finished_stages.append(cur)
        self.stage_index += 1
        if self.stage_index >= len(self.stages):
            return None
        return self.stages[self.stage_index]

    def reset(self) -> None:
        self.stage_index = 0
        self.finished_stages.clear()

    def status_label(self) -> str:
        if self.is_finished():
            return "Daily Chain Selesai"
        return f"Daily Chain [{self.stage_index + 1}/{len(self.stages)}: {self.current_stage()}]"
