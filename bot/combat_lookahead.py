"""2-Turn Combat Lookahead Mini-Solver for Smart AI (lethal conservation & multi-enemy optimization)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LookaheadCandidate:
    """One ready combat action evaluated by the 2-turn lookahead planner."""

    action_key: str
    slot_kind: str  # "jutsu" | "talent" | "attack"
    est_dmg_ratio: float
    cp_cost_ratio: float = 0.0
    cd_turns: float = 0.0
    is_aoe: bool = False


def _simulate_single_action(
    hp_list: list[float],
    cand: LookaheadCandidate,
) -> tuple[list[float], int, float]:
    """Return (remaining_hps, kills, effective_dmg_ratio) for applying `cand` cleanly."""
    if not hp_list or cand.est_dmg_ratio <= 0.0:
        return list(hp_list), 0, 0.0
    rem = list(hp_list)
    kills = 0
    eff = 0.0
    if cand.is_aoe and len(rem) > 1:
        for i, h in enumerate(rem):
            if h <= 0.0:
                continue
            dealt = min(h, cand.est_dmg_ratio)
            eff += dealt
            rem[i] = max(0.0, h - cand.est_dmg_ratio)
            if rem[i] <= 0.001:
                kills += 1
    else:
        # Target enemy #0 (already ordered or lowest-HP focus candidate)
        h0 = rem[0]
        dealt = min(h0, cand.est_dmg_ratio)
        eff += dealt
        rem[0] = max(0.0, h0 - cand.est_dmg_ratio)
        if rem[0] <= 0.001:
            kills += 1
    return [h for h in rem if h > 0.001], kills, eff


def evaluate_2turn_combat_plan(
    enemy_hp_ratios: Sequence[float],
    candidates: Sequence[LookaheadCandidate],
    *,
    cp_ratio: float | None = None,
    low_cp_threshold: float = 0.18,
    exact_enemy_hp: Sequence[int] | None = None,
    cooldown_slots: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """Choose the best turn-1 action via 1-turn lethal conservation and 2-turn combo lookahead."""
    hps = [max(0.0, float(h)) for h in enemy_hp_ratios if float(h) > 0.001]
    avail_cands = [c for c in candidates if c.action_key not in cooldown_slots]
    if not hps or not avail_cands:
        return None

    exact_single_low_hp = (
        exact_enemy_hp is not None
        and len(exact_enemy_hp) == 1
        and 0 < int(exact_enemy_hp[0]) <= 350
    )

    avail_cp = 1.0 if cp_ratio is None else max(0.0, float(cp_ratio))
    usable = [
        c
        for c in avail_cands
        if c.cp_cost_ratio <= 0.0 or avail_cp >= max(0.04, c.cp_cost_ratio)
    ]
    if not usable:
        usable = list(avail_cands)

    # 1. Exact 1-turn lethal conservation: finish surviving enemies while saving highest-CD/CP skills!
    one_turn_lethals: list[tuple[tuple[int, float, float, float], LookaheadCandidate, int]] = []
    for c in usable:
        rem, kills, eff = _simulate_single_action(hps, c)
        if exact_single_low_hp and (c.slot_kind == "attack" or c.cd_turns <= 1.0):
            rem = []
            kills = len(hps)
        if not rem or kills >= len(hps):
            overkill = max(0.0, c.est_dmg_ratio - sum(hps))
            # Prefer killing all enemies with lowest CD -> lowest CP -> basic/talent conservation
            kind_rank = 0 if c.slot_kind == "attack" else (1 if c.slot_kind == "talent" else 2)
            score_key = (
                -len(hps),
                float(c.cd_turns),
                float(c.cp_cost_ratio),
                float(kind_rank) * 0.1 + overkill,
            )
            one_turn_lethals.append((score_key, c, kills))
    if one_turn_lethals:
        one_turn_lethals.sort(key=lambda item: item[0])
        best_c = one_turn_lethals[0][1]
        if len(hps) == 1:
            return best_c.action_key, f"Lookahead 1T Kill ({best_c.action_key}, hemat CD {best_c.cd_turns:.0f}t)"
        return best_c.action_key, f"Lookahead Multi-Kill 1T ({best_c.action_key})"

    # 2. 2-Turn pair search (c1 on turn 1, c2 on turn 2 respecting cooldowns & CP budget)
    best_pair_score = -1e9
    best_c1: LookaheadCandidate | None = None
    best_c2: LookaheadCandidate | None = None
    best_kills_2t = 0
    for c1 in usable:
        rem1, k1, eff1 = _simulate_single_action(hps, c1)
        # Penalty if c1 puts CP below low threshold unless it finishes the target
        cp_after1 = avail_cp - max(0.0, c1.cp_cost_ratio)
        low_cp_pen = 0.08 if (cp_ratio is not None and cp_after1 < low_cp_threshold) else 0.0
        if not rem1:
            continue

        # Best follow-up c2 on turn 2 (exclude c1 if CD > 1.0 turns)
        follow_cands = [
            c2
            for c2 in usable
            if (c2.action_key != c1.action_key or c1.cd_turns <= 1.0)
            and (c2.cp_cost_ratio <= 0.0 or cp_after1 >= c2.cp_cost_ratio)
        ] or [c1]
        for c2 in follow_cands:
            rem2, k2, eff2 = _simulate_single_action(rem1, c2)
            tot_kills = k1 + k2
            tot_eff = eff1 + eff2
            aoe_bonus = 0.10 if (c1.is_aoe and len(hps) >= 2) else 0.0
            turn1_kill_bonus = 0.35 * k1
            # Slight preference for conserving mega-CD when another pair reaches same kill & damage
            cd_pen = 0.008 * float(c1.cd_turns)
            score = (tot_kills * 2.5) + tot_eff + turn1_kill_bonus + aoe_bonus - low_cp_pen - cd_pen
            if score > best_pair_score:
                best_pair_score = score
                best_c1 = c1
                best_c2 = c2
                best_kills_2t = tot_kills

    if best_c1 is None:
        return None
    if best_kills_2t > 0 and best_c2 is not None:
        return best_c1.action_key, f"Lookahead 2T Plan: {best_c1.action_key}→{best_c2.action_key} ({best_kills_2t} kill)"
    return best_c1.action_key, f"Lookahead DMG Max: {best_c1.action_key}"
