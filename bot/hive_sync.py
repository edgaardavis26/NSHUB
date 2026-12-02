"""Collective Hive-Mind Sync: anonymous sharing & merging of skill, scene & mission stats."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from bot.scene_engine import ActiveSceneEngine
from bot.self_learning import BRAIN_FILENAME, SelfLearningBrain

COMMUNITY_BRAIN_REL = "data/community_brain.json"


def export_anonymous_hive_brain(base_dir: Path) -> dict[str, Any]:
    """Export strictly anonymous skill, mission analytics & normalized scene stats to data/community_brain.json."""
    root = Path(base_dir)
    brain_raw: dict[str, Any] = {}
    brain_path = root / BRAIN_FILENAME
    if brain_path.is_file():
        try:
            loaded = json.loads(brain_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                brain_raw = loaded
        except Exception:
            brain_raw = {}

    scene_engine = ActiveSceneEngine(root)
    anon_skill_stats: dict[str, dict[str, float]] = {}
    raw_skills = brain_raw.get("skill_stats")
    if isinstance(raw_skills, dict):
        for sk, sv in raw_skills.items():
            if not isinstance(sv, dict):
                continue
            anon_skill_stats[str(sk)] = {
                "uses": float(sv.get("uses", 0.0)),
                "avg_hp_drop": float(sv.get("avg_hp_drop", 0.0)),
                "cd_turns": float(sv.get("cd_turns", 0.0)),
            }

    anon_missions: dict[str, dict[str, float]] = {}
    raw_missions = brain_raw.get("mission_analytics")
    if isinstance(raw_missions, dict):
        for mk, mv in raw_missions.items():
            if not isinstance(mv, dict):
                continue
            anon_missions[str(mk)] = {
                "runs": float(mv.get("runs", 0.0)),
                "ema_total_sec": float(mv.get("ema_total_sec", 0.0)),
                "best_sec": float(mv.get("best_sec", 0.0)),
                "ema_walk_sec": float(mv.get("ema_walk_sec", 0.0)),
                "ema_combat_sec": float(mv.get("ema_combat_sec", 0.0)),
                "ema_turns": float(mv.get("ema_turns", 0.0)),
            }

    raw_hotspots = brain_raw.get("mission_walk_hotspots")
    anon_hotspots: dict[str, list[dict[str, float]]] = {}
    if isinstance(raw_hotspots, dict):
        for mk, pts in raw_hotspots.items():
            if isinstance(pts, list):
                cleaned_pts = [
                    {
                        "x": float(p.get("x", 0.5)),
                        "y": float(p.get("y", 0.5)),
                        "hits": float(p.get("hits", 1.0)),
                    }
                    for p in pts
                    if isinstance(p, dict)
                ]
                if cleaned_pts:
                    anon_hotspots[str(mk)] = cleaned_pts[:10]

    anon_transitions: dict[str, dict[str, Any]] = {}
    for tk, tv in scene_engine.transitions.items():
        if not isinstance(tv, dict) or int(tv.get("successes", 0)) < 2:
            continue
        anon_transitions[str(tk)] = {
            "from_scene": str(tv.get("from_scene") or ""),
            "action_name": str(tv.get("action_name") or ""),
            "rel_x": float(tv.get("rel_x", 0.5)),
            "rel_y": float(tv.get("rel_y", 0.5)),
            "attempts": int(tv.get("attempts", 0)),
            "successes": int(tv.get("successes", 0)),
            "dead_clicks": 0,
            "to_scenes": dict(tv.get("to_scenes") or {}),
            "ema_latency_sec": float(tv.get("ema_latency_sec", 0.0)),
            "mission_modes": list(tv.get("mission_modes") or ()),
        }

    anon_scenes: dict[str, dict[str, Any]] = {}
    used_from = {str(v.get("from_scene") or "") for v in anon_transitions.values()}
    for cid, sv in scene_engine.scenes.items():
        if cid in used_from or int(sv.get("seen_count", 0)) >= 2:
            anon_scenes[str(cid)] = {
                "scene_type": str(sv.get("scene_type") or "unknown"),
                "dhash_hex": str(sv.get("dhash_hex") or ""),
                "color_sig": list(sv.get("color_sig") or ()),
                "seen_count": int(sv.get("seen_count", 1)),
                "missions": list(sv.get("missions") or ()),
            }

    anon_profiles: dict[str, dict[str, Any]] = {}
    for mk, mp in scene_engine.mission_profiles.items():
        if not isinstance(mp, dict):
            continue
        anon_profiles[str(mk)] = {
            "runs": int(mp.get("runs", 0)),
            "observed_scene_types": list(mp.get("observed_scene_types") or ()),
            "archetype": str(mp.get("archetype") or "unknown"),
            "has_walk": bool(mp.get("has_walk", False)),
            "has_battle": bool(mp.get("has_battle", False)),
            "has_seal": bool(mp.get("has_seal", False)),
            "has_card": bool(mp.get("has_card", False)),
            "has_dialog": bool(mp.get("has_dialog", False)),
            "blueprint_kind": str(mp.get("blueprint_kind") or ""),
        }

    payload: dict[str, Any] = {
        "version": 1,
        "skill_stats": anon_skill_stats,
        "mission_analytics": anon_missions,
        "mission_walk_hotspots": anon_hotspots,
        "scenes": anon_scenes,
        "transitions": anon_transitions,
        "mission_profiles": anon_profiles,
    }
    out_path = root / COMMUNITY_BRAIN_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return payload


def merge_community_hive_brain(
    base_dir: Path | None,
    brain: SelfLearningBrain | None,
    scene_engine: ActiveSceneEngine | None,
) -> dict[str, int]:
    """Non-destructively merge anonymous community insights where local sample counts are lower."""
    counts = {"skills": 0, "missions": 0, "hotspots": 0, "scenes": 0, "transitions": 0}
    if base_dir is None:
        return counts
    path = Path(base_dir) / COMMUNITY_BRAIN_REL
    if not path.is_file():
        return counts
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return counts
    if not isinstance(raw, dict):
        return counts

    if brain is not None:
        c_skills = raw.get("skill_stats")
        if isinstance(c_skills, dict):
            for sk, sv in c_skills.items():
                if not isinstance(sv, dict):
                    continue
                cur = brain.skill_stats.get(sk)
                if cur is None or float(cur.get("uses", 0.0)) < float(sv.get("uses", 0.0)):
                    brain.skill_stats[str(sk)] = dict(sv)
                    counts["skills"] += 1
        c_missions = raw.get("mission_analytics")
        if isinstance(c_missions, dict):
            for mk, mv in c_missions.items():
                if not isinstance(mv, dict):
                    continue
                cur_m = brain.mission_analytics.get(mk)
                if cur_m is None or float(cur_m.get("runs", 0.0)) < float(mv.get("runs", 0.0)):
                    brain.mission_analytics[str(mk)] = dict(mv)
                    counts["missions"] += 1
        c_hotspots = raw.get("mission_walk_hotspots")
        if isinstance(c_hotspots, dict):
            for mk, pts in c_hotspots.items():
                if isinstance(pts, list) and not brain.mission_walk_hotspots.get(mk):
                    brain.mission_walk_hotspots[str(mk)] = list(pts)
                    counts["hotspots"] += 1
        if counts["skills"] or counts["missions"] or counts["hotspots"]:
            brain._mark_dirty(flush=False)

    if scene_engine is not None:
        c_scenes = raw.get("scenes")
        if isinstance(c_scenes, dict):
            for cid, sv in c_scenes.items():
                if not isinstance(sv, dict):
                    continue
                if cid not in scene_engine.scenes:
                    scene_engine.scenes[str(cid)] = dict(sv)
                    counts["scenes"] += 1
        c_trans = raw.get("transitions")
        if isinstance(c_trans, dict):
            for tk, tv in c_trans.items():
                if not isinstance(tv, dict):
                    continue
                cur_t = scene_engine.transitions.get(tk)
                if cur_t is None or int(cur_t.get("successes", 0)) < int(tv.get("successes", 0)):
                    scene_engine.transitions[str(tk)] = dict(tv)
                    counts["transitions"] += 1
        c_profs = raw.get("mission_profiles")
        if isinstance(c_profs, dict):
            for mk, mp in c_profs.items():
                if isinstance(mp, dict) and mk not in scene_engine.mission_profiles:
                    scene_engine.mission_profiles[str(mk)] = dict(mp)
        if counts["scenes"] or counts["transitions"]:
            scene_engine._mark_dirty(flush_now=False)

    return counts
