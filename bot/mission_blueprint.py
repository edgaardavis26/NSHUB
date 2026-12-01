"""Passive SWF Mission Blueprint Learner: classify missions & extract walk/click targets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
from typing import Any
import zlib

BLUEPRINTS_FILENAME = "data/mission_blueprints.json"
_DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent

_QUIZ_MARKERS: tuple[bytes, ...] = (b"mc_correct", b"mc_wrong", b"ActionWhenFinishAnswerQuestion", b"mc_heart_1")
_WALK_MARKERS: tuple[bytes, ...] = (b"walk_area", b"walkAreaMc", b"exit_area", b"exitMc", b"Map_1", b"Map_2")
_DIALOG_MARKERS: tuple[bytes, ...] = (b"_dialog_", b"showDialogue")
_INTERACTIVE_TARGET_RE = re.compile(rb"\b(?:Btn_\d+|npc_shin)\b")
_CLICK_TARGET_NAME_RE = re.compile(r"^(?:walk_area|walkAreaMc|exit_area|exitMc|Btn_\d+|btn_[A-Za-z0-9_]+|npc_[A-Za-z0-9_]+|npcMc)$")


@dataclass(frozen=True)
class MissionBlueprint:
    """Learned structural recipe for one Ninja Saga mission SWF."""

    msn_id: str
    kind: str  # "walk_battle" | "interactive_click" | "minigame_quiz" | "direct_battle"
    has_walk_area: bool
    has_dialogue: bool
    auto_playable: bool
    click_targets: tuple[dict[str, object], ...] = ()
    named_objects: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "msn_id": self.msn_id,
            "kind": self.kind,
            "has_walk_area": bool(self.has_walk_area),
            "has_dialogue": bool(self.has_dialogue),
            "auto_playable": bool(self.auto_playable),
            "click_targets": list(self.click_targets),
            "named_objects": list(self.named_objects),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MissionBlueprint | None":
        msn_id = normalize_mission_id(str(raw.get("msn_id") or ""))
        if not msn_id:
            return None
        targets_raw = raw.get("click_targets") or []
        targets = tuple(t for t in targets_raw if isinstance(t, dict)) if isinstance(targets_raw, list) else ()
        objs_raw = raw.get("named_objects") or []
        objs = tuple(str(x) for x in objs_raw if str(x)) if isinstance(objs_raw, list) else ()
        return cls(
            msn_id=msn_id,
            kind=str(raw.get("kind") or "walk_battle"),
            has_walk_area=bool(raw.get("has_walk_area", True)),
            has_dialogue=bool(raw.get("has_dialogue", False)),
            auto_playable=bool(raw.get("auto_playable", True)),
            click_targets=targets,
            named_objects=objs,
            notes=str(raw.get("notes") or ""),
        )


class _BitReader:
    def __init__(self, data: bytes, byte_pos: int = 0) -> None:
        self.data = data
        self.bitpos = byte_pos * 8

    def read_ub(self, n: int) -> int:
        val = 0
        for _ in range(n):
            byte_i = self.bitpos >> 3
            if byte_i >= len(self.data):
                return val
            bit = (self.data[byte_i] >> (7 - (self.bitpos & 7))) & 1
            val = (val << 1) | bit
            self.bitpos += 1
        return val

    def read_sb(self, n: int) -> int:
        if n <= 0:
            return 0
        val = self.read_ub(n)
        if val & (1 << (n - 1)):
            val -= 1 << n
        return val

    def align(self) -> None:
        if self.bitpos & 7:
            self.bitpos += 8 - (self.bitpos & 7)

    def byte_pos(self) -> int:
        return self.bitpos >> 3


def _read_matrix_tx_ty(br: _BitReader) -> tuple[float, float]:
    if br.read_ub(1):
        nb = br.read_ub(5)
        br.read_sb(nb)
        br.read_sb(nb)
    if br.read_ub(1):
        nb = br.read_ub(5)
        br.read_sb(nb)
        br.read_sb(nb)
    nb = br.read_ub(5)
    tx = br.read_sb(nb) / 20.0
    ty = br.read_sb(nb) / 20.0
    br.align()
    return round(tx, 1), round(ty, 1)


def _skip_cxform(br: _BitReader) -> None:
    has_add = br.read_ub(1)
    has_mul = br.read_ub(1)
    nb = br.read_ub(4)
    if has_mul:
        for _ in range(4):
            br.read_sb(nb)
    if has_add:
        for _ in range(4):
            br.read_sb(nb)
    br.align()


def normalize_mission_id(raw: str) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    if s.startswith("cat_"):
        s = s[4:]
    if s.startswith("mission_"):
        s = "msn" + s[8:]
    elif s.isdigit():
        s = "msn" + s
    return s


def _scan_swf_placements(body: bytes) -> tuple[list[dict[str, object]], list[str]]:
    placements: list[dict[str, object]] = []
    seen_targets: set[tuple[str, float, float]] = set()
    named_objects: list[str] = []
    seen_names: set[str] = set()

    def _walk(buf: bytes, start: int, end: int) -> None:
        pos = start
        while pos + 2 <= end:
            tc = struct.unpack_from("<H", buf, pos)[0]
            pos += 2
            tag = tc >> 6
            length = tc & 0x3F
            if length == 0x3F:
                if pos + 4 > end:
                    break
                length = struct.unpack_from("<I", buf, pos)[0]
                pos += 4
            if pos + length > end:
                break
            data = buf[pos : pos + length]
            pos += length
            if tag == 39 and len(data) >= 4:
                _walk(data, 4, len(data))
            elif tag in (26, 70) and len(data) >= 3:
                fl = data[0]
                off = 1
                if tag == 70:
                    off += 1
                off += 2  # depth
                if tag == 70 and len(data) > 1 and (data[1] & 0x18):
                    nul = data.find(b"\x00", off)
                    if nul >= 0:
                        off = nul + 1
                if fl & 0x02:
                    off += 2
                tx, ty = 0.0, 0.0
                if (fl & 0x04) and off < len(data):
                    br = _BitReader(data, off)
                    tx, ty = _read_matrix_tx_ty(br)
                    off = br.byte_pos()
                if (fl & 0x08) and off < len(data):
                    br = _BitReader(data, off)
                    _skip_cxform(br)
                    off = br.byte_pos()
                if fl & 0x10:
                    off += 2
                if (fl & 0x20) and off < len(data):
                    nul = data.find(b"\x00", off)
                    if nul > off:
                        nm = data[off:nul].decode("ascii", errors="ignore").strip()
                        if nm:
                            if nm not in seen_names:
                                seen_names.add(nm)
                                named_objects.append(nm)
                            if (
                                len(placements) < 16
                                and _CLICK_TARGET_NAME_RE.match(nm)
                                and (abs(tx) > 0.1 or abs(ty) > 0.1)
                            ):
                                tk = (nm, tx, ty)
                                if tk not in seen_targets:
                                    seen_targets.add(tk)
                                    placements.append({"name": nm, "x": tx, "y": ty})
            if tag == 0:
                break

    if len(body) >= 8:
        br0 = _BitReader(body)
        nb = br0.read_ub(5)
        for _ in range(4):
            br0.read_sb(nb)
        br0.align()
        _walk(body, br0.byte_pos() + 4, len(body))
    return placements, named_objects


def analyze_mission_swf_bytes(raw_bytes: bytes, msn_id: str = "") -> MissionBlueprint:
    """Decompress a Ninja Saga mission_XXX.swf payload and classify its mechanics."""
    norm_id = normalize_mission_id(msn_id)
    body = raw_bytes
    if raw_bytes[:3] == b"CWS":
        try:
            body = zlib.decompress(raw_bytes[8:])
        except zlib.error:
            body = raw_bytes
    elif raw_bytes[:3] == b"FWS":
        body = raw_bytes[8:]

    placements, named_objects = _scan_swf_placements(body)
    named_set = set(named_objects)

    has_quiz = any(tok in body for tok in _QUIZ_MARKERS) or (b"btn_10" in body and b"mc_Result" in body)
    is_supported_card_game = any(tok in body for tok in (b"MemoryTestBase", b"MemoryFishingBase"))
    has_walk = any(tok in body for tok in _WALK_MARKERS) or any(
        nm in named_set for nm in ("walk_area", "walkAreaMc", "exit_area", "exitMc", "Map_1", "Map_2")
    )
    has_dialogue = any(tok in body for tok in _DIALOG_MARKERS)
    btn_numbered = [nm for nm in named_objects if re.match(r"^Btn_\d+$", nm)]
    has_interactive = bool(_INTERACTIVE_TARGET_RE.search(body)) or "npc_shin" in named_set or len(btn_numbered) >= 2

    if has_quiz:
        kind = "minigame_quiz"
        has_walk_area = False
        auto_playable = bool(is_supported_card_game)
        notes = (
            "Mini-game Kartu (Auto-Solver Pure Vision)"
            if is_supported_card_game
            else "Mini-game / Quiz (butuh input manual)"
        )
    elif has_interactive:
        kind = "interactive_click"
        has_walk_area = bool(has_walk)
        auto_playable = True
        notes = "Misi interaktif (klik objek/NPC + battle)"
    elif has_walk:
        kind = "walk_battle"
        has_walk_area = True
        auto_playable = True
        notes = "Map jalan + battle"
    else:
        kind = "direct_battle"
        has_walk_area = False
        auto_playable = True
        notes = "Dialog langsung battle"

    return MissionBlueprint(
        msn_id=norm_id,
        kind=kind,
        has_walk_area=has_walk_area,
        has_dialogue=has_dialogue,
        auto_playable=auto_playable,
        click_targets=tuple(placements[:16]),
        named_objects=tuple(named_objects[:32]),
        notes=notes,
    )


def _blueprints_path(base_dir: Path | None) -> Path:
    root = _DEFAULT_BASE_DIR if base_dir is None else Path(base_dir)
    return (root / BLUEPRINTS_FILENAME).resolve()


def load_mission_blueprints(base_dir: Path | None = None) -> dict[str, MissionBlueprint]:
    path = _blueprints_path(base_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    items = raw.get("blueprints") if isinstance(raw, dict) else raw
    if not isinstance(items, dict):
        return {}
    out: dict[str, MissionBlueprint] = {}
    for _k, val in items.items():
        if not isinstance(val, dict):
            continue
        bp = MissionBlueprint.from_dict(val)
        if bp is not None:
            out[bp.msn_id] = bp
    return out


def get_mission_blueprint(base_dir: Path | None, msn_id: str) -> MissionBlueprint | None:
    norm = normalize_mission_id(msn_id)
    if not norm:
        return None
    return load_mission_blueprints(base_dir).get(norm)


def save_mission_blueprint(base_dir: Path | None, bp: MissionBlueprint) -> None:
    if not bp.msn_id:
        return
    path = _blueprints_path(base_dir)
    cur = load_mission_blueprints(base_dir)
    cur[bp.msn_id] = bp
    payload = {
        "version": 1,
        "blueprints": {k: cur[k].to_dict() for k in sorted(cur)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def extract_blueprints_from_swf_dir(cache_dir: Path) -> dict[str, MissionBlueprint]:
    cache_dir = Path(cache_dir)
    out: dict[str, MissionBlueprint] = {}
    for p in sorted(cache_dir.glob("*mission_*.swf")):
        m = re.search(r"mission_(\d+)\.swf$", p.name, re.IGNORECASE)
        if not m:
            continue
        raw = p.read_bytes()
        probe = zlib.decompress(raw[8:]) if raw[:3] == b"CWS" else raw
        if b"MissionPanel_" in probe or b"panel_mission_list" in probe:
            continue
        msn_id = f"msn{m.group(1)}"
        bp = analyze_mission_swf_bytes(raw, msn_id=msn_id)
        out[msn_id] = bp
    return out


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze cached mission_XXX.swf into data/mission_blueprints.json")
    parser.add_argument("--from-cache", default="game_data_cache", help="Folder cache SWF")
    parser.add_argument("--out", default=BLUEPRINTS_FILENAME, help="Path file JSON output")
    args = parser.parse_args(argv)

    found = extract_blueprints_from_swf_dir(Path(args.from_cache))
    out_path = Path(args.out)
    existing = load_mission_blueprints(out_path.parent.parent if out_path.parent.name == "data" else None)
    existing.update(found)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "blueprints": {k: existing[k].to_dict() for k in sorted(existing)},
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = ", ".join(f"{k}={v.kind}(walk={v.has_walk_area})" for k, v in sorted(existing.items()))
    print(f"[OK] {len(existing)} blueprint misi tersimpan ke {out_path.resolve()}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
