"""Extract and serve Ninja Saga's official Mission Room & Skill catalog from SWF data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any, Sequence
import zlib

CATALOG_FILENAME = "data/game_catalog.json"
ROWS_PER_PAGE = 3
BUILTIN_MISSION_MODES: dict[str, str] = {
    "msn139": "rock_village",
    "msn143": "blacksmith_trouble",
    "msn144": "assassins_plot",
    "msn214": "fierce_cats",
    "msn219": "save_the_temple",
    "msn223": "the_legendary_weapon",
}

_GRADE_CONFIG: tuple[tuple[str, str, str], ...] = (
    ("A", "grade_a", "GRADE_A_MISSION_ARR"),
    ("B", "grade_b", "GRADE_B_MISSION_ARR"),
    ("C", "grade_c", "GRADE_C_MISSION_ARR"),
)

_DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent
_CATALOG_CACHE: dict[Path, dict[str, Any]] = {}


@dataclass(frozen=True)
class CatalogMission:
    """One official Ninja Saga Mission Room entry with exact pagination."""

    key: str
    msn_id: str
    grade: str
    category: str
    page: int
    row: int
    name: str
    level: int
    xp: int
    gold: int
    builtin_mode: str = ""
    has_forest_walk: bool = True

    @property
    def dropdown_label(self) -> str:
        if self.category == "tp":
            return f"[TP] Lv {self.level} · {self.name} (Hal {self.page}·B{self.row})"
        if self.category == "special":
            return f"[Special] Lv {self.level} · {self.name} (Hal {self.page}·B{self.row})"
        if self.category == "daily":
            return f"[Daily] Lv {self.level} · {self.name} (Hal {self.page}·B{self.row})"
        return f"[Grade {self.grade}] Lv {self.level} · {self.name} (Hal {self.page}·B{self.row})"

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "msn_id": self.msn_id,
            "grade": self.grade,
            "category": self.category,
            "page": int(self.page),
            "row": int(self.row),
            "name": self.name,
            "level": int(self.level),
            "xp": int(self.xp),
            "gold": int(self.gold),
            "builtin_mode": self.builtin_mode,
            "has_forest_walk": bool(self.has_forest_walk),
        }

    def to_custom_mission_spec(self):
        from bot.custom_missions import CustomMissionSpec

        return CustomMissionSpec(
            key=self.key,
            label=self.dropdown_label,
            category=self.category,
            page=self.page,
            row=self.row,
            has_forest_walk=self.has_forest_walk,
        )


def _read_u30(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    for _ in range(5):
        val = buf[pos]
        pos += 1
        res |= (val & 0x7F) << shift
        if not (val & 0x80):
            break
        shift += 7
    return res, pos


def _extract_abc_from_swf(swf_path: Path) -> bytes:
    raw = swf_path.read_bytes()
    header = raw[:3]
    if header == b"CWS":
        body = zlib.decompress(raw[8:])
    elif header == b"FWS":
        body = raw[8:]
    else:
        raise ValueError(f"Format SWF belum didukung untuk ekstraksi katalog: {swf_path}")

    nbits = body[0] >> 3
    pos = (5 + 4 * nbits + 7) // 8 + 4
    while pos + 2 <= len(body):
        tc = struct.unpack_from("<H", body, pos)[0]
        pos += 2
        tag_type = tc >> 6
        tag_len = tc & 0x3F
        if tag_len == 0x3F:
            tag_len = struct.unpack_from("<I", body, pos)[0]
            pos += 4
        if tag_type == 82:
            nul = body.find(b"\x00", pos + 4)
            if nul < 0 or nul >= pos + tag_len:
                raise ValueError(f"Tag DoABC korup di {swf_path}")
            return body[nul + 1 : pos + tag_len]
        pos += tag_len
    raise ValueError(f"Tag DoABC tidak ditemukan di {swf_path}")


def _skip_abc_traits(abc: bytes, pos: int) -> int:
    count, pos = _read_u30(abc, pos)
    for _ in range(count):
        _, pos = _read_u30(abc, pos)
        kind_byte = abc[pos]
        pos += 1
        kind = kind_byte & 0x0F
        if kind in (0, 6):
            _, pos = _read_u30(abc, pos)
            _, pos = _read_u30(abc, pos)
            vindex, pos = _read_u30(abc, pos)
            if vindex != 0:
                pos += 1
        elif kind in (1, 2, 3, 4, 5):
            _, pos = _read_u30(abc, pos)
            _, pos = _read_u30(abc, pos)
        if kind_byte & 0x40:
            meta_count, pos = _read_u30(abc, pos)
            for _ in range(meta_count):
                _, pos = _read_u30(abc, pos)
    return pos


def _parse_abc(
    abc: bytes,
) -> tuple[list[int], list[int], list[float], list[str], list[str], dict[int, str], dict[int, bytes]]:
    pos = 4  # skip minor/major ABC version
    n_int, pos = _read_u30(abc, pos)
    ints = [0]
    for _ in range(max(0, n_int - 1)):
        v, pos = _read_u30(abc, pos)
        ints.append(v - 0x100000000 if v & 0x80000000 else v)

    n_uint, pos = _read_u30(abc, pos)
    uints = [0]
    for _ in range(max(0, n_uint - 1)):
        v, pos = _read_u30(abc, pos)
        uints.append(v)

    n_dbl, pos = _read_u30(abc, pos)
    dbls = [0.0]
    for _ in range(max(0, n_dbl - 1)):
        dbls.append(struct.unpack_from("<d", abc, pos)[0])
        pos += 8

    n_str, pos = _read_u30(abc, pos)
    strs = [""]
    for _ in range(max(0, n_str - 1)):
        slen, pos = _read_u30(abc, pos)
        strs.append(abc[pos : pos + slen].decode("utf-8", errors="replace"))
        pos += slen

    n_ns, pos = _read_u30(abc, pos)
    for _ in range(max(0, n_ns - 1)):
        pos += 1
        _, pos = _read_u30(abc, pos)

    n_nsset, pos = _read_u30(abc, pos)
    for _ in range(max(0, n_nsset - 1)):
        cnt, pos = _read_u30(abc, pos)
        for _ in range(cnt):
            _, pos = _read_u30(abc, pos)

    n_mn, pos = _read_u30(abc, pos)
    mns = [""]
    for _ in range(max(0, n_mn - 1)):
        kind = abc[pos]
        pos += 1
        if kind in (0x07, 0x0D):
            _, pos = _read_u30(abc, pos)
            nm, pos = _read_u30(abc, pos)
            mns.append(strs[nm])
        elif kind in (0x0F, 0x10):
            nm, pos = _read_u30(abc, pos)
            mns.append(strs[nm])
        elif kind in (0x11, 0x12):
            mns.append("")
        elif kind in (0x09, 0x0E):
            nm, pos = _read_u30(abc, pos)
            _, pos = _read_u30(abc, pos)
            mns.append(strs[nm])
        elif kind in (0x1B, 0x1C):
            _, pos = _read_u30(abc, pos)
            mns.append("")
        elif kind == 0x1D:
            _, pos = _read_u30(abc, pos)
            cnt, pos = _read_u30(abc, pos)
            for _ in range(cnt):
                _, pos = _read_u30(abc, pos)
            mns.append("<gen>")

    n_meth, pos = _read_u30(abc, pos)
    for _ in range(n_meth):
        pcount, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        for _ in range(pcount):
            _, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        flags = abc[pos]
        pos += 1
        if flags & 0x08:
            ocount, pos = _read_u30(abc, pos)
            for _ in range(ocount):
                _, pos = _read_u30(abc, pos)
                pos += 1
        if flags & 0x80:
            for _ in range(pcount):
                _, pos = _read_u30(abc, pos)

    n_meta, pos = _read_u30(abc, pos)
    for _ in range(n_meta):
        _, pos = _read_u30(abc, pos)
        icount, pos = _read_u30(abc, pos)
        for _ in range(icount):
            _, pos = _read_u30(abc, pos)
            _, pos = _read_u30(abc, pos)

    n_cls, pos = _read_u30(abc, pos)
    cls_names: list[str] = []
    for _ in range(n_cls):
        ni, pos = _read_u30(abc, pos)
        cls_names.append(mns[ni])
        _, pos = _read_u30(abc, pos)
        fl = abc[pos]
        pos += 1
        if fl & 0x08:
            _, pos = _read_u30(abc, pos)
        ic, pos = _read_u30(abc, pos)
        for _ in range(ic):
            _, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        pos = _skip_abc_traits(abc, pos)

    cinit_to_cls: dict[int, str] = {}
    for ci in range(n_cls):
        cinit, pos = _read_u30(abc, pos)
        cinit_to_cls[cinit] = cls_names[ci]
        pos = _skip_abc_traits(abc, pos)

    n_scr, pos = _read_u30(abc, pos)
    for _ in range(n_scr):
        _, pos = _read_u30(abc, pos)
        pos = _skip_abc_traits(abc, pos)

    n_bod, pos = _read_u30(abc, pos)
    bodies: dict[int, bytes] = {}
    for _ in range(n_bod):
        mi, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        _, pos = _read_u30(abc, pos)
        clen, pos = _read_u30(abc, pos)
        code = abc[pos : pos + clen]
        pos += clen
        ec, pos = _read_u30(abc, pos)
        for _ in range(ec):
            for _ in range(5):
                _, pos = _read_u30(abc, pos)
        pos = _skip_abc_traits(abc, pos)
        bodies[mi] = code

    return ints, uints, dbls, strs, mns, cinit_to_cls, bodies


def _eval_linear_abc(
    code: bytes,
    ints: list[int],
    uints: list[int],
    dbls: list[float],
    strs: list[str],
    mns: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    pos = 0
    stack: list[Any] = []
    props: dict[str, Any] = {}
    dicts: dict[str, Any] = {}

    while pos < len(code):
        op = code[pos]
        pos += 1
        if op == 0x2C:
            i, pos = _read_u30(code, pos)
            stack.append(strs[i])
        elif op == 0x2D:
            i, pos = _read_u30(code, pos)
            stack.append(ints[i])
        elif op == 0x2E:
            i, pos = _read_u30(code, pos)
            stack.append(uints[i])
        elif op == 0x2F:
            i, pos = _read_u30(code, pos)
            stack.append(dbls[i])
        elif op == 0x24:
            v = code[pos]
            pos += 1
            stack.append(v - 256 if v >= 128 else v)
        elif op == 0x25:
            v, pos = _read_u30(code, pos)
            stack.append(v - 0x100000000 if v & 0x80000000 else v)
        elif op == 0x26:
            stack.append(True)
        elif op == 0x27:
            stack.append(False)
        elif op in (0x20, 0x21, 0x28):
            stack.append(None)
        elif op == 0x56:
            cnt, pos = _read_u30(code, pos)
            arr = stack[-cnt:] if cnt else []
            stack = stack[:-cnt] if cnt else stack
            stack.append(arr)
        elif op == 0x55:
            cnt, pos = _read_u30(code, pos)
            items = stack[-cnt * 2 :] if cnt else []
            stack = stack[: -cnt * 2] if cnt else stack
            obj: dict[str, Any] = {}
            for j in range(0, len(items), 2):
                obj[str(items[j])] = items[j + 1]
            stack.append(obj)
        elif op in (0x68, 0x61):
            i, pos = _read_u30(code, pos)
            nm = mns[i] if i < len(mns) else ""
            if nm == "":
                if len(stack) >= 3:
                    val = stack.pop()
                    key = stack.pop()
                    _obj = stack.pop()
                    dicts[str(key)] = val
            else:
                val = stack.pop() if stack else None
                if stack:
                    stack.pop()
                props[nm] = val
        elif op in (0x5D, 0x5E, 0x60):
            i, pos = _read_u30(code, pos)
            stack.append(mns[i] if i < len(mns) else "")
        elif op == 0x66:
            i, pos = _read_u30(code, pos)
            nm = mns[i] if i < len(mns) else ""
            if nm == "":
                if len(stack) >= 2:
                    stack.pop()
                    stack.pop()
                stack.append(None)
            else:
                if stack:
                    stack.pop()
                stack.append(props.get(nm, nm))
        elif op in (0xD0, 0xD1, 0xD2, 0xD3):
            stack.append("local")
        elif op in (0xD4, 0xD5, 0xD6, 0xD7, 0x30, 0x29):
            if stack:
                stack.pop()
        elif op in (0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A):
            pos += 3
            if op in (0x11, 0x12):
                if stack:
                    stack.pop()
            elif op != 0x10 and len(stack) >= 2:
                stack.pop()
                stack.pop()
        elif op in (0x09, 0x1D, 0x47, 0x48, 0x2A, 0x73, 0x74, 0x75, 0x76, 0x85, 0x90, 0x91, 0x93, 0x96, 0x2B):
            if op == 0x2A and stack:
                stack.append(stack[-1])
        elif op in (0x4A, 0x46, 0x4F):
            _i, pos = _read_u30(code, pos)
            ac, pos = _read_u30(code, pos)
            args = stack[-ac:] if ac else []
            stack = stack[:-ac] if ac else stack
            if stack:
                stack.pop()
            if op != 0x4F:
                stack.append(args[0] if len(args) == 1 else args)
        elif op in (0x42, 0x49, 0x41):
            ac, pos = _read_u30(code, pos)
            for _ in range(ac):
                if stack:
                    stack.pop()
            if op in (0x42, 0x41) and stack:
                stack.pop()
                stack.append(None)
            elif op == 0x49 and stack:
                stack.pop()
        elif op in (0x62, 0x63, 0x6C, 0x6D, 0x80, 0x82, 0x86, 0x58, 0x40, 0x53):
            _, pos = _read_u30(code, pos)
            if op in (0x62, 0x6C):
                stack.append(None)
            elif op in (0x63, 0x6D) and stack:
                stack.pop()
        elif op in (0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xAB, 0xAC, 0xAD, 0xae, 0xAF, 0xB0):
            b = stack.pop() if stack else None
            a = stack.pop() if stack else None
            if op == 0xA0 and isinstance(a, str) and isinstance(b, str):
                stack.append(a + b)
            else:
                stack.append(None)
        elif op in (0xF0, 0xF1):
            _, pos = _read_u30(code, pos)
        elif op == 0xEF:
            pos += 1
            _, pos = _read_u30(code, pos)
            pos += 1
            _, pos = _read_u30(code, pos)
        else:
            break

    return props, dicts


def _find_swf_by_pattern(cache_dir: Path, token: str) -> Path:
    matches = sorted(p for p in cache_dir.glob("*.swf") if token in p.name.lower())
    if not matches:
        raise FileNotFoundError(f"Tidak menemukan file SWF *{token}*.swf di {cache_dir}")
    return matches[0]


def extract_game_catalog_from_swf_dir(cache_dir: Path) -> dict[str, Any]:
    """Extract Mission Room list (Grade A/B/C) & Skill dictionary from cached SWFs."""
    cache_dir = Path(cache_dir)
    net_swf = _find_swf_by_pattern(cache_dir, "network_library")
    data_swf = _find_swf_by_pattern(cache_dir, "data_library_en")

    ints8, u8, d8, s8, m8, cinit8, bod8 = _parse_abc(_extract_abc_from_swf(net_swf))
    data_props: dict[str, Any] = {}
    for mi, cname in cinit8.items():
        if cname == "Data" and mi in bod8:
            data_props, _ = _eval_linear_abc(bod8[mi], ints8, u8, d8, s8, m8)
            break

    ints14, u14, d14, s14, m14, cinit14, bod14 = _parse_abc(_extract_abc_from_swf(data_swf))
    mission_details: dict[str, Any] = {}
    skills_raw: dict[str, Any] = {}
    bl_skills_raw: dict[str, Any] = {}
    sen_skills_raw: dict[str, Any] = {}
    enemies_raw: dict[str, Any] = {}

    for mi, cname in cinit14.items():
        if cname == "SystemDataEN" and mi in bod14:
            sys_props, _ = _eval_linear_abc(bod14[mi], ints14, u14, d14, s14, m14)
            if isinstance(sys_props.get("SKILL"), dict):
                skills_raw = sys_props["SKILL"]
            if isinstance(sys_props.get("BLOODLINE_SKILL"), dict):
                bl_skills_raw = sys_props["BLOODLINE_SKILL"]
            if isinstance(sys_props.get("SENJUTSU_SKILL"), dict):
                sen_skills_raw = sys_props["SENJUTSU_SKILL"]
            if isinstance(sys_props.get("ENEMY"), dict):
                enemies_raw = sys_props["ENEMY"]

    # MissionDetail dictionary is populated in the first body producing MISSION_DATA dicts.
    for _mi, code in bod14.items():
        if len(code) < 5000:
            continue
        p_b, d_b = _eval_linear_abc(code, ints14, u14, d14, s14, m14)
        if "MISSION_DATA" in p_b and any(str(k).startswith("msn") for k in d_b):
            mission_details = d_b
            break

    missions: list[dict[str, object]] = []
    seen_mission_ids: set[str] = set()
    for grade, cat, arr_name in _GRADE_CONFIG:
        arr = data_props.get(arr_name) or []
        if not isinstance(arr, list):
            continue
        for idx, raw_mid in enumerate(arr):
            mid = str(raw_mid or "").strip()
            if not mid:
                continue
            seen_mission_ids.add(mid)
            md = mission_details.get(mid) or {}
            if not isinstance(md, dict):
                md = {}
            builtin_mode = BUILTIN_MISSION_MODES.get(mid, "")
            key = builtin_mode or f"cat_{mid}"
            page = idx // ROWS_PER_PAGE + 1
            row = idx % ROWS_PER_PAGE + 1
            name = " ".join(str(md.get("name") or mid).split())
            missions.append(
                CatalogMission(
                    key=key,
                    msn_id=mid,
                    grade=grade,
                    category=cat,
                    page=page,
                    row=row,
                    name=name,
                    level=int(md.get("level") or 1),
                    xp=int(md.get("xp") or 0),
                    gold=int(md.get("gold") or 0),
                    builtin_mode=builtin_mode,
                    has_forest_walk=True,
                ).to_dict()
            )

    # Extract Daily (daily=True & vendor=True), Special (special=True & vendor=True), & TP Training (tp > 0)
    tp_entries: list[tuple[str, dict[str, Any]]] = []
    daily_entries: list[tuple[str, dict[str, Any]]] = []
    special_entries: list[tuple[str, dict[str, Any]]] = []
    for mid, md in mission_details.items():
        if not isinstance(md, dict):
            continue
        mid_s = str(mid or "").strip()
        if not mid_s or mid_s in seen_mission_ids:
            continue
        tp_val = int(md.get("tp") or 0)
        if tp_val > 0:
            tp_entries.append((mid_s, md))
        elif md.get("daily") and md.get("vendor"):
            daily_entries.append((mid_s, md))
        elif md.get("special") and md.get("vendor"):
            special_entries.append((mid_s, md))

    special_entries.sort(key=lambda item: (int(item[1].get("level") or 1), item[0]))
    for idx, (mid, md) in enumerate(special_entries):
        seen_mission_ids.add(mid)
        missions.append(
            CatalogMission(
                key=f"cat_{mid}",
                msn_id=mid,
                grade="Special",
                category="special",
                page=idx // ROWS_PER_PAGE + 1,
                row=idx % ROWS_PER_PAGE + 1,
                name=" ".join(str(md.get("name") or mid).split()),
                level=int(md.get("level") or 1),
                xp=int(md.get("xp") or 0),
                gold=int(md.get("gold") or 0),
                builtin_mode="",
                has_forest_walk=True,
            ).to_dict()
        )

    daily_entries.sort(key=lambda item: (int(item[1].get("level") or 1), item[0]))
    for idx, (mid, md) in enumerate(daily_entries):
        seen_mission_ids.add(mid)
        missions.append(
            CatalogMission(
                key=f"cat_{mid}",
                msn_id=mid,
                grade="Daily",
                category="daily",
                page=idx // ROWS_PER_PAGE + 1,
                row=idx % ROWS_PER_PAGE + 1,
                name=" ".join(str(md.get("name") or mid).split()),
                level=int(md.get("level") or 1),
                xp=int(md.get("xp") or 0),
                gold=int(md.get("gold") or 0),
                builtin_mode="",
                has_forest_walk=True,
            ).to_dict()
        )

    tp_entries.sort(key=lambda item: item[0])
    for idx, (mid, md) in enumerate(tp_entries):
        seen_mission_ids.add(mid)
        missions.append(
            CatalogMission(
                key=f"cat_{mid}",
                msn_id=mid,
                grade="TP",
                category="tp",
                page=idx // ROWS_PER_PAGE + 1,
                row=idx % ROWS_PER_PAGE + 1,
                name=" ".join(str(md.get("name") or mid).split()),
                level=int(md.get("level") or 1),
                xp=int(md.get("xp") or 0),
                gold=int(md.get("gold") or 0),
                builtin_mode="",
                has_forest_walk=True,
            ).to_dict()
        )

    skills: dict[str, dict[str, object]] = {}
    for sk_key, sk_val in skills_raw.items():
        if not isinstance(sk_val, dict):
            continue
        name = " ".join(str(sk_val.get("name") or "").split())
        if not name:
            continue
        dbid = sk_val.get("dbid")
        if dbid is None:
            raw_k = str(sk_key).strip()
            id_str = raw_k[5:] if raw_k.startswith("skill") else raw_k
        else:
            id_str = str(int(dbid))
        if not id_str:
            continue
        eff = sk_val.get("effect")
        eff_type = ""
        eff_dur = 0
        eff_amt = 0
        if isinstance(eff, dict):
            eff_type = str(eff.get("type") or "").strip()
            eff_dur = int(eff.get("duration") or 0)
            eff_amt = int(eff.get("amount") or 0)
        skills[id_str] = {
            "name": name,
            "level": int(sk_val.get("level") or 0),
            "cp": int(sk_val.get("cp") or 0),
            "cooldown": int(sk_val.get("cooldown") or 0),
            "damage": int(sk_val.get("damage") or 0),
            "type": str(sk_val.get("type") or "").strip(),
            "effect_type": eff_type,
            "effect_duration": eff_dur,
            "effect_amount": eff_amt,
        }

    bloodline_skills: dict[str, dict[str, object]] = {}
    for bk, bv in bl_skills_raw.items():
        if not isinstance(bv, dict):
            continue
        bname = " ".join(str(bv.get("name") or "").split())
        sid_raw = str(bv.get("skill_id") or bk).strip()
        bid_str = sid_raw[15:] if sid_raw.startswith("bloodline_skill") else (sid_raw[5:] if sid_raw.startswith("skill") else sid_raw)
        if not bid_str:
            continue
        bloodline_skills[bid_str] = {
            "id": bid_str,
            "bloodline_id": int(bv.get("bloodline_id") or 0),
            "name": bname or f"Bloodline #{bid_str}",
            "cooldown": int(bv.get("cooldown") or 0),
            "type": str(bv.get("type") or "").strip(),
        }

    senjutsu_skills: dict[str, dict[str, object]] = {}
    for skk, svv in sen_skills_raw.items():
        if not isinstance(svv, dict):
            continue
        sname = " ".join(str(svv.get("name") or "").split())
        sid_raw = str(svv.get("skill_id") or skk).strip()
        sid_str = sid_raw[14:] if sid_raw.startswith("senjutsu_skill") else (sid_raw[5:] if sid_raw.startswith("skill") else sid_raw)
        if not sid_str:
            continue
        senjutsu_skills[sid_str] = {
            "id": sid_str,
            "senjutsu_id": int(svv.get("senjutsu_id") or 0),
            "name": sname or f"Senjutsu #{sid_str}",
            "cooldown": int(svv.get("cooldown") or 0),
            "type": str(svv.get("type") or "").strip(),
        }

    enemies: dict[str, dict[str, object]] = {}
    for ek, ev in enemies_raw.items():
        if not isinstance(ev, dict):
            continue
        eid = str(ev.get("id") or ek).strip()
        ename = " ".join(str(ev.get("name") or eid).split())
        if not eid:
            continue
        enemies[eid] = {
            "id": eid,
            "name": ename,
            "level": int(ev.get("level") or 0),
            "xp": int(ev.get("xp") or 0),
            "gold": int(ev.get("gold") or 0),
        }

    tp_missions: list[dict[str, object]] = []
    for mid, md in mission_details.items():
        if not isinstance(md, dict):
            continue
        tp_val = int(md.get("tp") or 0)
        if tp_val > 0:
            tp_missions.append(
                {
                    "msn_id": str(mid),
                    "name": " ".join(str(md.get("name") or mid).split()),
                    "level": int(md.get("level") or 1),
                    "tp": tp_val,
                    "xp": int(md.get("xp") or 0),
                    "gold": int(md.get("gold") or 0),
                }
            )
    tp_missions.sort(key=lambda item: (int(item["level"]), str(item["msn_id"])))

    return {
        "version": 1,
        "rows_per_page": ROWS_PER_PAGE,
        "missions": missions,
        "tp_missions": tp_missions,
        "skills": skills,
        "bloodline_skills": bloodline_skills,
        "senjutsu_skills": senjutsu_skills,
        "enemies": enemies,
    }


def _resolve_catalog_path(base_dir: Path | None) -> Path:
    root = _DEFAULT_BASE_DIR if base_dir is None else Path(base_dir)
    return (root / CATALOG_FILENAME).resolve()


def load_game_catalog(base_dir: Path | None = None) -> dict[str, Any]:
    """Load data/game_catalog.json once per base_dir and cache in memory."""
    cat_path = _resolve_catalog_path(base_dir)
    empty: dict[str, Any] = {
        "missions": [],
        "tp_missions": [],
        "skills": {},
        "bloodline_skills": {},
        "senjutsu_skills": {},
        "enemies": {},
    }
    if not cat_path.is_file():
        return empty
    cached = _CATALOG_CACHE.get(cat_path)
    if cached is not None:
        return cached
    try:
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
    except Exception:
        return empty
    if not isinstance(raw, dict):
        return empty
    data = {
        "missions": raw.get("missions") if isinstance(raw.get("missions"), list) else [],
        "tp_missions": raw.get("tp_missions") if isinstance(raw.get("tp_missions"), list) else [],
        "skills": raw.get("skills") if isinstance(raw.get("skills"), dict) else {},
        "bloodline_skills": raw.get("bloodline_skills") if isinstance(raw.get("bloodline_skills"), dict) else {},
        "senjutsu_skills": raw.get("senjutsu_skills") if isinstance(raw.get("senjutsu_skills"), dict) else {},
        "enemies": raw.get("enemies") if isinstance(raw.get("enemies"), dict) else {},
    }
    _CATALOG_CACHE[cat_path] = data
    return data


def _mission_from_dict(raw: dict[str, Any]) -> CatalogMission | None:
    msn_id = str(raw.get("msn_id") or "").strip()
    key = str(raw.get("key") or "").strip()
    name = str(raw.get("name") or "").strip()
    if not key or not name:
        return None
    raw_grade = str(raw.get("grade") or "A").strip()
    low_grade = raw_grade.lower()
    if low_grade == "special":
        grade = "Special"
    elif low_grade == "daily":
        grade = "Daily"
    else:
        grade = raw_grade.upper()
    cat = str(raw.get("category") or f"grade_{grade.lower()}").strip().lower()
    return CatalogMission(
        key=key,
        msn_id=msn_id,
        grade=grade,
        category=cat,
        page=max(1, int(raw.get("page") or 1)),
        row=max(1, min(ROWS_PER_PAGE, int(raw.get("row") or 1))),
        name=name,
        level=int(raw.get("level") or 1),
        xp=int(raw.get("xp") or 0),
        gold=int(raw.get("gold") or 0),
        builtin_mode=str(raw.get("builtin_mode") or "").strip(),
        has_forest_walk=bool(raw.get("has_forest_walk", True)),
    )


def list_catalog_missions(
    base_dir: Path | None = None,
    *,
    include_builtins: bool = False,
) -> list[CatalogMission]:
    """Return official Mission Room entries ordered Grade A -> B -> C."""
    raw_list = load_game_catalog(base_dir).get("missions") or []
    out: list[CatalogMission] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        cm = _mission_from_dict(item)
        if cm is None:
            continue
        if not include_builtins and cm.builtin_mode:
            continue
        out.append(cm)
    return out


def get_catalog_mission_by_key(base_dir: Path | None, key: str) -> CatalogMission | None:
    target = str(key or "").strip()
    if not target:
        return None
    for cm in list_catalog_missions(base_dir, include_builtins=True):
        if cm.key == target or cm.msn_id == target:
            return cm
    return None


def resolve_mission_label(
    base_dir: Path | None,
    mission_mode: str,
    fallback: str | None = None,
) -> str:
    """Resolve any built-in, catalog (`cat_*`/`msn*`), or custom (`custom_*`) key to its UI label."""
    key = str(mission_mode or "").strip()
    if not key:
        return str(fallback or "")
    try:
        from bot.config import MISSION_MODE_LABELS

        if key in MISSION_MODE_LABELS:
            return MISSION_MODE_LABELS[key]
    except Exception:
        pass
    if key.startswith(("cat_", "msn")):
        cm = get_catalog_mission_by_key(base_dir, key)
        if cm is not None:
            return cm.dropdown_label
    if key.startswith("custom_") and base_dir is not None:
        try:
            from bot.custom_missions import load_custom_missions

            for spec in load_custom_missions(base_dir):
                if spec.key == key:
                    return spec.label
        except Exception:
            pass
    return str(fallback or key)


def get_skill_info(skill_id: str | int, base_dir: Path | None = None) -> dict[str, Any] | None:
    """Return full official catalog metadata (name, cp, cooldown, damage, effect_type, etc.) for a skill ID."""
    raw = str(skill_id or "").strip()
    norm_id = raw[5:] if raw.lower().startswith("skill") else raw
    if not norm_id:
        return None
    cat = load_game_catalog(base_dir)
    for bucket in ("skills", "bloodline_skills", "senjutsu_skills"):
        entry = (cat.get(bucket) or {}).get(norm_id)
        if isinstance(entry, dict):
            return entry
    return None


def get_skill_name(skill_id: str | int, base_dir: Path | None = None) -> str:
    """Resolve Ninja Saga numeric skill ID to official English skill name (incl. Bloodline/Senjutsu)."""
    raw = str(skill_id or "").strip()
    norm_id = raw[5:] if raw.lower().startswith("skill") else raw
    entry = get_skill_info(norm_id, base_dir)
    if isinstance(entry, dict) and entry.get("name"):
        return str(entry["name"])
    return f"Skill #{norm_id}" if norm_id else "Skill"


def list_all_catalog_skill_entries(base_dir: Path | None = None) -> dict[str, list[tuple[str, str]]]:
    """Return deduplicated sorted (skill_id, name) lists for skills, bloodline talents, and senjutsu."""
    cat = load_game_catalog(base_dir)
    out: dict[str, list[tuple[str, str]]] = {}
    for out_key, bucket in (
        ("skills", "skills"),
        ("bloodline", "bloodline_skills"),
        ("senjutsu", "senjutsu_skills"),
    ):
        raw_bucket = cat.get(bucket) or {}
        seen_names: set[str] = set()
        items: list[tuple[str, str]] = []
        for sid, info in raw_bucket.items():
            if not isinstance(info, dict):
                continue
            nm = " ".join(str(info.get("name") or "").strip().split())
            if not nm:
                continue
            low = nm.lower()
            if low in seen_names:
                continue
            seen_names.add(low)
            items.append((str(sid), nm))
        items.sort(key=lambda pair: pair[1].lower())
        out[out_key] = items
    return out


def format_skill_ids_with_names(
    skill_ids: Sequence[str],
    base_dir: Path | None = None,
) -> list[str]:
    """Format equipped skill IDs as numbered '1. <Skill Name>' labels."""
    return [f"{idx}. {get_skill_name(sid, base_dir)}" for idx, sid in enumerate(skill_ids, start=1)]


def resolve_skill_name_to_slot(
    query: str,
    equipped_skill_ids: Sequence[str],
    base_dir: Path | None = None,
) -> int | None:
    """Return 1-based slot index (1..N) of first equipped skill whose name matches query."""
    q = " ".join(str(query or "").strip().lower().split())
    if not q:
        return None
    for idx, sid in enumerate(equipped_skill_ids, start=1):
        nm = " ".join(get_skill_name(sid, base_dir).lower().split())
        if q in nm:
            return idx
    return None


def resolve_talent_name_to_slot(
    query: str,
    bloodline_skill_ids: Sequence[str],
    senjutsu_skill_ids: Sequence[str] = (),
    base_dir: Path | None = None,
) -> int | None:
    """Return 1-based talent slot index (1..8) matching query across bloodline/senjutsu IDs."""
    q = " ".join(str(query or "").strip().lower().split())
    if not q:
        return None
    combined = [*bloodline_skill_ids, *senjutsu_skill_ids]
    for idx, sid in enumerate(combined[:8], start=1):
        nm = " ".join(get_skill_name(sid, base_dir).lower().split())
        if q in nm:
            return idx
    return None


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Extract Ninja Saga Mission & Skill catalog into data/game_catalog.json")
    parser.add_argument("--from-cache", default="game_data_cache", help="Folder berisi SWF data game hasil --dump-game-catalog")
    parser.add_argument("--out", default=CATALOG_FILENAME, help="Path file JSON output")
    args = parser.parse_args(argv)

    catalog = extract_game_catalog_from_swf_dir(Path(args.from_cache))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    missions = catalog["missions"]
    by_grade = {g: sum(1 for m in missions if m["grade"] == g) for g in ("A", "B", "C", "Special", "Daily", "TP")}
    print(
        f"[OK] Katalog tersimpan ke {out_path.resolve()}: "
        f"{len(missions)} misi (A={by_grade['A']}, B={by_grade['B']}, C={by_grade['C']}, "
        f"Special={by_grade['Special']}, Daily={by_grade['Daily']}, TP={by_grade['TP']}), "
        f"{len(catalog['skills'])} skill, "
        f"{len(catalog.get('bloodline_skills') or {})} bloodline, "
        f"{len(catalog.get('senjutsu_skills') or {})} senjutsu, "
        f"{len(catalog.get('enemies') or {})} musuh."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
