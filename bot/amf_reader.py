"""Pure-stdlib passive AMF0/AMF3 decoder & Ninja Saga friend/stats resolver."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import struct
import time
from typing import Any, Sequence

from bot.progress import FriendCard, _normalize_ocr_fuzzy


@dataclass(frozen=True)
class AmfFriendInfo:
    """Friend record decoded from Ninja Saga's read-only AMF network response."""

    name: str
    level: int | None
    uid: str = ""
    character_id: str = ""
    recruit_last_time: int | None = None
    alias_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class AmfPlayerStats:
    """Active character profile stats decoded from Ninja Saga AMF network response."""

    name: str = ""
    level: int | None = None
    xp: int | None = None
    gold: int | None = None
    character_id: str = ""


@dataclass(frozen=True)
class AmfHuntingBoss:
    """One Hunting House boss room entry decoded from AMF response."""

    index: int
    boss_ids: tuple[str, ...]
    rank: str
    remaining: int
    xp: int
    gold: int
    rewards: tuple[str, ...] = ()


@dataclass(frozen=True)
class AmfDailyStatus:
    """Daily activities, gift bags & remaining quotas decoded from AMF responses."""

    daily_roulette_ready: bool | None = None
    wishing_tree_ready: bool | None = None
    daily_reward_claimable: bool | None = None
    daily_stamp_available: bool | None = None
    consecutive_days: int | None = None
    pending_gift_requests: int = 0
    remain_quotas: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AmfSkillLoadout:
    """Equipped skills, presets, bloodline/senjutsu & pet stats decoded from AMF."""

    equipped_skill_ids: tuple[str, ...] = ()
    profiles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    bloodline_skill_ids: tuple[str, ...] = ()
    senjutsu_skill_ids: tuple[str, ...] = ()
    pet_name: str = ""
    pet_level: int | None = None
    pet_xp: int | None = None


@dataclass(frozen=True)
class AmfLiveSnapshot:
    """Aggregated read-only live state captured from passive CDP AMF traffic."""

    friends: list[AmfFriendInfo] = field(default_factory=list)
    player_stats: AmfPlayerStats | None = None
    hunting_bosses: list[AmfHuntingBoss] = field(default_factory=list)
    daily_status: AmfDailyStatus = field(default_factory=AmfDailyStatus)
    skill_loadout: AmfSkillLoadout = field(default_factory=AmfSkillLoadout)


class _AmfDecoder:
    """Minimal safe AMF0 + AMF3 binary stream decoder."""

    def __init__(self, data: bytes) -> None:
        self._buf = data
        self._pos = 0
        self._amf0_refs: list[Any] = []
        self._amf3_strings: list[str] = []
        self._amf3_objects: list[Any] = []
        self._amf3_traits: list[tuple[bool, bool, str, list[str]]] = []

    def remaining(self) -> int:
        return len(self._buf) - self._pos

    def read_bytes(self, n: int) -> bytes:
        if n < 0 or self._pos + n > len(self._buf):
            raise EOFError("AMF stream truncated")
        out = self._buf[self._pos : self._pos + n]
        self._pos += n
        return out

    def read_u8(self) -> int:
        val = self._buf[self._pos]
        self._pos += 1
        return val

    def read_u16(self) -> int:
        return struct.unpack("!H", self.read_bytes(2))[0]

    def read_u32(self) -> int:
        return struct.unpack("!I", self.read_bytes(4))[0]

    def read_f64(self) -> float:
        return struct.unpack("!d", self.read_bytes(8))[0]

    def read_utf8_len(self, length: int) -> str:
        if length <= 0:
            return ""
        return self.read_bytes(length).decode("utf-8", errors="replace")

    def read_u29(self) -> int:
        val = 0
        for i in range(4):
            b = self.read_u8()
            if i < 3:
                val = (val << 7) | (b & 0x7F)
                if (b & 0x80) == 0:
                    return val
            else:
                val = (val << 8) | b
                return val
        return val

    def decode_amf0(self) -> Any:
        marker = self.read_u8()
        if marker == 0x00:  # Number
            return self.read_f64()
        if marker == 0x01:  # Boolean
            return bool(self.read_u8())
        if marker == 0x02:  # String
            return self.read_utf8_len(self.read_u16())
        if marker == 0x03:  # Object
            obj: dict[str, Any] = {}
            self._amf0_refs.append(obj)
            while True:
                key = self.read_utf8_len(self.read_u16())
                if not key and self.remaining() > 0 and self._buf[self._pos] == 0x09:
                    self.read_u8()
                    break
                obj[key] = self.decode_amf0()
            return obj
        if marker in (0x05, 0x06):  # Null / Undefined
            return None
        if marker == 0x07:  # Reference
            idx = self.read_u16()
            return self._amf0_refs[idx] if 0 <= idx < len(self._amf0_refs) else None
        if marker == 0x08:  # ECMA Array
            _count = self.read_u32()
            arr_obj: dict[str, Any] = {}
            self._amf0_refs.append(arr_obj)
            while True:
                key = self.read_utf8_len(self.read_u16())
                if not key and self.remaining() > 0 and self._buf[self._pos] == 0x09:
                    self.read_u8()
                    break
                arr_obj[key] = self.decode_amf0()
            return arr_obj
        if marker == 0x0A:  # Strict Array
            count = min(self.read_u32(), 10000)
            items: list[Any] = []
            self._amf0_refs.append(items)
            for _ in range(count):
                items.append(self.decode_amf0())
            return items
        if marker == 0x0B:  # Date
            ts = self.read_f64()
            self.read_bytes(2)
            return ts
        if marker in (0x0C, 0x0F):  # Long String / XML
            return self.read_utf8_len(self.read_u32())
        if marker == 0x10:  # Typed Object
            _cls = self.read_utf8_len(self.read_u16())
            tobj: dict[str, Any] = {}
            self._amf0_refs.append(tobj)
            while True:
                key = self.read_utf8_len(self.read_u16())
                if not key and self.remaining() > 0 and self._buf[self._pos] == 0x09:
                    self.read_u8()
                    break
                tobj[key] = self.decode_amf0()
            return tobj
        if marker == 0x11:  # AVM+ (AMF3)
            return self.decode_amf3()
        return None

    def _read_amf3_str(self) -> str:
        ref = self.read_u29()
        if (ref & 1) == 0:
            idx = ref >> 1
            return self._amf3_strings[idx] if 0 <= idx < len(self._amf3_strings) else ""
        s = self.read_utf8_len(ref >> 1)
        if s:
            self._amf3_strings.append(s)
        return s

    def decode_amf3(self) -> Any:
        marker = self.read_u8()
        if marker in (0x00, 0x01):  # Undefined / Null
            return None
        if marker == 0x02:
            return False
        if marker == 0x03:
            return True
        if marker == 0x04:  # Integer (signed 29-bit)
            raw = self.read_u29()
            return raw - 0x20000000 if (raw & 0x10000000) else raw
        if marker == 0x05:  # Double
            return self.read_f64()
        if marker == 0x06:  # String
            return self._read_amf3_str()
        if marker in (0x07, 0x0B):  # XMLDoc / XML
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else None
            txt = self.read_utf8_len(ref >> 1)
            self._amf3_objects.append(txt)
            return txt
        if marker == 0x08:  # Date
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else None
            ts = self.read_f64()
            self._amf3_objects.append(ts)
            return ts
        if marker == 0x09:  # Array
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else []
            dense_len = min(ref >> 1, 10000)
            assoc: dict[str, Any] = {}
            dense: list[Any] = []
            # Register container slot first; overwrite if purely dense after parsing.
            slot = len(self._amf3_objects)
            self._amf3_objects.append(dense)
            while True:
                k = self._read_amf3_str()
                if not k:
                    break
                assoc[k] = self.decode_amf3()
            for _ in range(dense_len):
                dense.append(self.decode_amf3())
            if assoc:
                for i, v in enumerate(dense):
                    assoc[str(i)] = v
                self._amf3_objects[slot] = assoc
                return assoc
            return dense
        if marker == 0x0A:  # Object
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else {}
            if (ref & 2) == 0:
                t_idx = ref >> 2
                ext, dyn, cls_name, props = self._amf3_traits[t_idx]
            else:
                ext = bool(ref & 4)
                dyn = bool(ref & 8)
                p_count = min(ref >> 4, 2000)
                cls_name = self._read_amf3_str()
                props = [self._read_amf3_str() for _ in range(p_count)]
                self._amf3_traits.append((ext, dyn, cls_name, props))
            obj: dict[str, Any] = {}
            self._amf3_objects.append(obj)
            if ext:
                return obj
            for pname in props:
                obj[pname] = self.decode_amf3()
            if dyn:
                while True:
                    dname = self._read_amf3_str()
                    if not dname:
                        break
                    obj[dname] = self.decode_amf3()
            return obj
        if marker == 0x0C:  # ByteArray
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else b""
            raw_b = self.read_bytes(ref >> 1)
            self._amf3_objects.append(raw_b)
            return raw_b
        if marker in (0x0D, 0x0E, 0x0F, 0x10):  # Vector<int/uint/double/Object>
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else []
            count = min(ref >> 1, 10000)
            _fixed = self.read_u8()
            if marker == 0x10:
                _type_name = self._read_amf3_str()
            vec: list[Any] = []
            self._amf3_objects.append(vec)
            for _ in range(count):
                if marker in (0x0D, 0x0E):
                    vec.append(struct.unpack("!i" if marker == 0x0D else "!I", self.read_bytes(4))[0])
                elif marker == 0x0F:
                    vec.append(self.read_f64())
                else:
                    vec.append(self.decode_amf3())
            return vec
        if marker == 0x11:  # Dictionary
            ref = self.read_u29()
            if (ref & 1) == 0:
                idx = ref >> 1
                return self._amf3_objects[idx] if 0 <= idx < len(self._amf3_objects) else {}
            count = min(ref >> 1, 5000)
            _weak = self.read_u8()
            d_out: dict[str, Any] = {}
            self._amf3_objects.append(d_out)
            for _ in range(count):
                k = self.decode_amf3()
                v = self.decode_amf3()
                d_out[str(k)] = v
            return d_out
        return None


def decode_amf_messages(raw: bytes) -> list[dict[str, Any]]:
    """Decode AMF0/AMF3 envelope messages preserving each target_uri, response_uri & body."""
    if not raw or len(raw) < 4:
        return []
    dec = _AmfDecoder(raw)
    messages: list[dict[str, Any]] = []
    try:
        _version = dec.read_u16()
        header_cnt = min(dec.read_u16(), 64)
        for _ in range(header_cnt):
            _hname = dec.read_utf8_len(dec.read_u16())
            _must = dec.read_u8()
            _hlen = dec.read_u32()
            _ = dec.decode_amf0()
        msg_cnt = min(dec.read_u16(), 128)
        for _ in range(msg_cnt):
            target = dec.read_utf8_len(dec.read_u16())
            resp = dec.read_utf8_len(dec.read_u16())
            _mlen = dec.read_u32()
            body = dec.decode_amf0()
            messages.append({"target_uri": target, "response_uri": resp, "body": body})
    except Exception:
        pass
    return messages


def decode_amf_packet(raw: bytes) -> list[Any]:
    """Decode an AMF0/AMF3 response envelope into Python values cleanly."""
    if not raw or len(raw) < 4:
        return []
    dec = _AmfDecoder(raw)
    values: list[Any] = []
    try:
        _version = dec.read_u16()
        header_cnt = min(dec.read_u16(), 64)
        for _ in range(header_cnt):
            _hname = dec.read_utf8_len(dec.read_u16())
            _must = dec.read_u8()
            _hlen = dec.read_u32()
            values.append(dec.decode_amf0())
        msg_cnt = min(dec.read_u16(), 128)
        for _ in range(msg_cnt):
            _target = dec.read_utf8_len(dec.read_u16())
            _resp = dec.read_utf8_len(dec.read_u16())
            _mlen = dec.read_u32()
            values.append(dec.decode_amf0())
    except Exception:
        pass
    return values


_SCHEMA_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|cookie|session|fb_sig|signature|character_hash|character_pre_hash|hash_str|expiry_hash|\bhash\b|auth|email|access_token|\bip\b|\bkey\b|api_?key|map_?key|site_?key)",
    re.IGNORECASE,
)


def sanitize_amf_for_schema(
    value: Any,
    *,
    max_depth: int = 6,
    max_list_items: int = 6,
) -> Any:
    """Convert decoded AMF structures to JSON-safe schema samples with secrets redacted."""
    if max_depth <= 0:
        return "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        return value if len(value) <= 160 else f"{value[:157]}..."
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in list(value.items())[:80]:
            ks = str(k)
            if _SCHEMA_SENSITIVE_KEY_RE.search(ks):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = sanitize_amf_for_schema(v, max_depth=max_depth - 1, max_list_items=max_list_items)
        if len(value) > 80:
            out["_truncated_keys"] = len(value) - 80
        return out
    if isinstance(value, (list, tuple)):
        if len(value) <= 24 and all(
            x is None or isinstance(x, (bool, int, float, str)) for x in value
        ):
            return [sanitize_amf_for_schema(x, max_depth=max_depth - 1, max_list_items=max_list_items) for x in value]
        if len(value) <= max_list_items:
            return [sanitize_amf_for_schema(x, max_depth=max_depth - 1, max_list_items=max_list_items) for x in value]
        return {
            "_list_len": len(value),
            "_sample": [
                sanitize_amf_for_schema(x, max_depth=max_depth - 1, max_list_items=max_list_items)
                for x in value[:max_list_items]
            ],
        }
    return str(value)


def _to_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    s = str(val).strip().replace(",", "")
    if s.lstrip("-").isdigit():
        return int(s)
    return None


def _to_id_str(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return ""
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float) and val.is_integer():
        return str(int(round(val)))
    return str(val).strip()


def extract_amf_friends(decoded: Any) -> list[AmfFriendInfo]:
    """Recursively discover Ninja Saga friend records from decoded AMF/JSON objects."""
    found: list[AmfFriendInfo] = []
    seen_keys: set[str] = set()

    def _build_aliases(node: dict[str, Any], name_s: str) -> tuple[str, ...]:
        raw_alias = str(node.get("name") or "").strip()
        if raw_alias and raw_alias.lower() != name_s.lower():
            return (raw_alias,)
        return ()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            cname = node.get("character_name")
            clv = node.get("character_level")
            # Player self-inventory packet also has character_xp/character_gold -> distinguish from friends.
            if cname and clv is not None and "character_xp" in node and "character_gold" not in node:
                name_s = str(cname).strip()
                lv_i = _to_int_or_none(clv)
                norm = _normalize_ocr_fuzzy(name_s) or name_s.lower()
                if name_s and norm not in seen_keys:
                    seen_keys.add(norm)
                    found.append(
                        AmfFriendInfo(
                            name=name_s,
                            level=lv_i,
                            uid=_to_id_str(node.get("uid")),
                            character_id=_to_id_str(node.get("character_id")),
                            recruit_last_time=_to_int_or_none(node.get("recruit_last_time")),
                            alias_names=_build_aliases(node, name_s),
                        )
                    )
            elif cname and clv is not None and "uid" in node and "character_gold" not in node:
                name_s = str(cname).strip()
                lv_i = _to_int_or_none(clv)
                norm = _normalize_ocr_fuzzy(name_s) or name_s.lower()
                if name_s and norm not in seen_keys:
                    seen_keys.add(norm)
                    found.append(
                        AmfFriendInfo(
                            name=name_s,
                            level=lv_i,
                            uid=_to_id_str(node.get("uid")),
                            character_id=_to_id_str(node.get("character_id")),
                            recruit_last_time=_to_int_or_none(node.get("recruit_last_time")),
                            alias_names=_build_aliases(node, name_s),
                        )
                    )
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    found.sort(key=lambda item: (item.level if item.level is not None else -1), reverse=True)
    return found


def extract_amf_friend_aliases(decoded: Any) -> dict[str, str]:
    """Extract UID -> top-bar display name map from AMF friend_list packets."""
    aliases: dict[str, str] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            fl = node.get("friend_list")
            if isinstance(fl, list):
                for item in fl:
                    if isinstance(item, dict):
                        fid = _to_id_str(item.get("id"))
                        fname = str(item.get("name") or "").strip()
                        if fid and fname:
                            aliases[fid] = fname
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    return aliases


def extract_amf_player_stats(decoded: Any) -> AmfPlayerStats | None:
    """Recursively discover active player's stats (level, XP, gold) from decoded AMF."""
    best: AmfPlayerStats | None = None

    def _walk(node: Any) -> None:
        nonlocal best
        if best is not None:
            return
        if isinstance(node, dict):
            if (
                node.get("character_name")
                and node.get("character_level") is not None
                and node.get("character_xp") is not None
                and node.get("character_gold") is not None
            ):
                best = AmfPlayerStats(
                    name=str(node.get("character_name") or "").strip(),
                    level=_to_int_or_none(node.get("character_level")),
                    xp=_to_int_or_none(node.get("character_xp")),
                    gold=_to_int_or_none(node.get("character_gold")),
                    character_id=_to_id_str(node.get("character_id")),
                )
                return
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    return best


def parse_amf_network_payload(raw_bytes: bytes) -> tuple[list[AmfFriendInfo], AmfPlayerStats | None]:
    """Decode raw AMF (or JSON) response bytes and extract (friends, player_stats)."""
    full = parse_amf_full_payload(raw_bytes)
    return full["friends"], full["player_stats"]


def extract_amf_hunting_bosses(decoded: Any) -> list[AmfHuntingBoss]:
    """Extract Hunting House boss list with remaining attempts from decoded AMF."""
    bosses: list[AmfHuntingBoss] = []

    def _walk(node: Any) -> None:
        nonlocal bosses
        if bosses:
            return
        if isinstance(node, dict):
            room = node.get("room")
            if isinstance(room, list) and room and isinstance(room[0], dict) and "boss" in room[0]:
                out: list[AmfHuntingBoss] = []
                for idx, entry in enumerate(room, start=1):
                    if not isinstance(entry, dict):
                        continue
                    raw_boss = entry.get("boss") or []
                    b_ids = tuple(str(x).strip() for x in raw_boss if str(x).strip()) if isinstance(raw_boss, (list, tuple)) else ()
                    raw_rew = entry.get("rewards") or []
                    rews = tuple(str(x).strip() for x in raw_rew if str(x).strip()) if isinstance(raw_rew, (list, tuple)) else ()
                    rem = _to_int_or_none(entry.get("time"))
                    out.append(
                        AmfHuntingBoss(
                            index=idx,
                            boss_ids=b_ids,
                            rank=str(entry.get("rank") or "").strip(),
                            remaining=max(0, rem if rem is not None else 0),
                            xp=max(0, _to_int_or_none(entry.get("xp")) or 0),
                            gold=max(0, _to_int_or_none(entry.get("gold")) or 0),
                            rewards=rews,
                        )
                    )
                if out:
                    bosses = out
                    return
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    return bosses


def extract_amf_daily_status(decoded: Any) -> AmfDailyStatus | None:
    """Extract Daily Roulette, Wishing Tree, Daily Reward & Gift Bag quotas from AMF."""
    roulette: bool | None = None
    wishing: bool | None = None
    daily_rew: bool | None = None
    stamp: bool | None = None
    consec: int | None = None
    gift_cnt = 0
    quotas: dict[str, int] = {}
    found_any = False

    def _walk(node: Any) -> None:
        nonlocal roulette, wishing, daily_rew, stamp, consec, gift_cnt, found_any
        if isinstance(node, dict):
            if "dailyRoulette_remainTime" in node:
                t = _to_int_or_none(node.get("dailyRoulette_remainTime"))
                if t is not None:
                    roulette = t <= 0
                    found_any = True
            if "wishing_tree_time" in node:
                t = _to_int_or_none(node.get("wishing_tree_time"))
                if t is not None:
                    wishing = t <= 0
                    found_any = True
            if isinstance(node.get("DailyReward"), dict):
                dr = node["DailyReward"]
                if "allow_to_claim" in dr:
                    daily_rew = bool(dr.get("allow_to_claim"))
                    found_any = True
            if "daily_stamp_available" in node:
                stamp = bool(node.get("daily_stamp_available"))
                found_any = True
            if "consecutive_days" in node:
                cd = _to_int_or_none(node.get("consecutive_days"))
                if cd is not None:
                    consec = cd
                    found_any = True
            if isinstance(node.get("requests"), list) and "remain" in node:
                gift_cnt = max(gift_cnt, len(node["requests"]))
                found_any = True
            if isinstance(node.get("remain"), dict):
                for rk, rv in node["remain"].items():
                    iv = _to_int_or_none(rv)
                    if iv is not None:
                        quotas[str(rk)] = iv
                        found_any = True
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    if not found_any:
        return None
    return AmfDailyStatus(
        daily_roulette_ready=roulette,
        wishing_tree_ready=wishing,
        daily_reward_claimable=daily_rew,
        daily_stamp_available=stamp,
        consecutive_days=consec,
        pending_gift_requests=gift_cnt,
        remain_quotas=quotas,
    )


def _parse_id_list_str(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, (list, tuple)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    if isinstance(raw, str):
        return tuple(part.strip() for part in raw.split(",") if part.strip())
    return ()


def extract_amf_skill_loadout(decoded: Any) -> AmfSkillLoadout | None:
    """Extract equipped skill IDs, preset profiles, bloodline/senjutsu & active pet from AMF."""
    equipped: tuple[str, ...] = ()
    profiles: dict[str, tuple[str, ...]] = {}
    bloodline: list[str] = []
    senjutsu: list[str] = []
    pet_name = ""
    pet_level: int | None = None
    pet_xp: int | None = None
    found_any = False

    def _walk(node: Any) -> None:
        nonlocal equipped, pet_name, pet_level, pet_xp, found_any
        if isinstance(node, dict):
            if isinstance(node.get("profiles"), dict):
                for pk, pv in node["profiles"].items():
                    ids = _parse_id_list_str(pv)
                    if ids:
                        profiles[str(pk)] = ids
                        found_any = True
            for sk_key in ("character_equipped_skills", "equipped_skill"):
                if sk_key in node and node.get(sk_key):
                    ids = _parse_id_list_str(node.get(sk_key))
                    if ids:
                        equipped = ids
                        found_any = True
            if isinstance(node.get("bloodline"), list):
                for entry in node["bloodline"]:
                    if isinstance(entry, dict) and entry.get("skill_id") is not None:
                        sid = str(_to_int_or_none(entry["skill_id"]) or entry["skill_id"])
                        if sid and sid not in bloodline:
                            bloodline.append(sid)
                            found_any = True
            if isinstance(node.get("senjutsu"), list):
                for entry in node["senjutsu"]:
                    if isinstance(entry, dict) and entry.get("skill_id") is not None:
                        sid = str(_to_int_or_none(entry["skill_id"]) or entry["skill_id"])
                        if sid and sid not in senjutsu:
                            senjutsu.append(sid)
                            found_any = True
            if isinstance(node.get("player_pet"), list) and node["player_pet"]:
                best_lv = -1
                for p in node["player_pet"]:
                    if not isinstance(p, dict):
                        continue
                    plv = _to_int_or_none(p.get("level")) or 0
                    is_eq = bool(p.get("equipped"))
                    score_lv = plv + (1000 if is_eq else 0)
                    if score_lv > best_lv:
                        best_lv = score_lv
                        pet_name = str(p.get("name") or "").strip()
                        pet_level = plv
                        pet_xp = _to_int_or_none(p.get("xp"))
                        found_any = True
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    if not found_any:
        return None
    return AmfSkillLoadout(
        equipped_skill_ids=equipped,
        profiles=profiles,
        bloodline_skill_ids=tuple(bloodline),
        senjutsu_skill_ids=tuple(senjutsu),
        pet_name=pet_name,
        pet_level=pet_level,
        pet_xp=pet_xp,
    )


def extract_amf_inventory_update(decoded: Any) -> dict[str, int] | None:
    """Extract incremental live XP / Pet XP / Gold from AMF update_inventory packet."""
    best: dict[str, int] | None = None

    def _walk(node: Any) -> None:
        nonlocal best
        if best is not None:
            return
        if isinstance(node, dict):
            inv = node.get("update_inventory")
            if isinstance(inv, dict) and ("xp" in inv or "gold" in inv):
                res: dict[str, int] = {}
                for k in ("xp", "pet_xp", "gold"):
                    iv = _to_int_or_none(inv.get(k))
                    if iv is not None:
                        res[k] = iv
                if res:
                    best = res
                    return
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(decoded)
    return best


def parse_amf_full_payload(raw_bytes: bytes) -> dict[str, Any]:
    """Decode raw AMF/JSON response and extract all live Ninja Saga state buckets."""
    empty: dict[str, Any] = {
        "friends": [],
        "friend_aliases": {},
        "player_stats": None,
        "hunting_bosses": [],
        "daily_status": None,
        "skill_loadout": None,
        "inventory_update": None,
    }
    if not raw_bytes:
        return empty
    stripped = raw_bytes.lstrip()
    if stripped.startswith((b"{", b"[")):
        try:
            decoded: Any = json.loads(stripped.decode("utf-8", errors="replace"))
        except Exception:
            decoded = None
    else:
        decoded = decode_amf_packet(raw_bytes)
    if not decoded:
        return empty
    return {
        "friends": extract_amf_friends(decoded),
        "friend_aliases": extract_amf_friend_aliases(decoded),
        "player_stats": extract_amf_player_stats(decoded),
        "hunting_bosses": extract_amf_hunting_bosses(decoded),
        "daily_status": extract_amf_daily_status(decoded),
        "skill_loadout": extract_amf_skill_loadout(decoded),
        "inventory_update": extract_amf_inventory_update(decoded),
    }


def is_friend_on_recruit_cooldown(
    friend: AmfFriendInfo,
    *,
    now_ts: float | None = None,
    cooldown_seconds: int = 86400,
) -> bool:
    """Return True if AMF recruit_last_time indicates this friend is still on recruit cooldown."""
    ts = friend.recruit_last_time
    if ts is None or ts < 1_000_000_000:
        return False
    cur = time.time() if now_ts is None else float(now_ts)
    elapsed = cur - float(ts)
    return 0.0 <= elapsed < float(cooldown_seconds)


def format_daily_and_amf_report(snap: AmfLiveSnapshot) -> str:
    """Format live AMF stats, daily readiness, Hunting House quotas, and skill presets."""
    lines: list[str] = []
    if snap.player_stats is not None:
        ps = snap.player_stats
        lv_s = f"Lv {ps.level}" if ps.level is not None else "Lv?"
        xp_s = f"{ps.xp:,}" if ps.xp is not None else "-"
        g_s = f"{ps.gold:,}" if ps.gold is not None else "-"
        lines.append(f"🥷 **Karakter (AMF):** `{ps.name or '-'}` ({lv_s}) | XP: `{xp_s}` | Gold: `{g_s}`")
    else:
        lines.append("🥷 **Karakter (AMF):** Menunggu data paket profil (coba refresh/buka menu game).")

    ds = snap.daily_status
    daily_bits: list[str] = []
    if ds.daily_roulette_ready is not None:
        daily_bits.append(f"🎰 Roulette: {'✅ Siap!' if ds.daily_roulette_ready else '⏳ Cooldown'}")
    if ds.wishing_tree_ready is not None:
        daily_bits.append(f"🌳 Wishing Tree: {'✅ Siap!' if ds.wishing_tree_ready else '⏳ Cooldown'}")
    if ds.daily_reward_claimable is not None:
        day_s = f" (Hari {ds.consecutive_days})" if ds.consecutive_days is not None else ""
        daily_bits.append(f"🎁 Daily Reward{day_s}: {'✅ Klaim!' if ds.daily_reward_claimable else '✔️ Sudah'}")
    if ds.daily_stamp_available is not None:
        daily_bits.append(f"📌 Stamp: {'✅ Ada' if ds.daily_stamp_available else '✔️ Selesai'}")
    if ds.pending_gift_requests > 0:
        daily_bits.append(f"🎒 Gift Bag Masuk: **{ds.pending_gift_requests}x**")
    if ds.remain_quotas:
        bh = ds.remain_quotas.get("battle_heart")
        bg = ds.remain_quotas.get("daily_gift_bag")
        q_parts: list[str] = []
        if bh is not None:
            q_parts.append(f"Heart={bh}")
        if bg is not None:
            q_parts.append(f"Bag={bg}")
        if q_parts:
            daily_bits.append("🎟️ Kuota: " + ", ".join(q_parts))
    if daily_bits:
        lines.append("\n**Radar Daily:**\n" + "\n".join(f"• {b}" for b in daily_bits))

    if snap.hunting_bosses:
        avail = [b for b in snap.hunting_bosses if b.remaining > 0]
        total_rem = sum(b.remaining for b in snap.hunting_bosses)
        summary = ", ".join(
            f"#{b.index}({b.rank}):{b.remaining}x" for b in snap.hunting_bosses[:10]
        )
        lines.append(
            f"\n🏹 **Hunting House:** {len(avail)}/{len(snap.hunting_bosses)} boss aktif (Total sisa `{total_rem}x`)\n`{summary}`"
        )

    sl = snap.skill_loadout
    sk_lines: list[str] = []
    if sl.equipped_skill_ids:
        try:
            from bot.game_catalog import format_skill_ids_with_names

            named_skills = format_skill_ids_with_names(sl.equipped_skill_ids)
            sk_lines.append("Equipped:\n  " + "\n  ".join(named_skills))
        except Exception:
            sk_lines.append(f"Equipped: `{','.join(sl.equipped_skill_ids)}`")
    if sl.profiles:
        prof_s = " | ".join(f"{k}=`{','.join(v[:4])}...`" for k, v in list(sl.profiles.items())[:3])
        sk_lines.append(f"Preset: {prof_s}")
    if sl.pet_name:
        plv = f"Lv {sl.pet_level}" if sl.pet_level is not None else ""
        pxp = f" | XP {sl.pet_xp:,}" if sl.pet_xp is not None else ""
        sk_lines.append(f"Pet: **{sl.pet_name}** ({plv}{pxp})")
    if sk_lines:
        lines.append("\n**Skill & Pet (AMF):**\n" + "\n".join(f"• {s}" for s in sk_lines))

    if snap.friends:
        cd_cnt = sum(1 for f in snap.friends if is_friend_on_recruit_cooldown(f))
        lines.append(f"\n👥 **Teman AMF:** {len(snap.friends)} terdeteksi ({cd_cnt} sedang cooldown recruit)")

    return "\n".join(lines)


def resolve_friend_cards_with_amf(
    cards: Sequence[FriendCard],
    amf_friends: Sequence[AmfFriendInfo],
) -> list[FriendCard]:
    """Upgrade OCR-read/placeholder friend cards with exact names & levels from AMF."""
    if not cards or not amf_friends:
        return list(cards)

    def _amf_key(af: AmfFriendInfo) -> str:
        norm = _normalize_ocr_fuzzy(af.name) or af.name.strip().lower()
        return af.uid or af.character_id or f"{norm}:{af.level}"

    by_norm: dict[str, list[AmfFriendInfo]] = {}
    for af in amf_friends:
        all_names = (af.name,) + tuple(af.alias_names)
        for nm in all_names:
            nk = _normalize_ocr_fuzzy(nm) or nm.strip().lower()
            if nk:
                bucket = by_norm.setdefault(nk, [])
                if af not in bucket:
                    bucket.append(af)

    used_keys: set[str] = set()
    resolved: list[FriendCard | None] = [None] * len(cards)

    # Pass 1: exact / fuzzy name & alias matches keep priority and claim their AMF entry.
    for idx, card in enumerate(cards):
        if card.name.startswith("Teman #"):
            continue
        cnorm = _normalize_ocr_fuzzy(card.name) or card.name.strip().lower()
        match_af: AmfFriendInfo | None = None
        if cnorm in by_norm:
            for cand in by_norm[cnorm]:
                if card.level is None or cand.level is None or cand.level == card.level:
                    match_af = cand
                    break
            if match_af is None:
                match_af = by_norm[cnorm][0]
        if match_af is not None:
            used_keys.add(_amf_key(match_af))
            resolved[idx] = FriendCard(
                name=match_af.name,
                level=match_af.level if match_af.level is not None else card.level,
                recruit_box=card.recruit_box,
            )
        else:
            resolved[idx] = card

    # Pass 2: unresolved / 'Teman #X' cards match remaining AMF friends with the same level.
    remaining_by_lv: dict[int, list[AmfFriendInfo]] = {}
    for af in amf_friends:
        if _amf_key(af) in used_keys:
            continue
        if af.level is not None:
            remaining_by_lv.setdefault(af.level, []).append(af)

    for idx, card in enumerate(cards):
        if resolved[idx] is not None:
            continue
        if card.level is not None and remaining_by_lv.get(card.level):
            picked = remaining_by_lv[card.level].pop(0)
            used_keys.add(_amf_key(picked))
            resolved[idx] = FriendCard(
                name=picked.name,
                level=picked.level,
                recruit_box=card.recruit_box,
            )

    # Pass 3: positional neighbor-bounded / closest-level fallback for any remaining unresolved card.
    for idx, card in enumerate(cards):
        if resolved[idx] is not None:
            continue
        unused = sorted(
            (af for af in amf_friends if _amf_key(af) not in used_keys),
            key=lambda af: (af.level if af.level is not None else 999, af.name.lower()),
        )
        picked: AmfFriendInfo | None = None
        if unused:
            lo_lv = max(
                (c.level for i, c in enumerate(resolved) if i < idx and c is not None and c.level is not None),
                default=0,
            )
            hi_lv = min(
                (c.level for i, c in enumerate(resolved) if i > idx and c is not None and c.level is not None),
                default=999,
            )
            in_bounds = [af for af in unused if af.level is not None and lo_lv <= af.level <= hi_lv]
            if in_bounds:
                if card.level is not None:
                    picked = min(in_bounds, key=lambda af: abs((af.level or 0) - card.level))
                else:
                    picked = in_bounds[0]
            elif card.level is not None:
                with_lv = [af for af in unused if af.level is not None]
                if with_lv:
                    cand = min(with_lv, key=lambda af: abs((af.level or 0) - card.level))
                    if cand.level is not None and abs(cand.level - card.level) <= 10:
                        picked = cand
            elif len(unused) == 1:
                picked = unused[0]

        if picked is not None:
            used_keys.add(_amf_key(picked))
            resolved[idx] = FriendCard(
                name=picked.name,
                level=picked.level if picked.level is not None else card.level,
                recruit_box=card.recruit_box,
            )
        else:
            resolved[idx] = card

    return [c for c in resolved if c is not None]
