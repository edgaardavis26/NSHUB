"""Natural-language Markdown (.md) combat script parser, preset manager, and turn evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Iterable, Sequence

from bot.combat_slots import BattleHudSnapshot, CombatDecision, SlotState
from bot.config import BASIC_SLOT_IDS, TALENT_SLOT_IDS


@dataclass(frozen=True)
class CombatCondition:
    """Optional battle/turn conditions attached to one natural-language rule."""

    turn_exact: int | None = None
    turn_min: int | None = None
    turn_max: int | None = None
    turn_every: int | None = None
    turn_parity: str | None = None  # "odd" | "even"
    cp_below: float | None = None
    cp_above: float | None = None
    hp_below: float | None = None
    hp_above: float | None = None
    sp_below: float | None = None
    sp_above: float | None = None
    enemy_hp_below: float | None = None
    enemy_hp_above: float | None = None
    when_restriction: bool = False
    enemy: str | None = None
    battles: tuple[int, ...] = ()
    fallback_rank: int = 1  # 0=conditional, 1=general/sisanya, 2=cooldown/last-resort

    @property
    def has_explicit_condition(self) -> bool:
        return any(
            (
                self.turn_exact is not None,
                self.turn_min is not None,
                self.turn_max is not None,
                self.turn_every is not None,
                self.turn_parity is not None,
                self.cp_below is not None,
                self.cp_above is not None,
                self.hp_below is not None,
                self.hp_above is not None,
                self.sp_below is not None,
                self.sp_above is not None,
                self.enemy_hp_below is not None,
                self.enemy_hp_above is not None,
                self.when_restriction,
                self.enemy is not None,
                bool(self.battles),
            )
        )


@dataclass(frozen=True)
class CombatRule:
    """Single parsed combat instruction with condition + ordered target actions."""

    raw_line: str
    condition: CombatCondition
    actions: tuple[str, ...]
    random_order: bool = False


@dataclass(frozen=True)
class ParsedCombatScript:
    """Full parsed result of a user's Markdown combat preset file."""

    name: str
    title: str
    raw_text: str
    rules: tuple[CombatRule, ...]
    excluded_actions: frozenset[str] = frozenset()
    allow_charge: bool = True
    warnings: tuple[str, ...] = ()


DEFAULT_COMBAT_SCRIPT_TEXTS: dict[str, str] = {
    "default.md": """# Preset Default (Cepat & Hemat)
# Tulis instruksi dengan bahasa Indonesia atau Inggris bebas:
- Jika CP di bawah 20%, charge dulu
- Jika kena restriction, attack biasa
- Pakai semua talent dulu, lalu slot 1-8 secara berurutan
- Kalau semua cooldown, attack biasa
""",
    "boss_burst.md": """# Boss Burst (Talent + Urutan Jutsu Kuat)
- Turn 1 pakai slot 8, lalu slot 4
- Jika CP di bawah 25%, charge dulu
- Sisanya pakai semua talent lalu slot 1-8
- Kalau semua cooldown, attack biasa
""",
    "hemat_cp.md": """# Hemat CP (Basic Attack + Talent Saja)
- Jika darah di bawah 30%, pakai semua talent lalu charge
- Turn ganjil pakai slot 1-8
- Sisanya attack biasa
- Jangan pakai charge kecuali CP di bawah 15%
""",
    "Level 60 Ala Edgar.md": """# Level 60 Ala Edgar
# Misi Grade A (Lv 60) - Fierce Cats Gone Wild

- Jangan pakai charge
- Jika kena restriction, attack biasa

## Lawan Fierce Evil Cat (Singa Biru)
- Gunakan slot 6, lalu slot 1, lalu slot 2, lalu slot 3

## Lawan Fierce Cat (Singa Merah)
- Gunakan slot 6, lalu slot 4, lalu slot 1, lalu slot 2, lalu slot 3

## Fallback
- Kalau semua cooldown, attack biasa
""",
    "Level 70 ala Edgar.md": """# Level 70 ala Edgar
# Misi Grade A (Lv 70) - Save the temple!

- Jangan pakai charge
- Jika kena restriction, attack biasa

## Combat 1 dan 2
- Gunakan slot 6, lalu slot 7, lalu slot 8

## Combat 3
- Gunakan slot 1, lalu slot 2, lalu slot 3, lalu slot 4, lalu slot 5

## Fallback
- Kalau semua cooldown, attack biasa
""",
    "Level 80 ala Edgar.md": """# Level 80 ala Edgar
# Misi Grade A (Lv 78) - The Legendary Weapon (ROI Farming Cepat)

- Jangan pakai charge
- Jika kena restriction, attack biasa

## Combat 1 dan 2
- Attack biasa

## Combat 3 - Lawan Toxic Village Jounin
- Gunakan "Hell Fire", lalu "Extreme Starfire", lalu "Flame Ghost"
- Sisanya pakai semua slot secara acak

## Combat 3
- Sisanya attack biasa

## Fallback
- Kalau semua cooldown, attack biasa
""",
    "Senior Tutor Sage Burst.md": """# Senior Tutor Sage Burst (Lv 80+ SP & Senjutsu)
# Aktifkan Sage Mode otomatis saat SP penuh di Combat 3, sisanya hemat CP

- Jangan pakai charge
- Jika kena restriction, attack biasa

## Combat 1 dan 2
- Attack biasa

## Combat 3
- Jika SP penuh, pakai sage mode lalu senjutsu 1-4
- Gunakan slot 1-4 secara berurutan
- Sisanya pakai slot 5-8

## Fallback
- Kalau semua cooldown, attack biasa
""",
}

ENEMY_LABELS: dict[str, str] = {
    "fierce_evil_cat": "Fierce Evil Cat",
    "fierce_cat": "Fierce Cat",
    "assassin_leader": "Assassin Leader",
    "ninja_assassin": "Ninja Assassin",
    "toxic_village_jounin": "Toxic Village Jounin",
    "toxic_village_chunin": "Toxic Village Chunin",
    "toxic_village_genin": "Toxic Village Genin",
}

# Ordered longest/most-specific first so 'Fierce Evil Cat' is always checked before 'Fierce Cat'.
ENEMY_ALIASES: tuple[tuple[str, str], ...] = (
    ("fierce_evil_cat", r"\b(?:fierce\s+evil\s+cat|singa\s+biru|kucing\s+biru)\b"),
    ("fierce_cat", r"\b(?:fierce\s+cat|singa\s+merah|singa\s+oranye|singa\s+orange|kucing\s+merah|kucing\s+oranye)\b"),
    ("assassin_leader", r"\bassassin\s+leader\b"),
    ("ninja_assassin", r"\bninja\s+assassin\b"),
    ("toxic_village_jounin", r"\b(?:toxic\s+village\s+jounin|toxic\s+jounin|jounin)\b"),
    ("toxic_village_chunin", r"\b(?:toxic\s+village\s+chunin|toxic\s+chunin)\b"),
    ("toxic_village_genin", r"\b(?:toxic\s+village\s+genin|toxic\s+genin)\b"),
)

_ENEMY_LEAD_PREFIX_RE = re.compile(
    r"\b(?:untuk|jika\s+musuh|kalau\s+musuh|bila\s+musuh|saat\s+lawan|saat\s+melawan|"
    r"melawan|lawan|musuh|vs\.?|enemy|lv\.?\s*60)\s+",
    re.IGNORECASE,
)


def _detect_enemy_key(text: str) -> tuple[str | None, str]:
    """Detect a known enemy condition in text and strip enemy keywords from remaining clause."""
    work = text or ""
    matched_key: str | None = None
    for key, pat in ENEMY_ALIASES:
        if re.search(pat, work, flags=re.IGNORECASE):
            matched_key = key
            work = re.sub(pat, " ", work, flags=re.IGNORECASE)
            break
    if matched_key is None:
        return None, work
    # Also remove secondary alias tokens in parentheses like "(Singa Biru)" or "(Singa Merah)".
    for _, pat in ENEMY_ALIASES:
        work = re.sub(pat, " ", work, flags=re.IGNORECASE)
    work = _ENEMY_LEAD_PREFIX_RE.sub(" ", work)
    work = re.sub(r"\(\s*\)", " ", work)
    return matched_key, work


_COMMA_CLAUSE_SPLIT_RE = re.compile(
    r",\s*(?=(?:jika|kalau|bila|saat|ketika|apabila|turn|giliran|ronde|"
    r"awal\s+battle|sisanya|selebihnya|terakhir|default|selanjutnya|"
    r"jangan|tanpa|hindari|skip|dilarang|if|when|else|otherwise)\b)",
    re.IGNORECASE,
)

_ACTION_TOKEN_RE = re.compile(
    r"(?:"
    r"(?:(?:pakai|gunakan|use)\s+)?(?:all\s+)?slots?\s*([1-8])\s*(?:-|–|s/?d\.?|sampai|hingga|to)\s*([1-8])\b"
    r"|semua\s+(?:slot|jutsu)(?:\s+(?:dasar|basic))?"
    r"|kanan\s+ke\s+kiri"
    r"|(?:semua\s+talent|talent\s*(?:1\s*(?:-|–|sampai|hingga|s/?d\.?|to)\s*[38]|mana\s*saja|bebas|apa\s*saja|tersedia|apapun)|(?:pakai|gunakan)\s+talent(?!\s*[1-8]\b))"
    r"|(?:semua\s+skill|\bauto(?:\s*skill)?\b)"
    r"|\b(?:sage\s*mode|senjutsu(?:\s*(?:1\s*(?:-|–|s/?d\.?|sampai|hingga|to)\s*4|semua|apa\s*saja))?)\b(?!\s*[1-4]\b)"
    r"|\bsenjutsu\s*([1-4])\b"
    r"|\bhell\s*fire(?:\s*(?:iii|3))?\b"
    r"|\b(?:talent|tl|t)\s*([1-8])\b"
    r"|\b(?:slot|jutsu|skill|s|b)\s*([1-8])\b"
    r"|\b(?:charge|isi\s*(?:cp|mana)|cas|recharge)\b"
    r"|\b(?:attack(?:\s*biasa)?|basic\s*attack|normal\s*attack|serang(?:an)?\s*biasa|pukul\s*biasa|hit\s*biasa)\b"
    r")",
    re.IGNORECASE,
)

_NEG_CLAUSE_RE = re.compile(
    r"\b(?:jangan(?:\s+pernah)?(?:\s+pakai|\s+gunakan)?|tidak\s+usah(?:\s+pakai|\s+gunakan)?|"
    r"tanpa|hindari|skip|kecuali\s+tidak|do\s+not\s+use|don't\s+use|never\s+use|no)\s+"
    r"([^,.;\n]+)",
    re.IGNORECASE,
)

_EXCEPT_IF_RE = re.compile(
    r"\bkecuali\s+(?:(?:jika|kalau|bila|saat)\s+)?(.+)$",
    re.IGNORECASE,
)


def _clamp_ratio_pct(val: str) -> float:
    num = float(val.replace(",", "."))
    return max(0.01, min(0.99, num / 100.0))


def _normalize_single_match_token(m: re.Match[str], random_hint: bool) -> str:
    full = m.group(0).lower()
    if m.group(1) and m.group(2):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo == 1 and hi == 8:
            return "B_ANY" if random_hint else "B_ALL_LR"
        if lo == 8 and hi == 1:
            return "B_ANY" if random_hint else "B_ALL_RL"
        if lo <= hi:
            return f"B_RANGE:{lo}:{hi}:ANY" if random_hint else f"B_RANGE:{lo}:{hi}:LR"
        return f"B_RANGE:{hi}:{lo}:ANY" if random_hint else f"B_RANGE:{hi}:{lo}:RL"
    if m.group(3):
        return f"SENJUTSU_{m.group(3)}"
    if m.group(4):
        return f"T{m.group(4)}"
    if m.group(5):
        return f"B{m.group(5)}"
    if "sage" in full or "senjutsu" in full:
        return "SENJUTSU_ANY"
    if re.search(r"hell\s*fire", full):
        return "B4"
    if "kanan ke kiri" in full:
        return "B_ALL_RL"
    if "semua talent" in full or "talent" in full:
        return "T_ANY"
    if "semua skill" in full or full.strip().startswith("auto"):
        return "AUTO"
    if "semua slot" in full or "semua jutsu" in full:
        return "B_ANY" if random_hint else "B_ALL_LR"
    if any(k in full for k in ("charge", "isi cp", "isi mana", "cas", "recharge")):
        return "charge"
    return "attack"


def _extract_tokens(text: str, *, random_hint: bool = False) -> tuple[str, ...]:
    tokens: list[str] = []
    work = text

    def _collect_quoted(m: re.Match[str]) -> str:
        q = m.group(1).strip()
        if q:
            tok = f"SKILL_NAME:{q}"
            if tok not in tokens:
                tokens.append(tok)
        return " "

    work = re.sub(r'"([^"]{2,60})"', _collect_quoted, work)
    for m in _ACTION_TOKEN_RE.finditer(work):
        tok = _normalize_single_match_token(m, random_hint)
        if tok not in tokens:
            tokens.append(tok)
    return tuple(tokens)


def _strip_markdown_syntax(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    return s.strip()


_BATTLE_NUM_CLAUSE_RE = re.compile(
    r"\b(?:(?:pada|di|untuk|saat|ketika|jika|kalau|bila)\s+)?"
    r"(?:combat|battle|pertarungan|gelombang|wave|babak)\s*(?:ke[-\s]*)?"
    r"(\d+(?:\s*(?:(?:-|–|s/?d\.?|sampai|hingga|to|dan|&|,|\+)\s*(?:ke[-\s]*)?\d+))*)\b",
    re.IGNORECASE,
)


def _detect_battle_numbers(text: str) -> tuple[tuple[int, ...], str]:
    """Detect combat/wave numbers such as 'Combat 1 dan 2', 'Combat ke-3', 'Battle 1-2' and strip them."""
    work = text or ""
    found: set[int] = set()

    def _collect(m: re.Match[str]) -> str:
        spec = m.group(1) or ""
        # Expand ranges like "1-2" or "1 sampai 3" first
        for rm in re.finditer(r"(\d+)\s*(?:-|–|s/?d\.?|sampai|hingga|to)\s*(\d+)", spec, flags=re.IGNORECASE):
            lo, hi = int(rm.group(1)), int(rm.group(2))
            if lo > hi:
                lo, hi = hi, lo
            for n in range(max(1, lo), min(9, hi) + 1):
                found.add(n)
        spec_no_range = re.sub(r"\d+\s*(?:-|–|s/?d\.?|sampai|hingga|to)\s*\d+", " ", spec, flags=re.IGNORECASE)
        for dm in re.finditer(r"\d+", spec_no_range):
            n = int(dm.group(0))
            if 1 <= n <= 9:
                found.add(n)
        return " "

    work = _BATTLE_NUM_CLAUSE_RE.sub(_collect, work)
    return tuple(sorted(found)), work


def _parse_condition_and_strip(
    clause: str,
    *,
    default_enemy: str | None = None,
    default_battles: tuple[int, ...] = (),
) -> tuple[CombatCondition, str]:
    enemy_key, work = _detect_enemy_key(clause)
    if enemy_key is None:
        enemy_key = default_enemy
    inline_battles, work = _detect_battle_numbers(work)
    battles = inline_battles if inline_battles else tuple(default_battles)
    turn_exact: int | None = None
    turn_min: int | None = None
    turn_max: int | None = None
    turn_every: int | None = None
    turn_parity: str | None = None
    cp_below: float | None = None
    cp_above: float | None = None
    hp_below: float | None = None
    hp_above: float | None = None
    sp_below: float | None = None
    sp_above: float | None = None
    enemy_hp_below: float | None = None
    enemy_hp_above: float | None = None
    when_restriction = False
    is_cooldown_fallback = False
    is_general_fallback = False

    def _sub_pattern(pattern: str, handler) -> None:
        nonlocal work
        work = re.sub(pattern, handler, work, flags=re.IGNORECASE)

    # Turn range: "turn 1-3" or "giliran 2 sampai 4"
    def _on_turn_range(m: re.Match[str]) -> str:
        nonlocal turn_min, turn_max
        a, b = int(m.group(1)), int(m.group(2))
        turn_min, turn_max = min(a, b), max(a, b)
        return " "

    _sub_pattern(r"\b(?:turn|giliran|ronde)\s*(\d+)\s*(?:-|–|s/?d\.?|sampai|hingga|to)\s*(\d+)\b", _on_turn_range)

    # Every N turns: "setiap 3 turn" / "tiap 2 giliran" / "every 3 turns"
    def _on_turn_every(m: re.Match[str]) -> str:
        nonlocal turn_every
        turn_every = max(1, int(m.group(1)))
        return " "

    _sub_pattern(r"\b(?:setiap|tiap|every)\s*(\d+)\s*(?:turn|giliran|ronde)s?\b", _on_turn_every)

    # Turn >= N / "mulai turn 2" / "setelah turn 1"
    def _on_turn_min(m: re.Match[str]) -> str:
        nonlocal turn_min
        num = int(m.group(2))
        op = (m.group(1) or "").lower()
        turn_min = num + 1 if any(k in op for k in ("setelah", "after", "lewat")) else num
        return " "

    _sub_pattern(r"\b(mulai|dari|setelah|after)\s+(?:turn|giliran|ronde)\s*(?:ke[-\s]*)?(\d+)\b", _on_turn_min)

    def _on_turn_ge(m: re.Match[str]) -> str:
        nonlocal turn_min
        turn_min = max(1, int(m.group(1)))
        return " "

    _sub_pattern(r"\b(?:turn|giliran|ronde)\s*>=\s*(\d+)\b", _on_turn_ge)

    # Parity: turn ganjil / genap
    def _on_parity(m: re.Match[str]) -> str:
        nonlocal turn_parity
        w = m.group(1).lower()
        turn_parity = "odd" if w in ("ganjil", "odd") else "even"
        return " "

    _sub_pattern(r"\b(?:turn|giliran|ronde)\s+(ganjil|genap|odd|even)\b", _on_parity)

    # "awal battle" / "giliran pertama" / "turn pertama"
    def _on_turn_first(_m: re.Match[str]) -> str:
        nonlocal turn_exact
        turn_exact = 1
        return " "

    _sub_pattern(r"\b(?:awal\s+(?:battle|pertarungan|misi)|(?:turn|giliran|ronde)\s+pertama)\b", _on_turn_first)

    # Exact turn: "turn 1" / "giliran ke-2"
    def _on_turn_exact(m: re.Match[str]) -> str:
        nonlocal turn_exact
        if turn_min is None and turn_max is None:
            turn_exact = max(1, int(m.group(1)))
        return " "

    _sub_pattern(r"\b(?:turn|giliran|ronde)\s*(?:ke[-\s]*)?(\d+)\b", _on_turn_exact)

    # CP / Mana threshold
    def _on_cp_cmp(m: re.Match[str]) -> str:
        nonlocal cp_below, cp_above
        op = m.group(1).lower()
        ratio = _clamp_ratio_pct(m.group(2))
        if any(k in op for k in ("bawah", "kurang", "below", "under", "<")):
            cp_below = ratio
        else:
            cp_above = ratio
        return " "

    _sub_pattern(
        r"\b(?:cp|mana|chakra)\s*(di\s*bawah|dibawah|kurang\s*dari|below|under|<=?|"
        r"di\s*atas|diatas|lebih\s*dari|above|over|>=?)\s*(\d+(?:[.,]\d+)?)\s*%?",
        _on_cp_cmp,
    )

    def _on_cp_word(m: re.Match[str]) -> str:
        nonlocal cp_below, cp_above
        w = m.group(1).lower()
        if any(k in w for k in ("rendah", "habis", "low", "kritis", "kosong", "sedikit")):
            cp_below = 0.20
        else:
            cp_above = 0.70
        return " "

    _sub_pattern(r"\b(?:cp|mana|chakra)\s*(rendah|habis|low|kritis|kosong|sedikit|penuh|full|tinggi)\b", _on_cp_word)

    # Enemy HP threshold (parsed BEFORE player HP so "hp musuh < 20%" does not trigger player hp_below)
    def _on_enemy_hp_cmp(m: re.Match[str]) -> str:
        nonlocal enemy_hp_below, enemy_hp_above
        op = m.group(1).lower()
        ratio = _clamp_ratio_pct(m.group(2))
        if any(k in op for k in ("bawah", "kurang", "below", "under", "<")):
            enemy_hp_below = ratio
        else:
            enemy_hp_above = ratio
        return " "

    _sub_pattern(
        r"\b(?:(?:hp|darah|nyawa)\s+(?:musuh|enemy|boss|target)|(?:enemy|musuh|boss)\s+hp)\s*"
        r"(di\s*bawah|dibawah|kurang\s*dari|below|under|<=?|di\s*atas|diatas|lebih\s*dari|above|over|>=?)\s*"
        r"(\d+(?:[.,]\d+)?)\s*%?",
        _on_enemy_hp_cmp,
    )

    def _on_enemy_hp_word(m: re.Match[str]) -> str:
        nonlocal enemy_hp_below, enemy_hp_above
        w = m.group(1).lower()
        if any(k in w for k in ("rendah", "sekarat", "kritis", "low", "tipis")):
            enemy_hp_below = 0.25
        else:
            enemy_hp_above = 0.70
        return " "

    _sub_pattern(
        r"\b(?:(?:hp|darah|nyawa)\s+(?:musuh|enemy|boss|target)|(?:enemy|musuh|boss)\s+hp)\s*"
        r"(rendah|sekarat|kritis|low|tipis|penuh|full|tinggi|tebal)\b",
        _on_enemy_hp_word,
    )

    # HP / Darah threshold
    def _on_hp_cmp(m: re.Match[str]) -> str:
        nonlocal hp_below, hp_above
        op = m.group(1).lower()
        ratio = _clamp_ratio_pct(m.group(2))
        if any(k in op for k in ("bawah", "kurang", "below", "under", "<")):
            hp_below = ratio
        else:
            hp_above = ratio
        return " "

    _sub_pattern(
        r"\b(?:hp|darah|nyawa)\s*(di\s*bawah|dibawah|kurang\s*dari|below|under|<=?|"
        r"di\s*atas|diatas|lebih\s*dari|above|over|>=?)\s*(\d+(?:[.,]\d+)?)\s*%?",
        _on_hp_cmp,
    )

    def _on_hp_word(m: re.Match[str]) -> str:
        nonlocal hp_below, hp_above
        w = m.group(1).lower()
        if any(k in w for k in ("rendah", "sekarat", "kritis", "low", "tipis")):
            hp_below = 0.35
        else:
            hp_above = 0.75
        return " "

    _sub_pattern(r"\b(?:hp|darah|nyawa)\s*(rendah|sekarat|kritis|low|tipis|penuh|full|tinggi)\b", _on_hp_word)

    # SP (Senjutsu / Sage Mode) threshold
    def _on_sp_cmp(m: re.Match[str]) -> str:
        nonlocal sp_below, sp_above
        op = m.group(1).lower()
        ratio = _clamp_ratio_pct(m.group(2))
        if any(k in op for k in ("bawah", "kurang", "below", "under", "<")):
            sp_below = ratio
        else:
            sp_above = ratio
        return " "

    _sub_pattern(
        r"\b(?:sp|sage\s*sp|senjutsu\s*sp)\s*(di\s*bawah|dibawah|kurang\s*dari|below|under|<=?|"
        r"di\s*atas|diatas|lebih\s*dari|above|over|>=?)\s*(\d+(?:[.,]\d+)?)\s*%?",
        _on_sp_cmp,
    )

    def _on_sp_word(m: re.Match[str]) -> str:
        nonlocal sp_below, sp_above
        w = m.group(1).lower()
        if any(k in w for k in ("rendah", "habis", "low", "kosong", "sedikit")):
            sp_below = 0.25
        else:
            sp_above = 0.90
        return " "

    _sub_pattern(r"\b(?:sp|sage\s*sp|senjutsu\s*sp)\s*(rendah|habis|low|kosong|sedikit|penuh|full|tinggi|siap|ready)\b", _on_sp_word)

    # Restriction
    if re.search(r"\b(?:restriction|tidak\s+bisa\s+(?:skill|jutsu)|kena\s+silent|terkena\s+restriction)\b", work, re.IGNORECASE):
        when_restriction = True
        work = re.sub(
            r"\b(?:jika|kalau|bila|saat|kena|terkena)?\s*(?:restriction|tidak\s+bisa\s+(?:skill|jutsu)|kena\s+silent)\b",
            " ",
            work,
            flags=re.IGNORECASE,
        )

    if re.search(r"\b(?:(?:kalau|jika|bila|saat)\s+(?:semua\s+)?(?:cooldown|cd|habis)|terakhir|last\s+resort|fallback)\b", work, re.IGNORECASE):
        is_cooldown_fallback = True
    elif re.search(r"\b(?:sisanya|selebihnya|selainnya|default|else|otherwise)\b", work, re.IGNORECASE):
        is_general_fallback = True

    has_cond = any(
        (
            turn_exact is not None,
            turn_min is not None,
            turn_max is not None,
            turn_every is not None,
            turn_parity is not None,
            cp_below is not None,
            cp_above is not None,
            hp_below is not None,
            hp_above is not None,
            sp_below is not None,
            sp_above is not None,
            enemy_hp_below is not None,
            enemy_hp_above is not None,
            when_restriction,
            enemy_key is not None,
            bool(battles),
        )
    )
    if is_cooldown_fallback:
        fallback_rank = 2
    elif is_general_fallback or not has_cond:
        fallback_rank = 1
    else:
        fallback_rank = 0

    cond = CombatCondition(
        turn_exact=turn_exact,
        turn_min=turn_min,
        turn_max=turn_max,
        turn_every=turn_every,
        turn_parity=turn_parity,
        cp_below=cp_below,
        cp_above=cp_above,
        hp_below=hp_below,
        hp_above=hp_above,
        sp_below=sp_below,
        sp_above=sp_above,
        enemy_hp_below=enemy_hp_below,
        enemy_hp_above=enemy_hp_above,
        when_restriction=when_restriction,
        enemy=enemy_key,
        battles=battles,
        fallback_rank=fallback_rank,
    )
    return cond, work


def parse_combat_script(text: str, *, name: str = "default.md") -> ParsedCombatScript:
    """Parse free-form Markdown natural language instructions into ordered combat rules."""
    title = name
    rules: list[CombatRule] = []
    excluded: set[str] = set()
    allow_charge = True
    warnings: list[str] = []
    in_code_block = False
    section_enemy: str | None = None
    section_battles: tuple[int, ...] = ()

    for raw_line in (text or "").splitlines():
        stripped_line = raw_line.strip()
        if stripped_line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block or not stripped_line:
            continue
        if stripped_line.startswith("#"):
            heading = stripped_line.lstrip("#").strip()
            if stripped_line.startswith("##"):
                sec_enemy, _ = _detect_enemy_key(heading)
                sec_battles, _ = _detect_battle_numbers(heading)
                if sec_enemy is not None or sec_battles:
                    section_enemy = sec_enemy
                    section_battles = sec_battles
                elif any(w in heading.lower() for w in ("umum", "default", "fallback", "semua musuh", "global")):
                    section_enemy = None
                    section_battles = ()
            else:
                if heading and title == name:
                    title = heading
                section_enemy = None
                section_battles = ()
            continue

        body = _strip_markdown_syntax(stripped_line)
        if not body:
            continue

        sentences = [
            seg.strip()
            for seg in re.split(r"(?<!\d)[.;]+(?!\d)", body)
            if seg.strip()
        ]
        clauses: list[str] = []
        for sent in sentences:
            for sub in _COMMA_CLAUSE_SPLIT_RE.split(sent):
                cleaned = sub.strip()
                if cleaned:
                    clauses.append(cleaned)

        line_enemy = section_enemy
        line_battles = section_battles
        for clause in clauses:
            inline_enemy, _ = _detect_enemy_key(clause)
            if inline_enemy is not None:
                line_enemy = inline_enemy
            inline_battles, _ = _detect_battle_numbers(clause)
            if inline_battles:
                line_battles = inline_battles
            # Handle "... kecuali jika <cond>" exception clauses cleanly (e.g. "Jangan pakai charge kecuali CP di bawah 15%")
            except_cond_text = ""
            m_exc = _EXCEPT_IF_RE.search(clause)
            main_part = clause
            if m_exc:
                except_cond_text = m_exc.group(1).strip()
                main_part = clause[: m_exc.start()].strip()

            neg_matched = False
            positive_part = main_part
            for m_neg in _NEG_CLAUSE_RE.finditer(main_part):
                neg_matched = True
                neg_span = m_neg.group(1)
                neg_toks = _extract_tokens(neg_span)
                for tok in neg_toks:
                    if tok == "charge":
                        allow_charge = False
                    elif tok == "T_ANY":
                        excluded.update(TALENT_SLOT_IDS)
                    elif tok in ("B_ALL_LR", "B_ALL_RL", "B_ANY"):
                        excluded.update(BASIC_SLOT_IDS)
                    elif tok == "AUTO":
                        excluded.update(TALENT_SLOT_IDS)
                        excluded.update(BASIC_SLOT_IDS)
                    else:
                        excluded.add(tok)
                positive_part = positive_part.replace(m_neg.group(0), " ")

            if m_exc and except_cond_text:
                exc_cond, _ = _parse_condition_and_strip(
                    except_cond_text,
                    default_enemy=line_enemy,
                    default_battles=line_battles,
                )
                exc_toks = _extract_tokens(main_part)
                if exc_cond.has_explicit_condition and exc_toks:
                    rules.append(
                        CombatRule(
                            raw_line=clause,
                            condition=exc_cond,
                            actions=exc_toks,
                            random_order=False,
                        )
                    )
                    continue

            cond, remaining_text = _parse_condition_and_strip(
                positive_part,
                default_enemy=line_enemy,
                default_battles=line_battles,
            )
            random_hint = bool(re.search(r"\b(?:acak|random|ngacak)\b", remaining_text, re.IGNORECASE))
            actions = _extract_tokens(remaining_text, random_hint=random_hint)
            if actions:
                rules.append(
                    CombatRule(
                        raw_line=clause,
                        condition=cond,
                        actions=actions,
                        random_order=random_hint,
                    )
                )
            elif not neg_matched:
                warnings.append(clause)

    return ParsedCombatScript(
        name=name,
        title=title,
        raw_text=text or "",
        rules=tuple(rules),
        excluded_actions=frozenset(excluded),
        allow_charge=allow_charge,
        warnings=tuple(warnings),
    )


def _condition_matches(
    cond: CombatCondition,
    *,
    turn_number: int,
    battle_number: int = 1,
    hp_ratio: float | None,
    cp_ratio: float | None,
    sp_ratio: float | None = None,
    restriction_active: bool,
    active_enemies: frozenset[str] = frozenset(),
    enemy_hp_ratio: float | None = None,
) -> bool:
    if cond.when_restriction and not restriction_active:
        return False
    if cond.battles and battle_number not in cond.battles:
        return False
    if cond.enemy is not None and cond.enemy not in active_enemies:
        return False
    if cond.turn_exact is not None and turn_number != cond.turn_exact:
        return False
    if cond.turn_min is not None and turn_number < cond.turn_min:
        return False
    if cond.turn_max is not None and turn_number > cond.turn_max:
        return False
    if cond.turn_every is not None and (turn_number % cond.turn_every) != 0:
        return False
    if cond.turn_parity == "odd" and (turn_number % 2) == 0:
        return False
    if cond.turn_parity == "even" and (turn_number % 2) != 0:
        return False
    if cond.cp_below is not None:
        if cp_ratio is None or cp_ratio >= cond.cp_below:
            return False
    if cond.cp_above is not None:
        if cp_ratio is None or cp_ratio < cond.cp_above:
            return False
    if cond.hp_below is not None:
        if hp_ratio is None or hp_ratio >= cond.hp_below:
            return False
    if cond.hp_above is not None:
        if hp_ratio is None or hp_ratio < cond.hp_above:
            return False
    if cond.sp_below is not None:
        if sp_ratio is None or sp_ratio >= cond.sp_below:
            return False
    if cond.sp_above is not None:
        if sp_ratio is None or sp_ratio < cond.sp_above:
            return False
    if cond.enemy_hp_below is not None:
        if enemy_hp_ratio is None or enemy_hp_ratio >= cond.enemy_hp_below:
            return False
    if cond.enemy_hp_above is not None:
        if enemy_hp_ratio is None or enemy_hp_ratio < cond.enemy_hp_above:
            return False
    return True


def _expand_rule_slots(
    token: str,
    hud: BattleHudSnapshot,
    *,
    excluded: frozenset[str],
    blocked: set[str],
    restriction_active: bool,
    allow_charge: bool,
    rng: random.Random,
    equipped_skill_ids: Sequence[str] = (),
    base_dir: Path | None = None,
) -> list[tuple[str, SlotState, str]]:
    out: list[tuple[str, SlotState, str]] = []

    def _can_use_skill(slot_id: str, slot: SlotState | None) -> bool:
        return bool(
            not restriction_active
            and slot is not None
            and slot.status == "ready"
            and slot_id not in excluded
            and slot_id not in blocked
        )

    if token.startswith("SKILL_NAME:"):
        query = token[len("SKILL_NAME:") :].strip()
        if query and equipped_skill_ids:
            from bot.game_catalog import resolve_skill_name_to_slot

            slot_num = resolve_skill_name_to_slot(query, equipped_skill_ids, base_dir)
            if slot_num is not None and 1 <= slot_num <= len(BASIC_SLOT_IDS):
                sid = BASIC_SLOT_IDS[slot_num - 1]
                s = hud.basic_slots.get(sid)
                if _can_use_skill(sid, s) and s is not None:
                    out.append((sid, s, "basic"))
    elif token in hud.basic_slots:
        s = hud.basic_slots[token]
        if _can_use_skill(token, s):
            out.append((token, s, "basic"))
    elif token in hud.talent_slots:
        s = hud.talent_slots[token]
        if _can_use_skill(token, s):
            out.append((token, s, "talent"))
    elif token == "B_ALL_LR":
        for sid in BASIC_SLOT_IDS:
            s = hud.basic_slots.get(sid)
            if _can_use_skill(sid, s) and s is not None:
                out.append((sid, s, "basic"))
    elif token == "B_ALL_RL":
        for sid in reversed(BASIC_SLOT_IDS):
            s = hud.basic_slots.get(sid)
            if _can_use_skill(sid, s) and s is not None:
                out.append((sid, s, "basic"))
    elif token.startswith("B_RANGE:"):
        _prefix, lo_s, hi_s, mode = token.split(":")
        lo_i, hi_i = max(1, int(lo_s)), min(len(BASIC_SLOT_IDS), int(hi_s))
        slice_ids = list(BASIC_SLOT_IDS[lo_i - 1 : hi_i])
        if mode == "RL":
            slice_ids.reverse()
        pool = [
            (sid, hud.basic_slots[sid], "basic")
            for sid in slice_ids
            if sid in hud.basic_slots and _can_use_skill(sid, hud.basic_slots[sid])
        ]
        if mode == "ANY":
            rng.shuffle(pool)
        out.extend(pool)
    elif token == "B_ANY":
        pool = [
            (sid, hud.basic_slots[sid], "basic")
            for sid in BASIC_SLOT_IDS
            if sid in hud.basic_slots and _can_use_skill(sid, hud.basic_slots[sid])
        ]
        rng.shuffle(pool)
        out.extend(pool)
    elif token == "T_ANY":
        for tid in TALENT_SLOT_IDS:
            s = hud.talent_slots.get(tid)
            if _can_use_skill(tid, s) and s is not None:
                out.append((tid, s, "talent"))
    elif token == "AUTO":
        for tid in TALENT_SLOT_IDS:
            s = hud.talent_slots.get(tid)
            if _can_use_skill(tid, s) and s is not None:
                out.append((tid, s, "talent"))
        for sid in BASIC_SLOT_IDS:
            s = hud.basic_slots.get(sid)
            if _can_use_skill(sid, s) and s is not None:
                out.append((sid, s, "basic"))
    elif token == "attack":
        if (
            hud.attack_slot.status == "ready"
            and "attack" not in excluded
            and "attack" not in blocked
        ):
            out.append(("attack", hud.attack_slot, "attack"))
    elif token == "charge":
        if (
            allow_charge
            and hud.charge_slot.status == "ready"
            and "charge" not in excluded
            and "charge" not in blocked
        ):
            out.append(("charge", hud.charge_slot, "charge"))
    return out


def evaluate_combat_script(
    script: ParsedCombatScript,
    hud: BattleHudSnapshot,
    *,
    turn_number: int = 1,
    battle_number: int = 1,
    restriction_active: bool = False,
    blocked_actions: Iterable[str] = (),
    active_enemies: Iterable[str] = (),
    equipped_skill_ids: Sequence[str] = (),
    enemy_hp_ratio: float | None = None,
    base_dir: Path | None = None,
    rng: random.Random | None = None,
) -> CombatDecision | None:
    """Evaluate parsed script rules in priority rank order against the current battle HUD."""
    rand = rng or random.Random()
    blocked = set(blocked_actions)
    enemy_set = frozenset(active_enemies)

    # Sort stably by fallback_rank: 0 (conditional) -> 1 (general/sisanya) -> 2 (cooldown/fallback)
    ordered_rules = sorted(enumerate(script.rules), key=lambda pair: (pair[1].condition.fallback_rank, pair[0]))

    for _idx, rule in ordered_rules:
        if not _condition_matches(
            rule.condition,
            turn_number=max(1, int(turn_number)),
            battle_number=max(1, int(battle_number)),
            hp_ratio=hud.hp_ratio,
            cp_ratio=hud.cp_ratio,
            sp_ratio=hud.sp_ratio,
            restriction_active=restriction_active,
            active_enemies=enemy_set,
            enemy_hp_ratio=enemy_hp_ratio,
        ):
            continue

        rule_allow_charge = script.allow_charge or (rule.condition.has_explicit_condition and "charge" in rule.actions)
        tokens = list(rule.actions)
        if rule.random_order and len(tokens) > 1:
            rand.shuffle(tokens)

        for tok in tokens:
            candidates = _expand_rule_slots(
                tok,
                hud,
                excluded=script.excluded_actions,
                blocked=blocked,
                restriction_active=restriction_active,
                allow_charge=rule_allow_charge,
                rng=rand,
                equipped_skill_ids=equipped_skill_ids,
                base_dir=base_dir,
            )
            if candidates:
                act_key, slot, skill_kind = candidates[0]
                return CombatDecision(
                    action_key=act_key,
                    slot=slot,
                    reason=f"script:{script.name}:{rule.raw_line[:40]}",
                    skill_kind=skill_kind,
                )

    # Safety fallback so battle never stalls if every rule is on cooldown or restricted
    if (
        hud.attack_slot.status == "ready"
        and "attack" not in script.excluded_actions
        and "attack" not in blocked
    ):
        return CombatDecision(
            action_key="attack",
            slot=hud.attack_slot,
            reason=f"script:{script.name}:fallback_attack",
            skill_kind="attack",
        )
    if (
        script.allow_charge
        and hud.charge_slot.status == "ready"
        and "charge" not in script.excluded_actions
        and "charge" not in blocked
    ):
        return CombatDecision(
            action_key="charge",
            slot=hud.charge_slot,
            reason=f"script:{script.name}:fallback_charge",
            skill_kind="charge",
        )
    return None


def _describe_condition(cond: CombatCondition) -> str:
    parts: list[str] = []
    if cond.turn_exact is not None:
        parts.append(f"Turn == {cond.turn_exact}")
    if cond.turn_min is not None and cond.turn_max is not None:
        parts.append(f"Turn {cond.turn_min}-{cond.turn_max}")
    elif cond.turn_min is not None:
        parts.append(f"Turn >= {cond.turn_min}")
    elif cond.turn_max is not None:
        parts.append(f"Turn <= {cond.turn_max}")
    if cond.turn_every is not None:
        parts.append(f"Tiap {cond.turn_every} Turn")
    if cond.turn_parity == "odd":
        parts.append("Turn Ganjil")
    elif cond.turn_parity == "even":
        parts.append("Turn Genap")
    if cond.cp_below is not None:
        parts.append(f"CP < {int(round(cond.cp_below * 100))}%")
    if cond.cp_above is not None:
        parts.append(f"CP >= {int(round(cond.cp_above * 100))}%")
    if cond.hp_below is not None:
        parts.append(f"HP < {int(round(cond.hp_below * 100))}%")
    if cond.hp_above is not None:
        parts.append(f"HP >= {int(round(cond.hp_above * 100))}%")
    if cond.sp_below is not None:
        parts.append(f"SP < {int(round(cond.sp_below * 100))}%")
    if cond.sp_above is not None:
        parts.append(f"SP >= {int(round(cond.sp_above * 100))}%")
    if cond.when_restriction:
        parts.append("Kena Restriction")
    if cond.battles:
        parts.append("Combat " + "/".join(str(b) for b in cond.battles))
    if cond.enemy is not None:
        parts.append(f"Musuh: {ENEMY_LABELS.get(cond.enemy, cond.enemy)}")
    if parts:
        return " & ".join(parts)
    if cond.fallback_rank >= 2:
        return "Fallback (Jika Semua Cooldown)"
    return "Aturan Utama"


_TOKEN_LABEL: dict[str, str] = {
    "B1": "Slot 1",
    "B2": "Slot 2",
    "B3": "Slot 3",
    "B4": "Slot 4",
    "B5": "Slot 5",
    "B6": "Slot 6",
    "B7": "Slot 7",
    "B8": "Slot 8",
    "T1": "Talent 1",
    "T2": "Talent 2",
    "T3": "Talent 3",
    "T4": "Talent 4",
    "T5": "Talent 5",
    "T6": "Talent 6",
    "T7": "Talent 7",
    "T8": "Talent 8",
    "B_ALL_LR": "Slot 1→8",
    "B_ALL_RL": "Slot 8→1",
    "B_ANY": "Slot 1-8 (Acak)",
    "T_ANY": "Semua Talent (T1-T8)",
    "SENJUTSU_1": "Senjutsu 1 (Sage)",
    "SENJUTSU_2": "Senjutsu 2 (Sage)",
    "SENJUTSU_3": "Senjutsu 3 (Sage)",
    "SENJUTSU_4": "Senjutsu 4 (Sage)",
    "SENJUTSU_ANY": "Sage Mode / Senjutsu 1-4",
    "AUTO": "Semua Talent + Slot 1-8",
    "attack": "Attack Biasa",
    "charge": "Charge",
}

SENJUTSU_SLOT_MAP: dict[str, str] = {
    "SENJUTSU_1": "B3",
    "SENJUTSU_2": "B4",
    "SENJUTSU_3": "B5",
    "SENJUTSU_4": "B6",
}


def script_requested_senjutsu_slots(
    script: ParsedCombatScript | None,
    *,
    turn_number: int,
    battle_number: int = 1,
    hp_ratio: float | None = None,
    cp_ratio: float | None = None,
    sp_ratio: float | None = None,
    restriction_active: bool = False,
    active_enemies: Iterable[str] = (),
    enemy_hp_ratio: float | None = None,
) -> tuple[str, ...] | None:
    """Return ordered Sage Mode bar slot IDs (`B3..B6`) if the highest-matching script rule requests Sage/Senjutsu."""
    if script is None or not script.rules or restriction_active:
        return None
    enemy_set = frozenset(active_enemies)
    ordered_rules = sorted(enumerate(script.rules), key=lambda pair: (pair[1].condition.fallback_rank, pair[0]))
    for _idx, rule in ordered_rules:
        if not _condition_matches(
            rule.condition,
            turn_number=max(1, int(turn_number)),
            battle_number=max(1, int(battle_number)),
            hp_ratio=hp_ratio,
            cp_ratio=cp_ratio,
            sp_ratio=sp_ratio,
            restriction_active=restriction_active,
            active_enemies=enemy_set,
            enemy_hp_ratio=enemy_hp_ratio,
        ):
            continue
        out: list[str] = []
        for tok in rule.actions:
            if tok == "SENJUTSU_ANY":
                for sid in ("B3", "B4", "B5", "B6"):
                    if sid not in out:
                        out.append(sid)
            elif tok in SENJUTSU_SLOT_MAP:
                sid = SENJUTSU_SLOT_MAP[tok]
                if sid not in out:
                    out.append(sid)
        if out:
            return tuple(out)
    return None


def _format_token_label(tok: str) -> str:
    if tok.startswith("B_RANGE:"):
        _prefix, lo_s, hi_s, mode = tok.split(":")
        if mode == "ANY":
            return f"Slot {lo_s}-{hi_s} (Acak)"
        if mode == "RL":
            return f"Slot {hi_s}→{lo_s}"
        return f"Slot {lo_s}→{hi_s}"
    return _TOKEN_LABEL.get(tok, tok)


def format_script_preview(script: ParsedCombatScript) -> str:
    """Format parsed script rules and warnings as a human-readable Indonesian summary."""
    lines: list[str] = [f"Preset: {script.title} ({script.name})"]
    if not script.rules and not script.excluded_actions and script.allow_charge:
        lines.append("- Belum ada aturan aksi yang terbaca.")
    else:
        ordered = sorted(enumerate(script.rules), key=lambda pair: (pair[1].condition.fallback_rank, pair[0]))
        for idx, (_orig, rule) in enumerate(ordered, start=1):
            cond_lbl = _describe_condition(rule.condition)
            act_lbl = " -> ".join(_format_token_label(tok) for tok in rule.actions)
            if rule.random_order:
                act_lbl += " (acak)"
            lines.append(f"{idx}. [{cond_lbl}] => {act_lbl}")
        if not script.allow_charge:
            lines.append("• Larangan: Jangan pakai Charge (kecuali syarat khusus di atas)")
        extra_excl = sorted(a for a in script.excluded_actions if a != "charge")
        if extra_excl:
            lbls = ", ".join(_format_token_label(a) for a in extra_excl)
            lines.append(f"• Dilewati (Skip): {lbls}")
    if script.warnings:
        lines.append("")
        lines.append("Catatan (kalimat belum terbaca):")
        for warn in script.warnings:
            lines.append(f"  ? {warn}")
    return "\n".join(lines)


def ensure_default_combat_scripts(scripts_dir: Path) -> None:
    """Ensure combat_scripts/ exists and contains starter Markdown preset files."""
    scripts_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in DEFAULT_COMBAT_SCRIPT_TEXTS.items():
        target = scripts_dir / fname
        if not target.exists():
            target.write_text(content, encoding="utf-8")


def sanitize_script_filename(filename: str) -> str:
    stem = Path(filename.strip()).stem
    cleaned = re.sub(r"[^A-Za-z0-9 ._-]+", "_", stem)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ._-")
    if not cleaned:
        cleaned = "custom_script"
    return f"{cleaned}.md"


def list_combat_scripts(scripts_dir: Path) -> list[str]:
    """Return sorted list of Markdown combat preset filenames inside scripts_dir."""
    if not scripts_dir.is_dir():
        return []
    return sorted(p.name for p in scripts_dir.glob("*.md") if p.is_file())


def load_combat_script_file(scripts_dir: Path, filename: str) -> ParsedCombatScript | None:
    """Read and parse one Markdown combat script file if it exists."""
    if not filename or not filename.strip():
        return None
    target = scripts_dir / Path(filename.strip()).name
    if not target.is_file():
        return None
    text = target.read_text(encoding="utf-8", errors="replace")
    return parse_combat_script(text, name=target.name)


def save_combat_script_file(scripts_dir: Path, filename: str, content: str) -> Path:
    """Save Markdown combat script text safely inside scripts_dir and return its path."""
    scripts_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_script_filename(filename)
    target = scripts_dir / safe_name
    normalized = content.rstrip() + "\n"
    target.write_text(normalized, encoding="utf-8")
    return target
