"""Release notes loader, per-machine seen-version tracking, and formatted changelog helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

RELEASE_NOTES_REL = "data/release_notes.json"
VERSION_FILE_NAME = ".nshub_version.json"
_DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ReleaseNote:
    """Structured release note entry shown automatically after app updates."""

    version: str
    date: str
    title: str
    changes: tuple[str, ...]
    how_to_use: tuple[str, ...]


def _resolve_base_dir(base_dir: Path | None) -> Path:
    return Path(base_dir) if base_dir is not None else _DEFAULT_BASE_DIR


def load_release_notes(base_dir: Path | None = None) -> list[ReleaseNote]:
    """Load all structured release notes (newest first) from data/release_notes.json."""
    root = _resolve_base_dir(base_dir)
    path = root / RELEASE_NOTES_REL
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    items = raw.get("releases") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[ReleaseNote] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        ver = str(entry.get("version") or "").strip()
        if not ver:
            continue
        title = str(entry.get("title") or f"NSHUB V{ver}").strip()
        date_s = str(entry.get("date") or "").strip()
        changes = tuple(str(c).strip() for c in (entry.get("changes") or ()) if str(c).strip())
        how = tuple(str(h).strip() for h in (entry.get("how_to_use") or ()) if str(h).strip())
        out.append(ReleaseNote(version=ver, date=date_s, title=title, changes=changes, how_to_use=how))
    return out


def get_latest_release_note(base_dir: Path | None = None) -> ReleaseNote | None:
    notes = load_release_notes(base_dir)
    return notes[0] if notes else None


def _read_version_meta(root: Path) -> dict[str, Any]:
    vpath = root / VERSION_FILE_NAME
    if not vpath.is_file():
        return {}
    try:
        data = json.loads(vpath.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_last_seen_release(base_dir: Path | None = None) -> str:
    root = _resolve_base_dir(base_dir)
    meta = _read_version_meta(root)
    return str(meta.get("last_seen_release") or "").strip()


def mark_release_seen(base_dir: Path | None, version: str) -> None:
    """Persist `last_seen_release` inside `.nshub_version.json` without losing `sha`/`commit`."""
    root = _resolve_base_dir(base_dir)
    ver = str(version or "").strip()
    if not ver:
        return
    meta = _read_version_meta(root)
    meta["last_seen_release"] = ver
    vpath = root / VERSION_FILE_NAME
    try:
        vpath.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def should_show_release_popup(base_dir: Path | None = None) -> ReleaseNote | None:
    """Return latest ReleaseNote if it has not been acknowledged on this machine yet."""
    latest = get_latest_release_note(base_dir)
    if latest is None:
        return None
    if get_last_seen_release(base_dir) == latest.version:
        return None
    return latest


def format_release_note_text(notes: ReleaseNote | list[ReleaseNote]) -> str:
    """Format one or more ReleaseNote entries into readable Indonesian changelog + usage text."""
    note_list = [notes] if isinstance(notes, ReleaseNote) else list(notes)
    blocks: list[str] = []
    for idx, note in enumerate(note_list[:3]):
        header = f"=== {note.title} ==="
        if note.date:
            header += f" ({note.date})"
        lines: list[str] = [header]
        if note.changes:
            lines.append("\n✨ Perubahan Terbaru:")
            for ch in note.changes:
                lines.append(f"  • {ch}")
        if note.how_to_use and idx == 0:
            lines.append("\n📘 Cara Penggunaan:")
            for step in note.how_to_use:
                lines.append(f"  {step}")
        blocks.append("\n".join(lines))
    return "\n\n" + ("\n\n" + "-" * 48 + "\n\n").join(blocks) if blocks else ""
