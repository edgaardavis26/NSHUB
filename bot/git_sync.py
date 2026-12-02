"""Safe GitHub pull/push helpers (with Zero-Git HTTP fallback) for HUD buttons and batch scripts."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import posixpath
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_GITHUB_REPO = "edgaardavis26/NSHUB"
DEFAULT_GITHUB_BRANCH = "main"
VERSION_FILE_NAME = ".nshub_version.json"
HTTP_PROTECTED_PREFIXES: tuple[str, ...] = (
    "config.json",
    "nshub_brain.json",
    "nshub_scene_graph.json",
    "templates_local",
    "amf_schema_report.json",
    "custom_missions.json",
    "game_assets_report.json",
    "game_data_cache",
    "debug",
    "browser_profile",
    ".venv",
    "logs",
    "recordings",
    ".git",
    VERSION_FILE_NAME,
    "NSHUB_UntukTeman.zip",
)


@dataclass(frozen=True)
class GitSyncResult:
    """Outcome of a Git pull or push synchronization operation."""

    ok: bool
    changed: bool
    message: str
    commit_line: str = ""


@dataclass(frozen=True)
class UpdateCheckResult:
    """Result of checking whether newer commits exist on the remote GitHub branch."""

    available: bool
    behind_count: int = 0
    latest_commit: str = ""
    error: str = ""


def _resolve_git_binary() -> str:
    found = shutil.which("git")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Microsoft" / "WinGet" / "Links" / "git.exe" if local_app else None,
        Path(r"C:\Program Files\Git\cmd\git.exe"),
        Path(r"C:\Program Files (x86)\Git\cmd\git.exe"),
        Path(local_app) / "Programs" / "Git" / "cmd" / "git.exe" if local_app else None,
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            return str(cand)
    return "git"


def _run_cmd(args: list[str], cwd: Path, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    resolved = list(args)
    if resolved and resolved[0] == "git":
        resolved[0] = _resolve_git_binary()
    kwargs: dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return subprocess.run(
        resolved,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        **kwargs,
    )


def _ensure_git_ready(base_dir: Path) -> str | None:
    try:
        v = _run_cmd(["git", "--version"], base_dir, timeout=10.0)
    except OSError:
        return "Git belum terinstall di PC ini. Install dari https://git-scm.com/downloads"
    if v.returncode != 0:
        return "Git belum terinstall di PC ini. Install dari https://git-scm.com/downloads"
    if not (base_dir / ".git").exists():
        return "Folder ini belum terhubung ke repository GitHub (.git tidak ditemukan)."
    rem = _run_cmd(["git", "remote", "get-url", "origin"], base_dir, timeout=10.0)
    if rem.returncode != 0 or not rem.stdout.strip():
        return (
            "Remote GitHub (origin) belum diset.\n"
            "Jalankan sekali: git remote add origin URL_REPO_GITHUB"
        )
    return None


def _current_branch(base_dir: Path) -> str:
    sym = _run_cmd(["git", "symbolic-ref", "--short", "HEAD"], base_dir, timeout=10.0)
    if sym.returncode == 0 and sym.stdout.strip():
        return sym.stdout.strip()
    rev = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], base_dir, timeout=10.0)
    if rev.returncode == 0 and rev.stdout.strip() and rev.stdout.strip() != "HEAD":
        return rev.stdout.strip()
    return "main"


def _remote_branch_exists(base_dir: Path, branch: str) -> bool:
    res = _run_cmd(["git", "ls-remote", "--heads", "origin", branch], base_dir, timeout=120.0)
    if res.returncode != 0:
        return False
    target_ref = f"refs/heads/{branch}"
    return any(target_ref in line.split() for line in res.stdout.splitlines() if line.strip())


def _head_hash(base_dir: Path) -> str:
    res = _run_cmd(["git", "rev-parse", "--verify", "HEAD"], base_dir, timeout=10.0)
    return res.stdout.strip() if res.returncode == 0 else ""


def _latest_commit_line(base_dir: Path) -> str:
    res = _run_cmd(["git", "log", "-1", "--oneline"], base_dir, timeout=10.0)
    return res.stdout.strip() if res.returncode == 0 else ""


def _ensure_local_config(base_dir: Path) -> None:
    cfg = base_dir / "config.json"
    example = base_dir / "config.example.json"
    if not cfg.exists() and example.is_file():
        shutil.copy2(example, cfg)


def _read_local_version(base_dir: Path) -> dict[str, str]:
    vpath = Path(base_dir) / VERSION_FILE_NAME
    if not vpath.is_file():
        return {}
    try:
        data = json.loads(vpath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_local_version(base_dir: Path, sha: str, commit_line: str) -> None:
    vpath = Path(base_dir) / VERSION_FILE_NAME
    payload = {"sha": str(sha), "commit": str(commit_line)}
    vpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _fetch_remote_head_http(
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    timeout: float = 12.0,
) -> tuple[str, str]:
    url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "NSHUB-Updater/1.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    sha = str(raw.get("sha") or "").strip()
    commit_obj = raw.get("commit") if isinstance(raw.get("commit"), dict) else {}
    msg = str(commit_obj.get("message") or "").strip().splitlines()[0] if commit_obj.get("message") else ""
    commit_line = f"{sha[:7]} {msg}".strip() if sha else msg
    if not sha:
        raise ValueError("Respons GitHub API tidak berisi SHA commit terbaru.")
    return sha, commit_line


def _download_repo_zip_http(
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    timeout: float = 45.0,
) -> bytes:
    url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "NSHUB-Updater/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _is_safe_http_update_path(rel_posix: str) -> bool:
    clean = (rel_posix or "").replace("\\", "/").lstrip("/")
    if not clean or clean.startswith("../") or "/../" in f"/{clean}":
        return False
    norm = posixpath.normpath(clean)
    if norm in ("", ".") or norm.startswith("..") or posixpath.isabs(norm):
        return False
    if "__pycache__/" in f"/{norm}/" or norm.endswith(".pyc"):
        return False
    for pref in HTTP_PROTECTED_PREFIXES:
        if norm == pref or norm.startswith(f"{pref}/"):
            return False
    return True


def _cleanup_stale_pycache(base_dir: Path) -> None:
    """Remove cached .pyc bytecode so updated .py files never hit stale/corrupt cache on startup."""
    for cache_dir in (base_dir / "__pycache__", base_dir / "bot" / "__pycache__"):
        if not cache_dir.is_dir():
            continue
        for pyc in cache_dir.glob("*.pyc"):
            try:
                pyc.unlink()
            except OSError:
                pass


def _write_bytes_atomic(dest: Path, data: bytes) -> None:
    """Write via temp sibling + atomic os.replace with short AV-lock retries."""
    tmp_path = dest.with_name(dest.name + ".nshub_tmp")
    tmp_path.write_bytes(data)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            os.replace(tmp_path, dest)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.08 * (attempt + 1))
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
    try:
        if tmp_path.exists():
            tmp_path.unlink()
    except OSError:
        pass
    assert last_exc is not None
    raise last_exc


def _has_missing_core_dependencies() -> bool:
    for mod_name in ("cv2", "mss", "PIL", "pyautogui"):
        if importlib.util.find_spec(mod_name) is None:
            return True
    return False


def _extract_repo_zip_safely(base_dir: Path, zip_bytes: bytes) -> tuple[int, bool]:
    base_dir = Path(base_dir)
    updated_files = 0
    req_path = base_dir / "requirements.txt"
    old_req = req_path.read_bytes() if req_path.is_file() else b""
    req_changed = False

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        entries: list[tuple[zipfile.ZipInfo, str, Path]] = []
        has_run_bot = False
        base_resolved = base_dir.resolve()
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.replace("\\", "/").split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue
            rel = parts[1]
            if not _is_safe_http_update_path(rel):
                continue
            dest = (base_dir / rel).resolve()
            try:
                dest.relative_to(base_resolved)
            except ValueError:
                continue
            if rel == "run_bot.py":
                has_run_bot = True
            entries.append((info, rel, dest))

        if not entries or not has_run_bot:
            raise ValueError("Arsip update tidak lengkap atau rusak (run_bot.py tidak ditemukan).")

        for info, rel, dest in entries:
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(info.filename)
            if rel == "requirements.txt" and data != old_req:
                req_changed = True
            _write_bytes_atomic(dest, data)
            updated_files += 1

    _cleanup_stale_pycache(base_dir)
    return updated_files, req_changed


def _check_update_http(
    base_dir: Path,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
) -> UpdateCheckResult:
    try:
        sha, commit_line = _fetch_remote_head_http(repo=repo, branch=branch)
    except Exception as exc:
        return UpdateCheckResult(available=False, error=str(exc))
    local_sha = str(_read_local_version(base_dir).get("sha") or "").strip()
    if local_sha != sha:
        return UpdateCheckResult(available=True, behind_count=1, latest_commit=commit_line)
    return UpdateCheckResult(available=False, behind_count=0, latest_commit=commit_line)


def _pull_latest_http(
    base_dir: Path,
    *,
    install_requirements: bool = True,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
) -> GitSyncResult:
    base_dir = Path(base_dir)
    sha = ""
    commit_line = ""
    try:
        sha, commit_line = _fetch_remote_head_http(repo=repo, branch=branch)
    except Exception:
        # GitHub API (api.github.com) has a 60/hr unauthenticated rate limit per IP;
        # fall through directly to codeload ZIP download (main.zip) which has no API quota!
        sha, commit_line = "", ""

    local_sha = str(_read_local_version(base_dir).get("sha") or "").strip()
    if sha and local_sha == sha and (base_dir / "run_bot.py").is_file():
        return GitSyncResult(
            ok=True,
            changed=False,
            message="Sudah memakai versi terbaru (tanpa Git).",
            commit_line=commit_line,
        )

    try:
        zip_bytes = _download_repo_zip_http(repo=repo, branch=branch)
        updated_files, req_changed = _extract_repo_zip_safely(base_dir, zip_bytes)
    except Exception as exc:
        return GitSyncResult(
            ok=False,
            changed=False,
            message=f"Gagal mengunduh update langsung dari GitHub:\n{exc}",
        )

    _ensure_local_config(base_dir)
    if sha:
        _write_local_version(base_dir, sha, commit_line)

    if install_requirements and (req_changed or _has_missing_core_dependencies()) and (base_dir / "requirements.txt").is_file():
        _run_cmd(
            [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "-r", "requirements.txt"],
            base_dir,
            timeout=180.0,
        )

    return GitSyncResult(
        ok=True,
        changed=True,
        message=f"Update terbaru berhasil diunduh langsung dari GitHub ({updated_files} file, tanpa Git)!",
        commit_line=commit_line,
    )


def check_update_available(base_dir: Path) -> UpdateCheckResult:
    """Non-destructively check updates via Git, or Zero-Git HTTP fallback when Git/.git is absent."""
    base_dir = Path(base_dir)
    err = _ensure_git_ready(base_dir)
    if err is not None:
        return _check_update_http(base_dir)

    branch = _current_branch(base_dir)
    try:
        fetch_res = _run_cmd(["git", "fetch", "origin", branch, "--quiet"], base_dir, timeout=15.0)
    except Exception as exc:
        return UpdateCheckResult(available=False, error=str(exc))
    if fetch_res.returncode != 0:
        detail = (fetch_res.stderr or fetch_res.stdout).strip()
        return UpdateCheckResult(available=False, error=detail)

    count_res = _run_cmd(["git", "rev-list", "--count", f"HEAD..origin/{branch}"], base_dir, timeout=10.0)
    if count_res.returncode != 0:
        return UpdateCheckResult(available=False, error=(count_res.stderr or "").strip())

    raw_cnt = count_res.stdout.strip()
    behind = int(raw_cnt) if raw_cnt.isdigit() else 0
    if behind > 0:
        log_res = _run_cmd(["git", "log", "-1", "--oneline", f"origin/{branch}"], base_dir, timeout=10.0)
        latest = log_res.stdout.strip() if log_res.returncode == 0 else ""
        return UpdateCheckResult(available=True, behind_count=behind, latest_commit=latest)

    return UpdateCheckResult(available=False, behind_count=0, latest_commit=_latest_commit_line(base_dir))


def _unmerged_paths(base_dir: Path) -> list[str]:
    res = _run_cmd(["git", "diff", "--name-only", "--diff-filter=U"], base_dir, timeout=10.0)
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _has_conflict_markers(file_path: Path) -> bool:
    if not file_path.is_file():
        return False
    try:
        txt = file_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "<<<<<<< " in txt and ">>>>>>> " in txt


def _cleanup_stale_git_conflicts(base_dir: Path) -> list[str]:
    """Clear leftover rebase/merge states and unmerged (`UU`) index entries safely."""
    git_dir = base_dir / ".git"
    if (git_dir / "rebase-merge").exists() or (git_dir / "rebase-apply").exists():
        _run_cmd(["git", "rebase", "--abort"], base_dir, timeout=15.0)
    if (git_dir / "MERGE_HEAD").exists():
        _run_cmd(["git", "merge", "--abort"], base_dir, timeout=15.0)

    cleared: list[str] = []
    for rel in _unmerged_paths(base_dir):
        target = base_dir / rel
        if _has_conflict_markers(target):
            _run_cmd(["git", "checkout", "HEAD", "--", rel], base_dir, timeout=15.0)
        else:
            _run_cmd(["git", "reset", "--", rel], base_dir, timeout=15.0)
        cleared.append(rel)
    return cleared


def pull_latest_from_github(base_dir: Path, *, install_requirements: bool = True) -> GitSyncResult:
    """Pull latest updates from GitHub via Git or Zero-Git HTTP without overwriting config.json."""
    base_dir = Path(base_dir)
    err = _ensure_git_ready(base_dir)
    if err is not None:
        return _pull_latest_http(base_dir, install_requirements=install_requirements)

    branch = _current_branch(base_dir)
    if not _remote_branch_exists(base_dir, branch):
        return GitSyncResult(
            ok=True,
            changed=False,
            message="Repo GitHub masih kosong (belum ada branch di origin). Klik Upload dulu pertama kali.",
            commit_line=_latest_commit_line(base_dir),
        )

    _cleanup_stale_git_conflicts(base_dir)

    before_head = _head_hash(base_dir)
    pull_res = _run_cmd(["git", "pull", "--rebase", "--autostash", "origin", branch], base_dir, timeout=120.0)
    if pull_res.returncode != 0:
        _run_cmd(["git", "rebase", "--abort"], base_dir, timeout=10.0)
        detail = (pull_res.stderr or pull_res.stdout).strip()
        git_dir = base_dir / ".git"
        if (git_dir / "rebase-merge").exists() or (git_dir / "rebase-apply").exists():
            _run_cmd(["git", "rebase", "--abort"], base_dir, timeout=15.0)
        _cleanup_stale_git_conflicts(base_dir)
        return GitSyncResult(
            ok=False,
            changed=False,
            message=f"Gagal menarik update dari GitHub:\n{detail}",
        )

    post_conflicts = _cleanup_stale_git_conflicts(base_dir)

    _run_cmd(["git", "branch", f"--set-upstream-to=origin/{branch}", branch], base_dir, timeout=10.0)
    _ensure_local_config(base_dir)

    after_head = _head_hash(base_dir)
    commit_line = _latest_commit_line(base_dir)
    changed = bool(after_head and before_head != after_head)

    if changed and install_requirements and (base_dir / "requirements.txt").is_file():
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], base_dir, timeout=180.0)

    conflict_note = ""
    if post_conflicts:
        conflict_note = (
            f"\n(Konflik pada {', '.join(post_conflicts)} dipulihkan otomatis ke versi update agar aplikasi tetap bisa dibuka; cadangan lokal tersimpan di git stash.)"
        )

    if changed:
        return GitSyncResult(
            ok=True,
            changed=True,
            message=f"Update terbaru berhasil diunduh dari GitHub ({branch})!{conflict_note}",
            commit_line=commit_line,
        )
    return GitSyncResult(
        ok=True,
        changed=False,
        message=f"Sudah memakai versi terbaru ({branch}).",
        commit_line=commit_line,
    )


def push_changes_to_github(base_dir: Path, commit_message: str = "Update macro") -> GitSyncResult:
    """Stage safe files (never config.json), commit, sync if remote exists, and push to GitHub."""
    base_dir = Path(base_dir)
    err = _ensure_git_ready(base_dir)
    if err is not None:
        return GitSyncResult(ok=False, changed=False, message=err)

    msg = (commit_message or "").strip() or "Update macro"
    branch = _current_branch(base_dir)

    has_remote = _remote_branch_exists(base_dir, branch)
    if has_remote and not _head_hash(base_dir):
        fetch_res = _run_cmd(["git", "fetch", "origin", branch], base_dir, timeout=120.0)
        if fetch_res.returncode != 0:
            detail = (fetch_res.stderr or fetch_res.stdout).strip()
            return GitSyncResult(ok=False, changed=False, message=f"Gagal mengambil histori dari GitHub:\n{detail}")
        _run_cmd(["git", "reset", "--soft", f"origin/{branch}"], base_dir, timeout=15.0)
        _run_cmd(["git", "reset"], base_dir, timeout=15.0)
        _run_cmd(["git", "branch", f"--set-upstream-to=origin/{branch}", branch], base_dir, timeout=10.0)

    add_res = _run_cmd(["git", "add", "-A"], base_dir, timeout=30.0)
    if add_res.returncode != 0:
        detail = (add_res.stderr or add_res.stdout).strip()
        return GitSyncResult(ok=False, changed=False, message=f"Gagal git add:\n{detail}")

    # Extra safety guard so personal config.json is never staged.
    _run_cmd(["git", "reset", "--", "config.json"], base_dir, timeout=10.0)

    diff_res = _run_cmd(["git", "diff", "--cached", "--quiet"], base_dir, timeout=15.0)
    if diff_res.returncode != 0:
        commit_res = _run_cmd(["git", "commit", "-m", msg], base_dir, timeout=30.0)
        if commit_res.returncode != 0:
            detail = (commit_res.stderr or commit_res.stdout).strip()
            hint = ""
            if "Author identity unknown" in detail or "user.name" in detail or "user.email" in detail:
                hint = (
                    "\n\nSet dulu identitas Git sekali:\n"
                    'git config --global user.name "NamaKamu"\n'
                    'git config --global user.email "email@kamu.com"'
                )
            return GitSyncResult(ok=False, changed=False, message=f"Commit gagal:\n{detail}{hint}")

    if not has_remote:
        has_remote = _remote_branch_exists(base_dir, branch)
    if has_remote:
        sync_res = _run_cmd(["git", "pull", "--rebase", "--autostash", "origin", branch], base_dir, timeout=120.0)
        if sync_res.returncode != 0:
            detail = (sync_res.stderr or sync_res.stdout).strip()
            return GitSyncResult(ok=False, changed=False, message=f"Konflik / gagal sinkronisasi sebelum push:\n{detail}")
        ahead = _run_cmd(["git", "rev-list", "--count", f"origin/{branch}..HEAD"], base_dir, timeout=15.0)
        if ahead.returncode == 0 and ahead.stdout.strip() == "0":
            return GitSyncResult(
                ok=True,
                changed=False,
                message="Sudah sinkron — belum ada perubahan baru untuk di-upload.",
                commit_line=_latest_commit_line(base_dir),
            )
    else:
        if not _head_hash(base_dir):
            return GitSyncResult(
                ok=True,
                changed=False,
                message="Belum ada perubahan baru untuk di-upload.",
            )

    push_res = _run_cmd(["git", "push", "-u", "origin", branch], base_dir, timeout=120.0)
    if push_res.returncode != 0:
        detail = (push_res.stderr or push_res.stdout).strip()
        return GitSyncResult(ok=False, changed=False, message=f"Push ke GitHub gagal:\n{detail}")

    return GitSyncResult(
        ok=True,
        changed=True,
        message=f"Berhasil upload ke GitHub (branch {branch})!",
        commit_line=_latest_commit_line(base_dir),
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    base_dir = Path(__file__).resolve().parent.parent
    mode = args[0].lower() if args else "pull"
    if mode == "pull":
        res = pull_latest_from_github(base_dir, install_requirements=True)
    elif mode == "push":
        msg = " ".join(args[1:]).strip() or "Update macro"
        res = push_changes_to_github(base_dir, commit_message=msg)
    else:
        print("Penggunaan: python -m bot.git_sync [pull | push <catatan>]")
        return 1

    print(res.message)
    if res.commit_line:
        print(f"Commit: {res.commit_line}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
