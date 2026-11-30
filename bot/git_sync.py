"""Safe GitHub pull/push helpers for in-app HUD buttons and batch scripts."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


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


def check_update_available(base_dir: Path) -> UpdateCheckResult:
    """Non-destructively fetch remote metadata and report if origin is ahead of HEAD."""
    base_dir = Path(base_dir)
    err = _ensure_git_ready(base_dir)
    if err is not None:
        return UpdateCheckResult(available=False, error=err)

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


def pull_latest_from_github(base_dir: Path, *, install_requirements: bool = True) -> GitSyncResult:
    """Pull latest updates from GitHub without overwriting local config.json."""
    base_dir = Path(base_dir)
    err = _ensure_git_ready(base_dir)
    if err is not None:
        return GitSyncResult(ok=False, changed=False, message=err)

    branch = _current_branch(base_dir)
    if not _remote_branch_exists(base_dir, branch):
        return GitSyncResult(
            ok=True,
            changed=False,
            message="Repo GitHub masih kosong (belum ada branch di origin). Klik Upload dulu pertama kali.",
            commit_line=_latest_commit_line(base_dir),
        )

    before_head = _head_hash(base_dir)
    pull_res = _run_cmd(["git", "pull", "--rebase", "--autostash", "origin", branch], base_dir, timeout=120.0)
    if pull_res.returncode != 0:
        detail = (pull_res.stderr or pull_res.stdout).strip()
        return GitSyncResult(
            ok=False,
            changed=False,
            message=f"Gagal menarik update dari GitHub:\n{detail}",
        )

    _run_cmd(["git", "branch", f"--set-upstream-to=origin/{branch}", branch], base_dir, timeout=10.0)
    _ensure_local_config(base_dir)

    after_head = _head_hash(base_dir)
    commit_line = _latest_commit_line(base_dir)
    changed = bool(after_head and before_head != after_head)

    if changed and install_requirements and (base_dir / "requirements.txt").is_file():
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], base_dir, timeout=180.0)

    if changed:
        return GitSyncResult(
            ok=True,
            changed=True,
            message=f"Update terbaru berhasil diunduh dari GitHub ({branch})!",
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
