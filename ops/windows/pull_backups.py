"""Copy the newest complete server backup to this Windows PC and check it.

Runs daily from the PhoneVisualAgent-BackupPull scheduled task (install_backup_pull_task.ps1).
SSH settings come from the connector's config.json, so no new keys or passwords are needed.

1. Find the newest complete set (one with manifest.json) on the server.
2. Copy it into <dest>/<set>.partial, compare file sizes with the server, then restore
   every database into a temporary folder and run SQLite integrity checks on it.
3. Rename the copy to <dest>/<set>, keep the newest KEEP_LOCAL sets made by this script.
4. Tell the server: write /opt/phone-agent/state/health/offsite.json, which the server's
   health check reads to alert when the off-site copy gets old.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parents[1] / "poc" / "evals"):
    if (candidate / "production_backup.py").is_file():
        sys.path.insert(0, str(candidate))
        break
from production_backup import DATABASES, restore_drill  # noqa: E402

REMOTE_BACKUPS = "/opt/phone-agent/state/backups"
REMOTE_HEALTH = "/opt/phone-agent/state/health"
SET_NAME = re.compile(r"^production-\d{8}T\d{12}Z$")
KEEP_LOCAL = 7
CONNECTOR_CONFIG = Path(os.environ.get("LOCALAPPDATA", "")) / "PhoneVisualAgent" / "connector" / "config.json"
DEFAULT_DEST = Path(r"D:\PhoneAgentBackups")
DEFAULT_LOG = Path(os.environ.get("LOCALAPPDATA", "")) / "PhoneVisualAgent" / "backup-pull" / "pull.log"


class PullError(RuntimeError):
    pass


def log(path: Path | None, message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class Remote:
    def __init__(self, ssh: str, key: str, host: str):
        self.ssh, self.key, self.host = ssh, key, host
        self.scp = str(Path(ssh).with_name("scp.exe" if ssh.lower().endswith(".exe") else "scp"))
        self.options = ["-i", key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]

    def run(self, command: str, stdin: str | None = None) -> str:
        done = subprocess.run([self.ssh, *self.options, self.host, command], input=stdin,
                              capture_output=True, text=True, encoding="utf-8", timeout=300)
        if done.returncode != 0:
            raise PullError(f"ssh failed ({done.returncode}): {done.stderr.strip()[:300]}")
        return done.stdout

    def copy_dir(self, remote_dir: str, local_dir: Path) -> None:
        done = subprocess.run([self.scp, *self.options, "-r", "-p", f"{self.host}:{remote_dir}", str(local_dir)],
                              capture_output=True, text=True, encoding="utf-8", timeout=3600)
        if done.returncode != 0:
            raise PullError(f"scp failed ({done.returncode}): {done.stderr.strip()[:300]}")


def remote_sets(remote: Remote) -> dict[str, dict[str, int]]:
    """Complete sets on the server: {set name: {file name: size}}."""
    listing = remote.run(
        f"cd {REMOTE_BACKUPS} && for d in production-*/; do d=${{d%/}}; "
        "[ -f \"$d/manifest.json\" ] && stat -c '%n %s' \"$d\"/*; done; true")
    sets: dict[str, dict[str, int]] = {}
    for line in listing.splitlines():
        path, _, size = line.rpartition(" ")
        name, _, file_name = path.partition("/")
        if SET_NAME.match(name) and file_name and size.isdigit():
            sets.setdefault(name, {})[file_name] = int(size)
    return {name: files for name, files in sets.items() if "manifest.json" in files and set(DATABASES) <= set(files)}


def local_sets(dest: Path) -> list[Path]:
    return sorted(p for p in dest.iterdir() if p.is_dir() and SET_NAME.match(p.name)
                  and (p / "manifest.json").is_file() and (p / "verify.json").is_file())


def verify_copy(folder: Path, sizes: dict[str, int]) -> dict:
    for name, size in sizes.items():
        local = folder / name
        if not local.is_file() or local.stat().st_size != size:
            raise PullError(f"{name}: size {local.stat().st_size if local.is_file() else 'missing'} != server {size}")
    with tempfile.TemporaryDirectory(prefix="restore-check-") as scratch:
        return restore_drill(folder, Path(scratch) / "restored")


def prune(dest: Path, keep: int, log_path: Path | None) -> list[str]:
    removed = []
    for old in local_sets(dest)[:-keep]:
        shutil.rmtree(old)
        removed.append(old.name)
    for stale in dest.glob("production-*.partial"):
        if time.time() - stale.stat().st_mtime > 86400:
            shutil.rmtree(stale, ignore_errors=True)
            removed.append(stale.name)
    if removed:
        log(log_path, f"removed old local copies: {', '.join(removed)}")
    return removed


def pull(remote: Remote, dest: Path, *, keep: int = KEEP_LOCAL, log_path: Path | None = None) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    sets = remote_sets(remote)
    if not sets:
        raise PullError("no complete backup set on the server")
    newest = max(sets)
    final = dest / newest
    if final.is_dir() and (final / "verify.json").is_file():
        log(log_path, f"{newest} already copied and checked")
        verification = json.loads((final / "verify.json").read_text(encoding="utf-8"))
    else:
        partial = dest / f"{newest}.partial"
        if partial.exists():
            shutil.rmtree(partial)
        log(log_path, f"copying {newest} ({sum(sets[newest].values()) // 1024 ** 2} MB)")
        remote.copy_dir(f"{REMOTE_BACKUPS}/{newest}", partial)
        verification = verify_copy(partial, sets[newest])
        (partial / "verify.json").write_text(json.dumps({**verification, "checked_at": time.time()}, indent=2), encoding="utf-8")
        if final.exists():
            shutil.rmtree(final)
        partial.rename(final)
        log(log_path, f"{newest} copied, integrity {verification['integrity']}")
    removed = prune(dest, keep, log_path)
    record = {"set": newest, "pulled_at": time.time(), "integrity": verification.get("integrity"),
              "local_copies": [p.name for p in local_sets(dest)]}
    remote.run(f"mkdir -p {REMOTE_HEALTH} && cat > {REMOTE_HEALTH}/offsite.json.tmp && "
               f"mv {REMOTE_HEALTH}/offsite.json.tmp {REMOTE_HEALTH}/offsite.json", stdin=json.dumps(record))
    return {**record, "removed": removed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy the newest server backup to this PC")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--config", type=Path, default=CONNECTOR_CONFIG)
    parser.add_argument("--keep", type=int, default=KEEP_LOCAL)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args(argv)
    if args.keep < 1:
        parser.error("--keep must be at least 1")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    remote = Remote(config["ssh_executable"], config["ssh_key"], config["ssh_host"])
    try:
        result = pull(remote, args.dest, keep=args.keep, log_path=args.log)
    except Exception as error:
        log(args.log, f"FAILED: {type(error).__name__}: {error}")
        return 1
    log(args.log, f"OK {result['set']}; local copies {len(result['local_copies'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
