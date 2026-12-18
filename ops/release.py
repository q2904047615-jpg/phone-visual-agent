"""Release one mainline commit to the server and the Windows connector together.

Run from a checkout on the Windows PC that hosts the connector:

  python ops/release.py deploy [--commit REF]          build, upload, run the tests on the server; stops there
  python ops/release.py deploy [--commit REF] --yes    ...then switch the server and the connector together
  python ops/release.py rollback --name NAME           undo the deploy NAME on both sides
  python ops/release.py status                         what runs where

A release is named <yyyymmdd>-<sha12> and holds poc/, ops/, trial.json and REVISION (the full sha), so the
revision shown on the website is the git commit. Only commits already on mainline can be
released: no hand-made patch stacks. The server side lives in ops/server/release_switch.sh;
it refuses to switch while a task or phone command is running, keeps a backup per release
and rolls itself back when the site does not come back.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
MAINLINE = "origin/codex/platform-policy-verifier-20261013"
REMOTE_RELEASES = "/opt/phone-agent/releases"
CONNECTOR_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "PhoneVisualAgent" / "connector"
CONNECTOR_TASK = "PhoneVisualAgent-DeviceConnector"
# The scheduled task runs this copy, not the one inside a release.
LAUNCHER = "windows_connector_start.py"
BUILD_DIR = Path(tempfile.gettempdir()) / "phone-agent-releases"
NAME = re.compile(r"^\d{8}-[0-9a-f]{12}$")
BUNDLED = ("poc", "ops", "trial.json")
TEST_ENV = ("ROBOT_WEB_MOCK=1 ROBOT_WEB_NO_BROWSER=1 DASHSCOPE_API_KEY= PYTHONUTF8=1 "
            "PHONE_VISUAL_AGENT_LEASE_DIR=/tmp/reltest-lease-{name} PYTHONPATH=.")


class ReleaseError(RuntimeError):
    pass


def say(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True)
    if done.returncode:
        raise ReleaseError(f"git {' '.join(args)}: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout.decode("utf-8").strip()


def resolve(ref: str) -> str:
    sha = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    if subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", sha, MAINLINE]).returncode:
        raise ReleaseError(f"{sha[:12]} is not on {MAINLINE}; merge it first (or git fetch)")
    return sha


def release_name(sha: str, when: datetime | None = None) -> str:
    return f"{(when or datetime.now()):%Y%m%d}-{sha[:12]}"


def build(sha: str, name: str, out_dir: Path = BUILD_DIR) -> Path:
    """poc/, ops/ and trial.json exactly as committed (no line-ending conversion), plus REVISION.

    trial.json sits at the repo root and web/shared.py reads it at import time.
    """
    archive = subprocess.run(["git", "-C", str(REPO), "-c", "core.autocrlf=false", "archive", "--format=tar", sha, *BUNDLED],
                             capture_output=True)
    if archive.returncode:
        raise ReleaseError(archive.stderr.decode("utf-8", "replace"))
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.tgz"
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as source, tarfile.open(target, "w:gz") as bundle:
        for member in source.getmembers():
            bundle.addfile(member, source.extractfile(member) if member.isfile() else None)
        revision = (sha + "\n").encode("ascii")
        info = tarfile.TarInfo("REVISION")
        info.size, info.mtime, info.mode = len(revision), int(time.time()), 0o644
        bundle.addfile(info, io.BytesIO(revision))
    return target


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Server:
    def __init__(self, config: dict):
        self.ssh, self.key, self.host = config["ssh_executable"], config["ssh_key"], config["ssh_host"]
        self.scp = str(Path(self.ssh).with_name("scp.exe"))
        self.options = ["-i", self.key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]

    def run(self, command: str, *, timeout: int = 300, check: bool = True, echo: bool = False) -> tuple[int, str]:
        done = subprocess.run([self.ssh, *self.options, self.host, command], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)
        output = (done.stdout + done.stderr).rstrip()
        if echo and output:
            print(output, flush=True)
        if check and done.returncode:
            raise ReleaseError(f"server command failed ({done.returncode}): {command[:80]}\n{output[-1500:]}")
        return done.returncode, output

    def upload(self, local: Path, remote: str) -> None:
        done = subprocess.run([self.scp, *self.options, str(local), f"{self.host}:{remote}"],
                              capture_output=True, text=True, timeout=900)
        if done.returncode:
            raise ReleaseError(f"upload failed: {done.stderr.strip()}")


def unpack_on_server(server: Server, bundle: Path, name: str) -> None:
    remote_tgz = f"/tmp/{name}.tgz"
    server.upload(bundle, remote_tgz)
    rel = f"{REMOTE_RELEASES}/{name}"
    server.run(
        f"set -e; echo '{sha256(bundle)}  {remote_tgz}' | sha256sum -c --quiet; "
        f"test ! -e {rel} || {{ echo 'release folder exists: {rel}'; exit 1; }}; "
        f"mkdir {rel}; tar -xzf {remote_tgz} -C {rel}; rm -f {remote_tgz}; "
        f"/opt/phone-agent/venv/bin/python -m compileall -q {rel}/poc >/dev/null; "
        f"find {rel} -name __pycache__ -type d -prune -exec rm -rf {{}} +; "
        f"test -f {rel}/REVISION -a -d {rel}/poc -a -f {rel}/ops/server/release_switch.sh")


def test_on_server(server: Server, name: str) -> None:
    rel, copy = f"{REMOTE_RELEASES}/{name}", f"/tmp/reltest-{name}"
    env = TEST_ENV.format(name=name)
    code, output = server.run(
        f"rm -rf {copy} /tmp/reltest-lease-{name} && mkdir -p /tmp/reltest-lease-{name} && cp -r {rel} {copy} && "
        f"cd {copy}/poc && {env} nice -n 10 /opt/phone-agent/venv/bin/python -m unittest discover "
        f"-s tests -t tests -p 'test_*.py' > {copy}.log 2>&1; rc=$?; tail -4 {copy}.log; "
        f"grep -E '^(FAIL|ERROR):' {copy}.log | head -20; rm -rf {copy} /tmp/reltest-lease-{name}; exit $rc",
        timeout=1800, check=False)
    print(output, flush=True)
    if code:
        raise ReleaseError(f"tests failed on the server (full log /tmp/reltest-{name}.log)")


def powershell(command: str) -> str:
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if done.returncode:
        raise ReleaseError(f"powershell failed: {done.stderr.strip()[:500]}")
    return done.stdout.strip()


def connector_running() -> bool:
    count = powershell("@(Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe' OR Name='python.exe'\" | "
                       "Where-Object { $_.CommandLine -like '*windows_connector_start.py*' }).Count")
    return int(count or 0) > 0


def stop_connector() -> None:
    powershell(f"Stop-ScheduledTask -TaskName '{CONNECTOR_TASK}'")
    for _ in range(30):
        if not connector_running():
            return
        time.sleep(1)
    raise ReleaseError("the connector did not stop within 30 s; nothing switched on this PC")


def start_connector(revision: str, log_path: Path, timeout: int = 90) -> None:
    started = datetime.now().replace(microsecond=0)
    powershell(f"Start-ScheduledTask -TaskName '{CONNECTOR_TASK}'")
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(3)
        for line in log_lines_since(log_path, started):
            if f"connector_started revision={revision}" in line:
                return
            if " ERROR " in line:
                raise ReleaseError(f"connector failed to start: {line.strip()}")
    raise ReleaseError(f"no 'connector_started revision={revision}' in {log_path} within {timeout} s")


def log_lines_since(path: Path, since: datetime) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]
    except OSError:
        return []
    found = []
    for line in lines:
        try:
            if datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S") >= since:
                found.append(line)
        except ValueError:
            continue
    return found


def backup_journal(journal: Path, target: Path) -> None:
    source = sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)
    copy = sqlite3.connect(target)
    try:
        source.backup(copy)
        if copy.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise ReleaseError("journal backup failed its integrity check")
    finally:
        copy.close()
        source.close()


def install_connector_release(bundle: Path, sha: str, releases: Path) -> Path:
    root = releases / sha
    if root.exists():
        if (root / "REVISION").read_text(encoding="ascii").strip() != sha:
            raise ReleaseError(f"{root} exists with another REVISION")
        return root
    staging = releases / f"{sha}.partial"
    with tarfile.open(bundle) as source:
        members = [m for m in source.getmembers() if m.name.startswith("poc/") or m.name in ("REVISION", "trial.json")]
        source.extractall(staging, members=members, filter="data")
    staging.rename(root)
    return root


def switch_connector(bundle: Path, sha: str, name: str) -> dict:
    config_path = CONNECTOR_DIR / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    config_backup = CONNECTOR_DIR / f"config.before-{name}.json"
    journal = Path(config["journal"])
    journal_backup = journal.with_name(f"{journal.name}.before-{name}")
    if config_backup.exists() or journal_backup.exists():
        raise ReleaseError(f"backup for {name} already exists in {CONNECTOR_DIR}")
    root = install_connector_release(bundle, sha, CONNECTOR_DIR / "releases")
    config_backup.write_text(config_path.read_text(encoding="utf-8-sig"), encoding="utf-8")
    backup_journal(journal, journal_backup)
    launcher_backup = install_launcher(root, name, CONNECTOR_DIR)
    config.update(release_root=str(root), revision=sha, server_release=f"{REMOTE_RELEASES}/{name}/poc")
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    start_connector(sha, Path(config["log"]))
    return {"release_root": str(root), "config_backup": str(config_backup), "journal_backup": str(journal_backup),
            "launcher_backup": str(launcher_backup) if launcher_backup else None}


def install_launcher(root: Path, name: str, connector_dir: Path) -> Path | None:
    """Put the release's launcher where the scheduled task runs it; keep the old one for rollback."""
    launcher = connector_dir / LAUNCHER
    backup = connector_dir / f"{LAUNCHER}.before-{name}"
    new = (root / "poc" / "scripts" / LAUNCHER).read_bytes()
    if launcher.exists():
        if launcher.read_bytes() == new:
            return None
        backup.write_bytes(launcher.read_bytes())
    launcher.write_bytes(new)
    return backup if backup.exists() else None


def restore_connector(name: str, *, restore_journal: bool) -> None:
    config_path = CONNECTOR_DIR / "config.json"
    config_backup = CONNECTOR_DIR / f"config.before-{name}.json"
    if not config_backup.exists():
        raise ReleaseError(f"missing {config_backup}")
    if connector_running():
        stop_connector()
    old = json.loads(config_backup.read_text(encoding="utf-8-sig"))
    if restore_journal:
        journal = Path(old["journal"])
        journal_backup = journal.with_name(f"{journal.name}.before-{name}")
        if journal_backup.exists():
            backup_journal(journal_backup, journal)
    config_path.write_text(config_backup.read_text(encoding="utf-8-sig"), encoding="utf-8")
    launcher_backup = CONNECTOR_DIR / f"{LAUNCHER}.before-{name}"
    if launcher_backup.exists():
        (CONNECTOR_DIR / LAUNCHER).write_bytes(launcher_backup.read_bytes())
    start_connector(old["revision"], Path(old["log"]))


def load_server() -> Server:
    return Server(json.loads((CONNECTOR_DIR / "config.json").read_text(encoding="utf-8-sig")))


def deploy(args) -> int:
    sha = resolve(args.commit)
    name = release_name(sha)
    server = load_server()
    say(f"release {name} = {sha}")
    code, live = server.run("readlink -f /opt/phone-agent/current", check=False)
    if live.strip() == f"{REMOTE_RELEASES}/{name}/poc":
        say("already live"); return 0
    bundle = build(sha, name)
    say(f"built {bundle} ({bundle.stat().st_size // 1024} KB)")
    code, _ = server.run(f"test -d {REMOTE_RELEASES}/{name}", check=False)
    if code:
        unpack_on_server(server, bundle, name)
        say(f"unpacked on the server: {REMOTE_RELEASES}/{name}")
    else:
        say(f"already on the server: {REMOTE_RELEASES}/{name}")
    if not args.skip_tests:
        say("running the full test suite on the server (a few minutes)")
        test_on_server(server, name)
    if not args.yes:
        say("stopped before switching; run again with --yes to switch the server and the connector")
        return 0
    switch_script = f"{REMOTE_RELEASES}/{name}/ops/server/release_switch.sh"
    code, output = server.run(f"sudo -n bash {switch_script} idle", check=False)
    if code:
        raise ReleaseError(f"server not idle, nothing changed: {output}")
    say("stopping the connector on this PC")
    stop_connector()
    say("switching the server")
    code, output = server.run(f"sudo -n bash {switch_script} switch {name}", timeout=600, check=False, echo=True)
    if code:
        say("server switch failed; starting the old connector again")
        old = json.loads((CONNECTOR_DIR / "config.json").read_text(encoding="utf-8-sig"))
        start_connector(old["revision"], Path(old["log"]))
        return 2
    say("switching the connector on this PC")
    try:
        result = switch_connector(bundle, sha, name)
    except Exception as error:
        say(f"connector switch failed: {error}; rolling back both sides")
        server.run(f"sudo -n bash {switch_script} rollback {name}", timeout=600, check=False, echo=True)
        if (CONNECTOR_DIR / f"config.before-{name}.json").exists():
            restore_connector(name, restore_journal=True)
        else:
            old = json.loads((CONNECTOR_DIR / "config.json").read_text(encoding="utf-8-sig"))
            start_connector(old["revision"], Path(old["log"]))
        return 3
    say(f"connector started on {sha[:12]} ({result['release_root']})")
    _, health = server.run("python3 /opt/phone-agent/state/maintenance/phone_agent_health.py --dry-run", check=False)
    print(health, flush=True)
    say(f"done. Roll back with: python ops/release.py rollback --name {name}")
    return 0


def rollback(args) -> int:
    if not NAME.match(args.name):
        raise ReleaseError("--name must look like 20261218-0123456789ab")
    server = load_server()
    say(f"rolling back {args.name} on the server")
    code, _ = server.run(f"sudo -n bash {REMOTE_RELEASES}/{args.name}/ops/server/release_switch.sh rollback {args.name}",
                         timeout=600, check=False, echo=True)
    if code:
        raise ReleaseError("server rollback failed; connector left as is")
    say("restoring the connector's previous release on this PC")
    restore_connector(args.name, restore_journal=True)
    say("rolled back")
    return 0


def status(_args) -> int:
    server = load_server()
    _, live = server.run("p=$(readlink -f /opt/phone-agent/current); echo $p; cat $(dirname $p)/REVISION 2>/dev/null; "
                         "grep -h '^ROBOT_CODE_REVISION=' /etc/phone-agent/phone-agent-owner.env 2>/dev/null || sudo -n grep -h '^ROBOT_CODE_REVISION=' /etc/phone-agent/phone-agent-owner.env",
                         check=False)
    config = json.loads((CONNECTOR_DIR / "config.json").read_text(encoding="utf-8-sig"))
    print("server:", live.replace("\n", " | "))
    print("connector revision:", config["revision"])
    print("connector expects server release:", config["server_release"])
    print("connector running:", connector_running())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("--commit", default=MAINLINE)
    d.add_argument("--skip-tests", action="store_true")
    d.add_argument("--yes", action="store_true", help="switch the server and the connector after the tests")
    r = sub.add_parser("rollback")
    r.add_argument("--name", required=True)
    sub.add_parser("status")
    args = parser.parse_args(argv)
    try:
        return {"deploy": deploy, "rollback": rollback, "status": status}[args.command](args)
    except ReleaseError as error:
        say(f"STOPPED: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
