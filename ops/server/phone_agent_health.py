#!/usr/bin/env python3
"""Server health checks with alerts. phone-agent-healthcheck.timer runs this every 5 minutes.

Checks: the website answers ready, free disk space, the nightly backup, the Windows
connector's last contact, and the off-site copy on the Windows PC.

An alert goes out when a check turns bad or good again, and every 12 hours while one
stays bad. Channels come from /etc/phone-agent/alert.env (see ops/README.md): a WeCom
group-robot webhook, SMTP mail, or both. With neither, the message only goes to the
journal. Standard library only, so it still runs when the app's venv is broken.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.message import EmailMessage
import json
import os
from pathlib import Path
import shutil
import smtplib
import socket
import sqlite3
import ssl
import subprocess
import sys
import time
import urllib.request

API_URL = "http://127.0.0.1:8765/api/session"
STATE_DIR = Path("/opt/phone-agent/state/runtime")
BACKUP_DIR = Path("/opt/phone-agent/state/backups")
HEALTH_DIR = Path("/opt/phone-agent/state/health")

MIN_FREE_BYTES = 5 * 1024 ** 3
BACKUP_MAX_AGE = 30 * 3600
CONNECTOR_MAX_SILENCE = 2 * 3600
OFFSITE_MAX_AGE = 50 * 3600
REMIND_EVERY = 12 * 3600
# remote_connector stores each accepted request nonce with expires_at = now + 180 s.
NONCE_TTL = 180

LABELS = {"api": "网站", "disk": "硬盘", "backup": "备份", "connector": "连接器", "offsite": "异地备份"}


def _ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{seconds // 60} 分钟"
    if seconds < 48 * 3600:
        return f"{seconds // 3600} 小时 {seconds % 3600 // 60} 分"
    return f"{seconds // 86400} 天"


def _local(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")


def check_api(url: str = API_URL) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # any failure to answer is the finding
        return False, f"打不开（{type(error).__name__}）"
    if body.get("ready") is True and not body.get("startup_error"):
        return True, "正常"
    return False, f"没有就绪：{body.get('startup_error') or 'ready=false'}"


def check_disk(path: Path = STATE_DIR, minimum: int = MIN_FREE_BYTES) -> tuple[bool, str]:
    usage = shutil.disk_usage(path)
    detail = f"剩余 {usage.free / 1024 ** 3:.1f} GB（已用 {usage.used * 100 // usage.total}%）"
    return usage.free >= minimum, detail


def newest_backup(backup_dir: Path) -> tuple[str, float] | None:
    best = None
    for manifest in backup_dir.glob("production-*/manifest.json"):
        try:
            created = datetime.fromisoformat(json.loads(manifest.read_text(encoding="utf-8"))["created_utc"]).timestamp()
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if best is None or created > best[1]:
            best = (manifest.parent.name, created)
    return best


def last_backup_run_failed() -> bool:
    try:
        result = subprocess.run(["systemctl", "show", "phone-agent-backup.service", "-p", "Result", "--value"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(result) and result != "success"


def check_backup(backup_dir: Path = BACKUP_DIR, now: float | None = None,
                 run_failed=last_backup_run_failed) -> tuple[bool, str]:
    now = time.time() if now is None else now
    newest = newest_backup(backup_dir)
    if newest is None:
        return False, "没有任何完整的备份"
    age = now - newest[1]
    detail = f"最近一次成功是 {_ago(age)}前（{_local(newest[1])}）"
    if run_failed():
        return False, "最近一次备份失败；" + detail
    return age <= BACKUP_MAX_AGE, detail


def check_connector(state_dir: Path = STATE_DIR, now: float | None = None) -> tuple[bool, str]:
    now = time.time() if now is None else now
    database = state_dir / "connector.sqlite3"
    try:
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=5)
        try:
            row = connection.execute("SELECT MAX(expires_at) FROM connector_nonces").fetchone()
        finally:
            connection.close()
    except sqlite3.Error as error:
        return False, f"读不了连接器记录（{error}）"
    if not row or row[0] is None:
        return False, "还没有连过服务器"
    silence = now - (float(row[0]) - NONCE_TTL)
    if silence <= CONNECTOR_MAX_SILENCE:
        return True, "在线"
    return False, f"已经 {_ago(silence)}没有连上服务器（如果是你主动停的，可以不管）"


def check_offsite(health_dir: Path = HEALTH_DIR, now: float | None = None) -> tuple[bool, str]:
    now = time.time() if now is None else now
    try:
        record = json.loads((health_dir / "offsite.json").read_text(encoding="utf-8"))
        pulled = float(record["pulled_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return False, "这台服务器的备份还没有复制到电脑上"
    age = now - pulled
    detail = f"电脑上最新的一份是 {record.get('set', '?')}，{_ago(age)}前复制"
    return age <= OFFSITE_MAX_AGE, detail


def run_checks(now: float | None = None) -> dict[str, tuple[bool, str]]:
    now = time.time() if now is None else now
    return {
        "api": check_api(),
        "disk": check_disk(),
        "backup": check_backup(now=now),
        "connector": check_connector(now=now),
        "offsite": check_offsite(now=now),
    }


def plan_alert(results: dict[str, tuple[bool, str]], state: dict, now: float) -> tuple[list[str], list[str], dict]:
    """Return (problems, recovered, new_state). new_state assumes the alert gets delivered."""
    problems, recovered, new_state = [], [], {}
    for name, (ok, detail) in results.items():
        old = state.get(name, {"notified_ok": True, "last_alert": 0.0})
        entry = {"ok": ok, "detail": detail, "notified_ok": old.get("notified_ok", True),
                 "last_alert": float(old.get("last_alert", 0.0))}
        if not ok and (entry["notified_ok"] or now - entry["last_alert"] >= REMIND_EVERY):
            problems.append(f"- {LABELS[name]}：{detail}")
            entry.update(notified_ok=False, last_alert=now)
        elif ok and not entry["notified_ok"]:
            recovered.append(f"- {LABELS[name]}：{detail}")
            entry.update(notified_ok=True, last_alert=now)
        new_state[name] = entry
    return problems, recovered, new_state


def compose(problems: list[str], recovered: list[str], host: str) -> str:
    lines = [f"【手机自动点击器】服务器 {host}，{datetime.now().strftime('%m-%d %H:%M')}"]
    if problems:
        lines += [f"有 {len(problems)} 个问题：", *problems]
    if recovered:
        lines += ["已恢复：", *recovered]
    return "\n".join(lines)


def send_wecom(webhook: str, text: str) -> None:
    payload = json.dumps({"msgtype": "text", "text": {"content": text}}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(webhook, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        reply = json.loads(response.read().decode("utf-8"))
    if reply.get("errcode") != 0:
        raise RuntimeError(f"wecom errcode {reply.get('errcode')}: {reply.get('errmsg')}")


def send_mail(env: dict, text: str) -> None:
    message = EmailMessage()
    message["Subject"] = text.splitlines()[0]
    message["From"] = env["ALERT_SMTP_USER"]
    message["To"] = env["ALERT_EMAIL_TO"]
    message.set_content(text)
    port = int(env.get("ALERT_SMTP_PORT") or 465)
    with smtplib.SMTP_SSL(env["ALERT_SMTP_HOST"], port, context=ssl.create_default_context(), timeout=20) as smtp:
        smtp.login(env["ALERT_SMTP_USER"], env["ALERT_SMTP_PASSWORD"])
        smtp.send_message(message)


def channels(env: dict) -> list[str]:
    found = []
    if env.get("ALERT_WECOM_WEBHOOK"):
        found.append("wecom")
    if all(env.get(k) for k in ("ALERT_SMTP_HOST", "ALERT_SMTP_USER", "ALERT_SMTP_PASSWORD", "ALERT_EMAIL_TO")):
        found.append("mail")
    return found


def deliver(text: str, env: dict) -> list[str]:
    """Send on every configured channel; return the names that worked. Raises if all failed."""
    configured, sent, errors = channels(env), [], []
    for name in configured:
        try:
            send_wecom(env["ALERT_WECOM_WEBHOOK"], text) if name == "wecom" else send_mail(env, text)
            sent.append(name)
        except Exception as error:
            errors.append(f"{name}: {type(error).__name__}: {error}")
    if configured and not sent:
        raise RuntimeError("; ".join(errors))
    for line in errors:
        print("alert channel failed:", line, file=sys.stderr)
    return sent


def read_env_file(path: Path) -> dict:
    """KEY=VALUE lines as systemd's EnvironmentFile reads them (no shell quoting or expansion)."""
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"')
    return values


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the checks, send nothing, keep state")
    parser.add_argument("--test-alert", action="store_true", help="send one test message on every channel")
    parser.add_argument("--env-file", type=Path, help="read alert settings from this file (systemd passes them in the environment)")
    args = parser.parse_args(argv)
    env, host = dict(os.environ), socket.gethostname()
    if args.env_file:
        env.update(read_env_file(args.env_file))
    if args.test_alert:
        if not channels(env):
            print("no alert channel configured in /etc/phone-agent/alert.env", file=sys.stderr)
            return 2
        sent = deliver(compose(["- 测试：这是一条测试提醒，收到说明提醒通道正常"], [], host), env)
        print(json.dumps({"sent": sent}))
        return 0
    now = time.time()
    results = run_checks(now)
    report = {name: {"ok": ok, "detail": detail} for name, (ok, detail) in results.items()}
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if all(ok for ok, _ in results.values()) else 1
    state_path = HEALTH_DIR / "state.json"
    problems, recovered, new_state = plan_alert(results, load_state(state_path), now)
    if problems or recovered:
        text = compose(problems, recovered, host)
        print(text)
        try:
            sent = deliver(text, env)
        except Exception as error:
            # Keep the old state so the next run tries again.
            print(f"alert not delivered: {error}", file=sys.stderr)
            save_state(state_path, {**load_state(state_path), "_last_report": report})
            return 1
        if not sent:
            print("no alert channel configured; message only in the journal", file=sys.stderr)
    save_state(state_path, {**new_state, "_last_report": report})
    return 0 if all(ok for ok, _ in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
