#!/usr/bin/env python3
"""Mail the user when a task has stopped to wait for a yes. Runs as phone-agent-reminder.service.

It only reads the task database and never touches a task. Channels are the same ones the
health check uses (/etc/phone-agent/alert.env), so the website process never holds the mail
password. One message per question: nothing is sent when the user answers within a minute,
and the same question is never sent twice. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phone_agent_health import HEALTH_DIR, STATE_DIR, channels, deliver, load_state, save_state  # noqa: E402

SITE_URL = "https://agent.jianlizhineng.cn/"
WAITING = "awaiting_effect_confirmation"
CHECK_EVERY = 10
# Someone who is at the page answers within this time and needs no mail.
GRACE = 60
RETRY_EVERY = 60
GOAL_LIMIT = 100
# The goal of a login or payment task may hold a password or an account number.
PRIVATE_EFFECTS = {"authentication", "financial_transaction"}


def phone_name(device_id: str) -> str:
    number = device_id.rsplit("-", 1)[-1]
    return f"{int(number)} 号手机" if number.isdigit() else device_id


def waiting_questions(state_dir: Path = STATE_DIR) -> dict[str, dict]:
    """Every question now waiting for a yes, keyed so that a new question gets a new key."""
    connection = sqlite3.connect(f"file:{state_dir / 'runtime.sqlite3'}?mode=ro", uri=True, timeout=5)
    try:
        rows = connection.execute(
            "SELECT session_id, device_id, snapshot_json FROM runtime_sessions WHERE status=?", (WAITING,)).fetchall()
    finally:
        connection.close()
    found = {}
    for session_id, device_id, raw in rows:
        snapshot = json.loads(raw)
        scope = snapshot.get("effect_confirmation_scope")
        if not scope:  # already answered
            continue
        policy = snapshot.get("policy_decision") or {}
        found[f"{session_id}:{scope['revision']}:{scope['intent_digest']}"] = {
            "device_id": str(device_id),
            "goal": str(snapshot.get("raw_goal") or ""),
            "reason": str(policy.get("reason") or "下一步需要用户先确认。"),
            "effects": [str(item) for item in policy.get("effect_ids") or ()],
        }
    return found


def compose(question: dict, site_url: str = SITE_URL) -> str:
    phone = phone_name(question["device_id"])
    lines = [f"【手机自动点击器】{phone}在等你确认", question["reason"]]
    goal = " ".join(question["goal"].split())
    if goal and not PRIVATE_EFFECTS & set(question["effects"]):
        lines.append("任务：" + (goal if len(goal) <= GOAL_LIMIT else goal[:GOAL_LIMIT] + "…"))
    lines += [f"打开网页核对后再确认：{site_url}",
              "点确认后请让网页开着，等任务做完再关；不想继续就在网页上点“停止”。"]
    return "\n".join(lines)


class Reminder:
    """Decides what to send. `sent` survives a restart; the waiting times do not need to."""

    def __init__(self, sent: dict[str, float]) -> None:
        self.sent = dict(sent)
        self.first_seen: dict[str, float] = {}
        self.retry_at: dict[str, float] = {}

    def due(self, questions: dict[str, dict], now: float) -> list[str]:
        for known in (self.sent, self.first_seen, self.retry_at):
            for key in [key for key in known if key not in questions]:
                del known[key]
        return [key for key in questions
                if key not in self.sent
                and now - self.first_seen.setdefault(key, now) >= GRACE
                and now >= self.retry_at.get(key, 0.0)]

    def step(self, questions: dict[str, dict], now: float, send) -> bool:
        """Send what is due; return whether `sent` changed."""
        before = dict(self.sent)
        for key in self.due(questions, now):
            try:
                send(compose(questions[key]))
            except Exception as error:
                print(f"reminder not delivered, trying again: {error}", file=sys.stderr, flush=True)
                self.retry_at[key] = now + RETRY_EVERY
            else:
                self.sent[key] = now
        return self.sent != before


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print what is waiting now, send nothing")
    args = parser.parse_args(argv)
    if args.dry_run:
        for question in waiting_questions().values():
            print(compose(question), end="\n\n")
        return 0
    env = dict(os.environ)
    configured = channels(env)
    print(f"watching for tasks that wait for a yes; channels: {', '.join(configured) or 'none, journal only'}", flush=True)

    def send(text: str) -> None:
        print(f"sent {deliver(text, env)}: {text.splitlines()[0]}", flush=True)

    state_path = HEALTH_DIR / "reminder.json"
    reminder = Reminder(load_state(state_path))
    failing = False
    while True:
        try:
            if reminder.step(waiting_questions(), time.time(), send):
                save_state(state_path, reminder.sent)
            failing = False
        except Exception as error:  # a locked database or a full disk must not end the watch
            if not failing:
                print(f"check failed, still trying: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            failing = True
        time.sleep(CHECK_EVERY)


if __name__ == "__main__":
    raise SystemExit(main())
