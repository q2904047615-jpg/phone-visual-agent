#!/bin/bash
# Server side of ops/release.py. Run as root:
#   release_switch.sh idle                 exit 0 when no task is running and no phone command is pending
#   release_switch.sh switch <name>        back up, install ops files, point current at releases/<name>/poc,
#                                          restart executor then API; roll back by itself if not ready
#   release_switch.sh rollback <name>      undo the switch to <name> from its backup folder
# <name> is a folder under /opt/phone-agent/releases holding poc/, ops/ and REVISION (a full git sha).
set -u
ROOT=/opt/phone-agent
STATE=$ROOT/state
MAINT=$STATE/maintenance
PY=$ROOT/venv/bin/python
ENVS="/etc/phone-agent/phone-agent-owner.env /etc/phone-agent/phone-agent-ingress.env"
UNITS="phone-agent.service phone-agent-executor.service phone-agent-backup.service phone-agent-backup.timer phone-agent-healthcheck.service phone-agent-healthcheck.timer phone-agent-reminder.service"

die() { echo "ERROR: $*"; exit 1; }

idle() {
  "$PY" - <<'EOF'
import sqlite3, sys, time
def ro(name):
    return sqlite3.connect(f"file:/opt/phone-agent/state/runtime/{name}?mode=ro", uri=True, timeout=5)
busy = []
terminal = ("succeeded", "blocked", "failed", "cancelled")
with ro("runtime.sqlite3") as db:
    busy += [f"task {sid[:8]} {status}" for sid, status in db.execute(
        f"SELECT session_id, status FROM runtime_sessions WHERE status NOT IN ({','.join('?' * len(terminal))})", terminal)]
# An open website tab keeps polling these; they never move the arm or touch the phone.
read_only = ("device_status", "capture_preview", "tool_describe", "text_status")
with ro("connector.sqlite3") as db:
    busy += [f"phone command {op} {status}" for op, status in db.execute(
        "SELECT operation, status FROM connector_commands_v2 WHERE status IN ('queued','claimed') AND expires_at > ? "
        f"AND operation NOT IN ({','.join('?' * len(read_only))})", (time.time(), *read_only))]
if busy:
    print("busy:", "; ".join(busy))
    sys.exit(1)
print("idle")
EOF
}

set_revision() {  # edit only the ROBOT_CODE_REVISION line of each env file
  for f in $ENVS; do
    "$PY" - "$f" "$1" <<'EOF' || return 1
import sys
path, revision = sys.argv[1], sys.argv[2]
lines = open(path, encoding="utf-8").read().splitlines(keepends=True)
hits = [i for i, line in enumerate(lines) if line.startswith("ROBOT_CODE_REVISION=")]
assert len(hits) == 1, (path, hits)
lines[hits[0]] = f"ROBOT_CODE_REVISION={revision}\n"
open(path, "w", encoding="utf-8").write("".join(lines))
EOF
  done
}

point_current() { ln -sfn "$1" $ROOT/current.next && mv -T $ROOT/current.next $ROOT/current && echo "current -> $(readlink $ROOT/current)"; }
restart() { systemctl restart phone-agent-executor.service && systemctl restart phone-agent.service; }
wait_ready() {
  for i in $(seq 1 45); do
    if curl -s -m 3 http://127.0.0.1:8765/api/session | "$PY" -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("ready") is True and not d.get("startup_error") else 1)' 2>/dev/null; then
      echo "ready after ~$((i * 2))s"; return 0
    fi
    sleep 2
  done
  echo "NOT ready after 90s"; return 1
}

install_ops() {  # $1 = release folder; maintenance scripts and systemd units from the same commit
  local rel=$1
  install -d -o root -g root -m 755 "$MAINT"
  install -d -o root -g ubuntu -m 750 "$MAINT/production-backup"
  install -o root -g root -m 644 "$rel/poc/evals/production_backup.py" "$rel/poc/evals/runtime_sqlite_backup.py" "$MAINT/production-backup/"
  install -o root -g root -m 755 "$rel/ops/server/phone-agent-backup" "$MAINT/phone-agent-backup"
  install -o root -g root -m 755 "$rel/ops/server/phone_agent_health.py" "$MAINT/phone_agent_health.py"
  install -o root -g root -m 755 "$rel/ops/server/phone_agent_reminder.py" "$MAINT/phone_agent_reminder.py"
  install -d -o ubuntu -g ubuntu -m 750 "$STATE/health"
  for u in $UNITS; do install -o root -g root -m 644 "$rel/ops/server/systemd/$u" "/etc/systemd/system/$u"; done
  systemctl daemon-reload
  # A missing reminder mail is no reason to take the website back to the old release.
  systemctl enable --quiet phone-agent-reminder.service && systemctl restart phone-agent-reminder.service \
    || echo "WARNING: phone-agent-reminder.service did not start; no mail when a task waits for a yes"
}

restore_ops() {  # $1 = backup folder made by switch
  local b=$1
  rm -rf "$MAINT" && tar -xzf "$b/maintenance.tgz" -C "$STATE"
  for u in $UNITS; do
    if [ -f "$b/systemd/$u" ]; then cp -p "$b/systemd/$u" "/etc/systemd/system/$u"
    elif [ -f "/etc/systemd/system/$u" ]; then systemctl disable --now "$u"; rm -f "/etc/systemd/system/$u"; fi  # new in the undone release
  done
  systemctl daemon-reload
  if [ -f "$b/systemd/phone-agent-reminder.service" ]; then systemctl restart phone-agent-reminder.service; fi
}

undo() {  # $1 = backup folder
  local b=$1
  [ -f "$b/current.before" ] || die "no backup in $b"
  for f in $ENVS; do cp -p "$b/$(basename "$f").before" "$f"; done
  restore_ops "$b"
  point_current "$(cat "$b/current.before")"
  restart
  wait_ready
}

switch() {
  local name=$1 rel=$ROOT/releases/$1 b=$STATE/backups/release-$1
  [ -f "$rel/REVISION" ] && [ -d "$rel/poc" ] && [ -d "$rel/ops" ] || die "not a release folder: $rel"
  local rev; rev=$(tr -d '[:space:]' < "$rel/REVISION")
  [[ "$rev" =~ ^[0-9a-f]{40}$ ]] || die "REVISION is not a full git sha"
  [ "$(readlink -f $ROOT/current)" != "$rel/poc" ] || die "already live: $rel/poc"
  [ ! -e "$b" ] || die "backup folder exists: $b"
  idle || die "not idle; nothing changed"

  mkdir -p "$b/systemd" && chmod 700 "$b"
  readlink -f $ROOT/current > "$b/current.before"
  for f in $ENVS; do cp -p "$f" "$b/$(basename "$f").before"; done
  tar -czf "$b/maintenance.tgz" -C "$STATE" maintenance
  for u in $UNITS; do [ -f "/etc/systemd/system/$u" ] && cp -p "/etc/systemd/system/$u" "$b/systemd/$u"; done
  "$PY" - "$b" <<'EOF' || die "database backup failed; nothing changed"
import sqlite3, sys
for name in ("runtime.sqlite3", "dispatch.sqlite3"):
    source = sqlite3.connect(f"file:/opt/phone-agent/state/runtime/{name}?mode=ro", uri=True)
    target = sqlite3.connect(f"{sys.argv[1]}/{name}")
    source.backup(target)
    assert target.execute("pragma integrity_check").fetchone()[0] == "ok", name
    target.close(); source.close()
print("databases backed up")
EOF
  echo "backup: $b (live was $(cat "$b/current.before"))"

  echo "switching at $(date -Is) to $rev"
  if set_revision "$rev" && install_ops "$rel" && point_current "$rel/poc" && restart && wait_ready; then
    systemctl is-active phone-agent-executor.service phone-agent.service
    echo SWITCH_OK
    return 0
  fi
  echo "ROLLING BACK"
  journalctl -u phone-agent-executor.service -u phone-agent.service --since "-3min" --no-pager | tail -30
  if undo "$b"; then echo ROLLED_BACK_OK; else echo "ROLLBACK NOT READY - needs attention"; fi
  return 2
}

case "${1:-}" in
  idle) idle ;;
  switch) [ -n "${2:-}" ] || die "usage: switch <name>"; switch "$2" ;;
  rollback)
    [ -n "${2:-}" ] || die "usage: rollback <name>"
    idle || echo "warning: not idle, rolling back anyway"
    undo "$STATE/backups/release-$2" && echo ROLLED_BACK_OK ;;
  *) die "usage: $0 idle | switch <name> | rollback <name>" ;;
esac
