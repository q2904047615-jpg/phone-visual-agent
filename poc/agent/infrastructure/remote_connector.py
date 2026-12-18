"""Authenticated command bridge between the cloud Runtime and a Windows connector.

The bridge is deliberately narrower than an RPC shell: commands name one
registered device operation, carry typed JSON arguments, expire, and can be
claimed only once. Results are idempotent and unknown on disconnect.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import threading
import time
from io import BytesIO
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

from PIL import Image
from .robot_controller import RobotController


LOGGER = logging.getLogger(__name__)
PROTOCOL = "2026-10-23-remote-device-connector-v3"
COMMAND_TTL_SECONDS = 30.0
# Results carry screenshots (~40 KB each), so the queue must not keep them forever.
KEEP_RECENT_COMMANDS = 1000
PRUNE_EVERY_COMPLETIONS = 500
PRUNE_BATCH_ROWS = 500
# A pruned command leaves a small tombstone so a connector that was offline can
# still have its stored result acknowledged instead of stalling on a rejection.
TOMBSTONE_TTL_SECONDS = 90 * 86400
PRUNABLE_STATUSES = ("completed", "not_dispatched", "unknown")
# The one historical row a restart reads; pruning keeps exactly this row per connector/device.
_LATEST_POSITION_WHERE = ("WHERE connector_id=? AND device_id=? AND operation='select_machine_position' "
                          "ORDER BY created_at DESC,rowid DESC LIMIT 1")
RESULT_WAIT_SECONDS = 35.0
# Existing ADB text profiles permit up to 30s for each of three preflight
# reads and the single broadcast. Keep the queue alive for that contract.
TOOL_RESULT_WAIT_SECONDS = 135.0
CONNECTOR_OPERATIONS = frozenset({
    "device_status", "capture_preview", "vision_capture", "select_machine_position",
    "begin_new_task", "prepare_machine_position", "request_stop",
    "vision_tap_relative", "vision_dismiss_overlay_relative",
    "vision_double_tap_relative", "vision_long_press_relative",
    "vision_drag_relative", "vision_swipe_relative", "vision_android_home",
    "vision_android_back", "vision_android_recent_apps",
    "vision_swipe_up", "vision_swipe_down", "vision_swipe_left",
    "vision_swipe_right", "vision_reveal_system_navigation",
    "tool_describe", "text_status", "text_append", "text_clear", "app_launch",
})
TOOL_OPERATIONS = frozenset({"tool_describe", "text_status", "text_append", "text_clear", "app_launch"})
TOOL_EFFECTS = frozenset({"text_append", "text_clear", "app_launch"})
PHYSICAL_ACTIONS = {
    "vision_tap_relative": "tap_semantic", "vision_dismiss_overlay_relative": "dismiss_overlay",
    "vision_double_tap_relative": "double_tap", "vision_long_press_relative": "long_press",
    "vision_drag_relative": "drag", "vision_swipe_relative": "swipe",
    "vision_android_home": "home", "vision_android_back": "back",
    "vision_android_recent_apps": "open_recent_apps", "vision_reveal_system_navigation": "reveal_system_navigation",
    **{f"vision_swipe_{direction}": "swipe" for direction in ("up", "down", "left", "right")},
}


class ConnectorProtocolError(RuntimeError):
    def __init__(self, message: str, *, attempted: bool = True):
        super().__init__(message)
        self.attempted = attempted


ARM_NOT_AT_PHONE = "arm_not_at_phone"
POSITION_NOT_THIS_PHONE = "position_not_this_phone"


def _position_or_none(value: Any) -> int | None:
    return value if type(value) is int and 1 <= value <= 10 else None


def arm_position_message(code: str, *, phone_position: Any, arm_position: Any = None,
                         requested_position: Any = None) -> str:
    """User-facing reason for a command the connector refused because of where the shared arm is."""
    phone = _position_or_none(phone_position)
    if code == POSITION_NOT_THIS_PHONE:
        return (f"{_position_or_none(requested_position) or '该'}号机位不是这台手机的机位（{phone}号）；"
                "请在网页上选那个机位的手机。")
    arm = _position_or_none(arm_position)
    where = f"{arm}号机位" if arm else "未确认的机位"
    return f"机械臂现在在{where}，不在这台手机（{phone}号机位）上，操作已取消，手机没有被点。"


class ArmPositionError(ConnectorProtocolError):
    """The shared arm is not (or may not be put) at the command's phone; nothing was sent to it."""

    def __init__(self, code: str, *, phone_position: int, arm_position: int | None = None,
                 requested_position: int | None = None):
        self.code = code
        self.details = {"arm_position_error": code, "phone_machine_position": phone_position,
                        "arm_machine_position": arm_position, "requested_machine_position": requested_position}
        super().__init__(arm_position_message(code, phone_position=phone_position, arm_position=arm_position,
                                              requested_position=requested_position), attempted=False)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def sign_message(secret: str, method: str, path: str, timestamp: str, body: bytes,
                 *, connector_id: str, nonce: str) -> str:
    material = "\n".join((PROTOCOL, connector_id, nonce, method.upper(), path, timestamp,
                          hashlib.sha256(body).hexdigest())).encode()
    return hmac.new(secret.encode(), material, hashlib.sha256).hexdigest()


def verify_message(secret: str, method: str, path: str, timestamp: str, body: bytes, signature: str,
                   *, connector_id: str, nonce: str) -> None:
    if not secret or not timestamp or not signature:
        raise ConnectorProtocolError("连接器认证材料不完整。")
    try:
        age = abs(time.time() - float(timestamp))
    except ValueError as exc:
        raise ConnectorProtocolError("连接器时间戳无效。") from exc
    if not math.isfinite(age) or age > 90:
        raise ConnectorProtocolError("连接器请求已过期。")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", connector_id) or not re.fullmatch(r"[a-f0-9]{32}", nonce):
        raise ConnectorProtocolError("连接器身份或 nonce 无效。")
    expected = sign_message(secret, method, path, timestamp, body, connector_id=connector_id, nonce=nonce)
    if not hmac.compare_digest(expected, signature):
        raise ConnectorProtocolError("连接器签名无效。")


def validate_args(operation: str, args: Any) -> None:
    if not isinstance(operation, str) or operation not in CONNECTOR_OPERATIONS or not isinstance(args, dict):
        raise ConnectorProtocolError("连接器操作或参数无效。")
    if operation in TOOL_OPERATIONS:
        from .remote_device_tools import validate_tool_args
        validate_tool_args(operation, args)
        return
    fields = {
        "select_machine_position": {"machine_position"}, "capture_preview": {"quality"},
        "vision_tap_relative": {"x", "y"}, "vision_dismiss_overlay_relative": {"x", "y"},
        "vision_double_tap_relative": {"x", "y"},
        "vision_long_press_relative": {"x", "y", "hold_seconds"},
        "vision_drag_relative": {"start_x", "start_y", "end_x", "end_y"},
        "vision_swipe_relative": {"start_x", "start_y", "end_x", "end_y", "direction"},
    }.get(operation, set())
    if set(args) != fields:
        raise ConnectorProtocolError("连接器参数字段不匹配。")
    for name, value in args.items():
        if name == "direction":
            valid = isinstance(value, str) and value in {"up", "down", "left", "right"}
        elif name == "hold_seconds":
            valid = type(value) in (int, float) and math.isfinite(value) and 0.5 <= value <= 2
        else:
            low, high = (1, 10) if name == "machine_position" else (1, 100) if name == "quality" else (0, 1000)
            valid = type(value) is int and low <= value <= high
        if not valid:
            raise ConnectorProtocolError("连接器参数值无效：" + name)


def validate_command(value: Any, *, connector_id: str | None = None, device_id: str | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"protocol", "command_id", "connector_id", "device_id", "operation", "args", "authority", "expires_at"}:
        raise ConnectorProtocolError("连接器命令字段无效。")
    if value["protocol"] != PROTOCOL or not isinstance(value["command_id"], str) or not value["command_id"]:
        raise ConnectorProtocolError("连接器命令协议或 ID 无效。")
    if any(not isinstance(value[field], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value[field])
           for field in ("device_id", "connector_id", "command_id")):
        raise ConnectorProtocolError("连接器命令缺少设备标识。")
    if (connector_id is not None and value["connector_id"] != connector_id) or (device_id is not None and value["device_id"] != device_id):
        raise ConnectorProtocolError("连接器命令归属不匹配。")
    validate_args(value["operation"], value["args"])
    authority = value["authority"]
    if value["operation"] in PHYSICAL_ACTIONS:
        from .orientation_safety import OrientationCredential
        if not isinstance(authority, dict) or set(authority) != {"capture_id", "credential"} or not isinstance(authority["capture_id"], str):
            raise ConnectorProtocolError("物理命令缺少平台单步凭据。")
        credential = OrientationCredential.from_dict(authority["credential"])
        credential.assert_authorizes(device_id=value["device_id"], scene_fingerprint=credential.scene_fingerprint,
                                     frame_size=credential.frame_size, action=PHYSICAL_ACTIONS[value["operation"]])
    elif value["operation"] in TOOL_EFFECTS:
        if (not isinstance(authority, dict) or set(authority) != {"capture_id"}
                or not isinstance(authority["capture_id"], str) or not authority["capture_id"]):
            raise ConnectorProtocolError("远程工具缺少当前观察。", attempted=False)
        if value["operation"] in {"text_append", "text_clear"} and value["args"]["scope"]["device_id"] != value["device_id"]:
            raise ConnectorProtocolError("文字 scope 不属于当前设备。", attempted=False)
    elif authority is not None:
        raise ConnectorProtocolError("非物理命令不应携带动作凭据。")
    if type(value["expires_at"]) not in (int, float) or not math.isfinite(value["expires_at"]) or value["expires_at"] <= time.time():
        raise ConnectorProtocolError("连接器命令已过期。")
    return dict(value)


class ConnectorCommandStore:
    """Persistent queue shared by API workers and the single Runtime owner."""

    def __init__(self, path: Path, *, secret: str = "", connector_id: str = "windows-local-01",
                 keys: dict[str, str] | None = None) -> None:
        self.path = Path(path)
        # Each key names exactly one connector. Never accept an arbitrary identity
        # simply because it knows a fleet-wide shared key.
        self.keys = dict(keys) if keys is not None else {
            os.environ.get("PHONE_AGENT_CONNECTOR_ID", connector_id):
            secret or os.environ.get("PHONE_AGENT_CONNECTOR_SECRET", "")}
        self._condition = threading.Condition()
        self._prune_lock = threading.Lock()
        self._completed_since_prune = 0

    @property
    def configured(self) -> bool:
        return any(self.keys.values())

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS connector_commands_v2 (
                    command_id TEXT PRIMARY KEY, connector_id TEXT NOT NULL, device_id TEXT NOT NULL,
                    operation TEXT NOT NULL, args_json TEXT NOT NULL, authority_json TEXT NOT NULL,
                    status TEXT NOT NULL, result_json TEXT, created_at REAL NOT NULL,
                    expires_at REAL NOT NULL, claimed_at REAL, updated_at REAL NOT NULL)""")
                db.execute("CREATE TABLE IF NOT EXISTS connector_nonces (connector_id TEXT NOT NULL, nonce TEXT NOT NULL, expires_at REAL NOT NULL, PRIMARY KEY(connector_id,nonce))")
                db.execute("""CREATE TABLE IF NOT EXISTS connector_command_tombstones (
                    command_id TEXT PRIMARY KEY, connector_id TEXT NOT NULL, device_id TEXT NOT NULL,
                    operation TEXT NOT NULL, status TEXT NOT NULL, result_sha256 TEXT,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, pruned_at REAL NOT NULL)""")
                yield db
        finally:
            db.close()

    def authenticate(self, *, connector_id: str, method: str, target: str, timestamp: str,
                     nonce: str, body: bytes, signature: str) -> None:
        verify_message(self.keys.get(connector_id, ""), method, target, timestamp, body, signature,
                       connector_id=connector_id, nonce=nonce)
        with self.connect() as db:
            db.execute("DELETE FROM connector_nonces WHERE expires_at < ?", (time.time(),))
            try:
                db.execute("INSERT INTO connector_nonces VALUES (?,?,?)", (connector_id, nonce, time.time() + 180))
            except sqlite3.IntegrityError as exc:
                raise ConnectorProtocolError("连接器请求已使用。") from exc

    def enqueue(self, *, connector_id: str, device_id: str, operation: str, args: dict[str, Any], authority: Any = None) -> str:
        command_id = secrets.token_hex(16)
        now = time.time()
        expires_at = now + (TOOL_RESULT_WAIT_SECONDS - 5 if operation in TOOL_EFFECTS or operation == "text_status" else COMMAND_TTL_SECONDS)
        validate_command(dict(protocol=PROTOCOL, command_id=command_id, connector_id=connector_id,
                              device_id=device_id, operation=operation, args=args, authority=authority, expires_at=expires_at))
        with self.connect() as db:
            db.execute("INSERT INTO connector_commands_v2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (command_id, connector_id, device_id, operation, _canonical(args).decode(), _canonical(authority).decode(), "queued", None,
                        now, expires_at, None, now))
        with self._condition:
            self._condition.notify_all()
        return command_id

    def claim(self, *, connector_id: str, device_id: str | None = None,
              device_ids: Iterable[str] | None = None) -> dict[str, Any] | None:
        """Hand out the oldest queued, unexpired command for one of these phones, at most once."""
        devices = tuple(device_ids) if device_ids is not None else (device_id,)
        if not devices or not all(isinstance(item, str) and item for item in devices):
            raise ConnectorProtocolError("device_id 无效。")
        now = time.time()
        marks = ",".join("?" * len(devices))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT command_id,operation,args_json,expires_at,authority_json,device_id FROM connector_commands_v2 "
                             f"WHERE connector_id=? AND device_id IN ({marks}) AND status='queued' AND expires_at>? "
                             "ORDER BY created_at LIMIT 1",
                             (connector_id, *devices, now)).fetchone()
            if row is None:
                return None
            device_id = row[5]
            changed = db.execute("UPDATE connector_commands_v2 SET status='claimed',claimed_at=?,updated_at=? "
                                 "WHERE command_id=? AND status='queued'", (now, now, row[0])).rowcount
            if changed != 1:
                return None
        return validate_command({"protocol": PROTOCOL, "command_id": row[0], "connector_id": connector_id, "device_id": device_id,
                                 "operation": row[1], "args": json.loads(row[2]), "expires_at": row[3], "authority": json.loads(row[4])})

    def complete(self, *, connector_id: str, result: dict[str, Any]) -> bool:
        validate_result(result, connector_id=connector_id)
        command_id = result["command_id"]
        encoded = _canonical(result).decode()
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status,result_json,expires_at FROM connector_commands_v2 WHERE command_id=? AND connector_id=? AND device_id=?",
                             (command_id, connector_id, result["device_id"])).fetchone()
            if row is None:
                return self._acknowledge_pruned(db, command_id=command_id, connector_id=connector_id,
                                                device_id=result["device_id"], encoded=encoded)
            if row[0] in {"completed", "unknown", "not_dispatched"} and row[1] is not None:
                return row[1] == encoded
            if row[0] not in {"claimed", "unknown"}:
                return False
            # Late evidence is retained, but cannot turn a timed-out command into
            # a successful Runtime step or cause its physical action to replay.
            status = "completed" if now < row[2] and row[0] == "claimed" else "unknown"
            db.execute("UPDATE connector_commands_v2 SET status=?,result_json=?,updated_at=? WHERE command_id=? AND status IN ('claimed','unknown')",
                       (status, encoded, now, command_id))
        with self._condition:
            self._condition.notify_all()
        self._prune_periodically()
        return True

    @staticmethod
    def _acknowledge_pruned(db: sqlite3.Connection, *, command_id: str, connector_id: str,
                            device_id: str, encoded: str) -> bool:
        """Answer a result for a pruned command exactly as the deleted row would have.

        A connector re-sends every unacknowledged result before it polls again, so
        rejecting one it legitimately holds would stop it for good.
        """
        stone = db.execute("SELECT status,result_sha256 FROM connector_command_tombstones "
                           "WHERE command_id=? AND connector_id=? AND device_id=?",
                           (command_id, connector_id, device_id)).fetchone()
        if stone is None:
            return False
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        if stone[1] is not None:
            return stone[1] == digest
        if stone[0] != "unknown":
            return False
        # The row would have stored this late evidence; afterwards only an exact repeat is accepted.
        db.execute("UPDATE connector_command_tombstones SET result_sha256=? WHERE command_id=? AND result_sha256 IS NULL",
                   (digest, command_id))
        return True

    def _prune_periodically(self) -> None:
        with self._prune_lock:
            self._completed_since_prune += 1
            if self._completed_since_prune < PRUNE_EVERY_COMPLETIONS:
                return
            self._completed_since_prune = 0
        try:
            # Bounded, so a request never pays for draining a large backlog at once.
            self.prune(max_batches=2)
        except sqlite3.Error:
            LOGGER.warning("Pruning the connector command store failed.", exc_info=True)

    @staticmethod
    def _latest_position_rowids(db: sqlite3.Connection) -> list[int]:
        """The rows ``last_confirmed_machine_position`` reads, one per connector/device."""
        pairs = db.execute("SELECT DISTINCT connector_id,device_id FROM connector_commands_v2 "
                           "WHERE operation='select_machine_position'").fetchall()
        return [db.execute("SELECT rowid FROM connector_commands_v2 " + _LATEST_POSITION_WHERE, pair).fetchone()[0]
                for pair in pairs]

    def prune(self, *, keep_recent: int | None = None, max_batches: int | None = None,
              secure_delete: bool | None = None) -> int:
        """Delete finished commands outside the recent window, leaving tombstones.

        Kept: the newest ``keep_recent`` commands, every command that is not
        finished, and per connector/device the row the machine-position restore
        reads. Freed pages are reused by later inserts, so this never VACUUMs.
        """
        keep_recent = KEEP_RECENT_COMMANDS if keep_recent is None else int(keep_recent)
        if keep_recent < 0:
            raise ValueError("keep_recent must not be negative")
        if not self.path.exists():
            return 0
        removed = batches = 0
        bound: int | None = None
        keep: list[int] = []
        while max_batches is None or batches < max_batches:
            batches += 1
            with self.connect() as db:
                if secure_delete is not None:
                    db.execute(f"PRAGMA secure_delete={'ON' if secure_delete else 'OFF'}")
                db.execute("BEGIN IMMEDIATE")
                if bound is None:
                    # Fixed for the whole call: rows added meanwhile are above the bound and
                    # never touched, and the kept position rows are found with one table scan.
                    top = db.execute("SELECT max(rowid) FROM connector_commands_v2").fetchone()[0]
                    bound = -1 if top is None else top - keep_recent
                    keep = self._latest_position_rowids(db) if top is not None else []
                excluded = f" AND rowid NOT IN ({','.join('?' * len(keep))})" if keep else ""
                rows = [] if bound < 1 else db.execute(
                    "SELECT rowid,command_id,connector_id,device_id,operation,status,result_json,created_at,updated_at "
                    f"FROM connector_commands_v2 WHERE rowid<=? AND status IN (?,?,?){excluded} ORDER BY rowid LIMIT ?",
                    (bound, *PRUNABLE_STATUSES, *keep, PRUNE_BATCH_ROWS)).fetchall()
                pruned_at = time.time()
                db.executemany("INSERT OR REPLACE INTO connector_command_tombstones VALUES (?,?,?,?,?,?,?,?,?)", [
                    (row[1], row[2], row[3], row[4], row[5],
                     None if row[6] is None else hashlib.sha256(row[6].encode()).hexdigest(), row[7], row[8], pruned_at)
                    for row in rows])
                db.executemany("DELETE FROM connector_commands_v2 WHERE rowid=?", [(row[0],) for row in rows])
            removed += len(rows)
            if len(rows) < PRUNE_BATCH_ROWS:
                break
        with self.connect() as db:
            db.execute("DELETE FROM connector_command_tombstones WHERE updated_at<?", (time.time() - TOMBSTONE_TTL_SECONDS,))
        return removed

    def wait(self, command_id: str, timeout: float = RESULT_WAIT_SECONDS) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.connect() as db:
                row = db.execute("SELECT status,result_json,expires_at FROM connector_commands_v2 WHERE command_id=?",
                                 (command_id,)).fetchone()
            if row is None:
                raise ConnectorProtocolError("连接器命令不存在。")
            if row[0] == "completed":
                return json.loads(row[1])
            if row[0] in {"unknown", "not_dispatched"} or row[2] < time.time():
                break
            with self._condition:
                self._condition.wait(timeout=min(0.25, max(0.01, deadline - time.time())))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE connector_commands_v2 SET status=CASE status WHEN 'queued' THEN 'not_dispatched' ELSE 'unknown' END,updated_at=? WHERE command_id=? AND status IN ('queued','claimed')",
                       (time.time(), command_id))
            row = db.execute("SELECT status,result_json FROM connector_commands_v2 WHERE command_id=?", (command_id,)).fetchone()
        if row and row[0] == "completed":
            return json.loads(row[1])
        if row and row[0] == "not_dispatched":
            raise ConnectorProtocolError("连接器未领取命令，未派发。", attempted=False)
        raise ConnectorProtocolError("连接器结果未知，不能自动重放。")

    def last_confirmed_machine_position(self, *, connector_id: str, device_id: str) -> int | None:
        """Restore the latest completed selection; never send a recovery action."""
        if not self.path.exists():
            return None
        with self.connect() as db:
            row = db.execute("SELECT args_json,status,result_json FROM connector_commands_v2 " + _LATEST_POSITION_WHERE,
                             (connector_id, device_id)).fetchone()
        if not row or row[1] != 'completed' or not row[2]:
            return None
        if json.loads(row[2]).get('ok') is not True:
            return None
        args = json.loads(row[0])
        validate_args('select_machine_position', args)
        return args['machine_position']


class RemoteRobotController(RobotController):
    """RobotController-shaped proxy backed by the authenticated command queue."""

    def __init__(self, *, device_id: str, connector_id: str, store: ConnectorCommandStore,
                 verified_actions: set[str] | frozenset[str] | None = None, **controller_options: Any) -> None:
        super().__init__(device_id=device_id, verified_actions=verified_actions, **controller_options)
        self.connector_id = connector_id
        self.store = store
        # A phone with a configured seller position always lives there (several
        # phones share one arm). Only an unconfigured device follows the last
        # confirmed manual selection across a restart.
        selected = store.last_confirmed_machine_position(connector_id=connector_id, device_id=device_id)
        if selected is not None and self.machine_position is None:
            self.machine_position = selected
        self._remote_frame: Image.Image | None = None
        self._remote_capture_id: str | None = None

    def _call(self, operation: str, **args: Any) -> Any:
        validate_args(operation, args)
        authority = None
        if operation in PHYSICAL_ACTIONS:
            if self.stop_event.is_set():
                raise ConnectorProtocolError("用户已请求停止任务。")
            action = PHYSICAL_ACTIONS[operation]
            self._require_verified_action(action, action)
            if self._remote_frame is None:
                raise ConnectorProtocolError("远程动作缺少当前观察。")
            credential = self._consume_physical_execution(action, self._remote_frame)
            authority = {"capture_id": self._remote_capture_id, "credential": credential.to_dict()}
            self._remote_frame = None
            self._remote_capture_id = None
        elif operation in TOOL_EFFECTS:
            if self.stop_event.is_set() or not self._remote_capture_id:
                raise ConnectorProtocolError("远程工具已停止或缺少当前观察。", attempted=False)
            authority = {"capture_id": self._remote_capture_id}
            self._remote_frame = None
            self._remote_capture_id = None
        command_id = self.store.enqueue(connector_id=self.connector_id, device_id=self.device_id, operation=operation, args=args, authority=authority)
        timeout = TOOL_RESULT_WAIT_SECONDS if operation in TOOL_EFFECTS or operation == "text_status" else RESULT_WAIT_SECONDS
        result = self.store.wait(command_id, timeout=3 if operation == "device_status" else timeout)
        if not result.get("ok"):
            value = result.get("value")
            message = str(result.get("error") or "连接器操作失败。")
            if isinstance(value, dict) and value.get("arm_position_error") in (ARM_NOT_AT_PHONE, POSITION_NOT_THIS_PHONE):
                message = arm_position_message(value["arm_position_error"],
                    phone_position=value.get("phone_machine_position"),
                    arm_position=value.get("arm_machine_position"),
                    requested_position=value.get("requested_machine_position"))
            raise ConnectorProtocolError(message,
                attempted=not (isinstance(value, dict) and value.get("attempted") is False))
        value = result.get("value")
        if operation in PHYSICAL_ACTIONS:
            if not isinstance(value, dict) or set(value) != {"return_value", "click_receipt", "long_press_receipt", "swipe_receipt"}:
                raise ConnectorProtocolError("远程动作回执无效，效果未知。")
            self._last_click_receipt = value["click_receipt"]
            self._last_long_press_receipt = value["long_press_receipt"]
            self._last_swipe_receipt = value["swipe_receipt"]
            return value["return_value"]
        return value

    def device_status(self) -> dict[str, Any]:
        try:
            value = self._call("device_status")
            if not isinstance(value, dict):
                raise ConnectorProtocolError("连接器状态响应无效。")
            return {**value, "busy": self.operation_lock.locked(), "connector_id": self.connector_id}
        except ConnectorProtocolError as exc:
            return {"controller_online": False, "camera_online": False, "busy": self.operation_lock.locked(),
                    "error": str(exc), "camera_error": str(exc), "execution_mode": "hardware",
                    "physical_execution": True, "connector_id": self.connector_id}

    def capture_preview(self, quality: int = 72) -> bytes:
        value = self._call("capture_preview", quality=quality)
        if not isinstance(value, str):
            raise ConnectorProtocolError("连接器预览响应无效。")
        try:
            return base64.b64decode(value, validate=True)
        except Exception as exc:
            raise ConnectorProtocolError("连接器预览数据无效。") from exc

    def vision_capture(self) -> Image.Image:
        value = self._call("vision_capture")
        with Image.open(BytesIO(base64.b64decode(value["png"], validate=True))) as frame:
            self._remote_frame = frame.convert("RGB")
        self._remote_capture_id = value["capture_id"]
        return self._remote_frame.copy()

    def begin_new_task(self) -> None:
        super().begin_new_task()
        self._remote_frame = None
        self._remote_capture_id = None
        self._call("begin_new_task")

    def prepare_machine_position(self) -> None:
        if self.machine_position is not None and not self._machine_position_ready:
            self.select_machine_position(self.machine_position)

    def request_stop(self) -> None:
        super().request_stop()
        # Do not block API cancellation/shutdown on a disconnected device.
        self.store.enqueue(connector_id=self.connector_id, device_id=self.device_id, operation="request_stop", args={})

    def select_machine_position(self, machine_position: int) -> None:
        self._machine_position_ready = False
        self._remote_frame = None
        self._remote_capture_id = None
        value = self._call("select_machine_position", machine_position=machine_position)
        self.machine_position = machine_position
        self._machine_position_ready = True
        return value

    def vision_tap_relative(self, x: int, y: int):
        return self._call("vision_tap_relative", x=x, y=y)

    def vision_dismiss_overlay_relative(self, x: int, y: int):
        return self._call("vision_dismiss_overlay_relative", x=x, y=y)

    def vision_double_tap_relative(self, x: int, y: int):
        return self._call("vision_double_tap_relative", x=x, y=y)

    def vision_long_press_relative(self, x: int, y: int, hold_seconds: float = 0.8):
        return self._call("vision_long_press_relative", x=x, y=y, hold_seconds=hold_seconds)

    def vision_drag_relative(self, start_x: int, start_y: int, end_x: int, end_y: int):
        return self._call("vision_drag_relative", start_x=start_x, start_y=start_y, end_x=end_x, end_y=end_y)

    def vision_swipe_relative(self, start_x: int, start_y: int, end_x: int, end_y: int, direction: str):
        return self._call("vision_swipe_relative", start_x=start_x, start_y=start_y,
                          end_x=end_x, end_y=end_y, direction=direction)

    def vision_android_home(self):
        return self._call("vision_android_home")

    def vision_android_back(self):
        return self._call("vision_android_back")

    def vision_android_recent_apps(self):
        return self._call("vision_android_recent_apps")

    def vision_reveal_system_navigation(self):
        return self._call("vision_reveal_system_navigation")

    def _vision_swipe(self, direction: str) -> None:
        self._call("vision_swipe_" + direction)


def result_payload(*, command_id: str, connector_id: str, device_id: str, ok: bool, value: Any = None, error: str = "") -> dict[str, Any]:
    return {"protocol": PROTOCOL, "command_id": command_id, "connector_id": connector_id, "device_id": device_id,
            "ok": ok, "value": value, "error": str(error or "")[:300]}


def validate_result(value: Any, *, connector_id: str) -> None:
    if not isinstance(value, dict) or set(value) != {"protocol", "command_id", "connector_id", "device_id", "ok", "value", "error"}:
        raise ConnectorProtocolError("连接器结果字段无效。")
    if value["protocol"] != PROTOCOL or value["connector_id"] != connector_id or type(value["ok"]) is not bool:
        raise ConnectorProtocolError("连接器结果协议或身份无效。")
    if any(not isinstance(value[field], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value[field])
           for field in ("command_id", "device_id")) or not isinstance(value["error"], str) or len(value["error"]) > 300:
        raise ConnectorProtocolError("连接器结果标识无效。")
    try:
        _canonical(value)
    except (TypeError, ValueError) as exc:
        raise ConnectorProtocolError("连接器结果不是有限 JSON。") from exc

