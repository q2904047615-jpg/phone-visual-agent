"""Authenticated HTTPS device transport on the seller's interactive desktop."""
from __future__ import annotations

import base64
import json
import secrets
import time
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from typing import Iterable, Mapping
from urllib.parse import urlencode, urlsplit

import httpx
from PIL import Image

from agent.infrastructure.connector_journal import ConnectorJournal
from agent.infrastructure.device_controller_registry import DeviceControllerRegistry
from agent.infrastructure.device_exclusivity import InterProcessLease, SHARED_DEVICE_LEASE_DIR
from agent.infrastructure.device_task_registry import DeviceTaskRegistry
from agent.infrastructure.orientation_safety import (
    OrientationCredential, _mint_single_step_scene_credential, frame_fingerprint,
)
from agent.infrastructure.remote_connector import (
    ARM_NOT_AT_PHONE, PHYSICAL_ACTIONS, POSITION_NOT_THIS_PHONE, TOOL_OPERATIONS,
    ArmPositionError, ConnectorProtocolError,
    result_payload, sign_message, validate_command,
)


class DeviceConnector:
    """Serve one or more phones that share this PC's seller window(s).

    Every phone has its own controller (calibration, navigation keys, seller
    position).  Phones on the same seller window share one arm, so before a
    capture the arm is moved to that phone's position, and a physical action
    is refused unless the arm is confirmed to still be there.
    """

    def __init__(self, *, base_url: str, connector_id: str, secret: str, registry_path: Path,
                 journal_path: Path, device_id: str | None = None, device_ids: Iterable[str] | None = None,
                 controller=None, controllers: Mapping[str, object] | None = None, client=None,
                 text_registry_path: Path | None = None, app_registry_path: Path | None = None,
                 lease_directory: Path = SHARED_DEVICE_LEASE_DIR,
                 arm_settle_seconds: float = 0.8, arm_settle_timeout: float = 6.0):
        url = urlsplit(base_url)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment:
            raise ConnectorProtocolError("连接器必须使用无路径、无凭据的 HTTPS 站点地址。")
        ids = tuple(str(item or "").strip() for item in (device_ids or ((device_id,) if device_id else ())))
        if not secret or not connector_id or not ids or not all(ids) or len(set(ids)) != len(ids):
            raise ConnectorProtocolError("连接器身份配置不完整。")
        self.base_url = base_url.rstrip("/")
        self.connector_id, self.secret = connector_id, secret
        self.device_ids, self.device_id = ids, ids[0]
        if controllers is None:
            if controller is not None:
                if len(ids) != 1:
                    raise ConnectorProtocolError("多台手机必须各自提供控制器。")
                controllers = {ids[0]: controller}
            else:
                registry = DeviceControllerRegistry(registry_path, promotable_actions=(), mock=False)
                if any(d.get("connector_id") for d in registry.descriptors()):
                    raise ConnectorProtocolError("Windows 连接器注册表必须指向本机控制器，不能递归代理。")
                controllers = {item: registry.controller(item) for item in ids}
        if set(controllers) != set(ids):
            raise ConnectorProtocolError("控制器与连接器手机列表不一致。")
        self.controllers = dict(controllers)
        self.controller = self.controllers[self.device_id]
        self.tools_by_device = {}
        if Path(registry_path).exists():
            from .remote_device_tools import LocalDeviceTools
            for item in ids:
                self.tools_by_device[item] = LocalDeviceTools(registry_path=registry_path, device_id=item,
                    text_registry_path=text_registry_path or Path(registry_path).with_name("adb_keyboard_registry.json"),
                    app_registry_path=app_registry_path or Path(registry_path).with_name("app_package_registry.json"))
        self.client = client or httpx.Client(timeout=httpx.Timeout(40, connect=8), follow_redirects=False, trust_env=False)
        self.journal = ConnectorJournal(journal_path)
        # A phone with a configured seller position always lives there.  Only a
        # phone without one follows the last confirmed manual selection.
        self._configured_positions = {item: c.machine_position for item, c in self.controllers.items()}
        for item, item_controller in self.controllers.items():
            if self._configured_positions[item] is not None:
                continue
            selected = self.journal.last_confirmed_machine_position(connector_id=connector_id, device_id=item)
            if selected is not None:
                item_controller.machine_position = selected
                item_controller._machine_position_ready = False
        # Last position this connector confirmed per seller window (one arm each).
        self._arm_positions: dict[str, int] = {}
        self.arm_settle_seconds, self.arm_settle_timeout = arm_settle_seconds, arm_settle_timeout
        self.lease_directory = Path(lease_directory)
        self._ownership = None

    def __enter__(self):
        ownership = ExitStack()
        try:
            tasks = DeviceTaskRegistry(lease_directory=self.lease_directory)
            for item in self.device_ids:
                tasks.reserve(item, "connector-" + self.connector_id)
                ownership.callback(tasks.release, item, "connector-" + self.connector_id)
            lease = InterProcessLease(self.lease_directory / "physical_hardware_action.lease",
                                      owner_id=self.connector_id, metadata={"device_id": self.device_id,
                                      "device_ids": list(self.device_ids), "purpose": "device_connector"})
            if not lease.acquire():
                raise ConnectorProtocolError("本机物理控制权已被其他进程占用。")
            ownership.callback(lease.release)
            self._ownership = ownership
            return self
        except BaseException:
            ownership.close()
            raise

    def __exit__(self, *exc):
        self._ownership.close()
        self._ownership = None
        self.client.close()

    def _headers(self, method: str, target: str, body: bytes = b"") -> dict[str, str]:
        timestamp, nonce = str(time.time()), secrets.token_hex(16)
        return {"X-Connector-Id": self.connector_id, "X-Connector-Timestamp": timestamp, "X-Connector-Nonce": nonce,
                "X-Connector-Signature": sign_message(self.secret, method, target, timestamp, body,
                                                     connector_id=self.connector_id, nonce=nonce),
                "Content-Type": "application/json"}

    @property
    def tools(self):
        """Typing/app tools of the first phone (single-phone callers and fixtures)."""
        return self.tools_by_device.get(self.device_id)

    @tools.setter
    def tools(self, value) -> None:
        if value is None:
            self.tools_by_device.pop(self.device_id, None)
        else:
            self.tools_by_device[self.device_id] = value

    def poll(self) -> dict | None:
        target = "/api/device-connector/v1/poll?" + urlencode([("device_id", item) for item in self.device_ids])
        response = self.client.get(self.base_url + target, headers=self._headers("GET", target))
        if response.status_code == 204:
            return None
        response.raise_for_status()
        return self._validate(response.json())

    def _validate(self, command) -> dict:
        device = command.get("device_id") if isinstance(command, dict) else None
        if device not in self.controllers:
            raise ConnectorProtocolError("命令不属于本连接器的手机。")
        return validate_command(command, connector_id=self.connector_id, device_id=device)

    # -- one arm, several phones -------------------------------------------------

    @staticmethod
    def _observed_position(controller) -> int | None:
        """What the seller toolbar shows, or None when it cannot be read (covered, minimised)."""
        read = getattr(controller, "observed_machine_position", None)
        if read is None:
            return None
        try:
            value = read()
        except Exception:
            return None
        return value if type(value) is int else None

    def _arm_position(self, controller) -> int | None:
        observed = self._observed_position(controller)
        return observed if observed is not None else self._arm_positions.get(controller.title)

    def _move_arm(self, controller, position: int) -> None:
        """Bring the shared arm to this phone; a no-op when it is already there."""
        known = self._arm_positions.get(controller.title)
        observed = self._observed_position(controller)
        if observed == position or (observed is None and known == position):
            self._arm_positions[controller.title] = position
            return
        self._arm_positions.pop(controller.title, None)
        controller.select_machine_position(position)
        self._arm_positions[controller.title] = position
        self._settle(controller)

    def _settle(self, controller) -> None:
        """After a real move, wait until the camera image stops changing (bounded)."""
        if self.arm_settle_timeout <= 0:
            return
        time.sleep(self.arm_settle_seconds)
        deadline = time.monotonic() + self.arm_settle_timeout
        previous = None
        while time.monotonic() < deadline:
            try:
                frame = controller.vision_capture().convert("L").resize((48, 86))
            except Exception:
                return
            if previous is not None:
                diff = sum(abs(a - b) for a, b in zip(frame.getdata(), previous.getdata())) / (48 * 86)
                if diff < 3.0:
                    return
            previous = frame
            time.sleep(0.4)

    def _require_arm_at(self, controller, position: int) -> None:
        """A touch needs the toolbar to confirm the arm right now; a remembered position is not enough
        (main.exe restarts on position 1, and someone may click the toolbar by hand)."""
        observed = None
        for attempt in range(3):  # the read-back is briefly unreadable now and then
            observed = self._observed_position(controller)
            if observed is not None:
                break
            time.sleep(0.2)
        if observed != position:
            raise ArmPositionError(ARM_NOT_AT_PHONE, phone_position=position, arm_position=observed)
        self._arm_positions[controller.title] = observed

    def _execute_operation(self, command):
        operation, args = command["operation"], command["args"]
        device = command["device_id"]
        controller = self.controllers[device]
        tools = self.tools_by_device.get(device)
        position = self._configured_positions[device]
        if position is not None:
            if operation == "select_machine_position":
                if args["machine_position"] != position:
                    raise ArmPositionError(POSITION_NOT_THIS_PHONE, phone_position=position,
                                           requested_position=args["machine_position"])
                self._move_arm(controller, position)
                controller._machine_position_ready = True
                return None
            if operation == "prepare_machine_position":
                self._move_arm(controller, position)
                controller._machine_position_ready = True
                return None
            if operation == "vision_capture":
                self._move_arm(controller, position)
            elif operation == "capture_preview":
                current = self._arm_position(controller)
                if current is not None and current != position:
                    raise ArmPositionError(ARM_NOT_AT_PHONE, phone_position=position, arm_position=current)
            elif operation in PHYSICAL_ACTIONS:
                self._require_arm_at(controller, position)
        if operation in TOOL_OPERATIONS:
            if tools is None:
                raise ConnectorProtocolError("本机工具配置未提供。", attempted=False)
            return tools.execute(command, controller=controller, journal=self.journal)
        if operation == "vision_capture":
            frame = controller.vision_capture().convert("RGB")
            buffer = BytesIO()
            frame.save(buffer, format="PNG")
            capture_position = controller.machine_position
            return {"png": base64.b64encode(buffer.getvalue()).decode(), "capture_id": command["command_id"],
                    "machine_position": capture_position,
                    "tool_binding": tools.describe(capture_position)["binding"] if tools else None}
        if operation == "capture_preview":
            return base64.b64encode(controller.capture_preview(**args)).decode()
        if operation == "device_status":
            status = dict(controller.device_status())
            if position is not None:
                status["machine_position"] = position
                status["arm_machine_position"] = self._arm_position(controller)
            return status
        if operation in PHYSICAL_ACTIONS:
            authority = command["authority"]
            capture = self.journal.consume_capture(authority["capture_id"], connector_id=self.connector_id, device_id=device)
            if capture.get("machine_position") != controller.machine_position:
                raise ConnectorProtocolError("观察后机位已变化。", attempted=False)
            with Image.open(BytesIO(base64.b64decode(capture["png"], validate=True))) as image:
                frame = image.convert("RGB")
            credential = OrientationCredential.from_dict(authority["credential"])
            action = PHYSICAL_ACTIONS[operation]
            credential.assert_authorizes(device_id=device, scene_fingerprint=credential.scene_fingerprint,
                                         frame_size=frame.size, action=action)
            if credential.frame_fingerprint != frame_fingerprint(frame):
                raise ConnectorProtocolError("平台单步凭据未绑定本机原始观察帧。")
            local = _mint_single_step_scene_credential(device_id=device, scene_fingerprint=credential.scene_fingerprint, frame=frame)
            controller.arm_physical_execution(local, action=action, scene_fingerprint=credential.scene_fingerprint)
        original_actions = controller.verified_actions
        try:
            # Cloud Registry/Policy is the single capability authority. Grant
            # only this authenticated, observation-bound operation locally;
            # do not permanently promote the Windows registry or bypass geometry.
            if operation in PHYSICAL_ACTIONS:
                controller.verified_actions = original_actions | {PHYSICAL_ACTIONS[operation]}
            value = getattr(controller, operation)(**args)
            if operation == "select_machine_position":
                self._arm_positions[controller.title] = args["machine_position"]
            if operation in PHYSICAL_ACTIONS:
                return {"return_value": value, "click_receipt": controller.consume_last_click_receipt(),
                        "long_press_receipt": controller.consume_last_long_press_receipt(),
                        "swipe_receipt": controller.consume_last_swipe_receipt()}
            return value
        finally:
            controller.verified_actions = original_actions
            controller.clear_physical_execution_authorization()

    def execute(self, command: dict) -> dict:
        if self._ownership is None:
            raise ConnectorProtocolError("连接器未持有本机控制租约。")
        self._validate(command)
        cached = self.journal.begin(command)
        if cached is not None:
            return cached
        try:
            value = self._execute_operation(command)
            payload = result_payload(command_id=command["command_id"], connector_id=self.connector_id,
                                     device_id=command["device_id"], ok=True, value=value)
        except Exception as exc:
            attempted = getattr(exc, "attempted", True)
            payload = result_payload(command_id=command["command_id"], connector_id=self.connector_id,
                                     device_id=command["device_id"], ok=False,
                                     value={"attempted": attempted, **getattr(exc, "details", {})},
                                     error=("operation_failed_effect_unknown:" if attempted else "operation_not_dispatched:") + type(exc).__name__)
        self.journal.finish(payload)
        return payload

    def submit(self, payload: dict) -> None:
        target = "/api/device-connector/v1/result"
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        response = self.client.post(self.base_url + target, content=body, headers=self._headers("POST", target, body))
        response.raise_for_status()
        value = response.json()
        if value.get("accepted") is not True or value.get("command_id") != payload["command_id"]:
            raise ConnectorProtocolError("云端结果回执不匹配。")
        self.journal.acknowledge(payload["command_id"])

    def run_once(self) -> bool:
        if self._ownership is None:
            raise ConnectorProtocolError("连接器未持有本机控制租约。")
        for payload in self.journal.pending():
            self.submit(payload)
        command = self.poll()
        if command is None:
            return False
        self.submit(self.execute(command))
        return True
