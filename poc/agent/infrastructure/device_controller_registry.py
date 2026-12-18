from __future__ import annotations

from agent.domain.validation import reject_if
import json
import threading
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.domain.action_capabilities import physical_capability_for_action

if TYPE_CHECKING:
    from agent.infrastructure.robot_controller import RobotController


class DeviceControllerRegistryError(RuntimeError):
    """The configured device-controller registry is unavailable or invalid."""


class ProvisionalDeviceControllerError(DeviceControllerRegistryError):
    """A provisional capability controller cannot be created."""


class DeviceControllerRegistry:
    """Resolve one controller and calibration per configured device_id."""

    def __init__(self, path: Path, *, promotable_actions: Collection[str], mock: bool=False, connector_store=None) -> None:
        self.path = Path(path)
        self._promotable_actions = frozenset((str(action or '').strip() for action in promotable_actions))
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise DeviceControllerRegistryError(f'设备注册表无法读取：{exc}') from exc
        reject_if(payload.get('version') != 1 or not isinstance(payload.get('devices'), list), DeviceControllerRegistryError('设备注册表版本或 devices 格式无效。'))
        # Keep the registry/configuration boundary importable without loading
        # the Windows seller-window adapter.  Real or mock controllers are
        # resolved only after the JSON contract has been validated.
        from agent.infrastructure.robot_controller import MockRobotController, RobotController
        from agent.infrastructure.remote_connector import ConnectorCommandStore, RemoteRobotController

        self.default_device_id = str(payload.get('default_device_id') or '').strip()
        # The global controller_config system-key ratios were measured on one
        # phone; every other phone must carry its own ``navigation`` block.
        self.global_navigation_device_id = str(payload.get('global_navigation_device_id')
                                               or self.default_device_id).strip()
        from agent.infrastructure.robot_controller import validate_navigation
        self._controllers: dict[str, RobotController] = {}
        self._descriptors: dict[str, dict[str, Any]] = {}
        # device_id -> the seller window (one physical arm) it shares with other phones.
        self._arms: dict[str, str] = {}
        window_positions: dict[str, set[int | None]] = {}
        # The operation lock is inspected through ``locked()`` by the runtime
        # status endpoint, so keep it as a plain Lock. Capture remains
        # re-entrant because nested passive/active frame helpers share it.
        window_locks: dict[str, threading.Lock] = {}
        window_capture_locks: dict[str, threading.RLock] = {}
        for raw in payload['devices']:
            if not isinstance(raw, dict) or raw.get('enabled') is not True:
                continue
            device_id = str(raw.get("device_id") or "").strip()
            window_title = str(raw.get("window_title") or "").strip()
            calibration_value = str(raw.get("calibration_path") or "").strip()
            raw_verified_actions = raw.get("verified_actions")
            if raw_verified_actions is None:
                verified_actions = None
            elif (not isinstance(raw_verified_actions, list) or not all((isinstance(item,
                str) and item.strip() for item in raw_verified_actions))):
                raise DeviceControllerRegistryError(f'设备 {device_id or 'missing'} 的 verified_actions 格式无效。')
            else:
                verified_actions = {str(item).strip() for item in raw_verified_actions}
            raw_machine_position = raw.get("machine_position")
            if raw_machine_position is None:
                machine_position = None
            else:
                reject_if(isinstance(raw_machine_position, bool) or not isinstance(raw_machine_position, int)
                    or not 1 <= raw_machine_position <= 10,
                    DeviceControllerRegistryError(f'设备 {device_id or "missing"} 的 machine_position 必须是1到10之间的整数。'))
                machine_position = raw_machine_position
            reject_if(not device_id or device_id in self._controllers, DeviceControllerRegistryError('设备注册表存在空或重复的 device_id。'))
            connector_id = str(raw.get("connector_id") or "").strip()
            try:
                navigation = validate_navigation(raw.get("navigation"))
            except ValueError as exc:
                raise DeviceControllerRegistryError(f'设备 {device_id or "missing"} 的 {exc}') from exc
            navigation_options = {"navigation": navigation,
                                  "navigation_required": device_id != self.global_navigation_device_id}
            effective_window = connector_id + ":" + (window_title or "__default_window__")
            existing_positions = window_positions.get(effective_window)
            if existing_positions is not None:
                if machine_position is None or None in existing_positions:
                    raise DeviceControllerRegistryError('两台已启用设备不能绑定同一个机械臂控制窗口。')
                reject_if(machine_position in existing_positions,
                    DeviceControllerRegistryError('同一卖家控制窗口必须为每台设备绑定不同的 machine_position。'))
            else:
                existing_positions = set()
                window_positions[effective_window] = existing_positions
            existing_positions.add(machine_position)
            operation_lock = window_locks.setdefault(effective_window, threading.Lock())
            capture_lock = window_capture_locks.setdefault(effective_window, threading.RLock())
            calibration_path = Path(calibration_value or "tap_calibration.json")
            if not calibration_path.is_absolute():
                calibration_path = self.path.parent / calibration_path
            controller: RobotController
            connector_id = str(raw.get("connector_id") or "").strip()
            if connector_id and mock:
                raise DeviceControllerRegistryError("模拟模式不能配置远程设备连接器。")
            if connector_id:
                if connector_store is None:
                    connector_store = ConnectorCommandStore(self.path.parent / "connector.sqlite3")
                controller = RemoteRobotController(device_id=device_id, connector_id=connector_id, store=connector_store,
                    verified_actions=verified_actions, machine_position=machine_position,
                    operation_lock=operation_lock, capture_lock=capture_lock,
                    calibration_path=calibration_path, **navigation_options,
                    **({"title": window_title} if window_title else {}))
            elif mock:
                controller = MockRobotController(device_id=device_id)
            elif window_title:
                controller = RobotController(window_title, calibration_path=calibration_path,
                    verified_actions=verified_actions, device_id=device_id, machine_position=machine_position,
                    operation_lock=operation_lock, capture_lock=capture_lock, **navigation_options)
            else:
                controller = RobotController(calibration_path=calibration_path, verified_actions=verified_actions,
                    device_id=device_id, machine_position=machine_position, operation_lock=operation_lock,
                    capture_lock=capture_lock, **navigation_options)
            self._controllers[device_id] = controller
            self._arms[device_id] = effective_window
            self._descriptors[device_id] = {'device_id': device_id, 'window_title': window_title,
                'connector_id': connector_id,
                'machine_position': machine_position, 'calibration_path': str(calibration_path),
                # The position this phone is fixed to (None = follows manual selection).
                'configured_machine_position': machine_position,
                'navigation_configured': bool(navigation),
                'verified_actions': sorted(controller.verified_actions)}
        reject_if(not self._controllers or self.default_device_id not in self._controllers, DeviceControllerRegistryError('设备注册表必须包含已启用的 default_device_id。'))

    def controller(self, device_id: str) -> RobotController:
        resolved = str(device_id or "").strip()
        controller = self._controllers.get(resolved)
        reject_if(controller is None, DeviceControllerRegistryError(f'device_id 未登记或未启用：{resolved or 'missing'}。'))
        return controller

    def request_stop_all(self) -> tuple[str, ...]:
        """Request a stop on every enabled device controller.

        Stop is intentionally broadcast to the registry rather than only to the
        default device.  A service-level stop/shutdown must be safe even when a
        task is currently running on another enabled device.
        """

        stopped: list[str] = []
        for device_id, controller in self._controllers.items():
            controller.request_stop()
            stopped.append(device_id)
        return tuple(sorted(stopped))

    def provisional_controller(self, device_id: str, candidate_action: str) -> RobotController:
        """Create an unregistered controller for one evidence-bound trial."""

        from agent.infrastructure.robot_controller import MockRobotController, RobotController

        resolved_device = str(device_id or "").strip()
        action = str(candidate_action or "").strip()
        physical_action = physical_capability_for_action(action)
        reject_if(action not in self._promotable_actions, ProvisionalDeviceControllerError(f'动作 {action or 'missing'} 不能进入真机能力验收。'))
        try:
            original = self._controllers[resolved_device]
            descriptor = self._descriptors[resolved_device]
        except KeyError as exc:
            raise ProvisionalDeviceControllerError(f'device_id 未登记或未启用：{resolved_device or 'missing'}。') from exc
        reject_if(physical_action in original.verified_actions,
            ProvisionalDeviceControllerError(f'设备能力 {action} 对应的物理能力已经通过真机验收。'))
        verified_actions = set(original.verified_actions) | {physical_action}
        if isinstance(original, MockRobotController):
            return MockRobotController(verified_actions=verified_actions, device_id=resolved_device)
        from agent.infrastructure.remote_connector import RemoteRobotController
        if isinstance(original, RemoteRobotController):
            return RemoteRobotController(device_id=resolved_device, connector_id=original.connector_id,
                store=original.store, title=original.title, calibration_path=original.calibration_path,
                verified_actions=verified_actions, machine_position=original.machine_position,
                operation_lock=original.operation_lock, capture_lock=original.capture_lock,
                navigation=original.navigation, navigation_required=original.navigation_required)
        # Keep the station, locks and system-key positions: an acceptance trial
        # on phone 2 must not touch whatever station happens to be selected.
        return RobotController(descriptor['window_title'] or original.title,
            calibration_path=Path(descriptor['calibration_path']), verified_actions=verified_actions,
            device_id=resolved_device, machine_position=original.machine_position,
            operation_lock=original.operation_lock, capture_lock=original.capture_lock,
            navigation=original.navigation, navigation_required=original.navigation_required)

    def arm_of(self, device_id: str) -> str | None:
        """Key of the physical arm this phone sits under; phones with the same key share one arm."""
        return self._arms.get(str(device_id or "").strip())

    def arm_mates(self, device_id: str) -> dict[str, int | None]:
        """Other enabled phones under the same arm, with their seller positions."""
        arm = self.arm_of(device_id)
        return {other: self._controllers[other].machine_position
                for other, key in sorted(self._arms.items()) if key == arm and other != device_id}

    def descriptors(self) -> list[dict[str, Any]]:
        descriptors: list[dict[str, Any]] = []
        for key in sorted(self._descriptors):
            descriptor = dict(self._descriptors[key])
            descriptor["machine_position"] = self._controllers[key].machine_position
            descriptors.append(descriptor)
        return descriptors
