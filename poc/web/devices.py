"""Routes: app catalog, devices, connector relay, pairing, machine position,
swipes and the runtime doctor."""
from __future__ import annotations

import json
from contextlib import nullcontext
from typing import Any, Mapping
from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import Response
from agent.infrastructure import (
    DeviceControllerRegistryError,
    ConnectorProtocolError,
    validate_result as validate_connector_result,
)
from agent.domain.action_capabilities import (
    physical_capability_for_action,
    unverified_promotable_actions,
)
from agent.infrastructure.adb_pairing import AdbPairingError
from agent.application.universal_agent_orchestrator import POST_ACTION_TRANSITION_PROTOCOL_VERSION
from agent.domain.universal_action_controller import UNIVERSAL_CONTROLLER_PROTOCOL_VERSION
from agent.domain.ui_scene import UI_SCENE_PROTOCOL_VERSION
from agent.domain.action_catalog import CANONICAL_ACTION_KINDS
from agent.domain.canonical_action_protocol import CANONICAL_ACTION_PROTOCOL
from agent.domain.recent_navigation import RECENT_NAVIGATION_PROTOCOL
from agent.infrastructure.runtime_doctor import run_runtime_doctor
from agent.infrastructure.robot_controller import MockRobotController
from agent.domain.execution_budget import DEFAULT_DEVICE_ACTION_BUDGET, DEFAULT_OBSERVATION_BUDGET
from agent.interfaces.http_models import (
    DevicePairRequest,
    DirectionalSwipeRequest,
    MachinePositionRequest,
)
from agent.bootstrap.runtime import Runtime, RuntimeUnavailable

from web import common, shared

router = APIRouter()


APP_CATALOG = [
    {
        "id": "universal-agent",
        "name": "通用视觉操作 Agent",
        "icon": "智",
        "route": "#/",
        "operations": [],
        "enabled": True,
        "note": "唯一默认入口；按当前画面逐步观察、执行和验证",
    },
]


def _website_model_status(value: Mapping[str, Any]) -> dict[str, Any]:
    # Process-wide last-request diagnostics have no user ownership. Per-run
    # model usage and context remain available through the owned task/ledger.
    return {key: item for key, item in value.items()
            if not key.startswith("last_") and key not in {"usage_totals", "successful_call_count"}}


@router.get("/api/apps")
def apps() -> dict[str, Any]:
    if isinstance(shared.runtime, RuntimeUnavailable):
        return {"apps": APP_CATALOG, "readiness": {
            "runtime": {"ready": False, "error": shared.runtime.startup_error}
        }}
    readiness = {"vision_agent": {
        "ready": bool(shared.runtime.vision_provider.status().get("configured")),
        "mode": shared.runtime.vision_provider.status().get("model", "unknown"),
        "thinking_enabled": shared.runtime.vision_provider.status().get(
            "thinking_enabled", False
        ),
        "missing_templates": [],
        "missing_capabilities": (
            []
            if shared.runtime.vision_provider.status().get("configured")
            else ["DASHSCOPE_API_KEY"]
        ),
    }}
    return {"apps": APP_CATALOG, "readiness": readiness}


@router.post("/api/device/{device_id}/machine-position")
def select_device_machine_position(
    device_id: str,
    body: MachinePositionRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Select one seller-control position from the web console."""

    common.verify_local_request(request, x_control_token)
    resolved_device = str(device_id or "").strip()
    try:
        controller = shared.runtime.controller_for_device(resolved_device)
    except DeviceControllerRegistryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if shared.runtime.device_task_registry.active_session(resolved_device):
        raise HTTPException(status_code=409, detail="该设备正在执行任务，暂不能切换机位。")
    registry = shared.runtime.device_controllers
    configured = next((item.get("configured_machine_position") for item in registry.descriptors()
                       if item.get("device_id") == resolved_device), None)
    if configured is not None and body.machine_position != configured:
        # Each position holds its own phone (calibration, keys, ADB); moving this
        # phone's identity to another position would tap that phone with the wrong settings.
        raise HTTPException(status_code=409, detail=(
            f"{body.machine_position}号机位不是这台手机的机位（{configured}号）；请选择那个机位上的手机。"))
    for other, position in registry.arm_mates(resolved_device).items():
        if shared.runtime.device_task_registry.active_session(other):
            where = f"{position}号机位的手机" if position is not None else f"手机 {other}"
            raise HTTPException(status_code=409, detail=f"机械臂正在给{where}做任务，请等它结束或先停止它。")
    try:
        with shared._supervised_hardware_lock(resolved_device):
            controller.select_machine_position(body.machine_position)
            status = controller.device_status()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"卖家控制端机位切换失败：{exc}") from exc
    return {
        "device_id": resolved_device,
        "machine_position": body.machine_position,
        "status": status,
    }


def _connector_store():
    store = getattr(shared.runtime, "connector_store", None)
    if store is None or not store.configured:
        raise HTTPException(status_code=503, detail="本机设备连接器尚未配置。")
    return store


def _connector_device_allowed(connector_id: str, device_id: str) -> None:
    descriptors = getattr(getattr(shared.runtime, "device_controllers", None), "descriptors", lambda: [])()
    match = next((item for item in descriptors if item.get("device_id") == device_id), None)
    if not match or match.get("connector_id") != connector_id:
        raise HTTPException(status_code=403, detail="连接器未获准操作该设备。")


@router.get("/api/device-connector/v1/poll")
async def device_connector_poll(
    request: Request,
    device_id: list[str] = Query(...),
    x_connector_id: str | None = Header(default=None, alias="X-Connector-Id"),
    x_connector_timestamp: str | None = Header(default=None, alias="X-Connector-Timestamp"),
    x_connector_signature: str | None = Header(default=None, alias="X-Connector-Signature"),
    x_connector_nonce: str | None = Header(default=None, alias="X-Connector-Nonce"),
) -> Response:
    store = _connector_store()
    connector_id = str(x_connector_id or "").strip()
    # One connector may serve several phones on its arm; it polls for all of them at once.
    device_ids = list(dict.fromkeys(str(item or "").strip() for item in device_id))
    if not device_ids or len(device_ids) > 10:
        raise HTTPException(status_code=400, detail="device_id 数量无效。")
    for item in device_ids:
        _connector_device_allowed(connector_id, item)
    try:
        store.authenticate(connector_id=connector_id, method="GET",
                           target=request.url.path + ("?" + request.url.query if request.url.query else ""),
                           timestamp=x_connector_timestamp or "", nonce=x_connector_nonce or "",
                           body=b"", signature=x_connector_signature or "")
    except ConnectorProtocolError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    command = store.claim(connector_id=connector_id, device_ids=device_ids)
    if command is None:
        return Response(status_code=204)
    return Response(content=json.dumps(command, ensure_ascii=False, separators=(",", ":")),
                    media_type="application/json")


@router.post("/api/device-connector/v1/result")
async def device_connector_result(
    request: Request,
    x_connector_id: str | None = Header(default=None, alias="X-Connector-Id"),
    x_connector_timestamp: str | None = Header(default=None, alias="X-Connector-Timestamp"),
    x_connector_signature: str | None = Header(default=None, alias="X-Connector-Signature"),
    x_connector_nonce: str | None = Header(default=None, alias="X-Connector-Nonce"),
) -> dict[str, Any]:
    store = _connector_store()
    body = await request.body()
    try:
        store.authenticate(connector_id=x_connector_id or "", method="POST",
                           target=request.url.path + ("?" + request.url.query if request.url.query else ""),
                           timestamp=x_connector_timestamp or "", nonce=x_connector_nonce or "",
                           body=body, signature=x_connector_signature or "")
        payload = json.loads(body.decode("utf-8"))
    except (ConnectorProtocolError, ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    try:
        validate_connector_result(payload, connector_id=x_connector_id or "")
    except ConnectorProtocolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _connector_device_allowed(x_connector_id or "", payload["device_id"])
    command_id = payload["command_id"]
    if not store.complete(connector_id=x_connector_id or "", result=payload):
        raise HTTPException(status_code=409, detail="连接器结果不匹配当前命令。")
    return {"accepted": True, "command_id": command_id}


@router.post("/api/device/{device_id}/directional-swipe")
def execute_directional_swipe(
    device_id: str,
    body: DirectionalSwipeRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Execute one configured directional swipe locally, without Qwen."""

    common.verify_local_request(request, x_control_token)
    resolved_device = str(device_id or "").strip()
    try:
        controller = shared.runtime.controller_for_device(resolved_device)
    except (DeviceControllerRegistryError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if shared.runtime.device_task_registry.active_session(resolved_device):
        raise HTTPException(status_code=409, detail="该设备正在执行任务，暂不能直接滑动。")
    status = controller.device_status()
    if not status.get("controller_online") or not status.get("camera_online"):
        raise HTTPException(status_code=409, detail="控制端或摄像头离线。")
    if status.get("busy"):
        raise HTTPException(status_code=409, detail="机械臂正在执行其他任务。")
    try:
        with shared._supervised_hardware_lock(resolved_device):
            controller.begin_new_task()
            execution = controller.vision_fixed_directional_swipe(body.direction)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"固定方向滑动执行失败：{exc}") from exc
    return {
        "device_id": resolved_device,
        "direction": body.direction,
        "physical_actions": 1,
        "qwen_called": False,
        "execution": execution,
    }


def _effective_hardware_capabilities(
    hardware_capabilities: dict[str, Any],
    hardware_capability_profile: dict[str, Any] | None,
    default_text_transport: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    effective_profile = hardware_capability_profile
    if isinstance(hardware_capability_profile, dict) and default_text_transport is not None:
        effective_profile = dict(hardware_capability_profile)
        copied_actions = {
            str(name): dict(spec)
            for name, spec in dict(effective_profile.get("actions") or {}).items()
            if isinstance(spec, dict)
        }
        for action_name, operation in (
            ("input_verified_text", "append_text"),
            ("clear_verified_text", "clear_text"),
        ):
            if action_name in copied_actions:
                copied_actions[action_name]["text_transport"] = "adb_keyboard"
                copied_actions[action_name]["operation"] = operation
                copied_actions[action_name]["implicit_clear"] = False
                copied_actions[action_name]["retry_on_failure"] = False
        effective_profile["actions"] = copied_actions
    profile_actions = (
        effective_profile.get("actions", {})
        if isinstance(effective_profile, dict)
        else {}
    )
    profile_capabilities = {
        str(action): bool(spec.get("enabled"))
        for action, spec in profile_actions.items()
        if isinstance(action, str) and isinstance(spec, dict)
    }
    return effective_profile, profile_capabilities or hardware_capabilities


def _enabled_physical_actions(
    device_capabilities: dict[str, Any],
    app_launcher: Any,
) -> set[str]:
    enabled_physical_actions = {
        action
        for action in CANONICAL_ACTION_KINDS
        if action != "wait_for_change"
        and bool(device_capabilities.get(physical_capability_for_action(action), False))
    }
    if bool(getattr(app_launcher, "enabled", False)):
        enabled_physical_actions.add("launch_app")
    return enabled_physical_actions


def _device_capability_snapshot(
    active_runtime: Runtime,
) -> tuple[str, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, set[str]]:
    default_device_id = active_runtime.device_controllers.default_device_id
    capability_provider = getattr(active_runtime.controller, "hardware_capabilities", None)
    hardware_capabilities = (
        capability_provider() if callable(capability_provider) else {}
    )
    capability_profile_provider = getattr(
        active_runtime.controller,
        "hardware_capability_profile",
        None,
    )
    hardware_capability_profile = (
        capability_profile_provider()
        if callable(capability_profile_provider)
        else None
    )
    default_text_transport = active_runtime.text_transport_for_device(default_device_id)
    text_transport_status = (
        default_text_transport.status()
        if default_text_transport is not None
        and callable(getattr(default_text_transport, "status", None))
        else None
    )
    hardware_capability_profile, device_capabilities = _effective_hardware_capabilities(
        hardware_capabilities, hardware_capability_profile, default_text_transport)
    default_app_launcher = active_runtime.app_launcher_for_device(default_device_id)
    enabled_physical_actions = _enabled_physical_actions(device_capabilities, default_app_launcher)
    return (
        default_device_id,
        hardware_capabilities,
        hardware_capability_profile,
        text_transport_status,
        enabled_physical_actions,
    )


def _public_device_statuses(active_runtime: Runtime, request: Request | None = None) -> list[dict[str, Any]]:
    devices = []
    for descriptor in active_runtime.device_controllers.descriptors():
        if not common._website_visible(request, "device", descriptor["device_id"]):
            continue
        public_status = dict(
            active_runtime.controller_for_device(descriptor["device_id"]).device_status()
        )
        public_status.pop("readiness", None)
        devices.append(
            {
                **descriptor,
                **public_status,
                "capability_acceptance_actions": unverified_promotable_actions(
                    descriptor.get("verified_actions", [])
                ),
            }
        )
    return devices


def _execution_architecture_status(
    active_runtime: Runtime,
    *,
    hardware_capabilities: dict[str, Any],
    hardware_capability_profile: dict[str, Any] | None,
    text_transport_status: dict[str, Any] | None,
    enabled_physical_actions: set[str],
) -> dict[str, Any]:
    return {
        "model_role": "whole_task_visual_agent",
        "controller": "universal_action_controller",
        "model_gateway": active_runtime.model_gateway_registry.status(),
        "tool_registry": active_runtime.tool_registry.status(),
        "fixed_app_workflows_retired": True,
        "active_orchestrator": "universal_agent",
        "universal_agent": {
            "goal_protocol": "2026-09-06-single-visual-task-v1",
            "scene_protocol": UI_SCENE_PROTOCOL_VERSION,
            "action_protocol": CANONICAL_ACTION_PROTOCOL,
            "recent_navigation_protocol": RECENT_NAVIGATION_PROTOCOL,
            "controller_protocol": UNIVERSAL_CONTROLLER_PROTOCOL_VERSION,
            "goal_preview_enabled": False,
            "scene_preview_enabled": True,
            "hardware_execution_enabled": active_runtime.hardware_mode,
            "execution_mode": (
                "mock"
                if active_runtime.mock_mode or isinstance(active_runtime.controller, MockRobotController)
                else ("hardware" if active_runtime.hardware_mode else "offline")
            ),
            "physical_execution": active_runtime.hardware_mode,
            "automatic_loop_enabled": True,
            "task_budget_default_actions": DEFAULT_DEVICE_ACTION_BUDGET,
            "task_budget_default_observations": DEFAULT_OBSERVATION_BUDGET,
            "supervised_single_step_enabled": False,
            "enabled_physical_actions": sorted(enabled_physical_actions),
            "protocol_physical_actions": sorted(CANONICAL_ACTION_KINDS - {"wait_for_change"}),
            "hardware_capabilities": hardware_capabilities,
            "hardware_capability_profile": hardware_capability_profile,
            "text_transport": text_transport_status,
            "supported_app_scope": "dynamic",
            "typed_effect_authority": {
                "authority_protocol": "2026-09-02-typed-effect-kind-v1",
                "effect_policy_protocol": "2026-12-19-publish-send-auth-payment-v1",
                "authority_scope": "qwen_current_action_effect_kind",
                "retired_remote_risk_diagnostics_enabled": False,
                "canonical_action_protocol": CANONICAL_ACTION_PROTOCOL,
            },
            "observer": active_runtime.generic_scene_observer.status(),
        },
    }


@router.post("/api/device/{device_id}/pair")
def pair_device(
    device_id: str,
    body: DevicePairRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Pair and reconnect one configured Android device from the local page."""

    common.verify_local_request(request, x_control_token)
    resolved_device = str(device_id or "").strip()
    if shared.runtime.device_task_registry.active_session(resolved_device):
        raise HTTPException(status_code=409, detail="该设备正在执行任务，暂不能配对。")
    try:
        service = shared.runtime.adb_pairing_service_for_device(resolved_device)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if service is None:
        raise HTTPException(status_code=409, detail="该设备没有配置可用的 ADB 连接。")
    try:
        result = service.pair_and_connect(
            pairing_host=body.pairing_host,
            pairing_port=body.pairing_port,
            pairing_code=body.pairing_code,
        )
    except AdbPairingError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "error": str(exc)}) from exc
    return {"device_id": resolved_device, "pairing": result}


@router.get("/api/device")
def device(request: Request = None) -> dict[str, Any]:
    if isinstance(shared.runtime, RuntimeUnavailable):
        raise HTTPException(status_code=503, detail={
            "code": "runtime_not_ready", "error": shared.runtime.startup_error,
        })
    devices = _public_device_statuses(shared.runtime, request)
    if not devices:
        return {"devices": [], "default_device_id": "", "active_tasks": [], "manual_motion_tests": [],
                "generic_supervised_execution": {"active_sessions": []}}
    default_owned = common._website_visible(request, "device", shared.runtime.device_controllers.default_device_id)
    status = dict(shared.runtime.controller.device_status()) if default_owned else dict(devices[0])
    if not default_owned:
        sessions = [item for item in common._active_session_status(shared.runtime)
                    if common._website_visible(request, "session", item["session_id"])]
        return {**status, "devices": devices, "default_device_id": devices[0]["device_id"],
                "active_tasks": sessions, "manual_motion_tests": [item for item in shared._MANUAL_MOTION_MONITOR.list()
                if common._website_visible(request, "motion", item["motion_id"])],
                "generic_supervised_execution": {"active_sessions": sessions}}
    status.pop("readiness", None)
    (
        default_device_id,
        hardware_capabilities,
        hardware_capability_profile,
        text_transport_status,
        enabled_physical_actions,
    ) = _device_capability_snapshot(shared.runtime)
    status["default_device_id"] = default_device_id if default_owned else devices[0]["device_id"]
    status["devices"] = devices
    status["vision_agent"] = _website_model_status(shared.runtime.vision_provider.status())
    status["execution_architecture"] = _execution_architecture_status(
        shared.runtime,
        hardware_capabilities=hardware_capabilities,
        hardware_capability_profile=hardware_capability_profile,
        text_transport_status=text_transport_status,
        enabled_physical_actions=enabled_physical_actions,
    )
    status["execution_architecture"]["universal_agent"]["observer"] = _website_model_status(
        status["execution_architecture"]["universal_agent"]["observer"])
    for gateway in status["execution_architecture"]["model_gateway"].get("gateways", []):
        gateway["provider_status"] = _website_model_status(gateway.get("provider_status", {}))
    active_sessions = [item for item in common._active_session_status(shared.runtime)
                       if common._website_visible(request, "session", item["session_id"])]
    status["active_tasks"] = [dict(item) for item in active_sessions]
    status["manual_motion_tests"] = [item for item in shared._MANUAL_MOTION_MONITOR.list()
                                     if common._website_visible(request, "motion", item["motion_id"])]
    status["generic_supervised_execution"] = {
        "enabled": True,
        "automatic_loop_enabled": True,
        "max_physical_actions_per_confirmation": 1,
        "post_action_transition_protocol": (
            POST_ACTION_TRANSITION_PROTOCOL_VERSION
        ),
        "active_sessions": active_sessions,
    }
    return status


@router.get("/api/doctor/{device_id}")
def runtime_doctor(device_id: str) -> dict[str, Any]:
    """Run the only current zero-action runtime readiness inspection."""

    try:
        controller = shared.runtime.controller_for_device(device_id)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    active_session = shared.runtime.device_task_registry.active_session(device_id)
    coordination_lock = shared.runtime.device_runtime_resources.coordination_lock(
        device_id
    )
    acquired = coordination_lock.acquire(blocking=False)
    if not acquired and not active_session:
        active_session = "device-coordination-busy"
    try:
        camera_session = (
            shared.runtime.serial_camera_session(device_id)
            if acquired
            else nullcontext()
        )
        with camera_session:
            return run_runtime_doctor(
                device_id=device_id,
                controller=controller,
                qwen_provider=shared.runtime.vision_provider,
                text_transport=shared.runtime.text_transport_for_device(device_id),
                active_session=active_session,
                protocols={
                    "goal": "2026-09-06-single-visual-task-v1",
                    "scene": UI_SCENE_PROTOCOL_VERSION,
                    "action": CANONICAL_ACTION_PROTOCOL,
                    "controller": UNIVERSAL_CONTROLLER_PROTOCOL_VERSION,
                    "risk": "2026-12-19-publish-send-auth-payment-v1",
                },
            )
    finally:
        if acquired:
            coordination_lock.release()
