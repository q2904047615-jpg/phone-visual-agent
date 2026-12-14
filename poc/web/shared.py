"""Shared runtime objects for the web console and how they are built.

Holds configuration, the Runtime, identity/OAuth state, feature monitors,
the async start-task registry and the device guards the Runtime is wired
with. Everything else reads these as `shared.X` so a replacement (for
example single_executor's durable task registry) is seen everywhere."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from fastapi import HTTPException
from agent.application import (
    AgentDeviceRuntimeError,
    RuntimeQuotaExceeded,
    StartUniversalAgentSessionCommand,
)
from agent.application.async_task_registry import AsyncTaskRegistry
from agent.domain import DeviceTaskRegistryError, EvidenceStoreError
from agent.infrastructure import (
    DeviceControllerRegistryError,
    DeviceRuntimeResourceError,
    InterProcessLease,
    SHARED_DEVICE_LEASE_DIR,
    ExternalIdentityProviderRegistry,
    GitHubOAuthConfigurationError,
    GitHubOAuthProvider,
)
from agent.infrastructure.manual_motion import BackgroundWindowTransport, ManualMotionMonitor
from agent.application.action_adapter import GenericActionAdapterError
from agent.application.universal_agent_orchestrator import UniversalAgentOrchestratorError
from agent.domain.universal_action_controller import UniversalActionError
from agent.infrastructure.robot_controller import MockRobotController, WEB_OUTPUT_DIR
from agent.domain.vision_model import VisionAgentError
from features.lucky_bag import DedicatedLuckyBagMonitor, FastLuckyBagSessionGateway
from features.lucky_bag.gmail import DurableNotificationRouter, configured_gmail_sink
from features.notifications import JsonlNotificationOutbox
from features.qishui_ad_test import QishuiAdTestMonitor
from agent.bootstrap.runtime import (
    Runtime,
    RuntimeUnavailable,
    current_code_revision as _current_code_revision,
)

_LOGGER = logging.getLogger("web_app")  # keep the historical logger name


_SENSITIVE_DIAGNOSTIC_RE = re.compile(
    r"(?i)(authorization|api[-_ ]?key|token|password|secret|cookie)\s*[:=]\s*[^\s,;]+"
)


def _diagnostic_error_text(error: BaseException, *, limit: int = 200) -> str:
    """Return a short, single-line diagnostic without a traceback or payload."""
    text = " ".join(str(error).split())
    if not text:
        return type(error).__name__
    return _SENSITIVE_DIAGNOSTIC_RE.sub(r"\1=[REDACTED]", text)[:limit]


ROOT = Path(__file__).resolve().parent.parent  # poc/


_TRIAL_CONFIG_PATH = ROOT.parent / "trial.json"


try:
    _TRIAL_CONFIG = json.loads(_TRIAL_CONFIG_PATH.read_text(encoding="utf-8"))
except (OSError, ValueError, TypeError):
    _TRIAL_CONFIG = {}


_TRIAL_MODE = str(_TRIAL_CONFIG.get("mode") or "")


_TRIAL_PORT = int(_TRIAL_CONFIG.get("port") or 8765)


_SERVICE_VERSION = f"0.2.0-trial-{_TRIAL_MODE}" if _TRIAL_MODE else "0.2.0"


STATIC_DIR = ROOT / "static"


CONTROL_TOKEN = secrets.token_urlsafe(24)


DEVICE_REGISTRY_PATH = Path(
    os.environ.get(
        "ROBOT_DEVICE_REGISTRY",
        (ROOT / "web_app.py").with_name("device_registry.json"),
    )
)


APP_PACKAGE_REGISTRY_PATH = Path(os.environ.get("ROBOT_APP_PACKAGE_REGISTRY",
    (ROOT / "web_app.py").with_name("app_package_registry.json")))


ADB_KEYBOARD_REGISTRY_PATH = Path(os.environ.get(
    "ROBOT_ADB_KEYBOARD_REGISTRY",
    (ROOT / "web_app.py").with_name("adb_keyboard_registry.json"),
))


try:
    runtime: Runtime | RuntimeUnavailable = Runtime(
        device_registry_path=DEVICE_REGISTRY_PATH,
        app_package_registry_path=APP_PACKAGE_REGISTRY_PATH,
        adb_keyboard_registry_path=ADB_KEYBOARD_REGISTRY_PATH,
        output_dir=WEB_OUTPUT_DIR,
        ensure_device_ready=lambda device_id: _require_agent_device_ready(device_id),
        exclusive_device_session=lambda device_id: _agent_device_execution(device_id),
        code_revision_provider=lambda: _current_code_revision(ROOT.parent),
    )
except Exception as exc:
    runtime = RuntimeUnavailable(exc)


control_plane_identity_registry = ExternalIdentityProviderRegistry()


_github_oauth_provider = None


try:
    _github_oauth_provider = GitHubOAuthProvider.from_environment(identity_store=getattr(runtime, "control_plane_repository", None))
except GitHubOAuthConfigurationError as exc:
    # A partial deployment configuration must fail closed for external login
    # without preventing the local phone Runtime from starting.
    _LOGGER.warning("GitHub OAuth provider disabled: %s", _diagnostic_error_text(exc))


if _github_oauth_provider is not None:
    control_plane_identity_registry.register(_github_oauth_provider)


class _QishuiAdTestGateway:
    """Expose only start, observe, one confirmed back, and cancel."""

    def start(self, *, goal: str, device_id: str, run_dir: Path) -> dict[str, Any]:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        session_id = uuid.uuid4().hex
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / ".evidence-run").touch()
        (run_dir / ".active").touch()
        started = runtime.universal_agent_session_service.start(
            StartUniversalAgentSessionCommand(
                session_id=session_id,
                raw_goal=goal,
                exact_input_text=None,
                exact_action_kind=None,
                exact_target_label="",
                device_id=device_id,
                run_dir=run_dir,
                auto_advance=False,
                max_physical_actions=1,
                max_observations=20,
            )
        )
        return {"session": started.session.snapshot()}

    def get(self, session_id: str) -> dict[str, Any]:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        return {"session": runtime.universal_agent_session_service.require(session_id).snapshot()}

    def observe(self, session_id: str, *, device_id: str) -> dict[str, Any]:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        session = runtime.universal_agent_session_service.require(session_id)
        refreshed = runtime.universal_agent_session_service.refresh(
            session, requested_device_id=device_id,
        )
        return {"session": refreshed.session.snapshot()}

    def confirm(self, session_id: str, *, device_id: str,
        confirmation: dict[str, Any]) -> dict[str, Any]:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        session = runtime.universal_agent_session_service.require(session_id)
        confirmed = runtime.universal_agent_session_service.confirm(
            session, confirmed=True, confirmation=confirmation,
        )
        return {"session": confirmed.session.snapshot()}

    def cancel(self, session_id: str, *, device_id: str) -> dict[str, Any]:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        session = runtime.universal_agent_session_service.require(session_id)
        cancelled = runtime.universal_agent_session_service.cancel(
            session_id, requested_device_id=device_id,
        )
        return {"session": cancelled.session.snapshot()}


class _LuckyBagGateway:
    """Adapter from the monitor to the isolated two-observation flow."""

    def _fast(self) -> FastLuckyBagSessionGateway:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        value = getattr(self, "_runner", None)
        if value is None:
            value = self._runner = FastLuckyBagSessionGateway(
                controller_for_device=runtime.controller_for_device,
                capture_frame=runtime.capture_agent_frame,
                observer=runtime.generic_scene_observer,
                ensure_device_ready=lambda device_id: _require_agent_device_ready(device_id),
                exclusive_device_session=lambda device_id: _agent_device_execution(device_id),
            )
        return value

    def start(self, *, goal: str, device_id: str, run_dir: Path, visual_reference_paths: tuple[Path, ...] = ()) -> dict[str, Any]:
        if isinstance(runtime, RuntimeUnavailable):
            raise RuntimeError(runtime.startup_error)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / ".evidence-run").touch()
        (run_dir / ".active").touch()
        return self._fast().start(
            goal=goal, device_id=device_id, run_dir=run_dir,
            visual_reference_paths=tuple(visual_reference_paths),
        )

    def get(self, session_id: str) -> dict[str, Any]:
        return self._fast().get(session_id)

    def auto(self, session_id: str, *, max_physical_actions: int, max_observations: int) -> dict[str, Any]:
        return self._fast().auto(
            session_id, max_physical_actions=max_physical_actions,
            max_observations=max_observations,
        )

    def pause(self, session_id: str) -> dict[str, Any]:
        return self._fast().pause(session_id)

    def cancel(self, session_id: str) -> dict[str, Any]:
        return self._fast().cancel(session_id)


_LUCKY_BAG_OUTPUT_DIR = WEB_OUTPUT_DIR / "lucky_bag"


_LUCKY_BAG_OUTBOX = JsonlNotificationOutbox(
    _LUCKY_BAG_OUTPUT_DIR / "lucky_bag_notifications.jsonl"
)


_LUCKY_BAG_NOTIFICATIONS = DurableNotificationRouter(
    outbox=_LUCKY_BAG_OUTBOX,
    remote=configured_gmail_sink(),
)


_LUCKY_BAG_MONITOR = DedicatedLuckyBagMonitor(
    runtime=runtime,
    hardware_lock=lambda device_id: _supervised_hardware_lock(device_id),
    output_root=_LUCKY_BAG_OUTPUT_DIR,
    notification_sink=_LUCKY_BAG_NOTIFICATIONS,
)


_QISHUI_AD_TEST_OUTPUT_DIR = WEB_OUTPUT_DIR / "qishui_ad_test"


_QISHUI_AD_TEST_MONITOR = QishuiAdTestMonitor(
    gateway=_QishuiAdTestGateway(),
    output_root=_QISHUI_AD_TEST_OUTPUT_DIR,
)


_GENERIC_START_TASKS = AsyncTaskRegistry(
    ttl_seconds=float(os.environ.get("ROBOT_START_TASK_TTL_SECONDS", "3600")),
    max_tasks=int(os.environ.get("ROBOT_START_TASK_MAX", "256")),
)


def _manual_transport_factory(device_id: str) -> BackgroundWindowTransport:
    controller = runtime.controller_for_device(device_id)
    return BackgroundWindowTransport(
        controller,
        mock=isinstance(controller, MockRobotController),
    )


_MANUAL_MOTION_OUTPUT_DIR = WEB_OUTPUT_DIR / "manual_motion"


_MANUAL_MOTION_MONITOR = ManualMotionMonitor(
    registry=(runtime.device_task_registry if not isinstance(runtime, RuntimeUnavailable) else None),
    transport_factory=_manual_transport_factory,
    output_dir=_MANUAL_MOTION_OUTPUT_DIR,
)


def _require_supervised_device_ready(device_id: str | None = None) -> None:
    controller = runtime.controller_for_device(
        device_id or runtime.device_controllers.default_device_id
    )
    status = controller.device_status()
    if not status.get("controller_online") or not status.get("camera_online"):
        raise HTTPException(status_code=409, detail="控制端或摄像头离线。")
    if status.get("busy"):
        raise HTTPException(status_code=409, detail="机械臂正在执行其他任务。")
    if not runtime.vision_provider.status().get("configured"):
        raise HTTPException(status_code=409, detail="千问视觉尚未配置。")


@contextmanager
def _supervised_hardware_lock(device_id: str | None = None) -> Iterator[None]:
    resolved_device = str(
        device_id or runtime.device_controllers.default_device_id
    ).strip()
    controller = runtime.controller_for_device(resolved_device)
    lease_path = (
        SHARED_DEVICE_LEASE_DIR / "physical_hardware_action.lease"
        if resolved_device == runtime.device_controllers.default_device_id
        else SHARED_DEVICE_LEASE_DIR
        / f"physical_hardware_action_{re.sub(r'[^A-Za-z0-9_.-]+', '_', resolved_device)}.lease"
    )
    process_lease = InterProcessLease(
        lease_path,
        owner_id=f"web-{os.getpid()}-{threading.get_ident()}",
        metadata={"purpose": "physical_hardware_action", "device_id": resolved_device},
    )
    if not process_lease.acquire():
        raise HTTPException(status_code=409, detail="另一进程已占用机械臂物理控制权。")
    coordination_lock = runtime.device_runtime_resources.coordination_lock(
        resolved_device
    )
    if not coordination_lock.acquire(blocking=False):
        process_lease.release()
        raise HTTPException(status_code=409, detail="已有语义观察或动作正在进行。")
    if not controller.operation_lock.acquire(blocking=False):
        coordination_lock.release()
        process_lease.release()
        raise HTTPException(status_code=409, detail="机械臂物理控制权已被占用。")
    try:
        with runtime.serial_camera_session(resolved_device):
            yield
    finally:
        controller.operation_lock.release()
        coordination_lock.release()
        process_lease.release()


def _require_agent_device_ready(device_id: str) -> None:
    try:
        _require_supervised_device_ready(device_id)
    except HTTPException as exc:
        raise AgentDeviceRuntimeError(
            exc.detail,
            status_code=exc.status_code,
        ) from exc


@contextmanager
def _agent_device_execution(device_id: str) -> Iterator[None]:
    try:
        with _supervised_hardware_lock(device_id):
            yield
    except HTTPException as exc:
        raise AgentDeviceRuntimeError(
            exc.detail,
            status_code=exc.status_code,
        ) from exc


COMMON_OPERATION_ERRORS = (
    DeviceControllerRegistryError,
    DeviceRuntimeResourceError,
    DeviceTaskRegistryError,
    GenericActionAdapterError,
    UniversalActionError,
    EvidenceStoreError,
    UniversalAgentOrchestratorError,
    VisionAgentError,
    RuntimeQuotaExceeded,
)
