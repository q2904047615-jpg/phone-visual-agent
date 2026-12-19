"""Routes: universal agent scenes, supervised sessions and chat."""
from __future__ import annotations

import shutil
import time
import uuid
from datetime import datetime
from typing import Any
from fastapi import APIRouter, Header, HTTPException, Request
from agent.interfaces import website_access
from agent.application import (
    AgentEntryRouteError,
    AgentEntryRouter,
    AgentDeviceRuntimeError,
    AgentSessionCommandError,
    AgentSessionRecoveryRequiredError,
    StartUniversalAgentSessionCommand,
)
from agent.domain import (
    AgentSession,
    AgentSessionConflictError,
    AgentSessionDeviceMismatchError,
    AgentSessionNotFoundError,
)
from agent.infrastructure.generic_action_adapter import persist_observer_failure_diagnostic
from agent.application.action_adapter import GenericActionAdapterError
from agent.domain.session import TERMINAL_SESSION_STATUSES
from agent.infrastructure.robot_controller import WEB_OUTPUT_DIR
from agent.infrastructure.sqlite_control_plane_repository import LOCAL_ORGANIZATION_ID
from agent.domain.vision_model import VisionAgentError
from agent.interfaces.http_models import (
    GenericEffectApprovalRequest,
    GenericSceneRequest,
    GenericSupervisedAutoRequest,
    GenericSupervisedDeviceRequest,
    GenericRecoveryReconciliationRequest,
    GenericSupervisedStartRequest,
    GenericSupervisedStepRequest,
    AgentChatRequest,
    AgentEntryRequest,
)
from agent.bootstrap.runtime import RuntimeUnavailable

from web import common, shared

router = APIRouter()


def _require_generic_supervised_session(session_id: str) -> AgentSession:
    try:
        return shared.runtime.universal_agent_session_service.require(session_id)
    except AgentSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _raise_agent_device_runtime_error(exc: AgentDeviceRuntimeError) -> None:
    raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _raise_agent_session_device_mismatch(
    exc: AgentSessionDeviceMismatchError,
) -> None:
    raise HTTPException(
        status_code=409,
        detail={
            "success": False,
            "physical_actions": 0,
            "error": str(exc),
        },
    ) from exc


@router.post("/api/agent/generic-scene")
def observe_generic_scene(
    body: GenericSceneRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Capture a stable scene graph without moving or clicking the robot."""

    common.verify_local_request(request, x_control_token)
    shared._require_supervised_device_ready()
    frames = []
    with shared._supervised_hardware_lock():
        for index in range(4):
            frame = shared.runtime.controller.vision_capture()
            if frame.width < 400 or frame.height < 700:
                raise HTTPException(
                    status_code=409,
                    detail="摄像头返回残缺画面，未调用通用观察器。",
                )
            frames.append(frame)
            if index < 3:
                time.sleep(0.5)
        try:
            scene = shared.runtime.generic_scene_observer.observe(
                frames=frames,
                goal_context=body.goal,
                device_id=shared.runtime.device_controllers.default_device_id,
            )
        except VisionAgentError as exc:
            failure_dir = WEB_OUTPUT_DIR / (
                "generic_scene_failure_"
                + datetime.now().strftime("%Y%m%d_%H%M%S_")
                + uuid.uuid4().hex[:8]
            )
            try:
                persist_observer_failure_diagnostic(
                    shared.runtime.generic_scene_observer,
                    evidence_dir=failure_dir,
                    prefix="generic_scene_preview",
                    error=exc,
                )
            except Exception:
                pass
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "mode": "generic_scene_preview",
        "executed": False,
        "physical_action_requested": False,
        "scene": scene.to_dict(),
        "diagnostics": dict(shared.runtime.generic_scene_observer.last_diagnostics),
    }


def _write_generic_supervised_report(session: AgentSession) -> str:
    """Return the atomic report already maintained by the orchestrator."""
    if session.status in TERMINAL_SESSION_STATUSES:
        try:
            (session.run_dir / ".active").unlink(missing_ok=True)
        except OSError:
            pass
    return str(session.run_dir / "report.json")


def _generic_supervised_failure(
    session: AgentSession | None,
    exc: Exception,
    *,
    request_action_count: int = 0,
) -> dict[str, Any]:
    physical_actions = max(0, int(request_action_count))
    if isinstance(exc, GenericActionAdapterError):
        physical_actions = max(physical_actions, int(exc.physical_actions))
    return {
        "success": False,
        "physical_actions": physical_actions,
        "error": str(exc),
        "evidence": (
            list(session.snapshot().get("evidence", [])) if session else []
        ),
        "session": session.snapshot() if session else None,
        "report": _write_generic_supervised_report(session) if session else None,
    }


GENERIC_SESSION_ERRORS = (
    AgentSessionCommandError,
    AgentSessionRecoveryRequiredError,
    AgentSessionConflictError,
    *shared.COMMON_OPERATION_ERRORS,
)


def _confirmation_payload(body: Any) -> dict[str, Any] | None:
    confirmation = getattr(body, "confirmation", None)
    return confirmation.model_dump() if confirmation is not None else None


def _execute_queued_generic_start(body, request, control_token):
    # A queued closure can outlive the request's identity/device leases. Reuse
    # the same authority at dispatch, rather than trusting cached principal data.
    import asyncio
    store = common._control_plane_store()
    asyncio.run(website_access.authorize(request, store, common.verify_local_origin,
                                        shared.runtime.device_controllers.default_device_id))
    with website_access.member_access(store, request):
        with website_access.device_access(store, request, request.state.website_devices):
            return start_generic_supervised_session(body, request, control_token)


@router.post("/api/agent/generic-supervised/start-async")
def start_generic_supervised_async(body: GenericSupervisedStartRequest, request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token")) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    task_id = uuid.uuid4().hex
    request.state.start_session_id = uuid.uuid4().hex
    common._claim_website_resource(request, "start", task_id, body.device_id)
    try:
        active = shared._GENERIC_START_TASKS.active_for("device_id", body.device_id)
        if active is not None:
            raise HTTPException(
                status_code=409,
                detail={
                    "success": False,
                    "code": "device_start_already_queued",
                    "error": f"设备 {body.device_id} 已有待启动任务。",
                    "task_id": active.get("task_id"),
                },
            )
        shared._GENERIC_START_TASKS.reserve(
            task_id,
            metadata={"task_id": task_id, "device_id": body.device_id,
                      "session_id": request.state.start_session_id},
        )
        shared._GENERIC_START_TASKS.submit(
            task_id,
            lambda: _execute_queued_generic_start(body, request, x_control_token),
        )
    except OverflowError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="异步启动执行器当前不可用。") from exc
    return {"task_id": task_id, "status": "running"}


@router.get("/api/agent/generic-supervised/start-async/{task_id}")
def get_generic_supervised_start_task(
    task_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    task = shared._GENERIC_START_TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="启动任务不存在或已过期。")
    payload = {"task_id": task_id, **{key: value for key, value in task.items() if key != "created_monotonic"}}
    error_detail = payload.get("error_detail")
    if error_detail is not None:
        payload["detail"] = error_detail
        if isinstance(error_detail, dict):
            for key in ("code", "phase", "recoverable"):
                if key in error_detail:
                    payload[key if key != "code" else "error_code"] = error_detail[key]
    return payload


@router.post("/api/agent/generic-supervised/start-async/{task_id}/cancel")
def cancel_generic_supervised_start_task(
    task_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Cancel a queued asynchronous start before it creates a device session."""

    common.verify_local_request(request, x_control_token)
    task = shared._GENERIC_START_TASKS.cancel(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="启动任务不存在或已过期。")
    payload = {"task_id": task_id, **{key: value for key, value in task.items() if key != "created_monotonic"}}
    error_detail = payload.get("error_detail")
    if error_detail is not None:
        payload["detail"] = error_detail
    return payload


@router.post("/api/agent/generic-supervised/start")
def start_generic_supervised_session(
    body: GenericSupervisedStartRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Start one canonical whole-task visual session.

    Automatic mode advances the same Planner ToolIntent loop with Qwen as the
    current Model Gateway; it does not build
    a local plan or restrict execution to a read-only action subset.
    """

    common.verify_local_request(request, x_control_token)
    session_id = getattr(request.state, "start_session_id", None) or uuid.uuid4().hex
    common._claim_website_resource(request, "session", session_id, body.device_id)
    run_dir = WEB_OUTPUT_DIR / (
        "generic_supervised_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_")
        + session_id[:8]
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / ".evidence-run").touch()
    (run_dir / ".active").touch()
    session = None
    try:
        started = shared.runtime.universal_agent_session_service.start(
            StartUniversalAgentSessionCommand(
                session_id=session_id,
                raw_goal=body.text,
                exact_input_text=body.exact_input_text,
                exact_action_kind=body.exact_action_kind,
                exact_target_label=body.exact_target_label,
                device_id=body.device_id,
                run_dir=run_dir,
                auto_advance=body.auto_advance,
                conversation=tuple(item.model_dump() for item in body.conversation),
                max_physical_actions=body.max_physical_actions,
                max_observations=body.max_observations,
                organization_id=str((getattr(request.state, "principal", None) or {}).get("organization_id") or LOCAL_ORGANIZATION_ID),
                principal_user_id=str((getattr(request.state, "principal", None) or {}).get("user_id") or "local-owner"),
            )
        )
        session = started.session
        auto_result = started.automatic_progress
        report = _write_generic_supervised_report(session)
        return {
            "mode": (
                "generic_supervised_autonomous_safe_loop"
                if body.auto_advance is True
                else "generic_supervised_single_step"
            ),
            "physical_actions": auto_result["physical_actions"],
            "automatic_loop_supported": True,
            "automatic_loop_enabled": body.auto_advance,
            "automatic_progress": auto_result,
            "session": session.snapshot(),
            "report": report,
        }
    except AgentDeviceRuntimeError as exc:
        try:
            if session is None:
                shutil.rmtree(run_dir, ignore_errors=True)
            else:
                (run_dir / ".active").unlink(missing_ok=True)
        except OSError:
            pass
        _raise_agent_device_runtime_error(exc)
    except GENERIC_SESSION_ERRORS as exc:
        if session is None:
            try:
                session = shared.runtime.universal_agent_session_service.require(session_id)
            except AgentSessionNotFoundError:
                try:
                    shutil.rmtree(run_dir, ignore_errors=True)
                except OSError:
                    pass
        failure = _generic_supervised_failure(session, exc)
        failure["evidence"] = [
            str(path) for path in sorted(run_dir.glob("*.jpg"))
        ]
        raise HTTPException(status_code=409, detail=failure) from exc


@router.get("/api/agent/generic-supervised/{session_id}")
def get_generic_supervised_session(
    session_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    return {
        "mode": "generic_supervised_single_step",
        "session": session.snapshot(),
        "report": str(session.run_dir / "report.json"),
    }


@router.get("/api/agent/generic-supervised/{session_id}/events")
def get_generic_supervised_events(
    session_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Return the durable Runtime event cursor for the console Trace view."""

    common.verify_local_request(request, x_control_token)
    _require_generic_supervised_session(session_id)
    after_raw = request.query_params.get("after_sequence", "0")
    limit_raw = request.query_params.get("limit", "200")
    try:
        after_sequence = int(after_raw)
        limit = int(limit_raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="after_sequence和limit必须是整数。") from exc
    if after_sequence < 0 or not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="after_sequence必须非负，limit必须在1～200之间。")
    repository = getattr(shared.runtime, "agent_session_repository", None)
    read_events = getattr(repository, "read_events", None)
    if not callable(read_events):
        raise HTTPException(status_code=503, detail="当前Runtime没有可查询的持久事件账本。")
    try:
        page = read_events(session_id, after_sequence=after_sequence, limit=limit)
    except AgentSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "protocol_version": page.to_dict()["protocol_version"],
        "session_id": session_id,
        "after_sequence": after_sequence,
        "events": [event.to_dict() for event in page.events],
        "next_sequence": page.next_sequence,
        "has_more": page.has_more,
    }


@router.post("/api/agent/chat")
def unified_agent_chat(
    body: AgentEntryRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Let the Model Gateway suggest chat-only or Runtime task routing."""

    common.verify_local_request(request, x_control_token)
    if isinstance(shared.runtime, RuntimeUnavailable):
        raise HTTPException(status_code=503, detail=shared.runtime.startup_error)
    text = body.text.strip()
    if not text:
        raise HTTPException(
            status_code=422,
            detail={"success": False, "code": "empty_message", "error": "消息不能为空。"},
        )
    try:
        conversation = [
            {"role": item.role, "content": item.content}
            for item in body.conversation
        ]
        conversation.append({"role": "user", "content": text})
        gateway = shared.runtime.model_gateway_registry.default()
        route = AgentEntryRouter(gateway).route(text=text, conversation=conversation[:-1])
        route_body = route.to_dict()
        if route.route == "chat_only":
            return {
                "mode": "agent_text_conversation",
                "reply": route.reply,
                "conversation": [*conversation, {"role": "assistant", "content": route.reply}],
                "phone_task_started": False,
                "route": route.route,
                "route_contract": route_body,
            }
        start_body = GenericSupervisedStartRequest(
            text=text,
            device_id=body.device_id,
            auto_advance=True,
            conversation=conversation,
            max_physical_actions=body.max_physical_actions,
            max_observations=body.max_observations,
        )
        started = start_generic_supervised_async(start_body, request, x_control_token)
        return {
            "mode": "agent_multimodal_conversation",
            "task_id": started["task_id"],
            "status": started["status"],
            "reply": route.reply,
            "conversation": conversation,
            "phone_task_started": True,
            "route": route.route,
            "route_contract": route_body,
        }
    except HTTPException:
        raise
    except AgentEntryRouteError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "success": False,
                "code": "agent_entry_route_failed",
                "phase": "agent_entry_route",
                "error": str(exc),
            },
        ) from exc
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/agent/generic-supervised/{session_id}/chat")
def unified_agent_chat_in_session(
    session_id: str,
    body: AgentChatRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Continue the multimodal conversation; Model Gateway suggestions are signed by Planner."""

    common.verify_local_request(request, x_control_token)
    if isinstance(shared.runtime, RuntimeUnavailable):
        raise HTTPException(status_code=503, detail=shared.runtime.startup_error)
    try:
        with shared.runtime.agent_session_repository.locked(session_id) as session:
            if session.device_id != body.device_id:
                raise AgentSessionDeviceMismatchError(session.device_id, body.device_id)
            session.conversation.append({"role": "user", "content": body.text.strip()})
            refreshed = shared.runtime.universal_agent_session_service.refresh(
                session, requested_device_id=body.device_id)
            snapshot = refreshed.session.snapshot()
        result = {
            "mode": "agent_multimodal_conversation",
            "reply": snapshot.get("qwen_reply", ""),
            "session": snapshot,
        }
        if snapshot.get("status") not in TERMINAL_SESSION_STATUSES:
            automatic = shared.runtime.universal_agent_session_service.run_automatic(
                shared.runtime.universal_agent_session_service.require(session_id),
                requested_device_id=body.device_id,
                confirmed=False,
                confirmation=None,
            )
            result["session"] = automatic.session.snapshot()
            result["automatic_progress"] = automatic.operation
            result["reply"] = result["session"].get("qwen_reply", "")
        return result
    except AgentSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/agent/generic-supervised/{session_id}/approve-effect")
def approve_generic_supervised_effect(
    session_id: str,
    body: GenericEffectApprovalRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Approve one canonical local-effect policy scope and execute at most one action."""

    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    before_actions = session.physical_actions
    try:
        approved = shared.runtime.universal_agent_session_service.approve_effects(
            session,
            confirmed=body.confirmed,
            confirmation=(
                _confirmation_payload(body)
            ),
        )
        result = approved.operation
        request_actions = approved.physical_actions
        report = _write_generic_supervised_report(session)
        response = {
            "mode": "generic_supervised_single_step",
            "physical_actions": request_actions,
            "automatic_loop_enabled": False,
            "session": session.snapshot(),
            "report": report,
        }
        if hasattr(result, "action_outcome"):
            response["execution"] = result.to_dict()
        else:
            response["proposal"] = result.proposal.to_dict()
        return response
    except AgentDeviceRuntimeError as exc:
        _raise_agent_device_runtime_error(exc)
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        request_actions = max(0, session.physical_actions - before_actions)
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=request_actions,
            ),
        ) from exc


@router.post("/api/agent/generic-supervised/{session_id}/confirm")
def confirm_generic_supervised_session(
    session_id: str,
    body: GenericSupervisedStepRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Consume one exact authority scope and execute at most one action."""

    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    before_actions = session.physical_actions
    try:
        confirmed = shared.runtime.universal_agent_session_service.confirm(
            session,
            confirmed=body.confirmed,
            confirmation=(
                _confirmation_payload(body)
            ),
        )
        result = confirmed.operation
        report = _write_generic_supervised_report(session)
        return {
            "mode": "generic_supervised_single_step",
            "automatic_loop_enabled": False,
            "execution": result.to_dict(),
            "session": session.snapshot(),
            "report": report,
        }
    except AgentDeviceRuntimeError as exc:
        _raise_agent_device_runtime_error(exc)
    except GENERIC_SESSION_ERRORS as exc:
        request_actions = max(0, session.physical_actions - before_actions)
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=request_actions,
            ),
        ) from exc


@router.post("/api/agent/generic-supervised/{session_id}/next")
def plan_next_generic_supervised_step(
    session_id: str,
    body: GenericSupervisedDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Reobserve and propose the next action without touching the robot."""

    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    before_actions = session.physical_actions
    try:
        refreshed = shared.runtime.universal_agent_session_service.refresh(
            session,
            requested_device_id=body.device_id,
        )
        decision = refreshed.operation
        report = _write_generic_supervised_report(session)
        return {
            "mode": "generic_supervised_single_step",
            "physical_actions": 0,
            "automatic_loop_enabled": False,
            "proposal": decision.proposal.to_dict(),
            "session": session.snapshot(),
            "report": report,
        }
    except AgentDeviceRuntimeError as exc:
        _raise_agent_device_runtime_error(exc)
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=max(
                    0, session.physical_actions - before_actions
                ),
            ),
        ) from exc


@router.post("/api/agent/generic-supervised/{session_id}/auto")
def run_generic_supervised_safe_loop(
    session_id: str,
    body: GenericSupervisedAutoRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Continue the task within cumulative limits; publishing, sending, login and payment stop for the user."""

    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    before_actions = session.physical_actions
    try:
        automatic = shared.runtime.universal_agent_session_service.run_automatic(
            session,
            requested_device_id=body.device_id,
            confirmed=body.confirmed,
            confirmation=(
                _confirmation_payload(body)
            ),
            max_physical_actions=body.max_physical_actions,
            max_observations=body.max_observations,
        )
        result = automatic.operation
        report = _write_generic_supervised_report(session)
        return {
            "mode": "generic_supervised_safe_loop",
            "automatic_loop_enabled": True,
            "execution": result,
            "session": session.snapshot(),
            "report": report,
        }
    except AgentDeviceRuntimeError as exc:
        _raise_agent_device_runtime_error(exc)
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=max(
                    0, session.physical_actions - before_actions
                ),
            ),
        ) from exc


@router.post("/api/agent/generic-supervised/{session_id}/cancel")
def cancel_generic_supervised_session(
    session_id: str,
    body: GenericSupervisedDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    try:
        cancelled = shared.runtime.universal_agent_session_service.cancel(
            session_id,
            requested_device_id=body.device_id,
        )
    except AgentSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=0,
            ),
        ) from exc
    session = cancelled.session
    report = _write_generic_supervised_report(session)
    return {"session": session.snapshot(), "report": report}


@router.post("/api/agent/generic-supervised/{session_id}/reconcile")
def reconcile_generic_supervised_session(
    session_id: str,
    body: GenericRecoveryReconciliationRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    try:
        reconciled = shared.runtime.universal_agent_session_service.reconcile_recovered(
            session_id,
            requested_device_id=body.device_id,
            external_effect=body.external_effect,
            confirmed=body.confirmed,
            resume=body.resume,
        )
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=0,
            ),
        ) from exc
    report = _write_generic_supervised_report(reconciled.session)
    replacement = reconciled.replacement
    return {
        "mode": "generic_supervised_recovery",
        "session": reconciled.session.snapshot(),
        "replacement_session": replacement.snapshot() if replacement is not None else None,
        "report": report,
    }


@router.post("/api/agent/generic-supervised/{session_id}/pause")
def pause_generic_supervised_session(
    session_id: str,
    body: GenericSupervisedDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Invalidate any pending confirmation without touching hardware."""

    common.verify_local_request(request, x_control_token)
    session = _require_generic_supervised_session(session_id)
    try:
        paused = shared.runtime.universal_agent_session_service.pause(
            session_id,
            requested_device_id=body.device_id,
        )
    except AgentSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AgentSessionDeviceMismatchError as exc:
        _raise_agent_session_device_mismatch(exc)
    except GENERIC_SESSION_ERRORS as exc:
        raise HTTPException(
            status_code=409,
            detail=_generic_supervised_failure(
                session,
                exc,
                request_action_count=0,
            ),
        ) from exc
    session = paused.session
    report = _write_generic_supervised_report(session)
    return {
        "physical_actions": 0,
        "session": session.snapshot(),
        "report": report,
    }
