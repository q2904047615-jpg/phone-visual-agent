"""Routes: bootstrap page, browser session and the control plane
(organizations, members, teams, projects, identities, GitHub OAuth)."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping
from fastapi import APIRouter, Header, HTTPException, Request
from agent.interfaces import website_access
from fastapi.responses import FileResponse, Response, RedirectResponse
from agent.infrastructure import (
    SqliteControlPlaneRepository,
    ExternalIdentityMappingNotFound,
    ExternalIdentityProviderUnavailable,
    GitHubOAuthProvider,
)
from agent.domain.control_plane import (
    manageable_member_roles,
    API_CONTRACT_VERSION,
    CONTROL_PLANE_PROTOCOL,
    EXTERNAL_IDENTITY_PROTOCOL,
    GITHUB_OAUTH_BROWSER_PROTOCOL,
)
from agent.infrastructure.manual_motion import ManualMotionMonitor
from agent.infrastructure.robot_controller import MockRobotController
from agent.interfaces.http_models import (
    ControlPlaneExternalIdentityRequest,
    ControlPlanePrincipalWriteRequest,
    ControlPlanePrincipalUpdateRequest,
    GitHubIdentityWriteRequest,
    ControlPlaneQuotaWriteRequest,
    ControlPlanePlatformRollbackRequest,
    DeviceAssignmentRequest,
    ControlPlaneTeamUpdateRequest,
    ControlPlaneTeamWriteRequest,
    ControlPlaneProjectUpdateRequest,
    ControlPlaneProjectWriteRequest,
)
from agent.bootstrap.runtime import (
    RuntimeUnavailable,
    current_code_revision as _current_code_revision,
)

from web import common, shared

router = APIRouter()


_github_oauth_pending_verifiers: dict[str, tuple[str, float, str]] = {}


_BROWSER_SESSION_COOKIE = website_access.PRINCIPAL_COOKIE


_OAUTH_BROWSER_COOKIE = "agent_oauth_browser"


_AUTH_COOKIE_PATH = "/api/control-plane/auth"


_GITHUB_OAUTH_STATE_TTL_SECONDS = 600


_API_RELOAD_LOCK = threading.Lock()


_API_RELOAD_SCHEDULED = False


def _api_reload_blockers() -> list[dict[str, Any]]:
    """Return active work that must settle before replacing this API process."""

    blockers: list[dict[str, Any]] = []
    queued_starts = getattr(shared._GENERIC_START_TASKS, "active_tasks", None)
    if callable(queued_starts):
        blockers.extend({"kind": "async_start", "task_id": item.get("task_id"),
                         "status": item.get("status")} for item in queued_starts())
    if not isinstance(shared.runtime, RuntimeUnavailable):
        blockers.extend(
            {
                "kind": "generic_session",
                "session_id": item["session_id"],
                "device_id": item["device_id"],
                "status": item["status"],
            }
            for item in common._active_session_status(shared.runtime)
        )
    for record in shared._LUCKY_BAG_MONITOR.list():
        if record.status in {"starting", "running", "waiting_confirmation"}:
            blockers.append({
                "kind": "lucky_bag_monitor",
                "monitor_id": record.monitor_id,
                "device_id": record.profile.device_id,
                "status": record.status,
            })
    for record in shared._MANUAL_MOTION_MONITOR.list():
        if record["status"] in ManualMotionMonitor.ACTIVE:
            blockers.append({
                "kind": "manual_motion",
                "motion_id": record["motion_id"],
                "device_id": record["profile"]["device_id"],
                "status": record["status"],
            })
    return blockers


def _replace_api_process() -> None:
    """Replace this checkout's API process after the HTTP response is sent."""

    global _API_RELOAD_SCHEDULED
    time.sleep(0.2)
    os.chdir(shared.ROOT)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            *(["single_executor:create_app", "--factory"]
              if os.environ.get("PHONE_AGENT_EXECUTOR_MODE") == "1" else ["web_app:app"]),
            "--host",
            os.environ.get("ROBOT_API_HOST", "127.0.0.1"),
            "--port",
            os.environ.get("ROBOT_API_PORT", "8765"),
        ],
    )


def _schedule_api_reload() -> bool:
    global _API_RELOAD_SCHEDULED
    with _API_RELOAD_LOCK:
        if _API_RELOAD_SCHEDULED:
            return False
        _API_RELOAD_SCHEDULED = True
        threading.Thread(
            target=_replace_api_process,
            name="api-self-reload",
            daemon=True,
        ).start()
        return True


def _control_plane_request_id(request: Request) -> str:
    value = str(request.headers.get("x-request-id") or "").strip()
    return value[:128] if value else uuid.uuid4().hex


def _control_plane_envelope(data: Any) -> dict[str, Any]:
    return {
        "control_plane_protocol": CONTROL_PLANE_PROTOCOL,
        "api_version": API_CONTRACT_VERSION,
        "data": data,
    }


def _validate_control_plane_page(after_sequence: int, limit: int) -> tuple[int, int]:
    if isinstance(after_sequence, bool) or after_sequence < 0:
        raise HTTPException(status_code=422, detail="after_sequence 必须是非负整数。")
    if isinstance(limit, bool) or limit < 1 or limit > 100:
        raise HTTPException(status_code=422, detail="limit 必须在 1-100。")
    return int(after_sequence), int(limit)


def _control_plane_write_context(
    request: Request,
    organization_id: str,
    operation: str,
    permission: str,
    x_control_token: str | None,
    x_control_plane_token: str | None,
    idempotency_key: str | None,
) -> tuple[SqliteControlPlaneRepository, dict[str, Any], str]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    request_id = _control_plane_request_id(request)
    x_control_plane_token = x_control_plane_token or website_access.identity_token(request)
    if not x_control_plane_token:
        store.record_audit(organization_id=organization_id, resource=operation, outcome="identity_required",
                           request_id=request_id, metadata={"permission": permission}, actor="anonymous")
        raise HTTPException(status_code=401, detail={"code": "identity_required", "message": "需要 Control Plane 主体会话。"})
    principal = store.authenticate_identity_session(x_control_plane_token)
    if principal is None:
        store.record_audit(organization_id=organization_id, resource=operation, outcome="identity_invalid",
                           request_id=request_id, metadata={"permission": permission}, actor="anonymous")
        raise HTTPException(status_code=401, detail={"code": "identity_invalid", "message": "Control Plane 主体会话无效或已过期。"})
    if principal["organization_id"] != organization_id:
        store.record_audit(organization_id=organization_id, resource=operation, outcome="organization_forbidden",
                           request_id=request_id, metadata={"permission": permission, "user_id": principal["user_id"]}, actor=principal["user_id"])
        raise HTTPException(status_code=403, detail={"code": "organization_forbidden", "message": "主体不属于请求组织。"})
    if permission not in principal["permissions"]:
        store.record_audit(organization_id=organization_id, resource=operation, outcome="permission_denied",
                           request_id=request_id, metadata={"permission": permission, "user_id": principal["user_id"]}, actor=principal["user_id"])
        raise HTTPException(status_code=403, detail={"code": "permission_denied", "message": f"缺少权限：{permission}。"})
    key = str(idempotency_key or "").strip()
    if not key or len(key) > 128:
        store.record_audit(organization_id=organization_id, resource=operation, outcome="idempotency_required",
                           request_id=request_id, metadata={"permission": permission, "user_id": principal["user_id"]}, actor=principal["user_id"])
        raise HTTPException(status_code=422, detail={"code": "idempotency_required", "message": "写操作必须提供 1-128 位 Idempotency-Key。"})
    store.record_audit(organization_id=organization_id, resource=operation, outcome="permission_allowed",
                       request_id=request_id, metadata={"permission": permission, "user_id": principal["user_id"]}, actor=principal["user_id"])
    return store, principal, key


def _control_plane_write_envelope(
    request: Request,
    data: dict[str, Any],
    *,
    idempotent_replay: bool,
) -> dict[str, Any]:
    result = _control_plane_envelope(data)
    result.update({
        "request_id": _control_plane_request_id(request),
        "idempotent_replay": bool(idempotent_replay),
    })
    return result


def _control_plane_write_request_hash(operation: str, organization_id: str, body: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {"operation": operation, "organization_id": organization_id, "body": dict(body)},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _control_plane_write_http_error(error: BaseException) -> HTTPException:
    code = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
    member_errors = {
        "team_conflict": (409, "团队已被其他操作修改，请刷新后重新选择成员。"),
        "team_permission_denied": (403, "当前角色不能管理团队。"),
        "project_conflict": (409, "项目已被其他操作修改，请刷新后重试。"),
        "project_permission_denied": (403, "当前角色不能管理项目。"),
        "project_member_not_found": (422, "项目成员必须是同一组织内已存在主体。"),
        "duplicate_project_member_ids": (422, "项目成员不能重复。"),
        "project_name_required": (422, "项目名称不能为空。"),
        "project_status_invalid": (422, "项目状态无效。"),
        "github_identity_in_use": (409, "此 GitHub 身份已有其他关联，不能直接覆盖。"),
        "github_identity_conflict": (409, "身份关联已变化，请重新查询或刷新。"),
        "github_subject_invalid": (422, "GitHub 用户 ID 必须是有效的稳定数字 ID。"),
        "github_login_invalid": (422, "请输入有效的 GitHub 用户名。"),
        "github_user_not_found": (404, "GitHub 账号不存在或不可公开查询。"),
        "member_permission_denied": (403, "当前角色不能管理此成员或授予该角色。"),
        "member_conflict": (409, "成员已被其他操作修改，请刷新后重试。"),
        "last_owner_required": (409, "组织必须保留至少一名启用的所有者。"),
        "last_linked_owner_required": (409, "组织必须保留至少一名已关联 GitHub 的启用所有者。"),
        "member_has_active_work": (409, "成员有未结束任务或正在处理的请求，请先处理后再停用。"),
    }
    if code in member_errors:
        status, message = member_errors[code]
        return HTTPException(status, detail={"code": code, "message": message})
    if code in {"organization_not_found", "team_not_found", "principal_not_found", "project_not_found"}:
        return HTTPException(status_code=404, detail={"code": code, "message": "Control Plane 资源不存在。"})
    if code in {"team_already_exists", "principal_already_exists", "idempotency_conflict"}:
        return HTTPException(status_code=409, detail={"code": code, "message": "Control Plane 写入冲突。"})
    if code in {"member_not_found", "duplicate_member_ids"}:
        return HTTPException(status_code=422, detail={"code": code, "message": "团队成员必须是同一组织内已存在主体且不可重复。"})
    if code == "team_not_found":
        return HTTPException(status_code=404, detail={"code": code, "message": "团队不存在。"})
    return HTTPException(status_code=422, detail={"code": "control_plane_validation", "message": str(error)})


@router.get("/")
def index() -> FileResponse:
    return FileResponse(shared.STATIC_DIR / "index.html")


@router.get("/api/session")
def session() -> dict[str, Any]:
    ready = not isinstance(shared.runtime, RuntimeUnavailable)
    return {
        "token": shared.CONTROL_TOKEN,
        "mock": bool(ready and isinstance(shared.runtime.controller, MockRobotController)),
        "ready": ready,
        "startup_error": shared.runtime.startup_error if not ready else None,
        "version": shared._SERVICE_VERSION,
        "reload_supported": True,
        "identity_required": True,
        "website_access_protocol": "2026-10-15-private-user-v1",
    }


@router.get("/api/control-plane/organizations/{organization_id}")
def control_plane_organization(
    organization_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    organization = store.get_organization(organization_id)
    store.record_audit(
        organization_id=organization_id, resource="organization", outcome="found" if organization else "not_found",
        request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET"},
    )
    if organization is None:
        raise HTTPException(status_code=404, detail="组织不存在。")
    return _control_plane_envelope({"organization": organization})


@router.get("/api/control-plane/organizations/{organization_id}/teams")
def control_plane_teams(
    organization_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        store.record_audit(organization_id=organization_id, resource="teams", outcome="not_found",
                           request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET"})
        raise HTTPException(status_code=404, detail="组织不存在。")
    teams = store.list_teams(organization_id)
    store.record_audit(organization_id=organization_id, resource="teams", outcome="ok",
                       request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET", "count": len(teams)})
    return _control_plane_envelope({"organization_id": organization_id, "teams": teams})


@router.get("/api/control-plane/organizations/{organization_id}/principals")
def control_plane_principals(
    organization_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        store.record_audit(organization_id=organization_id, resource="principals", outcome="not_found",
                           request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET"})
        raise HTTPException(status_code=404, detail="组织不存在。")
    principals = store.list_principals(organization_id)
    store.record_audit(organization_id=organization_id, resource="principals", outcome="ok",
                       request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET", "count": len(principals)})
    role = request.state.principal["role"]
    return _control_plane_envelope({"organization_id": organization_id,
        "create_roles": manageable_member_roles(role),
        "principals": [{**p, "editable_roles": manageable_member_roles(role, p["role"])} for p in principals]})


@router.get("/api/control-plane/organizations/{organization_id}/quotas")
def control_plane_quotas(
    organization_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        store.record_audit(organization_id=organization_id, resource="quotas", outcome="not_found",
                           request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET"})
        raise HTTPException(status_code=404, detail="组织不存在。")
    quotas = store.list_quotas(organization_id)
    store.record_audit(organization_id=organization_id, resource="quotas", outcome="ok",
                       request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"], metadata={"method": "GET", "count": len(quotas)})
    return _control_plane_envelope({"organization_id": organization_id, "quotas": quotas})


@router.get("/api/control-plane/organizations/{organization_id}/audit")
def control_plane_audit(
    organization_id: str,
    request: Request,
    after_sequence: int = 0,
    limit: int = 50,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    after_sequence, limit = _validate_control_plane_page(after_sequence, limit)
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        raise HTTPException(status_code=404, detail="组织不存在。")
    request_id = _control_plane_request_id(request)
    store.record_audit(organization_id=organization_id, resource="audit", outcome="ok",
                       request_id=request_id, actor=request.state.principal["user_id"], metadata={"method": "GET", "after_sequence": after_sequence, "limit": limit})
    page = store.read_audit(organization_id, after_sequence=after_sequence, limit=limit,
                            actor=request.state.principal["user_id"])
    return _control_plane_envelope({"organization_id": organization_id, **page})


@router.get("/api/control-plane/organizations/{organization_id}/billing")
def control_plane_billing(
    organization_id: str,
    request: Request,
    limit: int = 100,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    if isinstance(limit, bool) or limit < 1 or limit > 100:
        raise HTTPException(status_code=422, detail="limit 必须在 1-100。")
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        raise HTTPException(status_code=404, detail="组织不存在。")
    entries = store.list_billing(organization_id, limit=limit)
    store.record_audit(organization_id=organization_id, resource="billing", outcome="ok",
                       request_id=_control_plane_request_id(request), actor=request.state.principal["user_id"],
                       metadata={"method": "GET", "count": len(entries)})
    return _control_plane_envelope({"organization_id": organization_id, "entries": entries})


@router.get("/api/control-plane/organizations/{organization_id}/platform/releases")
def control_plane_platform_releases(
    organization_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        raise HTTPException(status_code=404, detail="组织不存在。")
    releases = store.list_platform_releases()
    return _control_plane_envelope({"organization_id": organization_id, "releases": releases})


@router.post("/api/control-plane/organizations/{organization_id}/platform/rollback")
def control_plane_platform_rollback(
    organization_id: str,
    body: ControlPlanePlatformRollbackRequest,
    request: Request,
    response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(
        request, organization_id, "platform.rollback", "identity.manage",
        x_control_token, x_control_plane_token, idempotency_key,
    )
    if principal["role"] != "owner":
        raise HTTPException(status_code=403, detail={"code": "owner_required", "message": "平台版本回滚仅允许组织所有者。"})
    request_hash = _control_plane_write_request_hash("platform.rollback", organization_id, body.model_dump())
    try:
        replay = store.idempotent_result(organization_id=organization_id, principal_user_id=principal["user_id"],
                                         idempotency_key=key, operation="platform.rollback", request_hash=request_hash)
    except ValueError as error:
        raise _control_plane_write_http_error(error) from error
    if replay:
        response.status_code = 200
        return _control_plane_write_envelope(request, replay[1], idempotent_replay=True)
    blockers = _api_reload_blockers()
    active_ids = [str(item.get("session_id") or item.get("task_id") or "") for item in blockers]
    try:
        plan = store.plan_platform_rollback(target_revision=body.target_revision, active_session_ids=active_ids)
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    if plan["active_revision"] != body.expected_active_revision:
        raise HTTPException(status_code=409, detail={"code": "platform_revision_conflict", "message": "当前活动版本已变化，请重新读取发布记录。", "plan": plan})
    if not plan["ready"]:
        store.record_audit(organization_id=organization_id, resource="platform.rollback", outcome="blocked",
                           request_id=_control_plane_request_id(request), actor=principal["user_id"], metadata={"plan": plan})
        return _control_plane_envelope({"plan": plan, "applied": False})
    if body.confirm is not True:
        return _control_plane_envelope({"plan": plan, "applied": False, "requires_confirmation": True})
    loaded_revision = _current_code_revision(shared.ROOT.parent)
    if loaded_revision != body.target_revision:
        raise HTTPException(status_code=409, detail={"code": "rollback_target_not_loaded", "message": "目标版本尚未由受控重载加载；先完成停机检查与重载，再提交回滚确认。", "loaded_revision": loaded_revision, "plan": plan})
    result = store.commit_platform_rollback(target_revision=body.target_revision, reason=body.reason)
    store.record_audit(organization_id=organization_id, resource="platform.rollback", outcome="committed",
                       request_id=_control_plane_request_id(request), actor=principal["user_id"], metadata={"revision": body.target_revision})
    response.status_code = 200
    payload = {"plan": plan, "release": result, "applied": True}
    store.save_idempotent_result(organization_id=organization_id, principal_user_id=principal["user_id"],
                                 idempotency_key=key, operation="platform.rollback", request_hash=request_hash,
                                 status_code=200, response=payload)
    return _control_plane_write_envelope(request, payload, idempotent_replay=False)


@router.get("/api/control-plane/organizations/{organization_id}/notifications")
def control_plane_notifications(
    organization_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    principal = request.state.principal
    if store.get_organization(organization_id) is None:
        raise HTTPException(status_code=404, detail="组织不存在。")
    notifications = store.list_notifications(organization_id, principal["user_id"])
    store.record_audit(organization_id=organization_id, resource="notifications", outcome="ok",
                       request_id=_control_plane_request_id(request), actor=principal["user_id"],
                       metadata={"method": "GET", "count": len(notifications)})
    return _control_plane_envelope({"organization_id": organization_id, "notifications": notifications})


@router.post("/api/control-plane/organizations/{organization_id}/notifications/{notification_id}/read")
def control_plane_mark_notification_read(
    organization_id: str,
    notification_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    principal = request.state.principal
    if store.get_organization(organization_id) is None:
        raise HTTPException(status_code=404, detail="组织不存在。")
    if not store.mark_notification_read(organization_id, principal["user_id"], notification_id):
        raise HTTPException(status_code=404, detail="通知不存在或不属于当前账号。")
    return _control_plane_envelope({"organization_id": organization_id, "notification_id": notification_id, "read": True})


@router.post("/api/control-plane/auth/external-sessions")
def control_plane_external_identity_session(
    body: ControlPlaneExternalIdentityRequest,
    request: Request,
) -> dict[str, Any]:
    """Exchange a provider-verified assertion through the explicit provider port."""
    common.verify_local_origin(request)
    store = common._control_plane_store()
    actor = f"external:{body.provider_id}"[:128]
    try:
        identity = shared.control_plane_identity_registry.authenticate(body.provider_id, body.assertion)
    except KeyError as error:
        store.record_audit(organization_id="unknown", resource="identity.external", outcome="provider_unavailable",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": body.provider_id}, actor=actor)
        raise HTTPException(status_code=503, detail={"code": str(error.args[0]), "message": "外部身份 provider 尚未配置。"}) from error
    except ExternalIdentityProviderUnavailable as error:
        store.record_audit(organization_id="unknown", resource="identity.external", outcome="provider_unavailable",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": body.provider_id}, actor=actor)
        raise HTTPException(status_code=503, detail={"code": "external_provider_unavailable", "message": "外部身份 provider 暂时不可用。"}) from error
    except ExternalIdentityMappingNotFound as error:
        store.record_audit(organization_id="unknown", resource="identity.external", outcome="mapping_not_found",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": body.provider_id}, actor=actor)
        raise HTTPException(status_code=404, detail={"code": "external_identity_mapping_not_found", "message": "外部身份尚未完成主体映射。"}) from error
    except (ValueError, TypeError) as error:
        store.record_audit(organization_id="unknown", resource="identity.external", outcome="assertion_rejected",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": body.provider_id}, actor=actor)
        raise HTTPException(status_code=401, detail={"code": "external_identity_rejected", "message": "外部身份断言未通过验证。"}) from error
    try:
        session = store.issue_external_identity_session(identity)
    except KeyError as error:
        if error.args[0] == "external_identity_mapping_changed":
            store.record_audit(organization_id=identity.organization_id, resource="identity.external", outcome="mapping_changed", actor=actor)
            raise HTTPException(401, detail={"code":"external_identity_mapping_changed", "message":"身份关联已变更，请重新登录。"}) from error
        if error.args[0] == "principal_disabled":
            store.record_audit(organization_id=identity.organization_id, resource="identity.external", outcome="principal_disabled",
                actor=actor, metadata={"user_id": identity.user_id})
            raise HTTPException(403, detail={"code": "principal_disabled", "message": "此组织成员已停用，请联系管理员。"}) from error
        store.record_audit(organization_id=identity.organization_id, resource="identity.external", outcome="principal_not_found",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": identity.provider_id, "user_id": identity.user_id}, actor=actor)
        raise HTTPException(status_code=404, detail={"code": "principal_not_found", "message": "外部身份映射的主体不存在。"}) from error
    store.record_audit(organization_id=identity.organization_id, resource="identity.external", outcome="issued",
                       request_id=_control_plane_request_id(request),
                       metadata={"provider_id": identity.provider_id, "subject": identity.subject, "user_id": identity.user_id},
                       actor=actor)
    return _control_plane_envelope({
        "external_identity_protocol": EXTERNAL_IDENTITY_PROTOCOL,
        "session": session,
    })


def _github_browser_provider() -> GitHubOAuthProvider:
    provider = shared.control_plane_identity_registry.get("github")
    if not isinstance(provider, GitHubOAuthProvider):
        raise HTTPException(
            status_code=503,
            detail={"code": "external_provider_not_configured", "message": "GitHub OAuth provider 尚未配置。"},
        )
    return provider


@router.get("/api/control-plane/auth/github/start")
def control_plane_github_oauth_start(
    request: Request,
    response: Response,
    browser: bool = False,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Start GitHub's browser authorization-code flow with state and PKCE."""
    common.verify_local_request(request, x_control_token)
    provider = _github_browser_provider()
    store = common._control_plane_store()
    now = time.time()
    for key, (_, expires_at, _) in list(_github_oauth_pending_verifiers.items()):
        if expires_at <= now:
            _github_oauth_pending_verifiers.pop(key, None)
    oauth_state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = provider.pkce_challenge(code_verifier)
    state_hash = hashlib.sha256(oauth_state.encode("utf-8")).hexdigest()
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=_GITHUB_OAUTH_STATE_TTL_SECONDS)
    expires_text = expires_at.isoformat(timespec="milliseconds")
    store.create_oauth_state(
        state_hash=state_hash,
        provider_id=provider.provider_id,
        redirect_uri=provider.redirect_uri,
        expires_at=expires_text,
    )
    binding = secrets.token_urlsafe(32) if browser else ""
    _github_oauth_pending_verifiers[state_hash] = (
        code_verifier, expires_at.timestamp(),
        hashlib.sha256(binding.encode()).hexdigest() if binding else "",
    )
    if browser:
        response.set_cookie(_OAUTH_BROWSER_COOKIE, binding, max_age=_GITHUB_OAUTH_STATE_TTL_SECONDS,
                            path=_AUTH_COOKIE_PATH, httponly=True, samesite="lax",
                            secure=request.url.scheme == "https")
    authorization_url = provider.authorization_url(state=oauth_state, code_challenge=code_challenge)
    store.record_audit(
        organization_id="unknown",
        resource="identity.external.oauth",
        outcome="authorization_started",
        request_id=_control_plane_request_id(request),
        metadata={"provider_id": provider.provider_id, "redirect_uri": provider.redirect_uri},
        actor="local-control-token",
    )
    return _control_plane_envelope({
        "github_oauth_browser_protocol": GITHUB_OAUTH_BROWSER_PROTOCOL,
        "oauth_flow": "authorization_code",
        "provider_id": provider.provider_id,
        "authorization_url": authorization_url,
        "redirect_uri": provider.redirect_uri,
        "expires_at": expires_text,
        "state_ttl_seconds": _GITHUB_OAUTH_STATE_TTL_SECONDS,
    })


def _complete_github_oauth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
) -> dict[str, Any]:
    """Consume GitHub's callback, exchange the code, then issue a local session."""
    provider = _github_browser_provider()
    store = common._control_plane_store()
    state_value = str(state or "").strip()
    state_hash = hashlib.sha256(state_value.encode("utf-8")).hexdigest() if state_value else ""
    pending = _github_oauth_pending_verifiers.get(state_hash)
    if pending and pending[2]:
        binding = request.cookies.get(_OAUTH_BROWSER_COOKIE, "")
        if not binding or not secrets.compare_digest(pending[2], hashlib.sha256(binding.encode()).hexdigest()):
            store.record_audit(organization_id="unknown", resource="identity.external.oauth",
                               outcome="browser_binding_rejected", metadata={"provider_id": "github"})
            raise HTTPException(status_code=400, detail={"code": "oauth_browser_mismatch", "message": "请在发起登录的浏览器中完成授权。"})
    record = store.consume_oauth_state(
        state_hash=state_hash,
        provider_id=provider.provider_id,
    ) if state_hash else None
    pending = _github_oauth_pending_verifiers.pop(state_hash, None) if state_hash else None
    if record is None or pending is None:
        store.record_audit(
            organization_id="unknown",
            resource="identity.external.oauth",
            outcome="state_rejected",
            request_id=_control_plane_request_id(request),
            metadata={"provider_id": provider.provider_id},
            actor="external:github",
        )
        raise HTTPException(status_code=400, detail={"code": "oauth_state_invalid", "message": "OAuth state 无效、已过期或已使用。"})
    code_verifier, expires_at, _ = pending
    if expires_at <= time.time() or record["redirect_uri"] != provider.redirect_uri:
        raise HTTPException(status_code=400, detail={"code": "oauth_state_invalid", "message": "OAuth state 无效或已过期。"})
    if error:
        store.record_audit(
            organization_id="unknown",
            resource="identity.external.oauth",
            outcome="authorization_denied",
            request_id=_control_plane_request_id(request),
            metadata={"provider_id": provider.provider_id, "error": str(error)[:64]},
            actor="external:github",
        )
        raise HTTPException(status_code=400, detail={"code": "oauth_authorization_denied", "message": "GitHub OAuth 授权未完成。"})
    code_value = str(code or "").strip()
    if not code_value:
        raise HTTPException(status_code=400, detail={"code": "oauth_code_missing", "message": "GitHub OAuth 回调缺少授权码。"})
    try:
        access_token = provider.exchange_code(code=code_value, code_verifier=code_verifier)
        identity = shared.control_plane_identity_registry.authenticate(
            provider.provider_id, {"access_token": access_token}
        )
    except ExternalIdentityProviderUnavailable as exc:
        store.record_audit(organization_id="unknown", resource="identity.external.oauth", outcome="provider_unavailable",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": provider.provider_id}, actor="external:github")
        raise HTTPException(status_code=503, detail={"code": "external_provider_unavailable", "message": "GitHub OAuth provider 暂时不可用。"}) from exc
    except ExternalIdentityMappingNotFound as exc:
        store.record_audit(organization_id="unknown", resource="identity.external.oauth", outcome="mapping_not_found",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": provider.provider_id}, actor="external:github")
        raise HTTPException(status_code=404, detail={"code": "external_identity_mapping_not_found", "message": "GitHub 身份尚未完成主体映射。"}) from exc
    except (ValueError, TypeError) as exc:
        store.record_audit(organization_id="unknown", resource="identity.external.oauth", outcome="assertion_rejected",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": provider.provider_id}, actor="external:github")
        raise HTTPException(status_code=401, detail={"code": "external_identity_rejected", "message": "GitHub OAuth 身份未通过验证。"}) from exc
    try:
        session = store.issue_external_identity_session(identity)
    except KeyError as exc:
        if exc.args[0] == "external_identity_mapping_changed":
            store.record_audit(organization_id=identity.organization_id, resource="identity.external.oauth", outcome="mapping_changed", actor="external:github")
            raise HTTPException(401, detail={"code":"external_identity_mapping_changed", "message":"身份关联已变更，请重新登录。"}) from exc
        if exc.args[0] == "principal_disabled":
            store.record_audit(organization_id=identity.organization_id, resource="identity.external.oauth", outcome="principal_disabled",
                actor="external:github", metadata={"user_id": identity.user_id})
            raise HTTPException(403, detail={"code": "principal_disabled", "message": "此组织成员已停用，请联系管理员。"}) from exc
        store.record_audit(organization_id=identity.organization_id, resource="identity.external.oauth", outcome="principal_not_found",
                           request_id=_control_plane_request_id(request), metadata={"provider_id": identity.provider_id, "user_id": identity.user_id}, actor="external:github")
        raise HTTPException(status_code=404, detail={"code": "principal_not_found", "message": "GitHub 身份映射的主体不存在。"}) from exc
    store.record_audit(
        organization_id=identity.organization_id,
        resource="identity.external.oauth",
        outcome="issued",
        request_id=_control_plane_request_id(request),
        metadata={"provider_id": identity.provider_id, "subject": identity.subject, "user_id": identity.user_id},
        actor="external:github",
    )
    return _control_plane_envelope({
        "github_oauth_browser_protocol": GITHUB_OAUTH_BROWSER_PROTOCOL,
        "oauth_flow": "authorization_code",
        "external_identity_protocol": EXTERNAL_IDENTITY_PROTOCOL,
        "session": session,
    })


@router.get("/api/control-plane/auth/github/callback", response_model=None)
def control_plane_github_oauth_callback(
    request: Request, code: str | None = None, state: str | None = None,
    error: str | None = None, error_description: str | None = None,
) -> Response | dict[str, Any]:
    state_hash = hashlib.sha256(str(state or "").strip().encode()).hexdigest()
    pending = _github_oauth_pending_verifiers.get(state_hash)
    browser = bool((pending and pending[2]) or request.cookies.get(_OAUTH_BROWSER_COOKIE))
    try:
        result = _complete_github_oauth_callback(request, code, state, error, error_description)
    except HTTPException as exc:
        if not browser:
            raise
        error_code = exc.detail.get("code", "login_failed") if isinstance(exc.detail, dict) else "login_failed"
        response = RedirectResponse("/?login_error=" + error_code, status_code=303)
        response.delete_cookie(_OAUTH_BROWSER_COOKIE, path=_AUTH_COOKIE_PATH)
        response.delete_cookie("agent_principal", path=_AUTH_COOKIE_PATH)
        return response
    if not browser:
        return result
    # Reuse the same durable principal session; the website never sees its token.
    session = result["data"]["session"]
    store = common._control_plane_store()
    previous = store.authenticate_identity_session(request.cookies.get(_BROWSER_SESSION_COOKIE, ""))
    if previous:
        store.revoke_identity_session(previous["session_id"])
        store.record_audit(organization_id=previous["organization_id"], resource="identity.session.revoke",
                           outcome="replaced", metadata={"session_id": previous["session_id"]}, actor=previous["user_id"])
    response = RedirectResponse("/?login=success", status_code=303)
    ttl = max(0, int((datetime.fromisoformat(session["expires_at"]) - datetime.now(timezone.utc)).total_seconds()))
    response.set_cookie(_BROWSER_SESSION_COOKIE, session["principal_token"], max_age=ttl,
                        path="/api", httponly=True, samesite="lax", secure=request.url.scheme == "https")
    response.delete_cookie(_OAUTH_BROWSER_COOKIE, path=_AUTH_COOKIE_PATH)
    response.delete_cookie("agent_principal", path=_AUTH_COOKIE_PATH)
    return response


@router.get("/api/control-plane/auth/browser-session")
def control_plane_browser_session(request: Request, response: Response,
                                  x_control_token: str | None = Header(default=None, alias="X-Control-Token")) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    token = request.cookies.get(_BROWSER_SESSION_COOKIE, "")
    principal = common._control_plane_store().authenticate_identity_session(token)
    if token and not principal:
        response.delete_cookie(_BROWSER_SESSION_COOKIE, path="/api")
    return _control_plane_envelope({
        "authenticated": principal is not None,
        "github_available": isinstance(shared.control_plane_identity_registry.get("github"), GitHubOAuthProvider),
        "session": ({key: principal[key] for key in ("user_id", "organization_id", "role", "expires_at", "permissions")}
                    if principal else None),
    })


@router.post("/api/control-plane/auth/browser-logout")
def control_plane_browser_logout(request: Request, response: Response,
                                 x_control_token: str | None = Header(default=None, alias="X-Control-Token")) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    token = request.cookies.get(_BROWSER_SESSION_COOKIE, "")
    principal = common._control_plane_store().authenticate_identity_session(token)
    if principal:
        control_plane_revoke_identity_session(
            principal["session_id"], request, response, x_control_token, token,
            "browser-logout-" + principal["session_id"],
        )
    response.delete_cookie(_BROWSER_SESSION_COOKIE, path="/api")
    response.delete_cookie(_OAUTH_BROWSER_COOKIE, path=_AUTH_COOKIE_PATH)
    response.delete_cookie("agent_principal", path=_AUTH_COOKIE_PATH)
    return _control_plane_envelope({"authenticated": False})


@router.delete("/api/control-plane/auth/sessions/{session_id}")
def control_plane_revoke_identity_session(
    session_id: str,
    request: Request,
    response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    request_id = _control_plane_request_id(request)
    x_control_plane_token = x_control_plane_token or website_access.identity_token(request)
    if not x_control_plane_token:
        store.record_audit(organization_id="unknown", resource="identity.session.revoke", outcome="identity_required",
                           request_id=request_id, metadata={"session_id": session_id}, actor="anonymous")
        raise HTTPException(status_code=401, detail={"code": "identity_required", "message": "需要 Control Plane 主体会话。"})
    principal = store.authenticate_identity_session(x_control_plane_token)
    if principal is None:
        store.record_audit(organization_id="unknown", resource="identity.session.revoke", outcome="identity_invalid",
                           request_id=request_id, metadata={"session_id": session_id}, actor="anonymous")
        raise HTTPException(status_code=401, detail={"code": "identity_invalid", "message": "Control Plane 主体会话无效或已过期。"})
    target = store.get_identity_session(session_id)
    if target is None:
        raise HTTPException(status_code=404, detail={"code": "identity_session_not_found", "message": "主体会话不存在。"})
    if target["organization_id"] != principal["organization_id"]:
        store.record_audit(organization_id=target["organization_id"], resource="identity.session.revoke", outcome="organization_forbidden",
                           request_id=request_id, metadata={"session_id": session_id, "user_id": principal["user_id"]}, actor=principal["user_id"])
        raise HTTPException(status_code=403, detail={"code": "organization_forbidden", "message": "主体不属于目标会话组织。"})
    is_self = target["user_id"] == principal["user_id"] and target["session_id"] == principal["session_id"]
    if not is_self and "identity.manage" not in principal["permissions"]:
        store.record_audit(organization_id=target["organization_id"], resource="identity.session.revoke", outcome="permission_denied",
                           request_id=request_id, metadata={"permission": "identity.manage", "session_id": session_id, "user_id": principal["user_id"]}, actor=principal["user_id"])
        raise HTTPException(status_code=403, detail={"code": "permission_denied", "message": "撤销他人会话需要 identity.manage。"})
    key = str(idempotency_key or "").strip()
    if not key or len(key) > 128:
        raise HTTPException(status_code=422, detail={"code": "idempotency_required", "message": "会话撤销必须提供 Idempotency-Key。"})
    store.record_audit(organization_id=target["organization_id"], resource="identity.session.revoke", outcome="permission_allowed",
                       request_id=request_id, metadata={"session_id": session_id, "user_id": principal["user_id"], "self": is_self}, actor=principal["user_id"])
    try:
        status_code, data, replay = store.revoke_identity_session_idempotent(
            organization_id=target["organization_id"], principal_user_id=principal["user_id"],
            idempotency_key=key,
            request_hash=_control_plane_write_request_hash("identity.session.revoke", target["organization_id"], {"session_id": session_id}),
            session_id=session_id,
        )
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    store.record_audit(organization_id=target["organization_id"], resource="identity.session.revoke",
                       outcome="replay" if replay else "revoked", request_id=request_id,
                       metadata={"session_id": session_id, "status_code": status_code}, actor=principal["user_id"])
    response.status_code = 200
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.get("/api/control-plane/organizations/{organization_id}/projects")
def control_plane_projects(organization_id: str, request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token")) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    if store.get_organization(organization_id) is None:
        raise HTTPException(404, detail={"code": "organization_not_found", "message": "组织不存在。"})
    projects = store.list_projects(organization_id)
    store.record_audit(organization_id=organization_id, resource='projects', outcome='ok', actor=request.state.principal['user_id'],
                       request_id=_control_plane_request_id(request), metadata={'count': len(projects)})
    return _control_plane_envelope({'organization_id': organization_id, 'projects': projects})


@router.post("/api/control-plane/organizations/{organization_id}/projects")
def control_plane_create_project(organization_id: str, body: ControlPlaneProjectWriteRequest, request: Request, response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(request, organization_id, 'project.create', 'team.manage', x_control_token, x_control_plane_token, idempotency_key)
    try:
        status_code, data, replay = store.create_project(organization_id=organization_id, principal_user_id=principal['user_id'],
            idempotency_key=key, request_hash=_control_plane_write_request_hash('project.create', organization_id, body.model_dump()),
            project_id=body.project_id, name=body.name, description=body.description, member_ids=tuple(body.member_ids))
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    if replay:
        store.record_audit(organization_id=organization_id, resource='project.create', outcome='replay', actor=principal['user_id'],
                           request_id=_control_plane_request_id(request), metadata={'project_id': body.project_id})
    response.status_code = 200 if replay else status_code
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.patch("/api/control-plane/organizations/{organization_id}/projects/{project_id}")
def control_plane_update_project(organization_id: str, project_id: str, body: ControlPlaneProjectUpdateRequest,
    request: Request, response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(request, organization_id, 'project.update', 'team.manage', x_control_token, x_control_plane_token, idempotency_key)
    if all(getattr(body, name) is None for name in ('name', 'description', 'status', 'member_ids')):
        raise HTTPException(422, detail={'code': 'empty_update', 'message': '至少提供一个项目字段。'})
    try:
        status_code, data, replay = store.update_project(organization_id=organization_id, principal_user_id=principal['user_id'],
            idempotency_key=key, request_hash=_control_plane_write_request_hash('project.update', organization_id, {'project_id': project_id, **body.model_dump()}),
            project_id=project_id, name=body.name, description=body.description, status=body.status,
            member_ids=tuple(body.member_ids) if body.member_ids is not None else None, expected_revision=body.expected_revision)
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    if replay:
        store.record_audit(organization_id=organization_id, resource='project.update', outcome='replay', actor=principal['user_id'],
                           request_id=_control_plane_request_id(request), metadata={'project_id': project_id})
    response.status_code = 200 if replay else status_code
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.post("/api/control-plane/organizations/{organization_id}/teams")
def control_plane_create_team(
    organization_id: str,
    body: ControlPlaneTeamWriteRequest,
    request: Request,
    response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(
        request, organization_id, "team.create", "team.manage", x_control_token, x_control_plane_token, idempotency_key,
    )
    try:
        status_code, data, replay = store.create_team(
            organization_id=organization_id,
            principal_user_id=principal["user_id"],
            idempotency_key=key,
            request_hash=_control_plane_write_request_hash("team.create", organization_id, body.model_dump()),
            team_id=body.team_id,
            name=body.name,
            member_ids=tuple(body.member_ids),
        )
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    if replay:
        store.record_audit(organization_id=organization_id, resource="team.create", outcome="replay",
                           actor=principal['user_id'], request_id=_control_plane_request_id(request), metadata={"team_id": body.team_id})
    response.status_code = 200 if replay else status_code
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.patch("/api/control-plane/organizations/{organization_id}/teams/{team_id}")
def control_plane_update_team(
    organization_id: str,
    team_id: str,
    body: ControlPlaneTeamUpdateRequest,
    request: Request,
    response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(
        request, organization_id, "team.update", "team.manage", x_control_token, x_control_plane_token, idempotency_key,
    )
    if body.name is None and body.member_ids is None:
        raise HTTPException(status_code=422, detail={"code": "empty_update", "message": "至少提供一个团队字段。"})
    try:
        status_code, data, replay = store.update_team(
            organization_id=organization_id,
            principal_user_id=principal["user_id"],
            idempotency_key=key,
            request_hash=_control_plane_write_request_hash("team.update", organization_id, {"team_id": team_id, **body.model_dump()}),
            team_id=team_id,
            name=body.name,
            member_ids=tuple(body.member_ids) if body.member_ids is not None else None,
            expected_revision=body.expected_revision,
        )
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    if replay:
        store.record_audit(organization_id=organization_id, resource="team.update", outcome="replay",
                           actor=principal['user_id'], request_id=_control_plane_request_id(request), metadata={"team_id": team_id})
    response.status_code = 200 if replay else status_code
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.post("/api/control-plane/organizations/{organization_id}/principals")
def control_plane_create_principal(
    organization_id: str,
    body: ControlPlanePrincipalWriteRequest,
    request: Request,
    response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(
        request, organization_id, "principal.create", "identity.manage", x_control_token, x_control_plane_token, idempotency_key,
    )
    try:
        status_code, data, replay = store.create_principal(
            organization_id=organization_id,
            principal_user_id=principal["user_id"],
            idempotency_key=key,
            request_hash=_control_plane_write_request_hash("principal.create", organization_id, body.model_dump()),
            user_id=body.user_id,
            role=body.role,
            team_ids=tuple(body.team_ids),
        )
    except (KeyError, ValueError) as error:
        store.record_audit(organization_id=organization_id, resource="principal.create", outcome=str(error.args[0]),
            actor=principal["user_id"], request_id=_control_plane_request_id(request), metadata={"user_id": body.user_id})
        raise _control_plane_write_http_error(error) from error
    if replay:
        store.record_audit(organization_id=organization_id, resource="principal.create", outcome="replay",
            request_id=_control_plane_request_id(request), actor=principal["user_id"], metadata={"user_id": body.user_id})
    response.status_code = 200 if replay else status_code
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


def _member_unavailable(store, organization_id, user_id, actor_id):
    # Own update counts once; other in-flight writes must settle before disabling.
    if website_access.inflight_member_writes[(organization_id, user_id)] > int(user_id == actor_id):
        return "member_inflight"
    principal = {"organization_id": organization_id, "user_id": user_id}
    for item in common._active_session_status(shared.runtime):
        if store.owned_resource("session", item["session_id"], principal):
            return "member_has_active_work"
    for item in store.device_assignments(organization_id):
        if item["user_id"] == user_id and _device_assignment_unavailable(item["device_id"]):
            return "member_has_active_work"
    return ""


@router.put("/api/control-plane/organizations/{organization_id}/principals/{user_id}")
def control_plane_update_principal(organization_id: str, user_id: str, body: ControlPlanePrincipalUpdateRequest,
    request: Request, x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    store, principal, key = _control_plane_write_context(request, organization_id, "principal.update", "identity.manage",
        x_control_token, x_control_plane_token, idempotency_key)
    try:
        with website_access.assignment_lock:
            reason = _member_unavailable(store, organization_id, user_id, principal["user_id"]) if body.status == "disabled" else ""
            _, data, replay = store.update_principal(organization_id=organization_id, principal_user_id=principal["user_id"],
                user_id=user_id, role=body.role, status=body.status, expected_revision=body.expected_revision,
                idempotency_key=key, unavailable_reason=reason)
    except (KeyError, ValueError) as error:
        store.record_audit(organization_id=organization_id, resource="principal.update", outcome=str(error.args[0]),
            actor=principal["user_id"], request_id=_control_plane_request_id(request), metadata={"user_id": user_id})
        raise _control_plane_write_http_error(error) from error
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.get("/api/control-plane/organizations/{organization_id}/github-identities")
def control_plane_github_identities(organization_id: str, request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token")):
    common.verify_local_request(request, x_control_token)
    store = common._control_plane_store()
    identities = store.list_github_identities(organization_id)
    role = request.state.principal["role"]
    store.record_audit(organization_id=organization_id, resource="github_identity.list", outcome="ok",
        actor=request.state.principal["user_id"], metadata={"count":len(identities)})
    return _control_plane_envelope({"identities":[{**i, "manageable":bool(manageable_member_roles(role, i["role"]))} for i in identities],
        "github_available": isinstance(shared.control_plane_identity_registry.get("github"), GitHubOAuthProvider)})


@router.get("/api/control-plane/organizations/{organization_id}/github-identities/lookup")
def control_plane_github_lookup(organization_id: str, request: Request, login: str | None = None, subject: str | None = None,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token")):
    common.verify_local_request(request, x_control_token)
    if (login is None) == (subject is None):
        raise HTTPException(422, detail={"code":"github_lookup_input", "message":"请提供用户名或稳定用户 ID 中的一项。"})
    try:
        profile = _github_browser_provider().public_user(login=login, subject=subject)
    except ExternalIdentityProviderUnavailable as error:
        raise HTTPException(503, detail={"code":"github_lookup_unavailable", "message":str(error)}) from error
    except (ValueError, KeyError) as error:
        raise _control_plane_write_http_error(error) from error
    binding = common._control_plane_store().github_identity(profile["subject"])
    foreign = bool(binding and binding["user_id"] and binding["organization_id"] != organization_id)
    return _control_plane_envelope({"profile":profile, "linked":bool(binding and binding["user_id"]),
        "user_id":binding["user_id"] if binding and not foreign else None,
        "revision":binding["revision"] if binding and not foreign else 0,
        "external_binding":foreign})


@router.put("/api/control-plane/organizations/{organization_id}/github-identities/{subject}")
def control_plane_update_github_identity(organization_id: str, subject: str, body: GitHubIdentityWriteRequest,
    request: Request, x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    store, principal, key = _control_plane_write_context(request, organization_id, "github_identity.update", "identity.manage",
        x_control_token, x_control_plane_token, idempotency_key)
    try:
        replay = store.idempotent_result(organization_id=organization_id, principal_user_id=principal["user_id"],
            idempotency_key=key, operation="github_identity.update", request_hash=store.request_hash({"subject":subject, **body.model_dump()}))
        if replay:
            return _control_plane_write_envelope(request, replay[1], idempotent_replay=True)
        # Verify account facts outside SQLite's write transaction. Identity and
        # target-role authority are rechecked atomically by the repository.
        profile = _github_browser_provider().public_user(subject=subject) if body.user_id is not None else {}
        with website_access.assignment_lock:
            store, principal, key = _control_plane_write_context(request, organization_id, "github_identity.update", "identity.manage",
                x_control_token, x_control_plane_token, idempotency_key)
            _, data, repeated = store.update_github_identity(organization_id=organization_id, principal_user_id=principal["user_id"],
                subject=subject, user_id=body.user_id, expected_revision=body.expected_revision, idempotency_key=key,
                login=profile.get("login", ""))
    except ExternalIdentityProviderUnavailable as error:
        raise HTTPException(503, detail={"code":"github_lookup_unavailable", "message":str(error)}) from error
    except (ValueError, KeyError) as error:
        store.record_audit(organization_id=organization_id, resource="github_identity.update", outcome=str(error.args[0]),
            actor=principal["user_id"], metadata={"subject":subject})
        raise _control_plane_write_http_error(error) from error
    return _control_plane_write_envelope(request, data, idempotent_replay=repeated)


@router.put("/api/control-plane/organizations/{organization_id}/quotas/{quota_key}")
def control_plane_update_quota(
    organization_id: str,
    quota_key: str,
    body: ControlPlaneQuotaWriteRequest,
    request: Request,
    response: Response,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    store, principal, key = _control_plane_write_context(
        request, organization_id, "quota.update", "quota.manage", x_control_token, x_control_plane_token, idempotency_key,
    )
    if body.quota_key != quota_key:
        raise HTTPException(status_code=422, detail={"code": "quota_key_mismatch", "message": "路径 quota_key 与请求体不一致。"})
    if body.max_runs is None and body.max_physical_actions is None and body.max_model_tokens is None:
        raise HTTPException(status_code=422, detail={"code": "quota_limit_required", "message": "至少提供一个配额上限。"})
    try:
        status_code, data, replay = store.upsert_quota(
            organization_id=organization_id,
            principal_user_id=principal["user_id"],
            idempotency_key=key,
            request_hash=_control_plane_write_request_hash("quota.update", organization_id, body.model_dump()),
            quota_key=body.quota_key,
            period=body.period,
            max_runs=body.max_runs,
            max_physical_actions=body.max_physical_actions,
            max_model_tokens=body.max_model_tokens,
        )
    except (KeyError, ValueError) as error:
        raise _control_plane_write_http_error(error) from error
    store.record_audit(organization_id=organization_id, resource="quota.update",
                       outcome="replay" if replay else "updated", request_id=_control_plane_request_id(request),
                       metadata={"quota_key": quota_key, "status_code": status_code})
    response.status_code = 200 if replay else status_code
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)


@router.post("/api/session/reload")
def reload_api(
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Reload this checkout's API after a browser refresh settles old work."""

    common.verify_local_request(request, x_control_token)
    blockers = _api_reload_blockers()
    if blockers:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "active_tasks",
                "error": "仍有活动任务，API 未重载。请先停止任务后再刷新。",
                "blockers": [{"kind": item.get("kind", "task")} for item in blockers],
            },
        )
    if not _schedule_api_reload():
        return {"reloading": True, "already_scheduled": True}
    return {
        "reloading": True,
        "already_scheduled": False,
        "revision": _current_code_revision(shared.ROOT.parent),
    }


def _device_assignment_unavailable(device_id: str) -> str:
    if website_access.inflight_devices[device_id]:
        return "device_inflight"
    if shared._GENERIC_START_TASKS.active_for("device_id", device_id):
        return "device_has_active_work"
    if shared.runtime.device_task_registry.active_session(device_id):
        return "device_has_active_work"
    if any(item["device_id"] == device_id for item in common._active_session_status(shared.runtime)):
        return "device_has_active_work"
    terminal = {"cancelled", "completed", "succeeded", "failed", "blocked", "expired", "stopped"}
    for monitor in (*shared._LUCKY_BAG_MONITOR.list(), *shared._QISHUI_AD_TEST_MONITOR.list()):
        if monitor.profile.device_id == device_id and monitor.status not in terminal:
            return "device_has_active_work"
    for trial in shared.runtime.capability_acceptance_manager.snapshots():
        if trial["device_id"] == device_id and trial["session"].get("status") not in terminal:
            return "device_has_active_work"
    if any(item["profile"]["device_id"] == device_id and item["status"] in ManualMotionMonitor.ACTIVE
           for item in shared._MANUAL_MOTION_MONITOR.list()):
        return "device_has_active_work"
    if shared.runtime.device_runtime_resources.coordination_lock(device_id).locked():
        return "device_inflight"
    if shared.runtime.controller_for_device(device_id).device_status().get("busy"):
        return "device_inflight"
    return ""


@router.get("/api/control-plane/organizations/{organization_id}/devices")
def control_plane_devices(organization_id: str, request: Request,
                         x_control_token: str | None = Header(default=None, alias="X-Control-Token")):
    common.verify_local_request(request, x_control_token)
    # Inventory metadata only: never include camera, task or model content.
    known = {item["device_id"]: item for item in shared.runtime.device_controllers.descriptors()}
    devices = [{**item, "registered": item["device_id"] in known}
               for item in common._control_plane_store().device_assignments(organization_id)]
    return _control_plane_envelope({"devices": devices})


@router.put("/api/control-plane/organizations/{organization_id}/devices/{device_id}/assignment")
def control_plane_assign_device(organization_id: str, device_id: str, body: DeviceAssignmentRequest,
    request: Request, x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
    x_control_plane_token: str | None = Header(default=None, alias="X-Control-Plane-Token"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
    store, principal, key = _control_plane_write_context(request, organization_id, "device.assign", "device.manage",
        x_control_token, x_control_plane_token, idempotency_key)
    try:
        with website_access.assignment_lock:
            own_inventory = {x["device_id"] for x in store.device_assignments(organization_id)}
            registered = {x["device_id"] for x in shared.runtime.device_controllers.descriptors()}
            if device_id not in own_inventory or device_id not in registered:
                raise KeyError("device_not_found")
            _status, data, replay = store.assign_device(organization_id=organization_id,
                principal_user_id=principal["user_id"], device_id=device_id, user_id=body.user_id,
                expected_revision=body.expected_revision, idempotency_key=key,
                unavailable_reason=_device_assignment_unavailable(device_id))
    except (KeyError, ValueError) as error:
        code = str(error.args[0])
        messages = {"device_not_found": (404, "设备未登记在当前组织。"),
                    "assignee_not_found": (422, "请选择当前组织中已存在的成员。"),
                    "assignment_conflict": (409, "设备分配已变化，请刷新后重试。"),
                    "device_has_active_work": (409, "设备有未结束任务，请先结束或取消任务后再分配。"),
                    "device_inflight": (409, "设备请求正在处理，请稍后重试。"),
                    "idempotency_conflict": (409, "此请求标识已用于其他操作，请刷新后重试。")}
        if code not in messages:
            raise
        status, message = messages[code]
        store.record_audit(organization_id=organization_id, resource="device.assign", outcome=code,
            request_id=_control_plane_request_id(request), actor=principal["user_id"], metadata={"device_id": device_id})
        raise HTTPException(status, detail={"code": code, "message": message}) from error
    return _control_plane_write_envelope(request, data, idempotent_replay=replay)
