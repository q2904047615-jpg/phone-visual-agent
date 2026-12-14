"""Request helpers shared by more than one route module."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit
from fastapi import HTTPException, Request
from agent.interfaces import website_access
from agent.infrastructure import SqliteControlPlaneRepository
from agent.bootstrap.runtime import Runtime, RuntimeUnavailable

from web import shared


def _configured_public_origin() -> str | None:
    """Return the one explicitly configured public HTTPS origin, if valid."""

    raw = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if not raw:
        return None
    parsed = urlsplit(raw)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or parsed.hostname.lower() in {"localhost", "127.0.0.1", "::1"}
    ):
        return None
    return f"https://{parsed.netloc}".rstrip("/")


def verify_local_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin:
        return
    normalized = origin.strip().rstrip("/")
    parsed = urlsplit(normalized)
    if (
        not parsed.scheme
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise HTTPException(status_code=403, detail="来源地址无效。")

    request_origin = str(request.base_url).rstrip("/")
    local_origin = parsed.hostname.lower() in {"127.0.0.1", "localhost", "::1"}
    if local_origin:
        if normalized != request_origin:
            raise HTTPException(status_code=403, detail="只允许本机同源网页请求。")
        return

    public_origin = _configured_public_origin()
    if public_origin and normalized == public_origin:
        return
    if public_origin:
        raise HTTPException(status_code=403, detail="只允许配置的公网同源网页请求。")
    raise HTTPException(status_code=403, detail="只允许本机网页请求。")


def verify_local_request(request: Request, token: str | None) -> None:
    verify_local_origin(request)
    if token != shared.CONTROL_TOKEN:
        raise HTTPException(status_code=403, detail="控制令牌无效。")


def _control_plane_store() -> SqliteControlPlaneRepository:
    if isinstance(shared.runtime, RuntimeUnavailable):
        raise HTTPException(status_code=503, detail="Control Plane 持久化尚未就绪。")
    store = getattr(shared.runtime, "control_plane_repository", None)
    if not isinstance(store, SqliteControlPlaneRepository):
        raise HTTPException(status_code=503, detail="Control Plane 持久化尚未就绪。")
    if not store.website_ownership_initialized():
        legacy = [("trial", item["trial_id"], item["device_id"])
                  for item in shared.runtime.capability_acceptance_manager.snapshots()]
        legacy += [("monitor", item.monitor_id, item.profile.device_id) for item in shared._LUCKY_BAG_MONITOR.list()]
        legacy += [("ad_test", item.test_id, item.profile.device_id) for item in shared._QISHUI_AD_TEST_MONITOR.list()]
        legacy += [("motion", item["motion_id"], item["profile"]["device_id"]) for item in shared._MANUAL_MOTION_MONITOR.list()]
        store.initialize_website_ownership(shared.runtime.device_controllers.default_device_id, legacy_resources=legacy)
    return store


def _claim_website_resource(request: Request, kind: str, resource_id: str, device_id: str):
    if getattr(getattr(request, "state", None), "principal", None):
        website_access.claim(_control_plane_store(), request, kind, resource_id, device_id)


def _website_visible(request: Request | None, kind: str, resource_id: str) -> bool:
    if not getattr(getattr(request, "state", None), "principal", None):
        return True  # Trusted in-process callers, never an HTTP identity fallback.
    return website_access.visible(_control_plane_store(), request, kind, resource_id)


def _active_session_status(active_runtime: Runtime) -> list[dict[str, Any]]:
    return [
        {
            "session_id": item["session_id"],
            "device_id": item["device_id"],
            "status": item["status"],
            "step_number": item["step_number"],
            "proposal": item["proposal"],
        }
        for item in active_runtime.universal_agent_session_service.active_snapshots()
    ]
