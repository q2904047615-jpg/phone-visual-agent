"""Routes: emergency stop and phone preview images/stream."""
from __future__ import annotations

import logging
import time
from typing import Any, Iterator
from fastapi import APIRouter, Header, HTTPException, Request
from agent.interfaces import website_access
from fastapi.responses import Response, StreamingResponse
from agent.infrastructure import DeviceControllerRegistryError, DeviceRuntimeResourceError
from agent.application.universal_agent_orchestrator import UniversalAgentOrchestratorError

from web import common, shared

_LOGGER = logging.getLogger("web_app")  # keep the historical logger name

router = APIRouter()


@router.post("/api/stop")
def stop_all(
    request: Request,
    x_control_token: str | None = Header(default=None),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    if getattr(request.state, "principal", None):
        stopped = []
        motions = []
        for descriptor in shared.runtime.device_controllers.descriptors():
            device_id = descriptor["device_id"]
            if common._website_visible(request, "device", device_id):
                shared.runtime.controller_for_device(device_id).request_stop()
                stopped.append(device_id)
                motions.extend(shared._MANUAL_MOTION_MONITOR.stop_all(device_id=device_id))
        trials = []
        for item in shared.runtime.capability_acceptance_manager.snapshots():
            if common._website_visible(request, "trial", item["trial_id"]):
                trial = shared.runtime.capability_acceptance_manager.get(item["trial_id"])
                if not trial.read_only_recovered and not trial.report_path.exists():
                    trial.controller.request_stop()
                    trials.append(trial.trial_id)
        return {"stop_requested": True, "stopped_device_ids": stopped, "queued_cancelled": [],
                "capability_stop_requested": trials, "manual_motion_stop_requested": motions,
                "note": "已请求停止当前账号的设备任务。"}
    stopped_devices = shared.runtime.device_controllers.request_stop_all()
    # Tests and embedding callers may replace the default controller after the
    # registry was built; keep that explicit runtime handle covered as well.
    shared.runtime.controller.request_stop()
    manual_motion_stop_requested = shared._MANUAL_MOTION_MONITOR.stop_all()
    capability_stop_requested = (
        shared.runtime.capability_acceptance_manager.request_stop_all()
    )
    return {
        "stop_requested": True,
        "stopped_device_ids": list(stopped_devices),
        "queued_cancelled": [],
        "capability_stop_requested": capability_stop_requested,
        "manual_motion_stop_requested": manual_motion_stop_requested,
        "note": "正在执行的任务会在当前最小动作结束后停止。",
    }


@router.get("/api/preview.jpg")
def preview_jpg(device_id: str) -> Response:
    try:
        content, cached = shared.runtime.capture_preview(device_id)
    except (
        DeviceControllerRegistryError,
        DeviceRuntimeResourceError,
        UniversalAgentOrchestratorError,
    ) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"实时相机预览不可用：{exc}",
        ) from exc
    return Response(
        content,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Camera-Source": "cache" if cached else "live",
        },
    )


@router.get("/api/preview.mjpg")
def preview_mjpg(device_id: str, request: Request) -> StreamingResponse:
    try:
        shared.runtime.controller_for_device(device_id)
    except (
        DeviceControllerRegistryError,
        DeviceRuntimeResourceError,
        UniversalAgentOrchestratorError,
    ) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    def generate() -> Iterator[bytes]:
        while True:
            principal = common._control_plane_store().authenticate_identity_session(website_access.identity_token(request))
            if principal is None or common._control_plane_store().owned_resource("device", device_id, principal) is None:
                return
            try:
                with website_access.device_access(common._control_plane_store(), request, {device_id}):
                    frame, _cached = shared.runtime.capture_preview(device_id, quality=68)
            except Exception as exc:
                error_type = type(exc).__name__
                error_text = shared._diagnostic_error_text(exc)
                _LOGGER.warning(
                    "mjpg_preview_stopped device_id=%s error_type=%s error=%s",
                    device_id,
                    error_type,
                    error_text,
                    extra={
                        "event": "mjpg_preview_stopped",
                        "device_id": device_id,
                        "error_type": error_type,
                        "error_message": error_text,
                    },
                )
                return
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                + frame
                + b"\r\n"
            )
            time.sleep(0.35)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
