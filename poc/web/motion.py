"""Routes: manual motion."""
from __future__ import annotations

import os
import threading
import webbrowser
from typing import Any
from fastapi import APIRouter, Header, HTTPException, Request
from agent.domain import DeviceTaskRegistryError
from agent.infrastructure.manual_motion import MotionProfile
from agent.interfaces.http_models import ManualMotionStartRequest
from agent.bootstrap.runtime import RuntimeUnavailable

from web import common, shared

router = APIRouter()


@router.post("/api/manual-motion/start")
def start_manual_motion(
    body: ManualMotionStartRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    if isinstance(shared.runtime, RuntimeUnavailable):
        raise HTTPException(status_code=503, detail=shared.runtime.startup_error)
    shared._MANUAL_MOTION_MONITOR.registry = shared.runtime.device_task_registry
    # Keep startup notices ASCII-only so a Windows cp1252 stdout cannot fail
    # the lifespan before the application is ready.
    print(f"Phone Visual Agent web console: http://127.0.0.1:{shared._TRIAL_PORT}/", flush=True)
    print("Local control token generated for the protected bootstrap page.", flush=True)
    if os.environ.get("ROBOT_WEB_NO_BROWSER") != "1":
        threading.Timer(
            1.0, lambda: webbrowser.open(f"http://127.0.0.1:{shared._TRIAL_PORT}/")
        ).start()
    try:
        shared.runtime.controller_for_device(body.device_id)
        profile = MotionProfile(
            device_id=body.device_id,
            kind=body.kind,
            point_a=tuple(body.point_a),
            point_b=tuple(body.point_b),
            interval_seconds=body.interval_seconds,
            duration_seconds=body.duration_seconds,
        )
        record = shared._MANUAL_MOTION_MONITOR.start(profile)
        common._claim_website_resource(request, "motion", record["motion_id"], body.device_id)
    except (ValueError, DeviceTaskRegistryError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"motion": record, "physical_actions": 0, "qwen_called": False}


@router.get("/api/manual-motion/{motion_id}")
def get_manual_motion(
    motion_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    record = shared._MANUAL_MOTION_MONITOR.get(motion_id)
    if record is None:
        raise HTTPException(status_code=404, detail="固定测试不存在。")
    return {"motion": record}


@router.post("/api/manual-motion/{motion_id}/stop")
def stop_manual_motion(
    motion_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    try:
        return {"motion": shared._MANUAL_MOTION_MONITOR.stop(motion_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="固定测试不存在。") from exc
