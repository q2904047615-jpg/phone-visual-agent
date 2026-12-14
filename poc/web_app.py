"""FastAPI application entry point (`uvicorn web_app:app`).

Builds the app, its lifespan, website authorization and cache headers, and
mounts the route modules from the `web` package in their original order.
Shared runtime objects live in `web.shared`."""
from __future__ import annotations

import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from typing import Iterator
from fastapi import Depends, FastAPI, Request
from agent.interfaces import website_access
from fastapi.staticfiles import StaticFiles

from web import common, shared, accounts, devices, app_features, motion, agent_sessions, capability, preview


@asynccontextmanager
async def lifespan(_app: FastAPI) -> Iterator[None]:
    shared.runtime.start()
    shared._MANUAL_MOTION_MONITOR.registry = shared.runtime.device_task_registry
    # Keep startup notices ASCII-only so a Windows cp1252 stdout cannot fail
    # the lifespan before the application is ready.
    print(f"Phone Visual Agent web console: http://127.0.0.1:{shared._TRIAL_PORT}/", flush=True)
    print("Local control token generated for the protected bootstrap page.", flush=True)
    if os.environ.get("ROBOT_WEB_NO_BROWSER") != "1":
        threading.Timer(
            1.0, lambda: webbrowser.open(f"http://127.0.0.1:{shared._TRIAL_PORT}/")
        ).start()
    yield
    # In single-executor mode this joins running starts before their Runtime
    # repositories/controllers are closed; the OS owner lease remains held.
    shared._GENERIC_START_TASKS.shutdown()
    if shared._github_oauth_provider is not None:
        shared._github_oauth_provider.close()
    shared._MANUAL_MOTION_MONITOR.shutdown()
    shared.runtime.shutdown()
    shared._LUCKY_BAG_MONITOR.shutdown()
    shared._QISHUI_AD_TEST_MONITOR.shutdown()


async def _authorize_website_request(request: Request):
    if request.url.path in {"/", "/api/session"}:
        yield
        return
    store = common._control_plane_store()
    await website_access.authorize(request, store, common.verify_local_origin,
                                   shared.runtime.device_controllers.default_device_id)
    devices = getattr(request.state, "website_devices", set())
    # A stream checks each frame; holding a lease for the entire stream would
    # make merely watching a phone prevent reassignment forever.
    with website_access.member_access(store, request):
        if devices and request.url.path != "/api/preview.mjpg":
            with website_access.device_access(store, request, devices):
                yield
        else:
            yield


app = FastAPI(
    title="多 App 机械臂网页控制平台",
    version=shared._SERVICE_VERSION,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    dependencies=[Depends(_authorize_website_request)],
)


app.mount("/assets", StaticFiles(directory=shared.STATIC_DIR), name="assets")


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    """Always serve the current local UI files when the console is refreshed."""

    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
    return response

app.include_router(accounts.router)
app.include_router(devices.router)
app.include_router(app_features.router)
app.include_router(motion.router)
app.include_router(agent_sessions.router)
app.include_router(capability.router)
app.include_router(preview.router)
