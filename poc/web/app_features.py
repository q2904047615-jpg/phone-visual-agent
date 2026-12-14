"""Routes: lucky-bag monitor and Qishui ad-test features."""
from __future__ import annotations

import os
from typing import Any
from fastapi import APIRouter, Header, HTTPException, Request
from features.lucky_bag import LuckyBagProfile, build_lucky_bag_goal
from features.lucky_bag.http import LuckyBagDeviceRequest, LuckyBagStartRequest
from features.lucky_bag.gmail import gmail_configuration_status
from features.qishui_ad_test import QishuiAdTestProfile, build_qishui_ad_test_goal
from features.qishui_ad_test.http import (
    QishuiAdTestConfirmationRequest,
    QishuiAdTestDeviceRequest,
    QishuiAdTestStartRequest,
)

from web import common, shared

router = APIRouter()


@router.get("/api/features/lucky-bag")
def lucky_bag_feature(
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Return the additive lucky-bag goal preset for the existing Agent entry."""

    common.verify_local_request(request, x_control_token)
    profile = LuckyBagProfile(
        device_id="device-local-01",
        recipient=os.environ.get(
            "LUCKY_BAG_NOTIFICATION_RECIPIENT",
            "q2904047615@gmail.com",
        ),
    )
    return {
        "feature_id": "lucky_bag",
        "stage": "goal_preset",
        "trial": shared._LUCKY_BAG_MONITOR.config,
        "notification": gmail_configuration_status(),
        "profile": {
            "device_id": profile.device_id,
            "recipient": profile.recipient,
            "duration_seconds": profile.duration_seconds,
            "app_alias": profile.app_alias,
            "subject": profile.subject,
            "body": profile.body,
        },
        "goal": build_lucky_bag_goal(profile),
        "notification": gmail_configuration_status(),
        "notice": "此入口可填充通用Agent目标并启动分段长期监控；启动前请确认 Gmail 通知状态。",
    }


@router.get("/api/features/qishui-ad-test")
def qishui_ad_test_feature(
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    """Return the explicit manual, single-ad test entry point."""

    common.verify_local_request(request, x_control_token)
    profile = QishuiAdTestProfile(device_id="device-local-01")
    return {
        "feature_id": "qishui_ad_test",
        "stage": "manual_start",
        "profile": {
            "device_id": profile.device_id,
            "app_alias": profile.app_alias,
            "duration_seconds": profile.duration_seconds,
        },
        "goal": build_qishui_ad_test_goal(profile),
        "notice": "用户手动打开一次广告；功能只观察页面并在奖励/结束页等待人工确认，不会自动领取金币。",
        "automatic_loop_enabled": False,
        "max_ads_per_round": 1,
    }


def _qishui_ad_test_profile_payload(profile: QishuiAdTestProfile) -> dict[str, Any]:
    return {
        "device_id": profile.device_id,
        "app_alias": profile.app_alias,
        "duration_seconds": profile.duration_seconds,
    }


def _qishui_ad_test_record_or_404(test_id: str):
    record = shared._QISHUI_AD_TEST_MONITOR.get(test_id)
    if record is None:
        raise HTTPException(status_code=404, detail="汽水广告测试不存在。")
    return record


@router.post("/api/features/qishui-ad-test/start")
def start_qishui_ad_test(
    body: QishuiAdTestStartRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    profile = QishuiAdTestProfile(
        device_id=body.device_id,
        duration_seconds=body.duration_seconds,
    )
    goal = build_qishui_ad_test_goal(profile)
    try:
        record = shared._QISHUI_AD_TEST_MONITOR.start(profile=profile, goal=goal)
        common._claim_website_resource(request, "ad_test", record.test_id, body.device_id)
        if record.session_id:
            common._claim_website_resource(request, "session", record.session_id, body.device_id)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "feature_id": "qishui_ad_test",
        "stage": "manual_observe",
        "test": record.snapshot(),
        "profile": _qishui_ad_test_profile_payload(profile),
        "goal": goal,
        "notice": "请手动打开一次广告，然后按需请求observe；测试不会自动点击广告或领取金币。",
    }


@router.get("/api/features/qishui-ad-test/{test_id}")
def get_qishui_ad_test(
    test_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    record = _qishui_ad_test_record_or_404(test_id)
    return {
        "feature_id": "qishui_ad_test",
        "stage": record.phase,
        "test": record.snapshot(),
        "profile": _qishui_ad_test_profile_payload(record.profile),
        "goal": record.goal,
    }


@router.post("/api/features/qishui-ad-test/{test_id}/observe")
def observe_qishui_ad_test(
    test_id: str,
    body: QishuiAdTestDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    _qishui_ad_test_record_or_404(test_id)
    try:
        updated = shared._QISHUI_AD_TEST_MONITOR.observe(test_id, device_id=body.device_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feature_id": "qishui_ad_test", "stage": updated.phase, "test": updated.snapshot()}


@router.post("/api/features/qishui-ad-test/{test_id}/confirm")
def confirm_qishui_ad_test(
    test_id: str,
    body: QishuiAdTestConfirmationRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    _qishui_ad_test_record_or_404(test_id)
    confirmation = body.confirmation.model_dump() if body.confirmation is not None else None
    try:
        updated = shared._QISHUI_AD_TEST_MONITOR.confirm(
            test_id,
            device_id=body.device_id,
            confirmed=body.confirmed,
            mode=body.mode,
            confirmation=confirmation,
        )
    except (KeyError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feature_id": "qishui_ad_test", "stage": updated.phase, "test": updated.snapshot()}


@router.post("/api/features/qishui-ad-test/{test_id}/cancel")
def cancel_qishui_ad_test(
    test_id: str,
    body: QishuiAdTestDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    _qishui_ad_test_record_or_404(test_id)
    try:
        updated = shared._QISHUI_AD_TEST_MONITOR.cancel(test_id, device_id=body.device_id)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feature_id": "qishui_ad_test", "stage": updated.phase, "test": updated.snapshot()}


def _lucky_bag_profile_payload(profile: LuckyBagProfile) -> dict[str, Any]:
    return {
        "device_id": profile.device_id,
        "recipient": profile.recipient,
        "duration_seconds": profile.duration_seconds,
        "app_alias": profile.app_alias,
        "subject": profile.subject,
        "body": profile.body,
    }


def _lucky_bag_record_or_404(monitor_id: str):
    record = shared._LUCKY_BAG_MONITOR.get(monitor_id)
    if record is None:
        raise HTTPException(status_code=404, detail="福袋监控不存在。")
    return record


@router.post("/api/features/lucky-bag/start")
def start_lucky_bag_monitor(
    body: LuckyBagStartRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    profile = LuckyBagProfile(
        device_id=body.device_id,
        recipient=body.recipient,
        duration_seconds=body.duration_seconds,
    )
    goal = build_lucky_bag_goal(profile)
    try:
        record = shared._LUCKY_BAG_MONITOR.start(profile=profile, goal=goal)
        common._claim_website_resource(request, "monitor", record.monitor_id, body.device_id)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "feature_id": "lucky_bag",
        "stage": "monitoring",
        "monitor": record.snapshot(),
        "profile": _lucky_bag_profile_payload(profile),
        "goal": goal,
        "notification": gmail_configuration_status(),
        "notice": "监控已排队启动；用户仍需手动打开直播间。",
    }


@router.get("/api/features/lucky-bag/monitors")
def list_lucky_bag_monitors(
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    records = shared._LUCKY_BAG_MONITOR.list()
    return {
        "feature_id": "lucky_bag",
        "monitors": [
            {
                "monitor": record.snapshot(),
                "profile": _lucky_bag_profile_payload(record.profile),
            }
            for record in records if common._website_visible(request, "monitor", record.monitor_id)
        ],
    }


@router.get("/api/features/lucky-bag/{monitor_id}")
def get_lucky_bag_monitor(
    monitor_id: str,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    record = _lucky_bag_record_or_404(monitor_id)
    return {
        "feature_id": "lucky_bag",
        "stage": "monitoring",
        "monitor": record.snapshot(),
        "profile": _lucky_bag_profile_payload(record.profile),
        "goal": record.goal,
    }


@router.post("/api/features/lucky-bag/{monitor_id}/pause")
def pause_lucky_bag_monitor(
    monitor_id: str,
    body: LuckyBagDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    record = _lucky_bag_record_or_404(monitor_id)
    if body.device_id != record.profile.device_id:
        raise HTTPException(status_code=409, detail="请求device_id与福袋监控设备不一致。")
    try:
        updated = shared._LUCKY_BAG_MONITOR.pause(monitor_id)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feature_id": "lucky_bag", "monitor": updated.snapshot()}


@router.post("/api/features/lucky-bag/{monitor_id}/resume")
def resume_lucky_bag_monitor(
    monitor_id: str,
    body: LuckyBagDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    record = _lucky_bag_record_or_404(monitor_id)
    if body.device_id != record.profile.device_id:
        raise HTTPException(status_code=409, detail="请求device_id与福袋监控设备不一致。")
    try:
        updated = shared._LUCKY_BAG_MONITOR.resume(monitor_id)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feature_id": "lucky_bag", "monitor": updated.snapshot()}


@router.post("/api/features/lucky-bag/{monitor_id}/cancel")
def cancel_lucky_bag_monitor(
    monitor_id: str,
    body: LuckyBagDeviceRequest,
    request: Request,
    x_control_token: str | None = Header(default=None, alias="X-Control-Token"),
) -> dict[str, Any]:
    common.verify_local_request(request, x_control_token)
    record = _lucky_bag_record_or_404(monitor_id)
    if body.device_id != record.profile.device_id:
        raise HTTPException(status_code=409, detail="请求device_id与福袋监控设备不一致。")
    try:
        updated = shared._LUCKY_BAG_MONITOR.cancel(monitor_id)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feature_id": "lucky_bag", "monitor": updated.snapshot()}
