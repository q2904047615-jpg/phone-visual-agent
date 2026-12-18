"""Several phones under one arm: one task at a time, the arm always at the phone it acts on."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from agent.domain import DeviceTaskRegistryError
from agent.infrastructure.device_controller_registry import DeviceControllerRegistry
from agent.infrastructure.device_task_registry import DeviceTaskRegistry
from agent.infrastructure.orientation_safety import _mint_single_step_scene_credential
from agent.infrastructure.remote_connector import ConnectorCommandStore, ConnectorProtocolError, RemoteRobotController
from agent.infrastructure.remote_connector_worker import DeviceConnector
from agent.infrastructure.robot_controller import RobotWorkflowError, validate_navigation
from test_remote_connector import CONNECTOR, FakeHardware

PHONE1, PHONE2, PHONE3 = "device-local-01", "device-local-02", "device-local-03"
NAV2 = {"android_back_x_ratio": 0.7, "android_back_y_ratio": 0.95,
        "android_home_x_ratio": 0.5, "android_home_y_ratio": 0.95}


class ArmPhone(FakeHardware):
    """A phone fixed to one seller position; the toolbar read-back shows the shared arm."""

    def __init__(self, device_id, position, arm):
        super().__init__(device_id=device_id)
        self.machine_position = position
        self.arm = arm

    def select_machine_position(self, machine_position):
        self.arm["moves"].append(machine_position)
        self.arm["position"] = machine_position
        super().select_machine_position(machine_position)

    def observed_machine_position(self):
        return self.arm["position"] if self.arm["readable"] else None


def write_registry(directory: Path, **overrides) -> Path:
    devices = [
        {"device_id": PHONE1, "enabled": True, "machine_position": 1, "window_title": "Seller",
         "calibration_path": "tap_calibration.json", "verified_actions": ["back"]},
        {"device_id": PHONE2, "enabled": True, "machine_position": 2, "window_title": "Seller",
         "calibration_path": "tap_calibration_02.json", "verified_actions": ["back"], "navigation": NAV2},
        {"device_id": PHONE3, "enabled": True, "machine_position": 1, "window_title": "Other seller",
         "calibration_path": "tap_calibration_03.json", "verified_actions": ["back"], "navigation": NAV2},
    ]
    for device in devices:
        device.update(overrides.get(device["device_id"], {}))
    payload = {"version": 1, "default_device_id": overrides.get("default", PHONE1), "devices": devices}
    payload.update(overrides.get("top", {}))
    path = directory / "device_registry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class ConnectorArmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.store = ConnectorCommandStore(self.path / "cloud.sqlite3", secret="fixture-secret")
        self.arm = {"position": 1, "moves": [], "readable": True}
        self.phones = {PHONE1: ArmPhone(PHONE1, 1, self.arm), PHONE2: ArmPhone(PHONE2, 2, self.arm)}
        self.polled = []
        self.worker = DeviceConnector(base_url="https://connector.test", connector_id=CONNECTOR,
            secret="fixture-secret", registry_path=self.path / "unused", device_ids=[PHONE1, PHONE2],
            controllers=self.phones, journal_path=self.path / "journal.sqlite3",
            client=httpx.Client(transport=httpx.MockTransport(self.handle)),
            lease_directory=self.path / "leases", arm_settle_timeout=0)
        self.worker.__enter__()
        self.addCleanup(self.worker.__exit__, None, None, None)
        self.proxies = {device: RemoteRobotController(device_id=device, connector_id=CONNECTOR,
                                                      store=self.store, machine_position=position)
                        for device, position in ((PHONE1, 1), (PHONE2, 2))}

    def handle(self, request):
        self.store.authenticate(connector_id=request.headers["X-Connector-Id"], method=request.method,
            target=request.url.raw_path.decode(), timestamp=request.headers["X-Connector-Timestamp"],
            nonce=request.headers["X-Connector-Nonce"], body=request.content,
            signature=request.headers["X-Connector-Signature"])
        if request.method == "GET":
            devices = request.url.params.get_list("device_id")
            self.polled.append(devices)
            command = self.store.claim(connector_id=CONNECTOR, device_ids=devices)
            return httpx.Response(200, json=command) if command else httpx.Response(204)
        value = json.loads(request.content)
        accepted = self.store.complete(connector_id=CONNECTOR, result=value)
        return httpx.Response(200 if accepted else 409, json={"accepted": accepted, "command_id": value["command_id"]})

    def roundtrip(self, function, *args):
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(function, *args)
            deadline = time.monotonic() + 5
            while not future.done() and time.monotonic() < deadline:
                self.worker.run_once()
                time.sleep(.005)
            return future.result(timeout=1)

    def taps(self, device):
        return [call for call in self.phones[device].calls if call[0] == "tap"]

    def test_one_poll_serves_both_phones_and_status_never_moves_the_arm(self):
        status = self.roundtrip(self.proxies[PHONE2].device_status)
        self.assertEqual([PHONE1, PHONE2], self.polled[-1])
        self.assertEqual(2, status["machine_position"])
        self.assertEqual(1, status["arm_machine_position"])
        self.assertEqual([], self.arm["moves"])

    def test_capture_brings_the_arm_to_that_phone_once(self):
        frame = self.roundtrip(self.proxies[PHONE2].vision_capture)
        self.assertEqual(frame.size, self.phones[PHONE2].frame.size)
        self.roundtrip(self.proxies[PHONE2].vision_capture)
        self.assertEqual([2], self.arm["moves"])
        self.roundtrip(self.proxies[PHONE1].vision_capture)
        self.assertEqual([2, 1], self.arm["moves"])

    def test_preview_of_a_phone_the_arm_is_not_on_does_not_move_it(self):
        with self.assertRaisesRegex(ConnectorProtocolError, "1号机位"):
            self.roundtrip(self.proxies[PHONE2].capture_preview)
        self.assertEqual([], self.arm["moves"])
        self.assertTrue(self.roundtrip(self.proxies[PHONE1].capture_preview).startswith(b"\xff\xd8"))

    def test_action_is_refused_when_the_arm_left_the_phone_after_the_observation(self):
        frame = self.roundtrip(self.proxies[PHONE1].vision_capture)
        credential = _mint_single_step_scene_credential(device_id=PHONE1, scene_fingerprint="scene", frame=frame)
        self.proxies[PHONE1].arm_physical_execution(credential, action="tap_semantic", scene_fingerprint="scene")
        self.arm["position"] = 2  # someone switched the seller toolbar in between
        with self.assertRaisesRegex(ConnectorProtocolError, "2号机位"):
            self.roundtrip(self.proxies[PHONE1].vision_tap_relative, 10, 20)
        self.assertEqual([], self.taps(PHONE1))
        self.assertEqual([], self.taps(PHONE2))

    def test_action_runs_on_the_phone_the_arm_is_on(self):
        frame = self.roundtrip(self.proxies[PHONE2].vision_capture)
        credential = _mint_single_step_scene_credential(device_id=PHONE2, scene_fingerprint="scene", frame=frame)
        self.proxies[PHONE2].arm_physical_execution(credential, action="tap_semantic", scene_fingerprint="scene")
        self.assertEqual([10, 20], self.roundtrip(self.proxies[PHONE2].vision_tap_relative, 10, 20))
        self.assertEqual([("tap", 10, 20)], self.taps(PHONE2))
        self.assertEqual([], self.taps(PHONE1))

    def test_a_phone_can_only_be_selected_at_its_own_position(self):
        with self.assertRaisesRegex(ConnectorProtocolError, "不是这台手机的机位"):
            self.roundtrip(self.proxies[PHONE1].select_machine_position, 3)
        self.assertEqual([], self.arm["moves"])
        self.roundtrip(self.proxies[PHONE2].select_machine_position, 2)
        self.assertEqual([2], self.arm["moves"])
        self.assertEqual(1, self.phones[PHONE1].machine_position)

    def test_unreadable_toolbar_allows_looking_but_not_touching(self):
        self.arm["readable"] = False
        frame = self.roundtrip(self.proxies[PHONE2].vision_capture)
        self.roundtrip(self.proxies[PHONE2].vision_capture)
        self.assertEqual([2], self.arm["moves"])  # remembered move: no second switch
        with self.assertRaisesRegex(ConnectorProtocolError, "2号机位"):
            self.roundtrip(self.proxies[PHONE1].capture_preview)
        frame = self.roundtrip(self.proxies[PHONE2].vision_capture)
        credential = _mint_single_step_scene_credential(device_id=PHONE2, scene_fingerprint="scene", frame=frame)
        self.proxies[PHONE2].arm_physical_execution(credential, action="tap_semantic", scene_fingerprint="scene")
        with self.assertRaisesRegex(ConnectorProtocolError, "未确认的机位"):
            self.roundtrip(self.proxies[PHONE2].vision_tap_relative, 10, 20)
        self.assertEqual([], self.taps(PHONE2))

    def test_connector_reserves_every_phone_and_rejects_foreign_commands(self):
        other = DeviceTaskRegistry(lease_directory=self.path / "leases")
        for device in (PHONE1, PHONE2):
            self.assertEqual("connector-" + CONNECTOR, other.active_session(device))
        with self.assertRaises(ConnectorProtocolError):
            self.worker._validate({"device_id": PHONE3})

    def test_settle_waits_for_a_still_image_after_a_real_move(self):
        self.worker.arm_settle_seconds, self.worker.arm_settle_timeout = 0, 2
        captures = []
        phone = self.phones[PHONE2]
        original = phone.vision_capture
        phone.vision_capture = lambda: captures.append(1) or original()
        self.roundtrip(self.proxies[PHONE2].vision_capture)
        self.assertGreaterEqual(len(captures), 3)  # two settle frames + the observation
        captures.clear()
        self.roundtrip(self.proxies[PHONE2].vision_capture)
        self.assertEqual(1, len(captures))  # no move, no settle


class ArmRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_phones_under_one_seller_window_share_an_arm(self):
        registry = DeviceControllerRegistry(write_registry(self.dir), promotable_actions=())
        self.assertEqual({PHONE2: 2}, registry.arm_mates(PHONE1))
        self.assertEqual({PHONE1: 1}, registry.arm_mates(PHONE2))
        self.assertEqual({}, registry.arm_mates(PHONE3))
        fixed = {item["device_id"]: item["configured_machine_position"] for item in registry.descriptors()}
        self.assertEqual({PHONE1: 1, PHONE2: 2, PHONE3: 1}, fixed)

    def test_one_task_at_a_time_per_arm(self):
        registry = DeviceControllerRegistry(write_registry(self.dir), promotable_actions=())
        tasks = DeviceTaskRegistry(lease_directory=self.dir / "leases", arm_mates=registry.arm_mates)
        tasks.reserve(PHONE1, "task-1")
        with self.assertRaisesRegex(DeviceTaskRegistryError, "1号机位的手机"):
            tasks.reserve(PHONE2, "task-2")
        tasks.reserve(PHONE3, "task-3")  # another arm is independent
        # A second process sees the busy arm through the lease files too.
        other_process = DeviceTaskRegistry(lease_directory=self.dir / "leases", arm_mates=registry.arm_mates)
        with self.assertRaises(DeviceTaskRegistryError):
            other_process.reserve(PHONE2, "task-2")
        tasks.release(PHONE1, "task-1")
        tasks.reserve(PHONE2, "task-2")
        tasks.release(PHONE2, "task-2")
        tasks.release(PHONE3, "task-3")

    def test_server_proxy_keeps_its_fixed_position_after_an_old_manual_switch(self):
        store = ConnectorCommandStore(self.dir / "connector.sqlite3", secret="fixture-secret")
        cid = store.enqueue(connector_id=CONNECTOR, device_id=PHONE2, operation="select_machine_position",
                            args={"machine_position": 7})
        store.claim(connector_id=CONNECTOR, device_ids=[PHONE1, PHONE2])
        from agent.infrastructure.remote_connector import result_payload
        store.complete(connector_id=CONNECTOR, result=result_payload(
            command_id=cid, connector_id=CONNECTOR, device_id=PHONE2, ok=True, value=None))
        self.assertEqual(2, RemoteRobotController(device_id=PHONE2, connector_id=CONNECTOR, store=store,
                                                  machine_position=2).machine_position)
        self.assertEqual(7, RemoteRobotController(device_id=PHONE2, connector_id=CONNECTOR, store=store,
                                                  machine_position=None).machine_position)


class NavigationTests(unittest.TestCase):
    """Each phone uses its own system-key positions; none borrows phone 1's."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_second_phone_uses_its_own_back_key(self):
        registry = DeviceControllerRegistry(write_registry(self.dir), promotable_actions=())
        self.assertEqual((0.7, 0.95), registry.controller(PHONE2).navigation_ratio("android_back"))

    def test_second_phone_without_navigation_refuses_instead_of_borrowing(self):
        registry = DeviceControllerRegistry(write_registry(self.dir, **{PHONE2: {"navigation": None}}),
                                            promotable_actions=())
        with self.assertRaisesRegex(RobotWorkflowError, "未配置自己的系统键位置"):
            registry.controller(PHONE2).navigation_ratio("android_back")
        registry = DeviceControllerRegistry(write_registry(self.dir), promotable_actions=())
        with self.assertRaises(RobotWorkflowError):
            registry.controller(PHONE2).navigation_ratio("android_recents")

    def test_global_keys_belong_to_the_phone_they_were_measured_on(self):
        registry = DeviceControllerRegistry(write_registry(
            self.dir, default=PHONE2, top={"global_navigation_device_id": PHONE1},
            **{PHONE2: {"navigation": None}}), promotable_actions=())
        self.assertFalse(registry.controller(PHONE1).navigation_required)
        self.assertTrue(registry.controller(PHONE2).navigation_required)

    def test_invalid_navigation_is_rejected(self):
        for bad in ({"android_back_x_ratio": 1.5, "android_back_y_ratio": 0.9},
                    {"android_back_x_ratio": 0.5}, {"tap_hold": 0.3}):
            with self.assertRaises(ValueError):
                validate_navigation(bad)

    def test_acceptance_controller_keeps_station_and_keys(self):
        registry = DeviceControllerRegistry(write_registry(self.dir, **{PHONE2: {"verified_actions": []}}),
                                            promotable_actions=("back",))
        trial = registry.provisional_controller(PHONE2, "back")
        self.assertEqual(2, trial.machine_position)
        self.assertEqual((0.7, 0.95), trial.navigation_ratio("android_back"))
        self.assertIs(registry.controller(PHONE2).operation_lock, trial.operation_lock)


if __name__ == "__main__":
    unittest.main()
