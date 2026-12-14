from __future__ import annotations
from agent.domain import AgentSessionConflictError
from agent.domain import AgentSessionDeviceMismatchError
from agent.infrastructure import InMemoryAgentSessionRepository
from pathlib import Path
from agent.application import AgentSessionCommandError, StartUniversalAgentSessionCommand
import tempfile
import unittest
from test_support.agent_modular_monolith import (
    FakeDeviceRegistry,
    FakeOrchestrator,
    FakeSession,
    _BaseAgentSessionApplicationTests,
)


class AgentSessionApplicationTests(_BaseAgentSessionApplicationTests):
    def _temp_run_dir(self, name: str) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name) / name

    def test_start_use_case_owns_task_boundary_and_session_registration(self) -> None:
        registry = FakeDeviceRegistry()
        orchestrator = FakeOrchestrator(registry)
        repository = InMemoryAgentSessionRepository()
        ready_calls: list[str] = []
        lease_calls: list[tuple[str, str]] = []
        task_calls: list[str] = []
        service = self._service(
            orchestrator,
            repository,
            ready_calls=ready_calls,
            lease_calls=lease_calls,
            task_calls=task_calls,
        )

        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run"
            result = service.start(
                StartUniversalAgentSessionCommand(
                    session_id="session-001",
                    raw_goal="查看详情",
                    exact_input_text=None,
                    exact_action_kind=None,
                    exact_target_label="",
                    device_id="phone-01",
                    run_dir=run_dir,
                    auto_advance=False,
                )
            )

            self.assertTrue(run_dir.is_dir())
            self.assertIs(result.session, repository.require("session-001"))
        self.assertEqual(["phone-01"], ready_calls)
        self.assertEqual(["phone-01", "phone-01"], registry.calls)
        self.assertEqual(["phone-01"], task_calls)
        self.assertEqual(
            [("enter", "phone-01"), ("exit", "phone-01")],
            lease_calls,
        )
        self.assertEqual(1, len(orchestrator.start_calls))
        self.assertEqual(0, orchestrator.auto_calls)
        self.assertEqual(0, result.automatic_progress["physical_actions"])

    def _first_observation_fault_service(self):
        class FirstObservationFaultOrchestrator(FakeOrchestrator):
            TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})

            def start(self, **kwargs):
                session = super().start(**kwargs)
                session.status = "needs_reobservation"
                error = RuntimeError("单步完整观察结果不符合协议")
                error.session = session
                raise error

        orchestrator = FirstObservationFaultOrchestrator(FakeDeviceRegistry())
        repository = InMemoryAgentSessionRepository()
        service = self._service(orchestrator, repository, ready_calls=[], lease_calls=[], task_calls=[])
        return orchestrator, repository, service

    def _fault_command(self, run_dir, *, auto_advance):
        return StartUniversalAgentSessionCommand(
            session_id="session-fault", raw_goal="计算 12+34", exact_input_text=None,
            exact_action_kind=None, exact_target_label="", device_id="phone-01",
            run_dir=run_dir, auto_advance=auto_advance)

    def test_automatic_start_retries_a_zero_action_fault_on_the_first_screenshot(self) -> None:
        # 2026-11-09 live run 2f88b96f stayed in needs_reobservation forever
        # because only the mid-task loop retried such faults.
        orchestrator, repository, service = self._first_observation_fault_service()
        with tempfile.TemporaryDirectory() as temp:
            result = service.start(self._fault_command(Path(temp) / "run", auto_advance=True))
        self.assertIs(result.session, repository.require("session-fault"))
        self.assertEqual(1, orchestrator.auto_calls)

    def test_manual_start_still_reports_the_first_screenshot_fault(self) -> None:
        orchestrator, repository, service = self._first_observation_fault_service()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "不符合协议"):
                service.start(self._fault_command(Path(temp) / "run", auto_advance=False))
        self.assertEqual("needs_reobservation", repository.require("session-fault").status)
        self.assertEqual(0, orchestrator.auto_calls)

    def test_active_device_conflict_stops_before_output_or_model_work(self) -> None:
        registry = FakeDeviceRegistry("existing-session")
        orchestrator = FakeOrchestrator(registry)
        repository = InMemoryAgentSessionRepository()
        ready_calls: list[str] = []
        lease_calls: list[tuple[str, str]] = []
        task_calls: list[str] = []
        service = self._service(
            orchestrator,
            repository,
            ready_calls=ready_calls,
            lease_calls=lease_calls,
            task_calls=task_calls,
        )

        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "must-not-exist"
            with self.assertRaisesRegex(
                AgentSessionConflictError,
                "已有活动任务",
            ):
                service.start(
                    StartUniversalAgentSessionCommand(
                        session_id="session-002",
                        raw_goal="返回上一页",
                        exact_input_text=None,
                        exact_action_kind=None,
                        exact_target_label="",
                        device_id="phone-01",
                        run_dir=run_dir,
                        auto_advance=True,
                    )
                )
            self.assertFalse(run_dir.exists())
        self.assertEqual([], ready_calls)
        self.assertEqual([], lease_calls)
        self.assertEqual([], task_calls)
        self.assertEqual([], orchestrator.start_calls)
        self.assertEqual(0, orchestrator.auto_calls)

    def test_cross_device_refresh_is_rejected_before_readiness_or_observation(self) -> None:
        orchestrator = FakeOrchestrator(FakeDeviceRegistry())
        repository = InMemoryAgentSessionRepository()
        session = FakeSession(
            session_id="session-003",
            device_id="phone-01",
            run_dir=Path("unused"),
        )
        repository.add(session)
        ready_calls: list[str] = []
        lease_calls: list[tuple[str, str]] = []
        service = self._service(
            orchestrator,
            repository,
            ready_calls=ready_calls,
            lease_calls=lease_calls,
            task_calls=[],
        )

        with self.assertRaises(AgentSessionDeviceMismatchError):
            service.refresh(session, requested_device_id="phone-02")

        self.assertEqual([], ready_calls)
        self.assertEqual([], lease_calls)
        self.assertEqual(0, orchestrator.refresh_calls)
        self.assertEqual(0, session.physical_actions)

    def test_active_snapshots_include_every_current_runtime_state_only(self) -> None:
        repository = InMemoryAgentSessionRepository()
        active_statuses = (
            "created",
            "planning",
            "observing",
            "awaiting_effect_confirmation",
            "awaiting_confirmation",
            "executing_one_action",
            "needs_reobservation",
            "budget_paused",
            "paused",
        )
        terminal_or_retired_statuses = (
            "succeeded",
            "blocked",
            "failed",
            "cancelled",
            "paused_after_action",
        )
        for index, status in enumerate((*active_statuses, *terminal_or_retired_statuses)):
            repository.add(
                FakeSession(
                    session_id=f"session-{index}",
                    device_id=f"phone-{index}",
                    run_dir=Path("unused"),
                    status=status,
                )
            )

        self.assertEqual(
            set(active_statuses),
            {item["status"] for item in repository.active_snapshots()},
        )

    def test_recovery_reconciliation_requires_confirmation_and_can_start_fresh_observation(self) -> None:
        registry = FakeDeviceRegistry()
        orchestrator = FakeOrchestrator(registry)
        repository = InMemoryAgentSessionRepository()

        class RecoveredFakeSession(FakeSession):
            recovery_required = True

            def snapshot(self):
                return {
                    **super().snapshot(),
                    "status": self.status,
                    "recovery_required": True,
                    "raw_goal": "只读查看当前页面",
                    "goal": {"entities": {
                        "exact_input_text": None,
                        "required_action_kind": "tap_semantic",
                        "exact_target_label": "我",
                    }},
                    "conversation": [],
                    "execution_budget": {
                        "max_physical_actions": 2,
                        "max_observations": 4,
                    },
                }

        session = RecoveredFakeSession(
            session_id="recovered-001",
            device_id="phone-01",
            run_dir=self._temp_run_dir("recovery-run"),
            status="recovery_required",
        )
        repository.add(session)
        ready_calls: list[str] = []
        service = self._service(
            orchestrator,
            repository,
            ready_calls=ready_calls,
            lease_calls=[],
            task_calls=[],
        )

        with self.assertRaisesRegex(AgentSessionCommandError, "明确确认"):
            service.reconcile_recovered(
                session.session_id,
                requested_device_id="phone-01",
                external_effect="not_dispatched",
                confirmed=False,
            )
        result = service.reconcile_recovered(
            session.session_id,
            requested_device_id="phone-01",
            external_effect="not_dispatched",
            confirmed=True,
            resume=True,
        )
        self.assertEqual("cancelled", result.session.status)
        self.assertFalse(getattr(result.session, "recovery_required", True))
        self.assertIsNotNone(result.replacement)
        self.assertNotEqual(session.session_id, result.replacement.session_id)
        self.assertEqual(["phone-01", "phone-01"], ready_calls)
        self.assertEqual("tap_semantic", orchestrator.start_calls[-1]["exact_action_kind"])
        self.assertEqual(0, result.replacement.physical_actions)

    def test_unknown_effect_with_prior_action_preserves_budget_and_never_replays(self) -> None:
        registry = FakeDeviceRegistry()
        orchestrator = FakeOrchestrator(registry)
        repository = InMemoryAgentSessionRepository()

        class RecoveredActionSession(FakeSession):
            recovery_required = True

            def snapshot(self):
                return {
                    **super().snapshot(),
                    "recovery_required": True,
                    "raw_goal": "点击当前页面按钮",
                    "goal": {"entities": {
                        "exact_input_text": None,
                        "required_action_kind": "tap_semantic",
                        "exact_target_label": "按钮",
                    }},
                    "conversation": [],
                    "execution_budget": {
                        "max_physical_actions": 2,
                        "max_observations": 4,
                        "physical_actions": self.physical_actions,
                        "observation_attempts": 2,
                    },
                }

        session = RecoveredActionSession(
            session_id="recovered-action-001",
            device_id="phone-01",
            run_dir=self._temp_run_dir("recovery-run"),
            status="recovery_required",
            physical_actions=1,
        )
        repository.add(session)
        ready_calls: list[str] = []
        service = self._service(
            orchestrator,
            repository,
            ready_calls=ready_calls,
            lease_calls=[],
            task_calls=[],
        )

        result = service.reconcile_recovered(
            session.session_id,
            requested_device_id="phone-01",
            external_effect="unknown",
            confirmed=True,
            resume=True,
        )
        self.assertEqual("cancelled", result.session.status)
        self.assertIsNotNone(result.replacement)
        self.assertEqual(1, result.replacement.physical_actions)
        self.assertEqual(1, orchestrator.start_calls[-1]["initial_physical_actions"])
        self.assertEqual(2, orchestrator.start_calls[-1]["initial_observation_attempts"])
        self.assertEqual("recovered-action-001", orchestrator.start_calls[-1]["recovery_parent_session_id"])
        self.assertEqual(
            "fresh_observation_after_unknown_effect",
            orchestrator.start_calls[-1]["recovery_mode"],
        )


if __name__ == "__main__":
    unittest.main()
