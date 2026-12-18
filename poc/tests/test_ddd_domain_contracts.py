from __future__ import annotations
from agent.domain import CANONICAL_SELECTION_RECEIPT_VERSION
from agent.domain import CanonicalSelectionReceipt
from agent.domain import ConfirmationAuthority
from agent.domain import EffectConfirmationAuthority
from pathlib import Path
import ast
from agent.domain.validation import bounds_overlap
import unittest


class AgentDependencyBoundaryTests(unittest.TestCase):
    def test_rectangle_overlap_has_one_domain_authority(self) -> None:
        partial = bounds_overlap((0.0, 0.0, 1.0, 1.0), (0.5, 0.0, 1.5, 1.0))
        contained = bounds_overlap((0, 0, 10, 10), (2, 2, 8, 8))
        disjoint = bounds_overlap((0.0, 0.0, 0.2, 0.2), (0.8, 0.8, 1.0, 1.0))

        self.assertAlmostEqual(1 / 3, partial["iou"])
        self.assertAlmostEqual(0.5, partial["intersection_over_smaller"])
        self.assertAlmostEqual(0.36, contained["iou"])
        self.assertEqual(1.0, contained["intersection_over_smaller"])
        self.assertEqual({"iou": 0.0, "intersection_over_smaller": 0.0}, disjoint)

    def test_confirmation_authorities_are_domain_scoped_and_stably_sorted(self) -> None:
        action = ConfirmationAuthority(
            session_id="session-1",
            task_id="task-1",
            device_id="phone-1",
            revision=3,
            step_id="authenticate",
            effect_ids=("risk-b", "risk-a"),
            observation_id="obs-1",
            fingerprint="frame-1",
            decision_node_id="node-1",
            action_digest="a" * 64,
        )
        effect = EffectConfirmationAuthority(
            session_id="session-1",
            task_id="task-1",
            device_id="phone-1",
            revision=3,
            step_id="authenticate",
            effect_ids=("risk-b", "risk-a"),
            intent_digest="b" * 64,
            intent_preview={"effect": "authentication"},
        )

        self.assertEqual(["risk-a", "risk-b"], action.scope()["effect_ids"])
        self.assertEqual(["risk-a", "risk-b"], effect.scope()["effect_ids"])
        self.assertNotIn("intent_preview", effect.scope())
        self.assertFalse(action.consumed)
        self.assertFalse(effect.consumed)

    def test_canonical_selection_receipt_is_one_domain_value_object(self) -> None:
        allowed = CanonicalSelectionReceipt(
            allowed=True,
            reason="唯一 canonical 候选已绑定。",
            canonical_class="tap_semantic",
        )
        denied = CanonicalSelectionReceipt(
            allowed=False,
            reason="当前设备不支持该动作。",
        )

        self.assertEqual(
            {
                "allowed": True,
                "reason": "唯一 canonical 候选已绑定。",
                "canonical_class": "tap_semantic",
                "policy_version": CANONICAL_SELECTION_RECEIPT_VERSION,
            },
            allowed.to_dict(),
        )
        self.assertEqual("", denied.to_dict()["canonical_class"])

    def test_domain_and_application_dependencies_point_inward(self) -> None:
        root = Path(__file__).resolve().parents[1] / "agent"
        banned_by_layer = {
            "domain": {
                "canonical_action_protocol",
                "fastapi",
                "pydantic",
                "web_app",
                "web",
                "agent.application",
                "agent.infrastructure",
                "robot_core",
                "vision_agent",
            },
            "application": {
                "canonical_action_protocol",
                "fastapi",
                "pydantic",
                "web_app",
                "web",
                "agent.infrastructure",
                "robot_core",
                "vision_agent",
            },
            "infrastructure": {
                "fastapi",
                "pydantic",
                "web_app",
                "web",
                "universal_agent_orchestrator",
            },
        }
        violations: list[str] = []
        for layer, banned in banned_by_layer.items():
            for path in (root / layer).rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    names: list[str] = []
                    if isinstance(node, ast.Import):
                        names = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        names = [node.module]
                    for name in names:
                        if any(
                            name == item or name.startswith(item + ".")
                            for item in banned
                        ):
                            violations.append(f"{path.name}: {name}")
        self.assertEqual([], violations)


if __name__ == "__main__":
    unittest.main()
