import json
import unittest
from pathlib import Path


POC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = POC_ROOT.parent
# A deployed release (ops/release.py) carries only poc/, ops/, trial.json and a REVISION file;
# the Windows launchers at the repo root are not part of it.
IN_RELEASE = (PROJECT_ROOT / "REVISION").is_file()


class ProjectBootstrapContractTests(unittest.TestCase):
    def test_frontend_browser_dependency_is_declared(self) -> None:
        manifest = json.loads((POC_ROOT / "package.json").read_text(encoding="utf-8"))

        self.assertEqual("1.62.1", manifest["devDependencies"]["playwright"])
        self.assertIn("test:browser", manifest["scripts"])
        self.assertIn("test_frontend_browser_contract.js", manifest["scripts"]["test:browser"])
        self.assertIn("test_phase2_console_browser_contract.js", manifest["scripts"]["test:browser"])

    @unittest.skipIf(IN_RELEASE, "repo-root launcher is not shipped in a release")
    def test_real_launcher_uses_typed_bootstrap_client(self) -> None:
        launcher = (PROJECT_ROOT / "启动机械臂网页控制台.cmd").read_text(encoding="utf-8")

        self.assertIn("agent_api_cli.py", launcher)
        self.assertIn("bootstrap", launcher)
        self.assertIn("restart_local_api.py", launcher)
        self.assertIn("fresh=1", launcher)
        self.assertNotIn("Invoke-WebRequest", launcher)
        self.assertNotIn("/api/device", launcher)

        helper = (POC_ROOT / "restart_local_api.py").read_text(encoding="utf-8")
        self.assertIn("ExecutablePath", helper)
        self.assertIn("web_app:app", helper)
        self.assertIn("taskkill", helper)

    @unittest.skipIf(IN_RELEASE, "repo-root launcher is not shipped in a release")
    def test_only_current_launcher_remains(self) -> None:
        self.assertEqual(
            ["启动机械臂网页控制台.cmd"],
            sorted(path.name for path in PROJECT_ROOT.glob("启动*.cmd")),
        )
        self.assertEqual([], list(PROJECT_ROOT.glob(".task-backups/**/启动*.cmd")))
        launcher = (PROJECT_ROOT / "启动机械臂网页控制台.cmd").read_text(encoding="utf-8")
        self.assertIn('import fastapi, uvicorn, httpx"', launcher)
        self.assertNotIn("pypinyin", launcher)

    def test_retired_deepseek_configuration_launchers_are_absent(self) -> None:
        for name in ("configure_deepseek_key.ps1", "配置DeepSeek文本理解密钥.ps1", "配置DeepSeek文本理解密钥.cmd"):
            with self.subTest(launcher=name):
                self.assertFalse((PROJECT_ROOT / name).exists())


if __name__ == "__main__":
    unittest.main()
