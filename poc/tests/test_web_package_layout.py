"""Layout rules for the web console split into web_app.py and the `web` package."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
ROUTE_MODULES = {"accounts", "devices", "app_features", "motion", "agent_sessions", "capability", "preview"}
# Which web modules each module may import. Routes never import each other.
ALLOWED_WEB_IMPORTS = {
    "shared": set(),
    "common": {"shared"},
    **{name: {"shared", "common"} for name in ROUTE_MODULES},
    "web_app": {"shared", "common", *ROUTE_MODULES},
}


def _modules() -> dict[str, Path]:
    found = {path.stem: path for path in WEB.glob("*.py") if path.stem != "__init__"}
    found["web_app"] = ROOT / "web_app.py"
    return found


class WebPackageLayoutTests(unittest.TestCase):
    def test_package_holds_exactly_the_known_modules(self) -> None:
        self.assertEqual(set(ALLOWED_WEB_IMPORTS), set(_modules()))

    def test_web_names_are_read_through_the_module(self) -> None:
        # `from web.shared import runtime` would copy the object at import time,
        # so a later replacement (single_executor, tests) would not be seen.
        problems = []
        for name, path in _modules().items():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("web."):
                    problems.append(f"{name}:{node.lineno} from {node.module} import ...")
                if isinstance(node, ast.ImportFrom) and node.level:
                    problems.append(f"{name}:{node.lineno} relative import")
                if isinstance(node, ast.Import) and any(a.name.startswith("web.") for a in node.names):
                    problems.append(f"{name}:{node.lineno} import web.<module>")
        self.assertEqual([], problems)

    def test_dependencies_point_one_way(self) -> None:
        problems = []
        for name, path in _modules().items():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imported = {
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module == "web"
                for alias in node.names
            }
            extra = imported - ALLOWED_WEB_IMPORTS[name]
            if extra:
                problems.append(f"{name} imports {sorted(extra)}")
        self.assertEqual([], problems)

    def test_routes_are_only_registered_on_module_routers(self) -> None:
        for name in ROUTE_MODULES:
            source = (WEB / f"{name}.py").read_text(encoding="utf-8")
            self.assertIn("router = APIRouter()", source, name)
            self.assertNotIn("@app.", source, name)

    def test_uvicorn_import_loads_each_web_file_once(self) -> None:
        # Same import path the server uses (`uvicorn web_app:app`), in a fresh
        # process: every file in web/ must be one module, never two copies.
        code = (
            "import json, sys\n"
            "from uvicorn.importer import import_from_string\n"
            "app = import_from_string('web_app:app')\n"
            "files = {}\n"
            "for name, module in list(sys.modules.items()):\n"
            "    path = getattr(module, '__file__', None)\n"
            "    if path:\n"
            "        files.setdefault(path, []).append(name)\n"
            "print(json.dumps({'routes': len(app.routes), 'files': files}))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        loaded = {
            str(Path(path).resolve()): names
            for path, names in payload["files"].items()
            if Path(path).resolve().parent == WEB or Path(path).resolve() == ROOT / "web_app.py"
        }
        expected = {str(path.resolve()) for path in [*_modules().values(), WEB / "__init__.py"]}
        self.assertEqual(expected, set(loaded))
        self.assertEqual([], [names for names in loaded.values() if len(names) != 1])
        self.assertGreater(payload["routes"], 80)


if __name__ == "__main__":
    unittest.main()
