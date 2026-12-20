"""Offline tests for the ops/ scripts: server health alerts, the off-site backup pull and the release tool."""
from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "poc" / "evals"))
from production_backup import DATABASES, backup_set  # noqa: E402


def load(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


health = load("ops/server/phone_agent_health.py", "ops_phone_agent_health")
reminder = load("ops/server/phone_agent_reminder.py", "ops_phone_agent_reminder")
pull_backups = load("ops/windows/pull_backups.py", "ops_pull_backups")
release = load("ops/release.py", "ops_release")


def make_state(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, tables in DATABASES.items():
        with sqlite3.connect(folder / name) as db:
            for table in tables:
                db.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute(f"INSERT INTO {tables[0]} (value) VALUES ('x')")
        db.close()
    return folder


class HealthAlertTests(unittest.TestCase):
    def test_alerts_once_on_failure_reminds_after_12h_and_reports_recovery(self):
        bad = {"disk": (False, "剩余 1.0 GB"), "api": (True, "正常")}
        problems, recovered, state = health.plan_alert(bad, {}, now=1000.0)
        self.assertEqual(["- 硬盘：剩余 1.0 GB"], problems)
        self.assertEqual([], recovered)
        problems, _, state = health.plan_alert(bad, state, now=1000.0 + 3600)
        self.assertEqual([], problems)
        problems, _, state = health.plan_alert(bad, state, now=1000.0 + health.REMIND_EVERY)
        self.assertEqual(1, len(problems))
        good = {"disk": (True, "剩余 20.0 GB"), "api": (True, "正常")}
        problems, recovered, state = health.plan_alert(good, state, now=99999.0)
        self.assertEqual(([], ["- 硬盘：剩余 20.0 GB"]), (problems, recovered))
        self.assertEqual(([], []), health.plan_alert(good, state, now=99999.0 + 60)[:2])

    def test_backup_check_uses_the_newest_manifest_and_the_last_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(health.check_backup(root, now=time.time(), run_failed=lambda: False)[0])
            created = datetime.now(timezone.utc) - timedelta(hours=10)
            (root / "production-1").mkdir()
            (root / "production-1" / "manifest.json").write_text(json.dumps({"created_utc": created.isoformat()}))
            (root / "production-2").mkdir()  # failed partial set: no manifest
            ok, detail = health.check_backup(root, now=time.time(), run_failed=lambda: False)
            self.assertTrue(ok, detail)
            self.assertFalse(health.check_backup(root, now=time.time(), run_failed=lambda: True)[0])
            self.assertFalse(health.check_backup(root, now=time.time() + 25 * 3600, run_failed=lambda: False)[0])

    def test_connector_check_reads_the_last_nonce(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "connector.sqlite3"
            with sqlite3.connect(database) as db:
                db.execute("CREATE TABLE connector_nonces (connector_id TEXT, nonce TEXT, expires_at REAL)")
            db.close()
            self.assertFalse(health.check_connector(Path(tmp), now=1000.0)[0])
            with sqlite3.connect(database) as db:
                db.execute("INSERT INTO connector_nonces VALUES ('c', 'n', ?)", (1000.0 + health.NONCE_TTL,))
            db.close()
            self.assertTrue(health.check_connector(Path(tmp), now=1000.0 + 60)[0])
            self.assertFalse(health.check_connector(Path(tmp), now=1000.0 + health.CONNECTOR_MAX_SILENCE + 60)[0])

    def test_offsite_and_disk_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(health.check_offsite(Path(tmp), now=1000.0)[0])
            (Path(tmp) / "offsite.json").write_text(json.dumps({"set": "production-x", "pulled_at": 1000.0}))
            self.assertTrue(health.check_offsite(Path(tmp), now=2000.0)[0])
            self.assertFalse(health.check_offsite(Path(tmp), now=1000.0 + health.OFFSITE_MAX_AGE + 1)[0])
            self.assertTrue(health.check_disk(Path(tmp), minimum=0)[0])
            self.assertFalse(health.check_disk(Path(tmp), minimum=10 ** 18)[0])

    def test_env_file_is_read_without_shell_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alert.env"
            path.write_text("# comment\nALERT_WECOM_WEBHOOK=https://example.invalid/send?key=a&b=$x\nALERT_SMTP_PASSWORD=\"p#1\"\n", encoding="utf-8")
            self.assertEqual({"ALERT_WECOM_WEBHOOK": "https://example.invalid/send?key=a&b=$x", "ALERT_SMTP_PASSWORD": "p#1"},
                             health.read_env_file(path))

    def test_without_a_channel_nothing_is_sent(self):
        self.assertEqual([], health.channels({}))
        self.assertEqual([], health.deliver("x", {}))
        self.assertEqual(["wecom", "mail"], health.channels({
            "ALERT_WECOM_WEBHOOK": "https://example.invalid/hook", "ALERT_SMTP_HOST": "smtp.example.invalid",
            "ALERT_SMTP_USER": "a@example.invalid", "ALERT_SMTP_PASSWORD": "p", "ALERT_EMAIL_TO": "b@example.invalid"}))


class ReminderTests(unittest.TestCase):
    QUESTION = {"device_id": "device-local-02", "goal": "发一篇笔记", "effects": ["publish_content"],
                "reason": "下一步会发布内容，需要用户先确认。"}

    def test_one_mail_per_question_and_none_for_a_quick_answer(self):
        sent, watch = [], reminder.Reminder({})
        first = {"s:1:a": self.QUESTION}
        self.assertFalse(watch.step(first, 1000.0, sent.append))
        self.assertFalse(watch.step({}, 1030.0, sent.append))  # answered within the minute
        self.assertFalse(watch.step(first, 2000.0, sent.append))
        self.assertTrue(watch.step(first, 2000.0 + reminder.GRACE, sent.append))
        self.assertFalse(watch.step(first, 90000.0, sent.append))
        self.assertEqual(1, len(sent))
        # A restart remembers what was sent; the next question of the same task gets its own mail.
        watch = reminder.Reminder(watch.sent)
        self.assertFalse(watch.step(first, 91000.0, sent.append))
        self.assertFalse(watch.step(first, 92000.0, sent.append))
        second = {"s:2:b": self.QUESTION}
        self.assertTrue(watch.step(second, 93000.0, sent.append))  # forgets the answered one
        self.assertTrue(watch.step(second, 93000.0 + reminder.GRACE, sent.append))
        self.assertEqual((2, {"s:2:b"}), (len(sent), set(watch.sent)))

    def test_a_failed_mail_is_tried_again_after_a_pause(self):
        def refuse(_text):
            raise OSError("mail server unreachable")
        watch, sent, start = reminder.Reminder({}), [], 1000.0 + reminder.GRACE
        with contextlib.redirect_stderr(io.StringIO()) as log:
            watch.step({"k": self.QUESTION}, 1000.0, refuse)
            self.assertFalse(watch.step({"k": self.QUESTION}, start, refuse))
            self.assertFalse(watch.step({"k": self.QUESTION}, start + 10, sent.append))
        self.assertIn("mail server unreachable", log.getvalue())
        self.assertEqual([], sent)
        self.assertTrue(watch.step({"k": self.QUESTION}, start + reminder.RETRY_EVERY, sent.append))
        self.assertEqual(1, len(sent))

    def test_mail_names_the_phone_and_hides_the_goal_of_a_login_or_payment(self):
        text = reminder.compose(self.QUESTION)
        self.assertEqual("【手机自动点击器】2 号手机在等你确认", text.splitlines()[0])
        for part in ("下一步会发布内容", "任务：发一篇笔记", reminder.SITE_URL):
            self.assertIn(part, text)
        long_goal = reminder.compose({**self.QUESTION, "goal": "第一行\n" + "字" * 300})
        self.assertIn("任务：第一行 字", long_goal)
        self.assertIn("…", long_goal)
        for effect in ("authentication", "financial_transaction"):
            private = reminder.compose({**self.QUESTION, "effects": [effect], "goal": "用密码 abc123 登录"})
            self.assertNotIn("abc123", private)


class FakeServer:
    def __init__(self, backups: Path):
        self.backups, self.written = backups, None

    def run(self, command, stdin=None):
        if stdin is not None:
            self.written = json.loads(stdin)
            return ""
        lines = []
        for folder in sorted(self.backups.glob("production-*")):
            if (folder / "manifest.json").is_file():
                lines += [f"{folder.name}/{f.name} {f.stat().st_size}" for f in sorted(folder.iterdir())]
        return "\n".join(lines) + "\n"

    def copy_dir(self, remote_dir, local_dir):
        shutil.copytree(self.backups / Path(remote_dir).name, local_dir)


class BackupPullTests(unittest.TestCase):
    def test_pulls_checks_and_reports_the_newest_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = make_state(root / "state")
            first = backup_set(state, root / "backups", now=datetime(2026, 12, 1, tzinfo=timezone.utc))
            newest = backup_set(state, root / "backups", now=datetime(2026, 12, 2, tzinfo=timezone.utc))
            (root / "backups" / "production-20261203T000000000000Z").mkdir()  # partial, no manifest
            server = FakeServer(root / "backups")
            result = pull_backups.pull(server, root / "pc", keep=1)
            name = Path(newest["backup_set"]).name
            self.assertEqual(name, result["set"])
            self.assertEqual(name, server.written["set"])
            self.assertTrue((root / "pc" / name / "verify.json").is_file())
            self.assertEqual({db: "ok" for db in DATABASES}, server.written["integrity"])
            self.assertNotEqual(Path(first["backup_set"]).name, name)
            again = pull_backups.pull(server, root / "pc", keep=1)
            self.assertEqual([name], again["local_copies"])

    def test_size_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            made = Path(backup_set(make_state(root / "state"), root / "backups")["backup_set"])
            sizes = {f.name: f.stat().st_size for f in made.iterdir()}
            sizes["runtime.sqlite3"] += 1
            with self.assertRaises(pull_backups.PullError):
                pull_backups.verify_copy(made, sizes)


class ReleaseToolTests(unittest.TestCase):
    @unittest.skipUnless((REPO / ".git").exists(), "needs a git checkout (a deployed release has none)")
    def test_bundle_holds_poc_ops_and_the_revision_only(self):
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = release.build(sha, release.release_name(sha), Path(tmp))
            with tarfile.open(bundle) as archive:
                names = archive.getnames()
                self.assertEqual(sha, archive.extractfile("REVISION").read().decode().strip())
            self.assertEqual({"poc", "ops", "trial.json", "REVISION"}, {n.split("/")[0] for n in names})
            self.assertIn("ops/server/release_switch.sh", names)
            root = release.install_connector_release(bundle, sha, Path(tmp) / "releases")
            self.assertEqual(sha, (root / "REVISION").read_text(encoding="ascii").strip())
            self.assertTrue((root / "poc" / "agent").is_dir())
            self.assertFalse((root / "ops").exists())
            self.assertTrue((root / "trial.json").is_file())

    def test_launcher_follows_the_release_and_keeps_the_old_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, connector = Path(tmp) / "release", Path(tmp) / "connector"
            (root / "poc" / "scripts").mkdir(parents=True)
            connector.mkdir()
            (root / "poc" / "scripts" / release.LAUNCHER).write_bytes(b"new launcher")
            self.assertIsNone(release.install_launcher(root, "first", connector))
            self.assertEqual(b"new launcher", (connector / release.LAUNCHER).read_bytes())
            self.assertIsNone(release.install_launcher(root, "same", connector))  # unchanged: no backup
            (root / "poc" / "scripts" / release.LAUNCHER).write_bytes(b"newer launcher")
            backup = release.install_launcher(root, "second", connector)
            self.assertEqual(b"new launcher", backup.read_bytes())
            self.assertEqual(b"newer launcher", (connector / release.LAUNCHER).read_bytes())

    def test_release_name_and_log_parsing(self):
        name = release.release_name("0123456789abcdef" * 2 + "01234567", datetime(2026, 12, 18))
        self.assertEqual("20261218-0123456789ab", name)
        self.assertTrue(release.NAME.match(name))
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "connector.log"
            log.write_text("2026-12-18 10:00:00,1 INFO old\n2026-12-18 10:05:00,1 INFO connector_started revision=x\n", encoding="utf-8")
            self.assertEqual(1, len(release.log_lines_since(log, datetime(2026, 12, 18, 10, 1))))

    def test_server_scripts_keep_lf_and_parse(self):
        # On Windows runners `bash` may be the WSL launcher without a distro, so only Linux parses.
        parse = sys.platform != "win32" and shutil.which("bash")
        for script in ("ops/server/release_switch.sh", "ops/server/phone-agent-backup"):
            with self.subTest(script=script):
                text = (REPO / script).read_bytes()
                self.assertNotIn(b"\r\n", text, "server scripts must keep LF line endings")
                if parse:
                    self.assertEqual(0, subprocess.run(["bash", "-n"], input=text, capture_output=True).returncode)


if __name__ == "__main__":
    unittest.main()
