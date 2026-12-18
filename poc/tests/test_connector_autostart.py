"""Offline launch failures must not import hardware or disclose credentials."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('connector_start', Path(__file__).resolve().parents[1] / 'scripts/windows_connector_start.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ConnectorAutostartTests(unittest.TestCase):
    def config(self):
        return dict(ssh_executable='ssh', ssh_key='test-key', ssh_host='test-host', server_release='/release/approved')

    def test_matching_release_loads_secret_without_command_line_secret(self):
        result = subprocess.CompletedProcess([], 0, json.dumps({'secret':'sentinel-secret', 'release':'/release/approved'}), '')
        with patch.object(launcher.subprocess, 'run', return_value=result) as run:
            self.assertEqual(launcher.load_credential(self.config()), 'sentinel-secret')
        args = run.call_args.args[0]
        self.assertNotIn('sentinel-secret', str(args))
        self.assertIn('BatchMode=yes', args)

    def test_other_release_and_missing_credential_rejected(self):
        for payload in ({'secret':'sentinel-secret','release':'/release/new'}, {'secret':'','release':'/release/approved'}):
            with self.subTest(payload=payload), patch.object(launcher.subprocess,'run',return_value=subprocess.CompletedProcess([],0,json.dumps(payload),'')):
                with self.assertRaises(launcher.StartupError): launcher.load_credential(self.config())

    def test_ssh_failure_does_not_expose_output(self):
        with patch.object(launcher.subprocess,'run',return_value=subprocess.CompletedProcess([],255,'sentinel-secret','private stderr')):
            with self.assertRaisesRegex(launcher.StartupError,'^credential_loading_failed$'):
                launcher.load_credential(self.config())

    def test_bad_local_release_stops_before_loading_credential(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'REVISION').write_text('other')
            with patch.object(launcher,'load_credential') as load:
                with self.assertRaisesRegex(launcher.StartupError,'local_release_mismatch'):
                    launcher.run({'release_root':directory,'revision':'expected'},None)
                load.assert_not_called()

    def test_failure_log_is_redacted_and_exit_is_retryable(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory,'config.json'); log = Path(directory,'connector.log')
            config.write_text(json.dumps({'log':str(log)}))
            with patch.object(launcher,'run',side_effect=RuntimeError('sentinel-secret')):
                self.assertEqual(launcher.main(['--config',str(config)]),1)
            text=log.read_text()
            self.assertIn('RuntimeError',text)
            self.assertNotIn('sentinel-secret',text)


if __name__ == '__main__': unittest.main()
