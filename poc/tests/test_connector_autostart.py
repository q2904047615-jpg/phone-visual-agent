"""Offline launch failures must not import hardware or disclose credentials."""
import importlib.util
import json
import logging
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

    def test_start_waits_for_the_network_after_boot(self):
        down = subprocess.CompletedProcess([], 255, '', 'private stderr')
        slow = subprocess.TimeoutExpired('ssh', 25, output='sentinel-secret')
        up = subprocess.CompletedProcess([], 0, json.dumps({'secret': 'sentinel-secret', 'release': '/release/approved'}), '')
        with patch.object(launcher.subprocess, 'run', side_effect=[down, slow] + [down] * 5 + [up]), \
                patch.object(launcher.time, 'sleep') as sleep, \
                self.assertLogs('connector-wait-test', 'INFO') as logs:
            secret = launcher.wait_for_credential(self.config(), logging.getLogger('connector-wait-test'))
        self.assertEqual('sentinel-secret', secret)
        self.assertEqual([2, 4, 8, 16, 32, 60, 60], [call.args[0] for call in sleep.call_args_list])
        # One line when it starts waiting and one when it gets through. Never ERROR: ops/release.py reads that as a failed start.
        self.assertEqual(['WARNING:connector-wait-test:credential_loading_failed retrying',
                          'INFO:connector-wait-test:credential_loaded'], logs.output)

    def test_wrong_release_or_empty_credential_is_not_retried(self):
        for payload in ({'secret': 'sentinel-secret', 'release': '/release/new'}, {'secret': '', 'release': '/release/approved'}):
            answer = subprocess.CompletedProcess([], 0, json.dumps(payload), '')
            with self.subTest(payload=payload), patch.object(launcher.subprocess, 'run', return_value=answer) as run, \
                    patch.object(launcher.time, 'sleep') as sleep:
                with self.assertRaises(launcher.StartupError):
                    launcher.wait_for_credential(self.config(), None)
                run.assert_called_once()
                sleep.assert_not_called()

    def test_bad_local_release_stops_before_loading_credential(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'REVISION').write_text('other')
            with patch.object(launcher,'load_credential') as load:
                with self.assertRaisesRegex(launcher.StartupError,'local_release_mismatch'):
                    launcher.run({'release_root':directory,'revision':'expected'},None)
                load.assert_not_called()

    def test_phone_list_defaults_to_the_single_device(self):
        self.assertEqual(['device-local-01'], launcher.device_ids({'device_id': 'device-local-01'}))
        self.assertEqual(['device-local-01', 'device-local-02'],
                         launcher.device_ids({'device_id': 'x', 'device_ids': ['device-local-01', ' device-local-02 ']}))
        for bad in ({}, {'device_ids': 'device-local-01'}, {'device_ids': ['device-local-01', '']}):
            with self.subTest(bad=bad), self.assertRaisesRegex(launcher.StartupError, '^device_ids_invalid$'):
                launcher.device_ids(bad)

    def test_local_files_must_exist_and_be_absolute(self):
        with tempfile.TemporaryDirectory() as directory:
            present = Path(directory, 'device_registry.json')
            present.write_text('{}')
            self.assertEqual(present, launcher.local_file({'device_registry': str(present)}, 'device_registry'))
            self.assertIsNone(launcher.local_file({}, 'device_registry'))
            for value in (str(Path(directory, 'missing.json')), 'relative.json'):
                with self.subTest(value=value), self.assertRaisesRegex(launcher.StartupError, '^device_registry_missing$'):
                    launcher.local_file({'device_registry': value}, 'device_registry')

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
