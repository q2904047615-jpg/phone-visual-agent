"""Interactive Windows connector launcher, started once by Task Scheduler at logon.

Uses an immutable release matching the server, the existing device lease/journal,
and SSH to load the credential into memory. Never starts the seller application.
Waits by itself for the server: Task Scheduler does not restart it when it exits.
"""
from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import subprocess
import sys
import time


class StartupError(RuntimeError):
    pass


class ServerUnavailable(StartupError):
    """The server did not answer, for example because Windows just started and is not online yet."""


REMOTE_CONFIG = """from pathlib import Path; import json; values=dict(line.split('=',1) for line in Path('/etc/phone-agent/phone-agent-owner.env').read_text().splitlines() if '=' in line and not line.startswith('#')); print(json.dumps({'release':str(Path('/opt/phone-agent/current').resolve()),'secret':values['PHONE_AGENT_CONNECTOR_SECRET']}))"""


def load_credential(config):
    try:
        result = subprocess.run(
            [config['ssh_executable'], '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
             '-i', config['ssh_key'], config['ssh_host'],
             'sudo /opt/phone-agent/venv/bin/python -c "' + REMOTE_CONFIG + '"'],
            capture_output=True, text=True, timeout=25,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except subprocess.TimeoutExpired:
        raise ServerUnavailable('credential_loading_failed') from None
    if result.returncode:
        raise ServerUnavailable('credential_loading_failed')
    try:
        payload = json.loads(result.stdout)
    except (ValueError, TypeError):
        raise StartupError('credential_response_invalid') from None
    if not isinstance(payload, dict) or payload.get('release') != config['server_release']:
        raise StartupError('server_release_mismatch')
    if not isinstance(payload.get('secret'), str) or not payload['secret'].strip():
        raise StartupError('credential_missing')
    return payload['secret'].strip()


def wait_for_credential(config, logger):
    """Retry until the server answers; a wrong release or an empty credential still stops at once."""
    delay, waiting = 2, False
    while True:
        try:
            secret = load_credential(config)
        except ServerUnavailable as exc:
            if not waiting:
                logger.warning('%s retrying', exc)
            waiting = True
            time.sleep(delay)
            delay = min(60, delay * 2)
            continue
        if waiting:
            logger.info('credential_loaded')
        return secret


def release_path(config):
    root = Path(config['release_root'])
    if (root / 'REVISION').read_text(encoding='ascii').strip() != config['revision']:
        raise StartupError('local_release_mismatch')
    return root / 'poc'


def device_ids(config):
    """Phones this connector serves: ``device_ids`` (several phones on one arm) or the single ``device_id``."""
    values = config.get('device_ids') or [config.get('device_id')]
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise StartupError('device_ids_invalid')
    return [v.strip() for v in values]


def local_file(config, key):
    """Optional per-PC file kept outside the release (serials, calibrations): never in the public repo."""
    value = config.get(key)
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise StartupError(key + '_missing')
    return path


def run(config, logger):
    poc = release_path(config)
    devices = device_ids(config)
    registry = local_file(config, 'device_registry') or poc / 'device_registry.json'
    text_registry = local_file(config, 'adb_keyboard_registry')
    app_registry = local_file(config, 'app_package_registry')
    secret = wait_for_credential(config, logger)
    # Only the pinned release is added, not the development checkout.
    sys.path.insert(0, str(poc))
    import httpx
    from agent.infrastructure.remote_connector_worker import DeviceConnector

    with DeviceConnector(base_url=config['base_url'], connector_id=config['connector_id'],
                         secret=secret, device_ids=devices, registry_path=registry,
                         text_registry_path=text_registry, app_registry_path=app_registry,
                         journal_path=Path(config['journal'])) as worker:
        logger.info('connector_started revision=%s devices=%s', config['revision'], ','.join(devices))
        delay = .25
        disconnected = False
        while True:
            try:
                worker.run_once()
                if disconnected:
                    logger.info('transport_reconnected')
                disconnected = False
                delay = .25
            except httpx.TransportError:
                if not disconnected:
                    logger.warning('transport_unavailable')
                disconnected = True
                delay = min(15, max(1, delay * 2))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise StartupError('connector_http_' + str(exc.response.status_code)) from None
                delay = min(15, max(1, delay * 2))
            time.sleep(delay)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(argv)
    logger = logging.getLogger('windows_connector')
    logger.setLevel(logging.INFO)
    try:
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        log_path = Path(config['log'])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_path, maxBytes=262144, backupCount=3, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        try:
            run(config, logger)
            return 0
        except StartupError as exc:
            # These are fixed codes; never log SSH stdout/stderr, signatures or bodies.
            logger.error('%s', exc)
            return 1
        except Exception as exc:
            logger.error('connector_failed type=%s', type(exc).__name__)
            return 1
        finally:
            logger.removeHandler(handler)
            handler.close()
    except Exception:
        return 1


if __name__ == '__main__':
    sys.exit(main())
