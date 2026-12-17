"""One-time maintenance: shrink a connector command store that grew before pruning existed.

Run it with the API and executor stopped. It prunes with the same rules as the
live store (tombstones included), proves the machine position a restart would
restore is unchanged, and with ``--vacuum`` compacts the file once the
filesystem has room for the compacted copy. Exit status 1 means a check failed.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

# Support `python poc/evals/prune_connector_store.py` from the repository root.
PROJECT_ROOT = Path(__file__).parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.infrastructure.remote_connector import (  # noqa: E402
    PRUNABLE_STATUSES, ConnectorCommandStore, KEEP_RECENT_COMMANDS,
)

VACUUM_MARGIN_BYTES = 256 * 1024 * 1024


def _positions(store: ConnectorCommandStore) -> dict[str, object]:
    """Every row a restart would read for its machine position, plus what it restores."""
    with store.connect() as db:
        rowids = store._latest_position_rowids(db)
        rows = [db.execute("SELECT rowid,connector_id,device_id,created_at,status,args_json,result_json "
                           "FROM connector_commands_v2 WHERE rowid=?", (rowid,)).fetchone() for rowid in rowids]
    return {f"{row[1]}/{row[2]}": {
        "row": list(row),
        "restores": store.last_confirmed_machine_position(connector_id=row[1], device_id=row[2]),
    } for row in rows}


def _counts(path: Path) -> dict[str, int]:
    with closing(sqlite3.connect(path)) as db:
        return {
            "commands": db.execute("SELECT count(*) FROM connector_commands_v2").fetchone()[0],
            "tombstones": db.execute("SELECT count(*) FROM connector_command_tombstones").fetchone()[0],
            "page_count": db.execute("PRAGMA page_count").fetchone()[0],
            "freelist_count": db.execute("PRAGMA freelist_count").fetchone()[0],
            "page_size": db.execute("PRAGMA page_size").fetchone()[0],
        }


def _vacuum_room(path: Path, counts: dict[str, int]) -> tuple[int, int]:
    """Bytes VACUUM needs (a temporary copy plus its journal) and the least free space it may use."""
    live_bytes = (counts["page_count"] - counts["freelist_count"]) * counts["page_size"]
    places = {path.parent, Path(tempfile.gettempdir())}
    if Path("/var/tmp").is_dir():
        places.add(Path("/var/tmp"))
    return 2 * live_bytes + VACUUM_MARGIN_BYTES, min(shutil.disk_usage(place).free for place in places)


def run(path: Path, *, keep_recent: int = KEEP_RECENT_COMMANDS, vacuum: bool = False,
        dry_run: bool = False) -> dict[str, object]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    store = ConnectorCommandStore(path, keys={})
    report: dict[str, object] = {"database": str(path), "bytes_before": path.stat().st_size,
                                 "keep_recent": keep_recent}
    before = _positions(store)
    report["counts_before"] = _counts(path)
    if dry_run:
        with store.connect() as db:
            top = db.execute("SELECT max(rowid) FROM connector_commands_v2").fetchone()[0] or 0
            keep = store._latest_position_rowids(db)
            candidates = db.execute("SELECT rowid FROM connector_commands_v2 WHERE rowid<=? AND status IN (?,?,?)",
                                    (top - keep_recent, *PRUNABLE_STATUSES)).fetchall()
        report["would_remove"] = len({row[0] for row in candidates} - set(keep))
        report["status"] = "dry_run"
        return report
    # Freed pages are overwritten only when they will not be compacted away afterwards.
    report["removed"] = store.prune(keep_recent=keep_recent, secure_delete=None if not vacuum else False)
    after = _positions(store)
    report["positions_unchanged"] = before == after
    report["restored_positions"] = {key: value["restores"] for key, value in after.items()}
    if vacuum:
        counts = _counts(path)
        needed, free = _vacuum_room(path, counts)
        report["vacuum_needed_bytes"], report["vacuum_free_bytes"] = needed, free
        if free < needed:
            report["vacuum"] = "skipped_no_room"
        else:
            with closing(sqlite3.connect(path, isolation_level=None)) as db:
                db.execute("VACUUM")
            report["vacuum"] = "done"
    with closing(sqlite3.connect(path)) as db:
        report["integrity"] = db.execute("PRAGMA integrity_check").fetchone()[0]
    report["positions_unchanged"] = report["positions_unchanged"] and _positions(store) == before
    report["counts_after"] = _counts(path)
    report["bytes_after"] = path.stat().st_size
    ok = report["integrity"] == "ok" and report["positions_unchanged"] and report.get("vacuum") != "skipped_no_room"
    report["status"] = "passed" if ok else "failed"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True, help="connector.sqlite3 to prune")
    parser.add_argument("--keep-recent", type=int, default=KEEP_RECENT_COMMANDS)
    parser.add_argument("--vacuum", action="store_true", help="compact the file after pruning")
    parser.add_argument("--dry-run", action="store_true", help="only count what would be removed")
    args = parser.parse_args(argv)
    report = run(args.db, keep_recent=args.keep_recent, vacuum=args.vacuum, dry_run=args.dry_run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] in {"passed", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
