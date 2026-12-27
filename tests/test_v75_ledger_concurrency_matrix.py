"""Strengthened WAL Event Ledger concurrency, crash-recovery & symlink-rejection matrix."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from amde_v75.ledger import (
    IdempotencyConflictError,
    TamperDetectedError,
    WalEventLedger,
    _cross_process_anchor_lock,
)


def _proc_init_and_append(db_path: str, proc_id: int, count: int) -> None:
    with WalEventLedger(db_path) as led:
        for i in range(count):
            led.append(f"p{proc_id}-e{i}", "STRESS", {"p": proc_id, "i": i}, actor=f"proc-{proc_id}")


def test_concurrent_first_time_init_threads_and_processes(tmp_path: Path) -> None:
    db = tmp_path / "fresh_wal.sqlite3"

    # Simultaneous first-time WAL init across 8 threads
    def _t_worker(tid: int) -> None:
        with WalEventLedger(db) as led:
            for i in range(25):
                led.append(f"t{tid}-e{i}", "INIT_T", {"t": tid, "i": i}, actor=f"thr-{tid}")

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_t_worker, range(8)))

    # Simultaneous multi-process open + append across 4 OS processes on a second fresh DB
    db_proc = tmp_path / "fresh_proc.sqlite3"
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from amde_v75.ledger import WalEventLedger; "
                    f"led=WalEventLedger({str(db_proc)!r}); "
                    "[led.append(f'p{sys.argv[1]}-{i}','P',{'i':i},actor='p') for i in range(25)]; "
                    "ok,seq,msg=led.verify_chain_streaming(); assert ok, msg; led.close()"
                ),
                str(pid),
            ],
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        )
        for pid in range(4)
    ]
    for p in procs:
        assert p.wait(timeout=30) == 0

    with WalEventLedger(db) as led:
        ok, seq, msg = led.verify_chain_streaming()
        assert ok and seq == 200, msg
    with WalEventLedger(db_proc) as led:
        ok, seq, msg = led.verify_chain_streaming()
        assert ok and seq == 100, msg


def test_sigkill_crash_while_holding_anchor_lock_recovers(tmp_path: Path) -> None:
    db = tmp_path / "crash.sqlite3"
    with WalEventLedger(db) as led:
        led.append("before", "EVT", {"ok": True}, actor="init")
        anchor = led.anchor_path

    ready_file = tmp_path / "locked.flag"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, time\nfrom amde_v75.ledger import _cross_process_anchor_lock\n"
                f"p = pathlib.Path({str(anchor)!r})\n"
                "with _cross_process_anchor_lock(p):\n"
                f"    pathlib.Path({str(ready_file)!r}).write_text('1')\n"
                "    time.sleep(60)\n"
            ),
        ],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.is_file(), "holder failed to acquire lock"

        # Confirm timeout triggers cleanly while holder is alive
        with pytest.raises(TimeoutError):
            with _cross_process_anchor_lock(anchor, timeout_s=0.15):
                pass

        # Force-kill holder mid-lock (SIGKILL on POSIX, TerminateProcess on Windows); OS releases lock.
        holder.kill()
        holder.wait(timeout=5)
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5)

    # Next opener recovers cleanly without stale lock deadlock
    with WalEventLedger(db) as led:
        led.append("after", "EVT", {"recovered": True}, actor="next")
        ok, seq, msg = led.verify_chain_streaming()
        assert ok and seq == 2, msg


def test_thread_exception_releases_lock_and_repeated_open_close(tmp_path: Path) -> None:
    db = tmp_path / "exc.sqlite3"
    with WalEventLedger(db) as led:
        with pytest.raises(RuntimeError, match="boom"):
            with _cross_process_anchor_lock(led.anchor_path):
                raise RuntimeError("boom")
        led.append("e0", "A", {"x": 1}, actor="a")
        with pytest.raises(IdempotencyConflictError):
            led.append("e0", "A", {"x": 1}, actor="different-actor")

    # Repeated open/close + multiple instances sharing one DB
    for i in range(1, 21):
        with WalEventLedger(db) as l1, WalEventLedger(db) as l2:
            l1.append(f"e{i}", "A", {"i": i}, actor="a")
            ok, seq, msg = l2.verify_chain_streaming()
            assert ok and seq == i + 1, msg


def test_corrupt_anchors_and_symlinks_rejected(tmp_path: Path) -> None:
    db = tmp_path / "sec.sqlite3"
    with WalEventLedger(db) as led:
        led.append("s0", "A", {"v": 1}, actor="a")
        anc = led.anchor_path
        for bad in ("{bad", "[]", '{"head_seq": true, "head_sha256": "0"}', '{"head_seq": 1.9, "head_sha256": "0"}'):
            anc.write_text(bad, encoding="utf-8")
            ok, _, _ = led.verify_chain_streaming()
            assert not ok

    # Symlinked DB, anchor, lock, -wal, -shm must all be rejected with TamperDetectedError
    target = tmp_path / "target"
    target.write_text("x", encoding="utf-8")
    for name in ("sym_db.sqlite3", "sym_anc.anchor.json", "sym_lk.anchor.json.lock", "sym_w.sqlite3-wal", "sym_s.sqlite3-shm"):
        d = tmp_path / f"sub_{name}"
        d.mkdir()
        db_p = d / "ledger.sqlite3"
        sym_path = (
            db_p
            if "db" in name
            else (
                d / "ledger.anchor.json"
                if "anc" in name
                else (
                    d / "ledger.anchor.json.lock"
                    if "lk" in name
                    else (d / "ledger.sqlite3-wal" if "-wal" in name else d / "ledger.sqlite3-shm")
                )
            )
        )
        try:
            sym_path.symlink_to(target)
        except OSError:
            pytest.skip("OS policy forbids unprivileged symlink creation")
        with pytest.raises(TamperDetectedError):
            WalEventLedger(db_p)


def test_windows_msvcrt_lock_acquired_before_zero_byte_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard: lock byte 0 before initializing an empty lock file to avoid Win32 Errno 13."""
    import types
    import amde_v75.ledger as ledger_mod

    anchor = tmp_path / "win_race.anchor.json"
    lock_path = anchor.with_suffix(anchor.suffix + ".lock")
    events: list[str] = []

    class _FakeMsvcrt:
        LK_NBLCK = 1
        LK_UNLCK = 2

        @staticmethod
        def locking(fd: int, mode: int, nbytes: int) -> None:
            assert nbytes == 1
            if mode == _FakeMsvcrt.LK_NBLCK:
                # Confirm lock file is still 0 bytes when acquiring byte 0 lock (no pre-lock write/flush).
                events.append(f"lock_size={os.fstat(fd).st_size}")
                if events.count("busy") == 0:
                    events.append("busy")
                    raise PermissionError(13, "Permission denied")
            elif mode == _FakeMsvcrt.LK_UNLCK:
                events.append(f"unlock_size={os.fstat(fd).st_size}")

    monkeypatch.setattr(ledger_mod, "_fcntl", None)
    monkeypatch.setattr(ledger_mod, "_msvcrt", _FakeMsvcrt)
    monkeypatch.setattr(ledger_mod, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None))

    with _cross_process_anchor_lock(anchor, timeout_s=2.0):
        events.append(f"inside_size={lock_path.stat().st_size}")

    assert events == ["lock_size=0", "busy", "lock_size=0", "inside_size=1", "unlock_size=1"]
