"""Regression tests for the ``audit_holds`` file sink feature.

The tests reuse the repository conventions: ``tmp_path`` file sinks,
``format="{message}"`` for exact byte comparisons, ``enqueue=True`` to exercise
the same writer queue used by log messages, and subprocesses to validate
persistence across a process restart and the single-process exclusivity.
"""
import os
import pathlib
import subprocess
import sys
import threading
import time

import pytest

import loguru
from loguru import logger

REPO_ROOT = str(pathlib.Path(loguru.__file__).resolve().parent.parent)

# Worker scripts run in a fresh interpreter. Configuration is passed through
# environment variables to avoid quoting issues.
_RESTART_WORKER = r"""
import os
import sys

sys.path.insert(0, os.environ["AUDIT_REPO_ROOT"])

from loguru import logger  # noqa: E402

path = os.environ["AUDIT_PATH"]
token = os.environ["AUDIT_TOKEN"]
kwargs = {"format": "{message}", "audit_holds": True}
if os.environ.get("AUDIT_COMPRESSION"):
    kwargs["compression"] = os.environ["AUDIT_COMPRESSION"]
if os.environ.get("AUDIT_RETENTION"):
    kwargs["retention"] = int(os.environ["AUDIT_RETENTION"])

handler_id = logger.add(path, **kwargs)
logger.info("child-before")
assert logger.audit_hold(handler_id, token) is True
logger.info("child-after")
logger.remove(handler_id)
"""

_HOLDER_WORKER = r"""
import os
import sys
import time

sys.path.insert(0, os.environ["AUDIT_REPO_ROOT"])

from loguru import logger  # noqa: E402

path = os.environ["AUDIT_PATH"]
token = os.environ["AUDIT_TOKEN"]
ready_file = os.environ["AUDIT_READY_FILE"]
release_file = os.environ["AUDIT_RELEASE_FILE"]

handler_id = logger.add(path, format="{message}", audit_holds=True)
logger.info("holder-line")
assert logger.audit_hold(handler_id, token) is True

with open(ready_file, "w") as handle:
    handle.write("ready")

deadline = time.time() + 20
while time.time() < deadline and not os.path.exists(release_file):
    time.sleep(0.05)

logger.remove(handler_id)
"""


def _worker_env(**overrides):
    env = os.environ.copy()
    env["AUDIT_REPO_ROOT"] = REPO_ROOT
    env.update(overrides)
    return env


def _wait_for_file(path, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for file: %s" % path)


# ---------------------------------------------------------------------------
# Basic hold / read semantics
# ---------------------------------------------------------------------------


def test_audit_hold_read_exact_raw_bytes(tmp_path):
    path = tmp_path / "audit.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)

    logger.info("before")
    assert logger.audit_hold(handler_id, "token") is True

    snapshot = logger.audit_read(handler_id, "token")
    assert snapshot == b"before\n"
    # The snapshot is the exact raw content of the active file at that moment.
    assert snapshot == path.read_bytes()

    logger.info("after")
    assert path.read_bytes() == b"before\nafter\n"
    # Later writes must never be included in the preserved bytes.
    assert logger.audit_read(handler_id, "token") == b"before\n"

    logger.remove(handler_id)


def test_audit_hold_preserves_utf8_raw_bytes(tmp_path):
    path = tmp_path / "audit-utf8.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, encoding="utf-8")

    logger.info("安全事件 🚀")
    assert logger.audit_hold(handler_id, "unicode") is True

    expected = "安全事件 🚀\n".encode("utf-8")
    assert logger.audit_read(handler_id, "unicode") == expected
    assert path.read_bytes() == expected

    logger.remove(handler_id)


def test_audit_hold_empty_file_preserves_empty_bytes(tmp_path):
    path = tmp_path / "empty.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)
    assert path.exists()  # delay defaults to False: the file is created upfront

    assert logger.audit_hold(handler_id, "empty") is True
    assert logger.audit_read(handler_id, "empty") == b""

    logger.info("later record")
    assert logger.audit_read(handler_id, "empty") == b""

    logger.remove(handler_id)


def test_audit_hold_missing_file_with_delay_preserves_empty_bytes(tmp_path):
    path = tmp_path / "delayed.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, delay=True)
    assert not path.exists()

    assert logger.audit_hold(handler_id, "delayed") is True
    assert logger.audit_read(handler_id, "delayed") == b""

    logger.info("written after the hold point")
    assert path.read_bytes() == b"written after the hold point\n"
    assert logger.audit_read(handler_id, "delayed") == b""

    logger.remove(handler_id)


def test_audit_hold_same_token_retry_returns_false_and_keeps_content(tmp_path):
    path = tmp_path / "retry.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)

    logger.info("first")
    assert logger.audit_hold(handler_id, "same") is True

    logger.info("second")
    # Retrying the same path/token must not overwrite the earlier snapshot.
    assert logger.audit_hold(handler_id, "same") is False
    assert logger.audit_read(handler_id, "same") == b"first\n"

    logger.remove(handler_id)


def test_audit_hold_different_tokens_are_independent(tmp_path):
    path = tmp_path / "tokens.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)

    logger.info("a")
    assert logger.audit_hold(handler_id, "t1") is True
    logger.info("b")
    assert logger.audit_hold(handler_id, "t2") is True
    logger.info("c")

    assert logger.audit_read(handler_id, "t1") == b"a\n"
    assert logger.audit_read(handler_id, "t2") == b"a\nb\n"

    logger.remove(handler_id)


def test_concurrent_holds_with_same_token_single_winner(tmp_path):
    path = tmp_path / "threads.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)
    logger.info("shared")

    results = []
    errors = []

    def worker():
        try:
            results.append(logger.audit_hold(handler_id, "shared-token"))
        except Exception as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert sorted(results) == [False] * 7 + [True]
    assert logger.audit_read(handler_id, "shared-token") == b"shared\n"

    logger.remove(handler_id)


# ---------------------------------------------------------------------------
# Release semantics
# ---------------------------------------------------------------------------


def test_audit_release_lifecycle_and_token_isolation(tmp_path):
    path = tmp_path / "release.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)

    logger.info("a")
    assert logger.audit_hold(handler_id, "t1") is True
    logger.info("b")
    assert logger.audit_hold(handler_id, "t2") is True

    assert logger.audit_release(handler_id, "t1") is True
    # Releasing an already released (or never existing) hold returns False.
    assert logger.audit_release(handler_id, "t1") is False
    assert logger.audit_release(handler_id, "never-held") is False

    # Only t1's data is gone; the other token remains readable.
    with pytest.raises(KeyError):
        logger.audit_read(handler_id, "t1")
    assert logger.audit_read(handler_id, "t2") == b"a\nb\n"

    # A released token can never be used to create a new hold.
    with pytest.raises(ValueError):
        logger.audit_hold(handler_id, "t1")

    assert logger.audit_release(handler_id, "t2") is True
    with pytest.raises(KeyError):
        logger.audit_read(handler_id, "t2")

    logger.remove(handler_id)


def test_audit_release_disk_error_keeps_original_entry(tmp_path, monkeypatch):
    path = tmp_path / "release-error.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)
    logger.info("data")
    assert logger.audit_hold(handler_id, "t") is True
    expected = logger.audit_read(handler_id, "t")

    def fail_rename(*args, **kwargs):
        raise OSError("simulated rename failure")

    monkeypatch.setattr("loguru._audit.os.rename", fail_rename)
    with pytest.raises(OSError, match="simulated rename failure"):
        logger.audit_release(handler_id, "t")
    monkeypatch.undo()

    # The failed release left the active entry untouched.
    assert logger.audit_read(handler_id, "t") == expected
    assert logger.audit_release(handler_id, "t") is True
    with pytest.raises(KeyError):
        logger.audit_read(handler_id, "t")

    logger.remove(handler_id)


# ---------------------------------------------------------------------------
# Validation and error mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["audit_hold", "audit_read", "audit_release"])
@pytest.mark.parametrize("token", ["", None, 0, 123, b"token", ["a"], {"a": 1}])
def test_invalid_token_raises_value_error(tmp_path, method, token):
    handler_id = logger.add(tmp_path / "token.log", audit_holds=True)

    with pytest.raises(ValueError):
        getattr(logger, method)(handler_id, token)

    logger.remove(handler_id)


@pytest.mark.parametrize("method", ["audit_hold", "audit_read", "audit_release"])
def test_unknown_handler_id_raises_key_error(tmp_path, method):
    logger.add(tmp_path / "known.log", audit_holds=True)

    with pytest.raises(KeyError):
        getattr(logger, method)(99999, "token")


@pytest.mark.parametrize("method", ["audit_hold", "audit_read", "audit_release"])
def test_handler_without_audit_holds_raises_key_error(tmp_path, method):
    file_handler = logger.add(tmp_path / "plain.log", format="{message}")
    callable_handler = logger.add(lambda message: None)

    with pytest.raises(KeyError):
        getattr(logger, method)(file_handler, "token")
    with pytest.raises(KeyError):
        getattr(logger, method)(callable_handler, "token")


def test_audit_holds_requires_file_path_sink():
    with pytest.raises(ValueError):
        logger.add(sys.stderr, audit_holds=True)

    with pytest.raises(ValueError):
        logger.add(lambda message: None, audit_holds=True)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "w"},
        {"mode": "x"},
        {"mode": "r"},
        {"mode": "a+"},
        {"watch": True},
        {"watch": 1},
        {"compression": "bz2"},
        {"compression": "zip"},
        {"compression": "xz"},
        {"compression": "tar.gz"},
        {"compression": lambda path: None},
        {"retention": -1},
        {"retention": -42},
        {"retention": 1.5},
        {"retention": "1 day"},
        {"retention": lambda logs: None},
    ],
)
def test_invalid_audit_configuration_raises_value_error(tmp_path, options):
    with pytest.raises(ValueError):
        logger.add(tmp_path / "bad-config.log", audit_holds=True, **options)

    # No audit store must have been created for a rejected configuration.
    assert not (tmp_path / ".bad-config.log.audit").exists()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mode": "a"},
        {"watch": False},
        {"compression": None},
        {"compression": "gz"},
        {"retention": None},
        {"retention": 0},
        {"retention": 1},
        {"retention": 10},
    ],
)
def test_valid_audit_configuration_is_accepted(tmp_path, options):
    path = tmp_path / "good-config.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, **options)

    logger.info("ok")
    assert logger.audit_hold(handler_id, "token") is True
    assert logger.audit_read(handler_id, "token") == b"ok\n"

    logger.remove(handler_id)


def test_audit_holds_defaults_to_disabled(tmp_path):
    path = tmp_path / "default.log"
    handler_id = logger.add(path, format="{message}")

    logger.info("plain")
    logger.remove(handler_id)

    assert path.read_bytes() == b"plain\n"
    assert not (tmp_path / ".default.log.audit").exists()


def test_failed_audit_add_does_not_leak_exclusive_lock(tmp_path):
    path = tmp_path / "failed-add.log"

    # An unrelated invalid parameter fails after audit validation ...
    with pytest.raises(ValueError):
        logger.add(path, audit_holds=True, level="NOT_A_REAL_LEVEL")

    # ... and must not leave the exclusive lock (or store state) behind: a
    # subsequent valid audit handler on the same path works immediately.
    handler_id = logger.add(path, format="{message}", audit_holds=True)
    assert logger.audit_hold(handler_id, "after-failure") is True
    assert logger.audit_read(handler_id, "after-failure") == b""
    logger.remove(handler_id)


def test_configure_handlers_supports_audit_holds(tmp_path):
    path = tmp_path / "configured.log"
    handler_ids = logger.configure(
        handlers=[{"sink": path, "format": "{message}", "audit_holds": True}]
    )

    assert len(handler_ids) == 1
    handler_id = handler_ids[0]

    logger.info("configured")
    assert logger.audit_hold(handler_id, "configured-token") is True
    assert logger.audit_read(handler_id, "configured-token") == b"configured\n"

    logger.remove(handler_id)


# ---------------------------------------------------------------------------
# Ordering with the write queue (enqueue=True)
# ---------------------------------------------------------------------------


def test_audit_hold_enqueue_orders_behind_queued_writes(tmp_path):
    path = tmp_path / "queued.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, enqueue=True)

    logger.info("before-1")
    logger.info("before-2")
    # The marker enters the same queue; the snapshot is taken by the writer
    # thread only after the two preceding messages have been written.
    assert logger.audit_hold(handler_id, "queue-token") is True

    logger.info("after-1")
    logger.complete()

    assert logger.audit_read(handler_id, "queue-token") == b"before-1\nbefore-2\n"
    assert path.read_bytes() == b"before-1\nbefore-2\nafter-1\n"

    logger.remove(handler_id)


def test_audit_hold_enqueue_duplicate_and_release(tmp_path):
    path = tmp_path / "queued-lifecycle.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, enqueue=True)

    logger.info("queued line")
    assert logger.audit_hold(handler_id, "q") is True
    assert logger.audit_hold(handler_id, "q") is False
    assert logger.audit_read(handler_id, "q") == b"queued line\n"

    assert logger.audit_release(handler_id, "q") is True
    with pytest.raises(KeyError):
        logger.audit_read(handler_id, "q")
    with pytest.raises(ValueError):
        logger.audit_hold(handler_id, "q")

    logger.remove(handler_id)


def test_audit_hold_enqueue_with_rotation_before_marker(tmp_path):
    path = tmp_path / "queued-rotation.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, enqueue=True, rotation=4)

    # Each message is longer than the 4-byte limit, so every write rotates the
    # previous active file before the next message is written.
    for i in range(6):
        logger.info("message-%d" % i)

    # The marker is queued after the six messages and processed only once all
    # their writes and rotations have completed.
    assert logger.audit_hold(handler_id, "rot-q") is True
    snapshot = logger.audit_read(handler_id, "rot-q")
    # The active file at the marker point contains only the last message.
    assert snapshot == b"message-5\n"

    logger.remove(handler_id)


# ---------------------------------------------------------------------------
# Rotation / gzip / retention must not affect preserved bytes
# ---------------------------------------------------------------------------


def test_audit_read_stable_through_rotation_gzip_and_retention(tmp_path):
    path = tmp_path / "rotating.log"
    handler_id = logger.add(
        path,
        format="{message}",
        audit_holds=True,
        rotation=8,
        compression="gz",
        retention=3,
    )

    for i in range(30):
        logger.info("line-%03d" % i)

    assert logger.audit_hold(handler_id, "durable") is True
    snapshot = logger.audit_read(handler_id, "durable")
    # With an 8-byte limit and 9-byte messages, each write rotates the
    # previous active file, so the active file at the hold point is line-029.
    assert snapshot == b"line-029\n"

    # Keep the application (and the cleanup tasks) running: many more rotations,
    # gzip compressions and retention deletions.
    for i in range(30, 90):
        logger.info("line-%03d" % i)

    assert logger.audit_read(handler_id, "durable") == snapshot

    # Regular archives follow the normal retention rule (at most 3 gz files).
    gz_archives = list(tmp_path.glob("*.log.gz"))
    assert 1 <= len(gz_archives) <= 3

    logger.remove(handler_id)

    # Re-enable the mode on the same path with a brand new handler id: the
    # preserved bytes are still readable and unchanged.
    new_id = logger.add(
        path,
        format="{message}",
        audit_holds=True,
        rotation=8,
        compression="gz",
        retention=3,
    )
    assert logger.audit_read(new_id, "durable") == snapshot
    logger.remove(new_id)

    # The audit store directory survived all glob-based retention cleanup.
    store_snapshots = list((tmp_path / ".rotating.log.audit" / "holds").rglob("snapshot.bin"))
    assert len(store_snapshots) == 1


def test_audit_snapshot_independent_of_later_same_name_rotation(tmp_path):
    path = tmp_path / "same-name.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True, rotation=10)

    logger.info("hold-content")
    assert logger.audit_hold(handler_id, "t") is True
    held = logger.audit_read(handler_id, "t")

    for _ in range(20):
        logger.info("rotate-me-please")

    assert logger.audit_read(handler_id, "t") == held == b"hold-content\n"
    # A rotated archive now exists alongside the active file.
    assert list(tmp_path.glob("same-name.*.log"))
    logger.remove(handler_id)


# ---------------------------------------------------------------------------
# Persistence across handler removal and process restart
# ---------------------------------------------------------------------------


def test_audit_readback_after_remove_and_readd_same_process(tmp_path):
    path = tmp_path / "reopen-inproc.log"
    first_id = logger.add(path, format="{message}", audit_holds=True)
    logger.info("persisted-bytes")
    assert logger.audit_hold(first_id, "token") is True
    logger.remove(first_id)

    second_id = logger.add(path, format="{message}", audit_holds=True)
    assert second_id != first_id
    assert logger.audit_read(second_id, "token") == b"persisted-bytes\n"
    # Same path/token retry through the new id still returns False and keeps
    # the original content.
    assert logger.audit_hold(second_id, "token") is False
    assert logger.audit_read(second_id, "token") == b"persisted-bytes\n"

    logger.remove(second_id)


def test_audit_readback_after_process_restart_and_gzip(tmp_path):
    path = tmp_path / "restart.log"
    env = _worker_env(AUDIT_PATH=str(path), AUDIT_TOKEN="restart-token", AUDIT_COMPRESSION="gz")

    result = subprocess.run(
        [sys.executable, "-c", _RESTART_WORKER],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    # The child removed its handler, which gzipped the active log as usual.
    assert (tmp_path / "restart.log.gz").exists()
    assert not path.exists()

    # Re-open audit mode in the test process with a new id and read the hold.
    new_id = logger.add(path, format="{message}", audit_holds=True)
    assert logger.audit_read(new_id, "restart-token") == b"child-before\n"
    logger.remove(new_id)


def test_audit_released_token_stays_blocked_after_restart(tmp_path):
    path = tmp_path / "tombstone.log"
    env = _worker_env(AUDIT_PATH=str(path), AUDIT_TOKEN="doomed")
    script = _RESTART_WORKER.replace(
        "assert logger.audit_hold(handler_id, token) is True",
        "assert logger.audit_hold(handler_id, token) is True\n"
        "assert logger.audit_release(handler_id, token) is True",
    )

    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr

    new_id = logger.add(path, format="{message}", audit_holds=True)
    with pytest.raises(KeyError):
        logger.audit_read(new_id, "doomed")
    with pytest.raises(ValueError):
        logger.audit_hold(new_id, "doomed")
    logger.remove(new_id)


# ---------------------------------------------------------------------------
# Single-process exclusive occupation of the fixed path
# ---------------------------------------------------------------------------


def test_audit_holds_rejects_second_handler_same_path_in_process(tmp_path):
    path = tmp_path / "exclusive.log"
    first_id = logger.add(path, format="{message}", audit_holds=True)

    with pytest.raises(ValueError):
        logger.add(path, format="{message}", audit_holds=True)

    logger.remove(first_id)

    # Once the handler (and its lock) is released, the path can be re-opened.
    second_id = logger.add(path, format="{message}", audit_holds=True)
    assert logger.audit_hold(second_id, "after-release") is True
    logger.remove(second_id)


def test_audit_holds_exclusive_across_processes(tmp_path):
    path = tmp_path / "cross-process.log"
    ready_file = tmp_path / "holder.ready"
    release_file = tmp_path / "holder.release"
    env = _worker_env(
        AUDIT_PATH=str(path),
        AUDIT_TOKEN="child-token",
        AUDIT_READY_FILE=str(ready_file),
        AUDIT_RELEASE_FILE=str(release_file),
    )

    process = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_WORKER],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_file(ready_file)

        # A second process (the pytest process) cannot enable audit mode on the
        # same fixed path while the holder is alive.
        with pytest.raises(ValueError):
            logger.add(path, format="{message}", audit_holds=True)

        release_file.write_text("release")
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 0, stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    # After the holder exited the exclusive lock is gone; the snapshot created
    # by the other process is readable through a new local handler id.
    new_id = logger.add(path, format="{message}", audit_holds=True)
    assert logger.audit_read(new_id, "child-token") == b"holder-line\n"
    logger.remove(new_id)


# ---------------------------------------------------------------------------
# Crash safety: leftover staging state is never visible as a hold entry
# ---------------------------------------------------------------------------


def test_stale_staging_directory_is_ignored_after_reopen(tmp_path):
    path = tmp_path / "crash.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)
    controller = logger._core.handlers[handler_id]._audit_controller

    # Simulate a process killed while a hold transaction was staging bytes.
    stale_dir = pathlib.Path(controller._staging_dir) / "stale-request"
    stale_dir.mkdir(parents=True)
    (stale_dir / "snapshot.bin.tmp").write_bytes(b"partial")

    logger.remove(handler_id)

    new_id = logger.add(path, format="{message}", audit_holds=True)
    new_controller = logger._core.handlers[new_id]._audit_controller
    assert os.listdir(new_controller._staging_dir) == []

    assert logger.audit_hold(new_id, "fresh") is True
    assert logger.audit_read(new_id, "fresh") == b""
    logger.remove(new_id)


def test_audit_hold_disk_error_has_no_readable_entry(tmp_path, monkeypatch):
    path = tmp_path / "hold-error.log"
    handler_id = logger.add(path, format="{message}", audit_holds=True)
    logger.info("before failure")

    def fail_rename(*args, **kwargs):
        raise OSError("simulated hold failure")

    monkeypatch.setattr("loguru._audit.os.rename", fail_rename)
    with pytest.raises(OSError, match="simulated hold failure"):
        logger.audit_hold(handler_id, "doomed")
    monkeypatch.undo()

    # The failed hold left no readable entry ...
    with pytest.raises(KeyError):
        logger.audit_read(handler_id, "doomed")

    # ... and the same token can be held once the disk operation works again.
    assert logger.audit_hold(handler_id, "doomed") is True
    assert logger.audit_read(handler_id, "doomed") == b"before failure\n"

    logger.remove(handler_id)
