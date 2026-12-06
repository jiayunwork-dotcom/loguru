"""Tests for the authenticated ``seal_key`` archive handoff feature."""

import gzip
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

import loguru
from loguru import logger
from loguru._seal import read_logical_bytes

REPO_ROOT = str(pathlib.Path(loguru.__file__).resolve().parent.parent)


@pytest.fixture
def seal_key():
    return os.urandom(32)


def _files(directory):
    return [str(path) for path in pathlib.Path(directory).iterdir() if path.is_file()]


def _copy_renamed(paths, destination, *, reverse=False, suffix=".bin"):
    destination = pathlib.Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source_paths = list(reversed(paths)) if reverse else list(paths)
    renamed = []
    for index, source in enumerate(source_paths):
        target = destination / ("handover-%03d%s" % (index, suffix))
        shutil.copy2(source, target)
        renamed.append(str(target))
    return renamed


# ---------------------------------------------------------------------------
# Basic seal / verify semantics
# ---------------------------------------------------------------------------


def test_seal_records_and_returns_short_receipt(tmp_path, seal_key):
    path = tmp_path / "audit.log"
    handler_id = logger.add(path, format="{message}", serialize=True, seal_key=seal_key)

    for index in range(3):
        logger.info("audit event {}", index)

    receipt = logger.seal(handler_id)

    assert isinstance(receipt, bytes)
    assert 0 < len(receipt) <= 256
    assert logger.verify_seal([str(path)], receipt, key=seal_key) == 3

    # The sealed id is closed and can no longer be used.
    with pytest.raises(KeyError):
        logger.seal(handler_id)


def test_zero_records_can_be_sealed_and_verified(tmp_path, seal_key):
    path = tmp_path / "empty.log"
    handler_id = logger.add(path, format="{message}", serialize=True, seal_key=seal_key)

    receipt = logger.seal(handler_id)

    assert path.exists()
    assert path.stat().st_size == 0
    assert logger.verify_seal([str(path)], receipt, seal_key) == 0


def test_zero_record_gzip_archive_is_supported(tmp_path, seal_key):
    path = tmp_path / "empty.log"
    handler_id = logger.add(
        path,
        format="{message}",
        serialize=True,
        compression="gz",
        seal_key=seal_key,
    )

    receipt = logger.seal(handler_id)

    gz_path = tmp_path / "empty.log.gz"
    assert gz_path.exists()
    assert not path.exists()
    assert gzip.decompress(gz_path.read_bytes()) == b""
    assert logger.verify_seal([str(gz_path)], receipt, key=seal_key) == 0

    # Content-based decompression works after an arbitrary rename.
    renamed = tmp_path / "renamed-empty.data"
    gz_path.rename(renamed)
    assert logger.verify_seal([str(renamed)], receipt, seal_key) == 0


def test_verify_accepts_renamed_files_and_reordered_list(tmp_path, seal_key):
    log_dir = tmp_path / "stream"
    log_dir.mkdir()
    path = log_dir / "events.log"
    handler_id = logger.add(
        path,
        format="{message}",
        serialize=True,
        enqueue=True,
        rotation=96,
        compression="gz",
        seal_key=seal_key,
    )

    for index in range(24):
        logger.info("rotated audit event {:03d} with payload".format(index))

    receipt = logger.seal(handler_id)
    paths = _files(log_dir)
    assert len(paths) > 1
    assert logger.verify_seal(paths, receipt, key=seal_key) == 24

    renamed_paths = _copy_renamed(paths, tmp_path / "receiver", reverse=True, suffix=".archive")
    assert logger.verify_seal(renamed_paths, receipt, key=seal_key) == 24


def test_rotation_without_compression_lists_all_generation_files(tmp_path, seal_key):
    log_dir = tmp_path / "rotating"
    log_dir.mkdir()
    path = log_dir / "events.log"
    handler_id = logger.add(
        path,
        format="{message}",
        serialize=True,
        enqueue=True,
        rotation=80,
        seal_key=seal_key,
    )

    for index in range(10):
        logger.info("plain rotated event {:03d}".format(index))

    receipt = logger.seal(handler_id)
    paths = _files(log_dir)

    # Every record is longer than the size limit after JSON framing, so several
    # generation files remain and the active file is not compressed because a
    # rotation function is configured.
    assert len(paths) > 1
    assert all(not p.endswith(".gz") for p in paths)
    assert logger.verify_seal(paths, receipt, key=seal_key) == 10


def test_enqueue_seal_is_ordered_before_later_records(tmp_path, seal_key):
    path = tmp_path / "ordered.log"
    handler_id = logger.add(
        path, format="{message}", serialize=True, enqueue=True, seal_key=seal_key
    )

    logger.info("before seal one")
    logger.info("before seal two")
    receipt = logger.seal(handler_id)

    # This call has no effect on the removed sealed receiver.
    logger.info("after seal must not be counted")

    assert logger.verify_seal([str(path)], receipt, key=seal_key) == 2
    raw = path.read_bytes()
    assert b"before seal one" in raw
    assert b"before seal two" in raw
    assert b"after seal must not be counted" not in raw


def test_other_handlers_continue_after_seal(tmp_path, seal_key):
    sealed_path = tmp_path / "sealed.log"
    other_path = tmp_path / "other.log"

    sealed_id = logger.add(sealed_path, format="{message}", serialize=True, seal_key=seal_key)
    other_id = logger.add(other_path, format="{message}")

    logger.info("to both")
    receipt = logger.seal(sealed_id)

    logger.info("only to remaining receiver")
    logger.remove(other_id)

    assert logger.verify_seal([str(sealed_path)], receipt, key=seal_key) == 1
    other_content = other_path.read_text()
    assert "to both" in other_content
    assert "only to remaining receiver" in other_content


def test_configure_handlers_supports_seal_key(tmp_path, seal_key):
    path = tmp_path / "configured.log"
    handler_ids = logger.configure(
        handlers=[
            {
                "sink": path,
                "format": "{message}",
                "serialize": True,
                "enqueue": True,
                "compression": "gz",
                "seal_key": seal_key,
            }
        ]
    )

    assert len(handler_ids) == 1
    logger.info("configured sealed event")
    receipt = logger.seal(handler_ids[0])
    paths = _files(tmp_path)
    assert logger.verify_seal(paths, receipt, key=seal_key) == 1


# ---------------------------------------------------------------------------
# Validation and error mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [b"", b"short", b"x" * 31, b"x" * 33, "0" * 32, bytearray(b"x" * 32), 32],
)
def test_invalid_seal_key_raises_value_error(tmp_path, key):
    with pytest.raises(ValueError):
        logger.add(tmp_path / "bad-key.log", serialize=True, seal_key=key)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "w"},
        {"mode": "x"},
        {"mode": "a+"},
        {"watch": True},
        {"watch": 1},
        {"retention": 0},
        {"retention": 3},
        {"compression": "bz2"},
        {"compression": "xz"},
        {"compression": "zip"},
        {"compression": lambda path: None},
        {"audit_holds": True},
    ],
)
def test_invalid_seal_configuration_raises_value_error(tmp_path, seal_key, options):
    path = tmp_path / "bad-config.log"
    with pytest.raises(ValueError):
        logger.add(path, serialize=True, seal_key=seal_key, **options)

    assert not path.exists()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mode": "a"},
        {"watch": False},
        {"retention": None},
        {"compression": None},
        {"compression": "gz"},
        {"enqueue": True},
        {"rotation": 1024},
        {"rotation": "1 hour"},
    ],
)
def test_valid_seal_configuration_is_accepted(tmp_path, seal_key, options):
    path = tmp_path / "good-config.log"
    handler_id = logger.add(path, format="{message}", serialize=True, seal_key=seal_key, **options)
    logger.info("valid config event")
    receipt = logger.seal(handler_id)
    paths = _files(tmp_path)
    assert logger.verify_seal(paths, receipt, key=seal_key) == 1


def test_existing_and_placeholder_paths_are_rejected(tmp_path, seal_key):
    existing = tmp_path / "existing.log"
    existing.write_bytes(b"old stream\n")
    with pytest.raises(ValueError):
        logger.add(existing, serialize=True, seal_key=seal_key)

    placeholder = tmp_path / "events_{time}.log"
    with pytest.raises(ValueError):
        logger.add(placeholder, serialize=True, seal_key=seal_key)
    assert not placeholder.exists()


def test_seal_requires_path_sink(tmp_path, seal_key):
    with pytest.raises(ValueError):
        logger.add(sys.stderr, serialize=True, seal_key=seal_key)

    with pytest.raises(ValueError):
        logger.add(lambda message: None, serialize=True, seal_key=seal_key)


def test_seal_unknown_or_unsealed_handler_raises_key_error(tmp_path, seal_key):
    plain_id = logger.add(tmp_path / "plain.log", format="{message}")
    audit_id = logger.add(tmp_path / "audit.log", audit_holds=True)

    with pytest.raises(KeyError):
        logger.seal(99999)
    with pytest.raises(KeyError):
        logger.seal(plain_id)
    with pytest.raises(KeyError):
        logger.seal(audit_id)

    logger.remove(plain_id)
    logger.remove(audit_id)


def test_seal_key_none_keeps_regular_behavior(tmp_path):
    path = tmp_path / "regular.log"
    handler_id = logger.add(path, format="{message}", seal_key=None)
    logger.info("regular")
    logger.remove(handler_id)
    assert path.read_bytes() == b"regular\n"

    with pytest.raises(KeyError):
        logger.seal(handler_id)


def test_rotation_callback_error_closes_receiver_and_seal_raises_oserror(tmp_path, seal_key):
    path = tmp_path / "rotation-error.log"

    def failing_rotation(message, file):
        raise OSError("simulated rotation failure")

    handler_id = logger.add(
        path,
        format="{message}",
        serialize=True,
        seal_key=seal_key,
        rotation=failing_rotation,
        catch=False,
    )

    with pytest.raises(OSError, match="simulated rotation failure"):
        logger.info("trigger failing rotation")

    with pytest.raises(OSError, match="simulated rotation failure"):
        logger.seal(handler_id)

    # The receiver was removed and closed despite the error.
    with pytest.raises(KeyError):
        logger.seal(handler_id)


def test_close_error_closes_receiver_and_seal_raises_oserror(tmp_path, seal_key, monkeypatch):
    from loguru._file_sink import FileSink

    def failing_close(self):
        raise OSError("simulated close failure")

    monkeypatch.setattr(FileSink, "_close_file", failing_close)

    path = tmp_path / "close-error.log"
    handler_id = logger.add(path, format="{message}", serialize=True, seal_key=seal_key)

    with pytest.raises(OSError, match="simulated close failure"):
        logger.seal(handler_id)

    with pytest.raises(KeyError):
        logger.seal(handler_id)


# ---------------------------------------------------------------------------
# Verification tamper detection
# ---------------------------------------------------------------------------


@pytest.fixture
def sealed_bundle(tmp_path, seal_key):
    log_dir = tmp_path / "bundle"
    log_dir.mkdir()
    path = log_dir / "events.log"
    handler_id = logger.add(
        path,
        format="{message}",
        serialize=True,
        enqueue=True,
        rotation=72,
        compression="gz",
        seal_key=seal_key,
    )
    for index in range(12):
        logger.info("bundle event {:02d} secret payload".format(index))
    receipt = logger.seal(handler_id)
    paths = _files(log_dir)
    assert logger.verify_seal(paths, receipt, key=seal_key) == 12
    return tmp_path, log_dir, path, receipt, paths, seal_key


def test_verify_rejects_corrupt_and_truncated_receipt(sealed_bundle):
    _, _, _, receipt, paths, key = sealed_bundle

    corrupted = receipt[:-1] + bytes([receipt[-1] ^ 0x01])
    with pytest.raises(ValueError):
        logger.verify_seal(paths, corrupted, key=key)

    with pytest.raises(ValueError):
        logger.verify_seal(paths, receipt[:-1], key=key)


def test_verify_rejects_wrong_key(sealed_bundle):
    _, _, _, receipt, paths, key = sealed_bundle
    with pytest.raises(ValueError):
        logger.verify_seal(paths, receipt, key=b"x" * 32)
    with pytest.raises(ValueError):
        logger.verify_seal(paths, receipt, key=b"short")


def test_verify_rejects_missing_and_duplicate_files(sealed_bundle):
    _, _, _, receipt, paths, key = sealed_bundle

    with pytest.raises(ValueError):
        logger.verify_seal(paths[:-1], receipt, key=key)

    with pytest.raises(ValueError):
        logger.verify_seal(paths + [paths[0]], receipt, key=key)


def test_verify_rejects_mixed_stream(sealed_bundle):
    tmp_path, _, _, receipt, paths, key = sealed_bundle

    other_dir = tmp_path / "other-stream"
    other_dir.mkdir()
    other_path = other_dir / "other.log"
    other_id = logger.add(other_path, format="{message}", serialize=True, seal_key=key)
    logger.info("different stream")
    other_receipt = logger.seal(other_id)
    other_paths = _files(other_dir)

    assert logger.verify_seal(other_paths, other_receipt, key=key) == 1
    with pytest.raises(ValueError):
        logger.verify_seal(paths + other_paths, receipt, key=key)


def test_verify_rejects_modified_added_deleted_and_reordered_records(tmp_path, seal_key):
    path = tmp_path / "mutable.log"
    handler_id = logger.add(path, format="{message}", serialize=True, seal_key=seal_key)
    for index in range(4):
        logger.info("mutable event {}".format(index))
    receipt = logger.seal(handler_id)
    original_lines = path.read_bytes().splitlines()
    assert len(original_lines) == 4

    # Modify one record byte-for-byte.
    modified = tmp_path / "modified.log"
    data = path.read_bytes().replace(b"mutable event 0", b"mutable event X")
    modified.write_bytes(data)
    with pytest.raises(ValueError):
        logger.verify_seal([str(modified)], receipt, key=seal_key)

    # Add an arbitrary JSON line without valid seal metadata.
    added = tmp_path / "added.log"
    added.write_bytes(path.read_bytes() + b'{"unexpected": true}\n')
    with pytest.raises(ValueError):
        logger.verify_seal([str(added)], receipt, key=seal_key)

    # Delete one physical record line.
    deleted = tmp_path / "deleted.log"
    deleted.write_bytes(b"\n".join(original_lines[:2] + original_lines[3:]) + b"\n")
    with pytest.raises(ValueError):
        logger.verify_seal([str(deleted)], receipt, key=seal_key)

    # Reverse physical record order while carrying the embedded sequence numbers.
    reordered = tmp_path / "reordered.log"
    reordered.write_bytes(b"\n".join(reversed(original_lines)) + b"\n")
    with pytest.raises(ValueError):
        logger.verify_seal([str(reordered)], receipt, key=seal_key)


def test_verify_rejects_tampered_gzip_content(sealed_bundle):
    tmp_path, log_dir, _, receipt, paths, key = sealed_bundle
    tamper_dir = tmp_path / "tampered-gz"
    tamper_dir.mkdir()

    tampered_paths = []
    for index, source in enumerate(paths):
        target = tamper_dir / ("archive-%03d.gz" % index)
        raw = pathlib.Path(source).read_bytes()
        if raw.startswith(b"\x1f\x8b"):
            logical = read_logical_bytes(source)
            # Event 05 was rotated into a gzip archive; the final active file
            # contains event 11 because a rotation callback/limit is configured.
            logical = logical.replace(b"bundle event 05", b"bundle event 99")
            target.write_bytes(gzip.compress(logical))
        else:
            shutil.copy2(source, target)
        tampered_paths.append(str(target))

    with pytest.raises(ValueError):
        logger.verify_seal(tampered_paths, receipt, key=key)


def test_verify_can_run_in_another_process(tmp_path, seal_key):
    log_dir = tmp_path / "cross-process-logs"
    log_dir.mkdir()
    path = log_dir / "events.log"
    handler_id = logger.add(
        path,
        format="{message}",
        serialize=True,
        enqueue=True,
        rotation=64,
        compression="gz",
        seal_key=seal_key,
    )
    for index in range(10):
        logger.info("cross process event {:02d}".format(index))
    receipt = logger.seal(handler_id)

    receipt_path = tmp_path / "receipt.bin"
    paths_path = tmp_path / "paths.json"
    receipt_path.write_bytes(receipt)
    paths = _files(log_dir)
    paths_path.write_text(json.dumps(paths))

    verifier = r"""
import json
import os
import pathlib
import sys

sys.path.insert(0, os.environ["SEAL_REPO_ROOT"])
from loguru import logger

work = pathlib.Path(os.environ["SEAL_WORK"])
key = bytes.fromhex(os.environ["SEAL_KEY_HEX"])
receipt = (work / "receipt.bin").read_bytes()
paths = json.loads((work / "paths.json").read_text())
count = logger.verify_seal(paths, receipt, key=key)
assert count == 10, count
print("cross-process verify count:", count)
"""
    env = os.environ.copy()
    env["SEAL_REPO_ROOT"] = REPO_ROOT
    env["SEAL_WORK"] = str(tmp_path)
    env["SEAL_KEY_HEX"] = seal_key.hex()

    result = subprocess.run(
        [sys.executable, "-c", verifier],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "cross-process verify count: 10" in result.stdout
