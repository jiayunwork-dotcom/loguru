import gzip
import json
import os
from pathlib import Path

import pytest

import loguru._file_sink as file_sink
from loguru import logger


def add_indexed(tmp_path, *, retention=3, compression=None, enqueue=False, **kwargs):
    log_path = tmp_path / "app.log"
    index_path = tmp_path / "archive-index.json"
    handler_id = logger.add(
        log_path,
        archive_index=index_path,
        retention=retention,
        rotation=0,
        compression=compression,
        enqueue=enqueue,
        format="{message}",
        catch=False,
        **kwargs,
    )
    return handler_id, log_path, index_path


def test_invalid_archive_index_configuration(tmp_path):
    base = {
        "sink": str(tmp_path / "app.log"),
        "archive_index": str(tmp_path / "index.json"),
        "retention": 1,
        "rotation": 1,
        "mode": "a",
        "watch": False,
        "compression": None,
        "format": "{message}",
        "catch": False,
    }

    cases = [
        {**base, "sink": "relative-app.log"},
        {**base, "archive_index": "relative-index.json"},
        {**base, "archive_index": base["sink"]},
        {**base, "sink": str(tmp_path / "app_{time}.log")},
        {**base, "mode": "w"},
        {**base, "mode": "a+"},
        {**base, "watch": True},
        {**base, "rotation": None},
        {**base, "rotation": object()},
        {**base, "retention": None},
        {**base, "retention": -1},
        {**base, "retention": 1.0},
        {**base, "retention": True},
        {**base, "retention": False},
        {**base, "compression": "bz2"},
        {**base, "compression": ".gz"},
        {**base, "compression": lambda path: None},
        {**base, "archive_index": 123},
    ]

    for case in cases:
        with pytest.raises(ValueError):
            logger.add(**case)

    assert list(tmp_path.iterdir()) == []


def test_inventory_order_persistence_and_decoys(tmp_path):
    decoys = {
        "app.2020-01-01_00-00-00_000000.log": "decoy-1",
        "app.2020-01-01_00-00-00_000000.2.log": "decoy-2",
        "app.2020-01-01_00-00-00_000000.log.gz": "decoy-gz",
        "other-program.log": "other",
    }
    for name, content in decoys.items():
        (tmp_path / name).write_text(content)

    handler_id, log_path, index_path = add_indexed(tmp_path, retention=10)

    for number in range(4):
        logger.info("message-%d" % number)

    inventory = logger.archive_inventory(handler_id)
    assert len(inventory) == 4
    assert all(isinstance(path, str) and os.path.isabs(path) for path in inventory)
    assert [Path(path).read_bytes() for path in inventory] == [
        b"",
        b"message-0\n",
        b"message-1\n",
        b"message-2\n",
    ]
    assert log_path.read_bytes() == b"message-3\n"

    index_data = json.loads(index_path.read_text())
    assert index_data["path"] == str(log_path.resolve())
    assert [record["path"] for record in index_data["archives"]] == inventory

    for name, content in decoys.items():
        assert (tmp_path / name).read_text() == content

    logger.remove(handler_id)
    with pytest.raises(KeyError):
        logger.archive_inventory(handler_id)

    handler_id_2, _, _ = add_indexed(tmp_path, retention=10)
    assert logger.archive_inventory(handler_id_2) == inventory

    logger.info("message-4")
    logger.info("message-5")
    extended = logger.archive_inventory(handler_id_2)
    assert len(extended) == 6
    assert extended[:4] == inventory

    logger.remove(handler_id_2)


def test_retention_keeps_latest_registered_archives(tmp_path):
    decoy = tmp_path / "app.2019.log"
    decoy.write_text("unowned")

    handler_id, log_path, index_path = add_indexed(tmp_path, retention=2)
    for number in range(5):
        logger.info("rotation-%d" % number)

    inventory = logger.archive_inventory(handler_id)
    assert len(inventory) == 2
    assert len(json.loads(index_path.read_text())["archives"]) == 2
    assert all(Path(path).is_file() for path in inventory)
    assert decoy.read_text() == "unowned"
    assert log_path.is_file()
    assert index_path.is_file()

    logger.remove(handler_id)

    handler_id_2, _, _ = add_indexed(tmp_path, retention=1)
    reopened = logger.archive_inventory(handler_id_2)
    assert len(reopened) == 1
    assert reopened == [inventory[-1]]

    logger.remove(handler_id_2)


def test_zero_retention_removes_only_registered_archives(tmp_path):
    decoy = tmp_path / "app.2019-01-01_00-00-00_000000.log"
    decoy.write_text("unowned")

    handler_id, _, index_path = add_indexed(tmp_path, retention=0)
    for number in range(3):
        logger.info("zero-%d" % number)

    assert logger.archive_inventory(handler_id) == []
    assert json.loads(index_path.read_text())["archives"] == []
    assert decoy.read_text() == "unowned"

    logger.remove(handler_id)


def test_tampered_archive_is_permanently_revoked(tmp_path):
    handler_id, _, index_path = add_indexed(tmp_path, retention=10)
    for number in range(3):
        logger.info("tamper-%d" % number)

    original = logger.archive_inventory(handler_id)
    assert len(original) == 3
    logger.remove(handler_id)

    middle = Path(original[1])
    middle.write_bytes(middle.read_bytes() + b"changed")

    reopened_id, _, _ = add_indexed(tmp_path, retention=10)
    after_tamper = logger.archive_inventory(reopened_id)
    assert after_tamper == [original[0], original[2]]
    assert middle.is_file()
    indexed_paths = [record["path"] for record in json.loads(index_path.read_text())["archives"]]
    assert str(middle) not in indexed_paths

    # Restoring the bytes does not make the revoked record eligible again.
    middle.write_bytes(b"tamper-0\n")
    assert logger.archive_inventory(reopened_id) == [original[0], original[2]]

    # A later missing record is revoked through a query as well.
    Path(original[0]).unlink()
    assert logger.archive_inventory(reopened_id) == [original[2]]
    Path(original[0]).write_bytes(b"")
    assert logger.archive_inventory(reopened_id) == [original[2]]

    logger.remove(reopened_id)


def test_foreign_and_unparseable_index_rejected_without_changes(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    index_path = tmp_path / "index.json"

    first_id = logger.add(
        first_dir / "app.log",
        archive_index=index_path,
        retention=2,
        rotation=0,
        format="{message}",
        catch=False,
    )
    logger.info("first")
    logger.remove(first_id)

    before = {path.name: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    index_bytes = index_path.read_bytes()

    with pytest.raises(ValueError, match="belongs to another log path"):
        logger.add(
            second_dir / "app.log",
            archive_index=index_path,
            retention=2,
            rotation=0,
            format="{message}",
            catch=False,
        )

    after = {path.name: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before
    assert index_path.read_bytes() == index_bytes
    assert not (second_dir / "app.log").exists()

    index_path.write_bytes(b"{not valid json")
    with pytest.raises(ValueError, match="Cannot parse archive index"):
        logger.add(
            first_dir / "app.log",
            archive_index=index_path,
            retention=2,
            rotation=0,
            format="{message}",
            catch=False,
        )
    assert index_path.read_bytes() == b"{not valid json"


def test_gzip_archives_are_registered_and_collisions_are_safe(tmp_path, monkeypatch):
    decoy_gz = tmp_path / "app.2020.log.gz"
    decoy_gz.write_bytes(b"not a real gzip archive")

    handler_id, _, _ = add_indexed(tmp_path, retention=10, compression="gz")
    for number in range(3):
        logger.info("gz-%d" % number)

    inventory = logger.archive_inventory(handler_id)
    assert len(inventory) == 3
    assert all(path.endswith(".gz") for path in inventory)
    contents = [gzip.open(path, "rb").read() for path in inventory]
    assert contents == [b"", b"gz-0\n", b"gz-1\n"]
    assert decoy_gz.read_bytes() == b"not a real gzip archive"
    logger.remove(handler_id)

    collision_root = tmp_path / "collision"
    collision_root.mkdir()
    log_path = collision_root / "collide.log"
    index_path = collision_root / "index.json"
    blocked_raw = collision_root / "collide.1970-01-01_00-00-00_000000.log"
    blocked_gz = collision_root / "collide.1970-01-01_00-00-00_000000.2.log.gz"
    blocked_raw.write_text("unowned raw")
    blocked_gz.write_bytes(b"unowned gzip")

    monkeypatch.setattr(file_sink, "get_ctime", lambda path: 0.0)
    collision_id = logger.add(
        log_path,
        archive_index=index_path,
        retention=10,
        rotation=0,
        compression="gz",
        format="{message}",
        catch=False,
    )
    logger.info("collision")
    collision_inventory = logger.archive_inventory(collision_id)
    assert len(collision_inventory) == 1
    final_path = Path(collision_inventory[0])
    assert final_path != blocked_gz
    assert final_path.name == "collide.1970-01-01_00-00-00_000000.2.log.1.gz"
    assert blocked_raw.read_text() == "unowned raw"
    assert blocked_gz.read_bytes() == b"unowned gzip"
    # rotation=0 rotates the empty active file before the first message is written.
    assert gzip.open(final_path, "rb").read() == b""
    assert log_path.read_bytes() == b"collision\n"
    logger.remove(collision_id)


def test_enqueue_inventory_is_ordered_through_queue(tmp_path):
    handler_id, _, _ = add_indexed(tmp_path, retention=10, enqueue=True)

    for number in range(3):
        logger.info("queued-%d" % number)

    inventory = logger.archive_inventory(handler_id)
    assert len(inventory) == 3

    logger.info("after-query")
    assert len(logger.archive_inventory(handler_id)) == 4

    logger.remove(handler_id)


def test_unknown_and_disabled_handlers_raise_keyerror(tmp_path):
    with pytest.raises(KeyError):
        logger.archive_inventory(999999)

    normal_id = logger.add(tmp_path / "normal.log", format="{message}")
    with pytest.raises(KeyError):
        logger.archive_inventory(normal_id)

    logger.remove(normal_id)


def test_unregistered_similar_files_are_never_cleaned(tmp_path):
    handler_id, log_path, index_path = add_indexed(tmp_path, retention=10)
    logger.info("one message")
    assert len(logger.archive_inventory(handler_id)) == 1
    logger.remove(handler_id)

    orphan_log = tmp_path / "app.2020-01-01_00-00-00_000000.log"
    orphan_gz = tmp_path / "app.2020-01-01_00-00-00_000000.log.gz"
    orphan_log.write_text("complete-looking orphan")
    orphan_gz.write_bytes(b"complete-looking gzip orphan")

    reopened_id, _, _ = add_indexed(tmp_path, retention=0)
    assert logger.archive_inventory(reopened_id) == []
    assert orphan_log.read_text() == "complete-looking orphan"
    assert orphan_gz.read_bytes() == b"complete-looking gzip orphan"
    assert log_path.is_file()
    assert index_path.is_file()

    logger.remove(reopened_id)
