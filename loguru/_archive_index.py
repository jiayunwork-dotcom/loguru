"""Persistent, ownership-checked archive index for rotating file sinks.

The index is intentionally private to this Loguru feature.  It records only
archives created through an ``archive_index`` configured sink.  Similar files
left by other programs are never discovered or adopted.
"""

import hashlib
import json
import os
import stat
import string
import tempfile
import threading

INDEX_FORMAT = "loguru-archive-index"
INDEX_VERSION = 1
HASH_CHUNK_SIZE = 1024 * 1024


def validate_archive_options(*, path, index, rotation, retention, compression, mode, watch):
    """Validate the optional archive-index configuration.

    Every rejected configuration is a ``ValueError`` so callers can rely on
    the same exception type as the rest of ``logger.add()`` validation.
    """
    if not isinstance(path, str):
        raise ValueError("The log path must be a string when archive_index is used")

    if isinstance(index, str):
        index_text = index
    elif hasattr(index, "__fspath__"):
        index_text = index.__fspath__()
    else:
        raise ValueError("archive_index must be a path-like string")

    if not isinstance(index_text, str):
        raise ValueError("archive_index must be a path-like string")

    if "\x00" in path or "\x00" in index_text:
        raise ValueError("Paths must not contain NUL characters")

    if not os.path.isabs(path):
        raise ValueError("The log path must be an absolute path when archive_index is used")
    if not os.path.isabs(index_text):
        raise ValueError("archive_index must be an absolute path")

    path_absolute = os.path.abspath(path)
    index_absolute = os.path.abspath(index_text)

    if path_absolute == index_absolute:
        raise ValueError("The log path and archive_index must be different paths")

    # The ordinary Loguru path formatter can contain fields such as {time}.
    # With a durable index the active path must remain stable across rotations
    # and process restarts.
    try:
        parsed_path = list(string.Formatter().parse(path))
    except ValueError as exc:
        raise ValueError("The log path contains an invalid format placeholder") from exc

    if any(field_name is not None for _, field_name, *_ in parsed_path):
        raise ValueError("The log path must not contain format placeholders with archive_index")

    if mode != "a":
        raise ValueError("archive_index requires mode='a'")

    if watch is not False:
        raise ValueError("archive_index requires watch=False")

    if rotation is None:
        raise ValueError("archive_index requires a non-None rotation")

    # ``bool`` is a subclass of ``int``, but True/False are not valid counts.
    if isinstance(retention, bool) or not isinstance(retention, int) or retention < 0:
        raise ValueError("retention must be a non-negative integer when archive_index is used")

    if compression is not None and compression != "gz":
        raise ValueError("archive_index supports compression=None or compression='gz'")

    return path_absolute, index_absolute


def hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class ArchiveRegistry:
    """A durable ordered list of registered archive fingerprints."""

    def __init__(self, index_path, managed_path, retention, compression):
        self.index_path = index_path
        self.managed_path = managed_path
        self.retention = retention
        self.compression = compression
        self.records = []
        self._next_seq = 1
        self._lock = threading.RLock()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_lock"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def initialize(self):
        with self._lock:
            if os.path.lexists(self.index_path):
                self.records = self._load_index()
                self._next_seq = max((record["seq"] for record in self.records), default=0) + 1
                # Reconcile records from a previous session before enforcing
                # retention on reopen.
                self._reconcile_locked()
                self._prune_locked()
            else:
                directory = os.path.dirname(self.index_path)
                if directory:
                    os.makedirs(directory, exist_ok=True)
                self.records = []
                self._next_seq = 1
                self._write_index_locked()

    def inventory(self):
        with self._lock:
            records = self._reconcile_locked()
            return [record["path"] for record in sorted(records, key=lambda item: item["seq"])]

    def register(self, archive_path):
        with self._lock:
            archive_path = os.path.abspath(archive_path)
            fingerprint = self._fingerprint(archive_path)
            if fingerprint is None:
                raise OSError("The rotated archive is not a regular file: %s" % archive_path)

            record = {
                "seq": self._next_seq,
                "path": archive_path,
                "dev": fingerprint["dev"],
                "ino": fingerprint["ino"],
                "size": fingerprint["size"],
                "sha256": fingerprint["sha256"],
            }
            self._next_seq += 1
            self.records.append(record)
            self._write_index_locked()
            return record

    def prune(self):
        with self._lock:
            self._reconcile_locked()
            return self._prune_locked()

    def _load_index(self):
        with open(self.index_path, "rb") as file:
            raw_index = file.read()

        try:
            data = json.loads(raw_index.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Cannot parse archive index: %s" % self.index_path) from exc

        if (
            not isinstance(data, dict)
            or data.get("format") != INDEX_FORMAT
            or data.get("version") != INDEX_VERSION
        ):
            raise ValueError("Invalid archive index format: %s" % self.index_path)

        indexed_path = data.get("path")
        if not isinstance(indexed_path, str):
            raise ValueError("Archive index does not contain its managed log path")

        if os.path.abspath(indexed_path) != self.managed_path:
            raise ValueError("Archive index %s belongs to another log path" % self.index_path)

        raw_records = data.get("archives")
        if not isinstance(raw_records, list):
            raise ValueError("Invalid archive index records: %s" % self.index_path)

        records = []
        required_fields = ("seq", "path", "dev", "ino", "size", "sha256")
        for raw_record in raw_records:
            if not isinstance(raw_record, dict):
                raise ValueError("Invalid archive index record: %s" % self.index_path)
            try:
                record = {field: raw_record[field] for field in required_fields}
            except KeyError as exc:
                raise ValueError("Invalid archive index record: %s" % self.index_path) from exc

            if isinstance(record["seq"], bool) or not isinstance(record["seq"], int):
                raise ValueError("Invalid archive sequence in index: %s" % self.index_path)
            if not isinstance(record["path"], str):
                raise ValueError("Invalid archive path in index: %s" % self.index_path)
            for field in ("dev", "ino", "size"):
                if isinstance(record[field], bool) or not isinstance(record[field], int):
                    raise ValueError("Invalid archive metadata in index: %s" % self.index_path)
            if not isinstance(record["sha256"], str):
                raise ValueError("Invalid archive checksum in index: %s" % self.index_path)

            records.append(record)

        return records

    def _write_index_locked(self):
        payload = {
            "format": INDEX_FORMAT,
            "version": INDEX_VERSION,
            "path": self.managed_path,
            "archives": self.records,
        }
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

        directory = os.path.dirname(self.index_path) or "."
        temporary_path = None
        try:
            descriptor, temporary_path = tempfile.mkstemp(
                prefix="." + os.path.basename(self.index_path) + ".",
                suffix=".tmp",
                dir=directory,
            )
            with os.fdopen(descriptor, "wb") as file:
                file.write(encoded)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, self.index_path)
            temporary_path = None
            self._fsync_directory(directory)
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass

    @staticmethod
    def _fsync_directory(directory):
        if os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
            return
        try:
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)

    @staticmethod
    def _fingerprint(path):
        try:
            stat_result = os.lstat(path)
        except FileNotFoundError:
            return None

        if not stat.S_ISREG(stat_result.st_mode):
            return None

        return {
            "dev": stat_result.st_dev,
            "ino": stat_result.st_ino,
            "size": stat_result.st_size,
            "sha256": hash_file(path),
        }

    def _record_is_valid(self, record):
        fingerprint = self._fingerprint(record["path"])
        if fingerprint is None:
            return False
        return (
            fingerprint["dev"] == record["dev"]
            and fingerprint["ino"] == record["ino"]
            and fingerprint["size"] == record["size"]
            and fingerprint["sha256"] == record["sha256"]
        )

    def _reconcile_locked(self):
        valid_records = []
        index_changed = False

        for record in self.records:
            if self._record_is_valid(record):
                valid_records.append(record)
            else:
                # A missing or altered archive is revoked permanently.  The
                # record is removed from the index; restoring the file later
                # cannot make it eligible again.
                index_changed = True

        if index_changed:
            self.records = valid_records
            self._write_index_locked()

        return self.records

    def _prune_locked(self):
        ordered = sorted(self.records, key=lambda record: record["seq"])
        count = self.retention

        if count == 0:
            obsolete = ordered
            kept = []
        elif len(ordered) > count:
            obsolete = ordered[:-count]
            kept = ordered[-count:]
        else:
            obsolete = []
            kept = ordered

        for record in obsolete:
            os.remove(record["path"])

        if obsolete:
            self.records = kept
            self._write_index_locked()

        return [record["path"] for record in kept]
