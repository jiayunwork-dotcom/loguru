"""Authenticated sealing and verification for archived audit streams.

A sealed Loguru file sink writes JSON records through a small framing layer so
that every record has a stream-local, contiguous sequence number.  At seal time
the controller closes the sink (which performs the usual final rotation / gzip
compression), commits a compact hash chain over the ordered records and a
second commitment over the multiset of decompressed archive files, and returns
a short HMAC-authenticated receipt.

The receiver only needs the final files (under any names and in any list
order), the receipt and the shared 32-byte key.  Verification reconstructs the
stream from the content: gzip members are decompressed by magic number, files
are ordered through their embedded sequence ranges, and every commitment is
checked before the record count is returned.
"""

import glob
import gzip
import hashlib
import hmac
import itertools
import json
import os
import string
import struct
import sys
import threading
import zlib
from collections import namedtuple

if sys.version_info >= (3, 6):
    from os import PathLike
else:  # pragma: no cover - Python 3.5 compatibility
    from pathlib import PurePath as PathLike

try:  # POSIX advisory locking, used to enforce one process per fixed path.
    import fcntl
except ImportError:  # pragma: no cover - only relevant on non-POSIX platforms
    fcntl = None

try:  # pragma: no cover - Windows only
    import msvcrt
except ImportError:
    msvcrt = None


SEAL_MAGIC = b"LOGSEAL1"
SEAL_VERSION = 1
KEY_SIZE = 32
STREAM_ID_SIZE = 16
DIGEST_SIZE = 32
METADATA_KEY = "_loguru_seal"

# >8s magic, B version, 16s stream id, Q record count, Q file count,
# 32s record root, 32s file root.  The HMAC-SHA256 tag is appended separately.
_RECEIPT_BODY = struct.Struct(">8sB16sQQ32s32s")
RECEIPT_SIZE = _RECEIPT_BODY.size + DIGEST_SIZE

# A marker pushed into the same write queue as log messages when
# ``enqueue=True``.  It only carries a primitive request id so it can be pickled
# through the multiprocessing queue if needed.
SealMarker = namedtuple("SealMarker", ["request_id"])


def validate_seal_key(key):
    """Validate the shared sealing key and return it unchanged."""
    if not isinstance(key, bytes) or len(key) != KEY_SIZE:
        raise ValueError("seal_key must be exactly %d bytes, got: %r" % (KEY_SIZE, key))
    return key


def validate_seal_config(options, audit_holds):
    """Validate the restricted configuration accepted by ``seal_key``.

    The sealed mode is one-shot append-only archive mode.  It does not support
    external watchers, retention pruning, or the separate audit-hold store.
    Compression is limited to no compression or standard ``"gz"``.
    """
    if audit_holds:
        raise ValueError(
            "seal_key cannot be combined with audit_holds=True; use either "
            "point-in-time audit holds or a sealed archive handoff"
        )

    mode = options.get("mode", "a")
    if mode != "a":
        raise ValueError("seal_key requires the default append mode 'a', got mode=%r" % (mode,))

    if options.get("watch", False):
        raise ValueError("seal_key requires 'watch=False'")

    retention = options.get("retention", None)
    if retention is not None:
        raise ValueError("seal_key requires 'retention=None', got retention=%r" % (retention,))

    compression = options.get("compression")
    if compression is not None and compression != "gz":
        raise ValueError(
            "seal_key only supports compression omitted or set to 'gz', "
            "got compression=%r" % (compression,)
        )


def validate_seal_path(sink):
    """Return the absolute fixed path for a not-yet-existing seal sink."""
    if isinstance(sink, PathLike):
        path = os.fspath(sink)
    elif isinstance(sink, str):
        path = sink
    else:
        raise ValueError(
            "seal_key is only supported for file path sinks, not for objects "
            "of type '%s'" % type(sink).__name__
        )

    if not isinstance(path, str):
        raise ValueError("The sealed log path must be a string or path-like object")
    if "\x00" in path:
        raise ValueError("The sealed log path must not contain NUL characters")

    try:
        parsed = list(string.Formatter().parse(path))
    except ValueError as exc:
        raise ValueError("The sealed log path contains an invalid format placeholder") from exc

    if any(field_name is not None for _, field_name, _, _ in parsed):
        raise ValueError("The sealed log path must be a fixed path without format placeholders")

    absolute_path = os.path.abspath(path)
    if not os.path.basename(absolute_path):
        raise ValueError("The sealed log path must name a file")
    if os.path.lexists(absolute_path):
        raise ValueError("The sealed log path must not already exist: %s" % absolute_path)

    return absolute_path


def read_logical_bytes(path):
    """Read a delivered file, transparently decompressing a gzip member.

    Detection is content-based (the gzip magic number), so receivers may rename
    ``*.log.gz`` to an arbitrary archive name.
    """
    with open(path, "rb") as handle:
        raw = handle.read()

    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError("Cannot decompress gzip sealed file: %s" % path) from exc

    return raw


def file_manifest_root(file_digests):
    """Build an order-independent commitment to the multiset of file contents."""
    digest = hashlib.sha256()
    digest.update(b"loguru-seal-file-manifest-v1")
    digest.update(struct.pack(">Q", len(file_digests)))
    for item in sorted(file_digests):
        digest.update(struct.pack(">Q", len(item)))
        digest.update(item)
    return digest.digest()


def encode_receipt(key, *, stream_id, record_count, file_count, record_root, file_root):
    """Encode and authenticate a compact binary seal receipt."""
    body = _RECEIPT_BODY.pack(
        SEAL_MAGIC,
        SEAL_VERSION,
        stream_id,
        record_count,
        file_count,
        record_root,
        file_root,
    )
    mac = hmac.new(key, body, hashlib.sha256).digest()
    return body + mac


def parse_receipt(receipt, key):
    """Validate the receipt envelope and HMAC, returning its committed fields."""
    if isinstance(receipt, (bytes, bytearray, memoryview)):
        receipt_bytes = bytes(receipt)
    else:
        raise ValueError("Seal receipt must be bytes, got: %r" % type(receipt).__name__)

    if len(receipt_bytes) != RECEIPT_SIZE:
        raise ValueError(
            "Invalid seal receipt length: expected %d bytes, got %d"
            % (RECEIPT_SIZE, len(receipt_bytes))
        )

    body = receipt_bytes[:-DIGEST_SIZE]
    supplied_mac = receipt_bytes[-DIGEST_SIZE:]
    expected_mac = hmac.new(key, body, hashlib.sha256).digest()
    if not hmac.compare_digest(supplied_mac, expected_mac):
        raise ValueError("Seal receipt authentication failed (corrupt receipt or wrong key)")

    try:
        (
            magic,
            version,
            stream_id,
            record_count,
            file_count,
            record_root,
            file_root,
        ) = _RECEIPT_BODY.unpack(body)
    except struct.error as exc:  # pragma: no cover - length is fixed above
        raise ValueError("Malformed seal receipt") from exc

    if magic != SEAL_MAGIC or version != SEAL_VERSION:
        raise ValueError("Unsupported seal receipt format or version")
    if record_count < 0 or file_count < 0:
        raise ValueError("Seal receipt contains an invalid count")

    return {
        "stream_id": stream_id,
        "stream_id_hex": stream_id.hex(),
        "record_count": record_count,
        "file_count": file_count,
        "record_root": record_root,
        "file_root": file_root,
    }


def annotate_message(message, sequence, stream_id_hex):
    """Add the seal framing metadata to one serialized record.

    ``Logger.add(..., serialize=True)`` already produces one JSON object per
    record.  If a caller does not enable serialization, the plain message is
    wrapped in a JSON envelope so record boundaries remain unambiguous even
    when the formatted text contains newlines (for example a traceback).
    """
    if not isinstance(message, str):
        message = str(message)

    try:
        payload = json.loads(message)
    except (ValueError, TypeError):
        payload = {"__loguru_seal_payload__": message}

    if not isinstance(payload, dict):
        payload = {"__loguru_seal_payload__": message}

    payload[METADATA_KEY] = {
        "v": SEAL_VERSION,
        "sid": stream_id_hex,
        "seq": sequence,
    }

    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return encoded + "\n"


def replace_message_text(message, text):
    """Replace a Loguru ``Message``'s text while preserving its ``.record``.

    Rotation callables receive the formatted ``Message`` (a ``str`` subclass)
    and may inspect ``message.record`` (for example time-based rotation).  The
    seal framing changes the textual payload, so the replacement must remain
    the same message type with the original record attached.
    """
    record = getattr(message, "record", None)
    message_type = type(message)
    if message_type is str:
        return text

    try:
        sealed_message = message_type(text)
    except Exception:
        return text

    if record is not None:
        try:
            sealed_message.record = record
        except (AttributeError, TypeError):
            pass
    return sealed_message


class SealSink:
    """Sink proxy that assigns ordered seal sequences and observes failures."""

    def __init__(self, sink, controller):
        self._sink = sink
        self._controller = controller

    @property
    def encoding(self):
        return getattr(self._sink, "encoding", "utf-8")

    def write(self, message):
        return self._controller.write_message(self._sink, message)

    def stop(self):
        return self._sink.stop()

    def tasks_to_complete(self):
        return self._sink.tasks_to_complete()

    def __getattr__(self, name):
        return getattr(self._sink, name)


class SealController:
    """Stateful sender-side commitment for one sealed file handler."""

    def __init__(self, key, path, sink):
        validate_seal_key(key)
        self.key = key
        self.path = path
        self._sink = sink

        self.stream_id = os.urandom(STREAM_ID_SIZE)
        self.stream_id_hex = self.stream_id.hex()

        directory = os.path.dirname(path) or os.curdir
        os.makedirs(directory, exist_ok=True)
        basename = os.path.basename(path)
        self._lock_path = os.path.join(directory, "." + basename + ".seal.lock")

        self._thread_lock = threading.RLock()
        self._pending_lock = threading.Lock()
        self._pending = {}
        self._request_ids = itertools.count(1)

        self._next_sequence = 0
        self.record_count = 0
        self._record_hasher = hashlib.sha256()
        self._write_error = None
        self._receipt = None
        self._closed = False

        self._lock_fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        self._acquire_exclusive_lock()

    def _acquire_exclusive_lock(self):
        try:
            if fcntl is not None:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif msvcrt is not None:  # pragma: no cover - Windows only
                msvcrt.locking(self._lock_fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            os.close(self._lock_fd)
            self._lock_fd = None
            raise ValueError(
                "A sealed path is already exclusively owned by another process: %s" % self.path
            ) from None

    def close(self):
        """Release the cross-process lock and drop queued marker state."""
        if self._closed:
            return
        self._closed = True

        with self._pending_lock:
            pending = self._pending
            self._pending = {}
        for box in pending.values():
            box["event"].set()

        if self._lock_fd is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                elif msvcrt is not None:  # pragma: no cover - Windows only
                    msvcrt.locking(self._lock_fd, msvcrt.LK_UNLCK, 1)
            finally:
                try:
                    os.close(self._lock_fd)
                except OSError:
                    pass
                self._lock_fd = None

        try:
            os.unlink(self._lock_path)
        except OSError:
            pass

    def _record_error(self, exc):
        with self._thread_lock:
            if self._write_error is None:
                self._write_error = exc

    def write_message(self, sink, message):
        with self._thread_lock:
            sequence = self._next_sequence
            self._next_sequence += 1
            sealed_text = annotate_message(message, sequence, self.stream_id_hex)
            if sealed_text.endswith("\n"):
                line_bytes = sealed_text[:-1].encode("ascii")
            else:  # pragma: no cover - annotate_message always adds a newline
                line_bytes = sealed_text.encode("ascii")

        sealed_message = replace_message_text(message, sealed_text)
        try:
            sink.write(sealed_message)
        except Exception as exc:
            self._record_error(exc)
            raise

        with self._thread_lock:
            self.record_count += 1
            self._record_hasher.update(struct.pack(">Q", len(line_bytes)))
            self._record_hasher.update(line_bytes)

    # ------------------------------------------------------------------
    # Enqueued ordering marker, mirroring the audit-hold marker protocol.
    # ------------------------------------------------------------------

    def create_marker(self):
        request_id = next(self._request_ids)
        box = {"event": threading.Event(), "value": None, "error": None}
        with self._pending_lock:
            self._pending[request_id] = box
        return SealMarker(request_id)

    def discard_marker(self, request_id):
        with self._pending_lock:
            self._pending.pop(request_id, None)

    def wait_marker(self, request_id):
        with self._pending_lock:
            box = self._pending.get(request_id)
        if box is None:
            raise RuntimeError("Missing seal result for request %d" % request_id)
        box["event"].wait()
        error = box["error"]
        if error is not None:
            raise error
        return box["value"]

    def resolve_marker(self, marker):
        """Execute a queued seal marker in the writer thread."""
        with self._pending_lock:
            box = self._pending.pop(marker.request_id, None)

        try:
            receipt = self.seal()
        except Exception as exc:
            if box is not None:
                box["error"] = exc
        else:
            if box is not None:
                box["value"] = receipt
        finally:
            if box is not None:
                box["event"].set()

    def _collect_final_paths(self):
        patterns = getattr(self._sink, "_glob_patterns", [])
        paths = set()
        for pattern in patterns:
            for path in glob.glob(pattern):
                try:
                    is_file = os.path.isfile(path)
                except OSError:
                    is_file = False
                if is_file:
                    paths.add(os.path.abspath(path))
        return sorted(paths)

    def seal(self):
        """Close the sink, commit the stream and return the receipt.

        Any previously observed write/rotation error, or an error raised while
        closing/compressing the final files, is re-raised as ``OSError``.  The
        sink has still been asked to close; the owning ``Logger.seal`` call
        removes and stops the handler regardless of the outcome.
        """
        with self._thread_lock:
            if self._receipt is not None:
                return self._receipt

            error = self._write_error

            try:
                self._sink.stop()
            except OSError as exc:
                if error is None:
                    error = exc

            # Inventory and hashing are best-effort after a failure; the stored
            # I/O error always takes precedence and no receipt is issued.
            file_paths = self._collect_final_paths()
            file_digests = []
            inventory_error = None
            for path in file_paths:
                try:
                    logical_bytes = read_logical_bytes(path)
                except ValueError as exc:
                    inventory_error = OSError(str(exc))
                    break
                file_digests.append(hashlib.sha256(logical_bytes).digest())

            if error is None and inventory_error is not None:
                error = inventory_error

            if error is not None:
                if isinstance(error, OSError):
                    raise error
                raise OSError("A sealed log write, rotation, or close failed") from error

            record_root = self._record_hasher.digest()
            root = file_manifest_root(file_digests)
            receipt = encode_receipt(
                self.key,
                stream_id=self.stream_id,
                record_count=self.record_count,
                file_count=len(file_digests),
                record_root=record_root,
                file_root=root,
            )
            self._receipt = receipt
            self._final_paths = file_paths
            return receipt


def _parse_sealed_records(data, expected_stream_id_hex):
    """Return ``(sequence, exact_line_bytes)`` pairs in physical file order."""
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()

    records = []
    for line in lines:
        if not line.strip():
            raise ValueError("Sealed archive contains an empty record line")
        try:
            obj = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("Sealed archive contains an unreadable JSON record") from exc

        if not isinstance(obj, dict):
            raise ValueError("Sealed archive record is not a JSON object")

        metadata = obj.get(METADATA_KEY)
        if not isinstance(metadata, dict):
            raise ValueError("Sealed archive record is missing seal metadata")
        if metadata.get("v") != SEAL_VERSION:
            raise ValueError("Unsupported seal record version")
        if metadata.get("sid") != expected_stream_id_hex:
            raise ValueError("Sealed files belong to a different seal stream")

        sequence = metadata.get("seq")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("Sealed archive record has an invalid sequence number")

        records.append((sequence, line))

    return records


def verify_seal(paths, receipt, key):
    """Verify all delivered files against a seal receipt.

    Returns the number of authenticated records.  Every integrity, identity,
    ordering, completeness or duplication problem is reported as
    :class:`ValueError`.
    """
    validate_seal_key(key)
    envelope = parse_receipt(receipt, key)

    if isinstance(paths, (str, bytes, PathLike)) and not isinstance(paths, (str, bytes)):
        # A single path-like is convenient but the documented API takes a list.
        path_items = [paths]
    elif isinstance(paths, (str, bytes)):
        raise ValueError("'paths' must be a list of file paths, not a single path string")
    else:
        try:
            path_items = list(paths)
        except TypeError as exc:
            raise ValueError("'paths' must be an iterable of file paths") from exc

    file_digests = []
    file_groups = []
    seen_inodes = set()

    for item in path_items:
        if isinstance(item, PathLike):
            path = os.fspath(item)
        elif isinstance(item, (str, bytes)):
            path = os.fsdecode(item) if isinstance(item, bytes) else item
        else:
            raise ValueError("Sealed file paths must be strings or path-like objects")

        if "\x00" in path:
            raise ValueError("Sealed file path contains NUL characters")

        try:
            stat_result = os.stat(path)
        except OSError as exc:
            raise ValueError("Missing sealed archive file: %s" % path) from exc

        if not os.path.isfile(path):
            raise ValueError("Sealed path is not a regular file: %s" % path)

        file_identity = (stat_result.st_dev, stat_result.st_ino)
        if file_identity in seen_inodes:
            raise ValueError("Duplicate sealed archive file in paths: %s" % path)
        seen_inodes.add(file_identity)

        try:
            logical_bytes = read_logical_bytes(path)
        except ValueError as exc:
            raise ValueError("Cannot verify sealed archive file: %s" % path) from exc
        except OSError as exc:
            raise ValueError("Cannot read sealed archive file: %s" % path) from exc

        file_digests.append(hashlib.sha256(logical_bytes).digest())
        records = _parse_sealed_records(logical_bytes, envelope["stream_id_hex"])
        file_groups.append(records)

    if len(file_digests) != envelope["file_count"]:
        raise ValueError(
            "Sealed file count mismatch: receipt commits %d file(s), paths contains %d"
            % (envelope["file_count"], len(file_digests))
        )

    expected_file_root = file_manifest_root(file_digests)
    if not hmac.compare_digest(expected_file_root, envelope["file_root"]):
        raise ValueError(
            "Sealed file set mismatch: files are missing, duplicated, renamed content, or mixed"
        )

    # Files may be supplied in any order.  Their contiguous sequence ranges
    # identify the original generation order.  Inside each file the physical
    # line order is still enforced, so moving records/lines is detected.
    nonempty_groups = [group for group in file_groups if group]
    nonempty_groups.sort(key=lambda group: group[0][0])

    ordered_lines = []
    expected_sequence = 0
    for group in nonempty_groups:
        for sequence, line in group:
            if sequence != expected_sequence:
                raise ValueError("Sealed record order or sequence is invalid")
            expected_sequence += 1
            ordered_lines.append(line)

    if expected_sequence != envelope["record_count"]:
        raise ValueError(
            "Sealed record count mismatch: receipt commits %d record(s), found %d"
            % (envelope["record_count"], expected_sequence)
        )

    record_hasher = hashlib.sha256()
    for line in ordered_lines:
        record_hasher.update(struct.pack(">Q", len(line)))
        record_hasher.update(line)

    if not hmac.compare_digest(record_hasher.digest(), envelope["record_root"]):
        raise ValueError("Sealed record content mismatch: records were added, removed, or modified")

    return envelope["record_count"]
