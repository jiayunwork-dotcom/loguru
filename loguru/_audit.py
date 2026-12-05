"""Audit holds for the file sink.

This module implements the point-in-time preservation of the raw bytes of the
active file managed by a :class:`~loguru._file_sink.FileSink`.

An audit hold is identified by a (resolved log path, token) pair. The preserved
bytes are copied into a persistent, crash-safe store located next to the log
file so that they remain available after the handler is removed or the process
restarts. The store is never touched by the regular rotation, compression and
retention machinery of the file sink.
"""
import hashlib
import itertools
import os
import shutil
import threading
from collections import namedtuple

try:  # POSIX advisory locking, used to enforce a single process per path.
    import fcntl
except ImportError:  # pragma: no cover - only relevant on non-POSIX platforms
    fcntl = None

try:  # pragma: no cover - Windows only
    import msvcrt
except ImportError:
    msvcrt = None


# A marker pushed into the same write queue as log messages when ``enqueue=True``.
# It only carries primitive values so it can be pickled through the queue.
AuditMarker = namedtuple("AuditMarker", ["request_id", "token"])


def validate_audit_token(token):
    """Ensure an audit token is a non-empty string, raise ``ValueError`` otherwise."""
    if not isinstance(token, str) or len(token) == 0:
        raise ValueError("Audit token must be a non-empty string, not: %r" % (token,))
    return token


def validate_audit_config(options):
    """Validate the file sink options restricted by ``audit_holds=True``.

    The audit mode only supports the default append mode, the watch mechanism
    disabled, no compression (or ``"gz"``) and no retention (or a non-negative
    integer count). Any mismatch raises ``ValueError`` before the sink is built.
    """
    mode = options.get("mode", "a")
    if mode != "a":
        raise ValueError(
            "audit_holds=True requires the default append mode 'a', " "got mode=%r" % (mode,)
        )

    if options.get("watch", False):
        raise ValueError("audit_holds=True requires 'watch' to be disabled")

    compression = options.get("compression")
    if compression is not None and compression != "gz":
        raise ValueError(
            "audit_holds=True only supports compression omitted or set to 'gz', "
            "got compression=%r" % (compression,)
        )

    retention = options.get("retention")
    if retention is not None:
        if not isinstance(retention, int) or retention < 0:
            raise ValueError(
                "audit_holds=True only supports retention omitted or set to a "
                "non-negative integer, got retention=%r" % (retention,)
            )


class AuditController:
    """Own the persistent hold store of one audit-enabled file handler."""

    def __init__(self, sink, path):
        self._sink = sink
        self.path = os.path.abspath(os.fspath(path))

        directory = os.path.dirname(self.path) or os.curdir
        basename = os.path.basename(self.path)
        self._root = os.path.join(directory, "." + basename + ".audit")
        self._holds_dir = os.path.join(self._root, "holds")
        self._released_dir = os.path.join(self._root, "released")
        self._staging_dir = os.path.join(self._root, "staging")
        self._lock_path = os.path.join(self._root, "lock")

        os.makedirs(self._holds_dir, exist_ok=True)
        os.makedirs(self._released_dir, exist_ok=True)
        os.makedirs(self._staging_dir, exist_ok=True)

        # Remove staging leftovers from a process killed during a previous hold.
        for name in os.listdir(self._staging_dir):
            shutil.rmtree(os.path.join(self._staging_dir, name), ignore_errors=True)

        self._thread_lock = threading.Lock()
        self._pending = {}
        self._pending_lock = threading.Lock()
        self._request_ids = itertools.count(1)
        self._closed = False

        # Exclusive cross-process occupation of the fixed path. The lock file is
        # released automatically by the kernel when the process exits.
        self._lock_fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        self._acquire_exclusive_lock()

    def _acquire_exclusive_lock(self):
        try:
            if fcntl is not None:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif msvcrt is not None:  # pragma: no cover - Windows only
                msvcrt.locking(self._lock_fd, msvcrt.LK_NBLCK, 1)
            # Without any locking primitive there is nothing more to enforce.
        except OSError:
            os.close(self._lock_fd)
            self._lock_fd = None
            raise ValueError(
                "Audit holds are already enabled for path '%s' by another " "process" % (self.path,)
            ) from None

    def close(self):
        """Release the exclusive lock and drop in-memory request state."""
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
                os.close(self._lock_fd)
                self._lock_fd = None

    @staticmethod
    def _token_key(token):
        # Hash the token so arbitrary characters (slashes, NUL, unicode, ...)
        # map to a safe, fixed-size filesystem entry name.
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _active_dir(self, key):
        return os.path.join(self._holds_dir, key)

    def _snapshot_path(self, key):
        return os.path.join(self._holds_dir, key, "snapshot.bin")

    def _released_marker(self, key):
        return os.path.join(self._released_dir, key)

    def capture_active_bytes(self):
        """Return the raw bytes currently held by the file sink.

        The sink file is flushed first so every bytes written through the
        handler is visible to the independent read performed here. When the
        active file does not exist yet (``delay=True`` and no write happened),
        an empty bytes object is returned.
        """
        file_object = getattr(self._sink, "_file", None)
        if file_object is not None:
            file_object.flush()

        active_path = getattr(self._sink, "_file_path", None)
        if not active_path or not os.path.exists(active_path):
            return b""

        with open(active_path, "rb") as handle:
            return handle.read()

    def hold(self, token):
        """Create a hold for ``token``.

        Returns ``True`` when the snapshot was created for the first time,
        ``False`` when the same path/token already has an active hold (the
        previous content is kept). Raises ``ValueError`` when the token was
        previously released and ``OSError`` on disk failures.
        """
        validate_audit_token(token)
        key = self._token_key(token)

        with self._thread_lock:
            if os.path.exists(self._released_marker(key)):
                raise ValueError("Audit token %r was released and cannot be used again" % (token,))

            snapshot_path = self._snapshot_path(key)
            if os.path.isfile(snapshot_path):
                return False

            data = self.capture_active_bytes()

            staging_name = "%s-%d-%d" % (key, os.getpid(), next(self._request_ids))
            staging_dir = os.path.join(self._staging_dir, staging_name)
            os.makedirs(staging_dir)
            temporary_path = os.path.join(staging_dir, "snapshot.bin.tmp")
            final_snapshot_path = os.path.join(staging_dir, "snapshot.bin")

            try:
                with open(temporary_path, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.rename(temporary_path, final_snapshot_path)
                # The directory rename is the atomic commit point: either the
                # whole hold entry is visible or none of it is.
                os.rename(staging_dir, self._active_dir(key))
            except BaseException:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise

            return True

    def read(self, token):
        """Return the preserved bytes for ``token`` or raise ``KeyError``."""
        validate_audit_token(token)
        key = self._token_key(token)
        snapshot_path = self._snapshot_path(key)

        if not os.path.isfile(snapshot_path):
            raise KeyError(token)

        with open(snapshot_path, "rb") as handle:
            return handle.read()

    def release(self, token):
        """End the hold for ``token``.

        Returns ``True`` when an active hold was released, ``False`` when there
        was no active hold. The state flip is an atomic rename so a disk error
        leaves the original entry intact.
        """
        validate_audit_token(token)
        key = self._token_key(token)

        with self._thread_lock:
            active_dir = self._active_dir(key)
            snapshot_path = self._snapshot_path(key)

            if not os.path.isdir(active_dir) or not os.path.isfile(snapshot_path):
                return False

            released_marker = self._released_marker(key)
            # Atomic transition from an active hold to a released tombstone.
            os.rename(active_dir, released_marker)

            # The preserved bytes are no longer needed for this token; remove
            # them best-effort while keeping the tombstone which forbids reuse.
            try:
                os.remove(os.path.join(released_marker, "snapshot.bin"))
            except OSError:
                pass

            return True

    # ------------------------------------------------------------------
    # Enqueued ordering: a marker is inserted in the handler write queue and
    # processed by the dedicated writer thread after every preceding message.
    # The result is handed back to the calling thread through a pending box.
    # ------------------------------------------------------------------

    def create_marker(self, token):
        request_id = next(self._request_ids)
        box = {"event": threading.Event(), "value": None, "error": None}
        with self._pending_lock:
            self._pending[request_id] = box
        return AuditMarker(request_id, token)

    def discard_marker(self, request_id):
        with self._pending_lock:
            self._pending.pop(request_id, None)

    def wait_marker(self, request_id):
        with self._pending_lock:
            box = self._pending.get(request_id)
        if box is None:
            raise RuntimeError("Missing audit hold result for request %d" % request_id)
        box["event"].wait()
        error = box["error"]
        if error is not None:
            raise error
        return box["value"]

    def resolve_marker(self, marker):
        """Execute a queued marker in the writer thread and report its result."""
        with self._pending_lock:
            box = self._pending.pop(marker.request_id, None)

        try:
            value = self.hold(marker.token)
        except Exception as exc:  # Reported back to the waiting caller.
            if box is not None:
                box["error"] = exc
        else:
            if box is not None:
                box["value"] = value
        finally:
            if box is not None:
                box["event"].set()
