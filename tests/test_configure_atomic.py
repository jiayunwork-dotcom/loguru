"""Regression tests for the ``atomic=True`` mode of :meth:`Logger.configure`.

The atomic mode prepares a whole replacement handler group (opening fixed file
sinks immediately in append mode and starting ``enqueue`` writer threads) while
the previous receivers and default ``extra`` keep working, then publishes the
new configuration with a single swap. These tests cover:

* the strict parameter validation (``ValueError`` for every condition that
  the atomic mode restricts);
* the original failure mode: a later new sink failing must not have removed
  the old receivers or published the earlier new sinks;
* cleanup of files and queues opened/started for a failed preparation;
* a blocking file ``opener`` not stalling logs written to the old receivers;
* consistent routing of logs overlapping the switch (one generation per log,
  no missing, duplicated or split delivery);
* draining of messages already queued into retired handler queues by
  :meth:`Logger.complete`;
* the audit-receiver switching scenario with the ``audit_holds`` store.

The tests reuse the repository conventions: the autouse ``reset_logger``
fixture, the ``writer`` sink fixture, ``tmp_path`` file sinks with
``format="{message}"`` and the same ``enqueue=True`` queue machinery as
``test_add_option_enqueue.py`` / ``test_audit_holds.py``.
"""
import io
import logging
import os
import threading
import time

import pytest

from loguru import logger

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _writer_thread_count():
    return sum(
        1
        for thread in threading.enumerate()
        if thread.name.startswith("loguru-writer-") and thread.is_alive()
    )


def _wait_for_writer_threads(expected, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _writer_thread_count() == expected:
            return
        time.sleep(0.01)
    raise AssertionError(
        "Expected %d live loguru writer threads, got %d" % (expected, _writer_thread_count())
    )


class _SyncCallableSink:
    """A plain synchronous callable object without a ``write`` method."""

    def __init__(self):
        self.lines = []

    def __call__(self, message):
        self.lines.append(str(message))


class _AsyncCallableSink:
    async def __call__(self, message):
        return None


async def _async_function_sink(message):
    return None


def _tracking_opener(opened_fds):
    """Return an opener recording the file descriptors it creates."""

    def opener(path, flags):
        fd = os.open(path, flags)
        opened_fds.append(fd)
        return fd

    return opener


# ---------------------------------------------------------------------------
# Validation of the new "atomic" argument itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_atomic", [None, 0, 1, 2, 1.0, "true", "false", object()])
def test_atomic_argument_must_be_a_boolean(bad_atomic):
    with pytest.raises(ValueError):
        logger.configure(
            handlers=[{"sink": lambda message: None}],
            extra={},
            atomic=bad_atomic,
        )


def test_atomic_false_and_omitted_keep_legacy_behavior(writer):
    # Explicit False must follow the historical configure path, including the
    # usual "remove all previous handlers first" semantics.
    first_id = logger.add(writer, format="first:{message}")
    assert first_id == 0

    ids = logger.configure(
        handlers=[{"sink": writer, "format": "second:{message}"}],
        extra={"a": 1},
        atomic=False,
    )

    assert ids == [1]
    logger.info("hello")
    assert writer.read() == "second:hello\n"

    with pytest.raises(ValueError):
        logger.remove(first_id)  # The legacy configure removed id 0.

    # The default path (atomic omitted) is unchanged as well.
    logger.configure(handlers=[{"sink": writer, "format": "third:{message}"}])
    logger.info("world")
    assert writer.read() == "second:hello\nthird:world\n"


# ---------------------------------------------------------------------------
# Structural validation of the atomic configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("handlers", [None, [], (), "handlers", {}, 42, [None], [42]])
def test_atomic_requires_non_empty_list_of_dicts(handlers):
    with pytest.raises(ValueError):
        logger.configure(handlers=handlers, extra={}, atomic=True)


@pytest.mark.parametrize("extra", [None, [], (), "extra", 1, 1.5, object()])
def test_atomic_requires_dict_extra(extra):
    with pytest.raises(ValueError):
        logger.configure(
            handlers=[{"sink": lambda message: None}],
            extra=extra,
            atomic=True,
        )


@pytest.mark.parametrize(
    "other_params",
    [
        {"levels": [{"name": "NEW", "no": 13}]},
        {"patcher": lambda record: None},
        {"activation": [("", False)]},
        {"levels": [], "patcher": None, "activation": None},
    ],
)
def test_atomic_rejects_levels_patcher_and_activation(other_params):
    with pytest.raises(ValueError):
        logger.configure(
            handlers=[{"sink": lambda message: None}],
            extra={},
            atomic=True,
            **other_params,
        )


def test_atomic_accepts_explicit_none_for_other_config_params(writer):
    ids = logger.configure(
        handlers=[{"sink": writer, "format": "{message}"}],
        extra={"k": "v"},
        levels=None,
        patcher=None,
        activation=None,
        atomic=True,
    )
    assert len(ids) == 1
    logger.info("ok")
    assert writer.read() == "ok\n"


@pytest.mark.parametrize(
    "sink",
    [
        io.StringIO(),
        logging.StreamHandler(),
        _async_function_sink,
        _AsyncCallableSink(),
        object(),
        123,
    ],
)
def test_atomic_rejects_unsupported_sink_kinds(sink):
    with pytest.raises(ValueError):
        logger.configure(handlers=[{"sink": sink}], extra={}, atomic=True)


def test_atomic_accepts_sync_callables_and_fixed_paths(writer, tmp_path):
    callable_sink = _SyncCallableSink()
    file_path = tmp_path / "atomic-ok.log"

    ids = logger.configure(
        handlers=[
            {"sink": writer, "format": "{message}"},
            {"sink": callable_sink, "format": "{message}"},
            {"sink": file_path, "format": "{message}"},
            {"sink": lambda message: None, "enqueue": True, "format": "{message}"},
        ],
        extra={"service": "demo"},
        atomic=True,
    )

    assert len(ids) == 4
    assert ids == sorted(ids)
    assert all(isinstance(handler_id, int) for handler_id in ids)

    logger.info("routed")
    logger.complete()

    assert writer.read() == "routed\n"
    assert callable_sink.lines == ["routed\n"]
    assert file_path.read_text() == "routed\n"


@pytest.mark.parametrize(
    "options",
    [
        {"audit_holds": True},
        {"audit_holds": 1},
        {"mode": "w"},
        {"mode": "x"},
        {"mode": "r"},
        {"mode": "a+"},
        {"mode": "wb"},
        {"delay": True},
        {"delay": 1},
    ],
)
def test_atomic_rejects_audit_holds_and_non_append_delayed_files(tmp_path, options):
    path = tmp_path / "restricted.log"
    with pytest.raises(ValueError):
        logger.configure(
            handlers=[{"sink": path, "format": "{message}", **options}],
            extra={},
            atomic=True,
        )

    # A rejected audit configuration must not create its store.
    assert not (tmp_path / ".restricted.log.audit").exists()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mode": "a"},
        {"delay": False},
        {"mode": "a", "delay": False},
        {"audit_holds": False},
        {"encoding": "utf-8", "buffering": 1},
    ],
)
def test_atomic_accepts_default_append_immediate_files(tmp_path, options):
    path = tmp_path / "append-ok.log"
    ids = logger.configure(
        handlers=[{"sink": path, "format": "{message}", **options}],
        extra={},
        atomic=True,
    )

    # The file must already exist because it was opened during preparation.
    assert path.exists()
    logger.info("appended")
    assert path.read_text() == "appended\n"
    logger.remove(ids[0])


def test_atomic_invalid_add_arguments_still_raise_add_exceptions(writer):
    # Conditions outside the atomic restriction list are validated through the
    # exact same builder as add(), so their usual exceptions are preserved.
    with pytest.raises(ValueError, match="does not exist"):
        logger.configure(
            handlers=[{"sink": writer, "level": "NOT_A_REAL_LEVEL"}],
            extra={},
            atomic=True,
        )

    with pytest.raises(TypeError):
        logger.configure(
            handlers=[{"sink": writer, "filter": 12345}],
            extra={},
            atomic=True,
        )

    with pytest.raises(TypeError):
        logger.configure(
            handlers=[{"sink": writer, "unexpected_option": 1}],
            extra={},
            atomic=True,
        )


def test_atomic_handler_dict_without_sink_raises_add_type_error():
    # The atomic validator only enforces the restricted sink *kinds*; a missing
    # sink argument remains the usual add()/**params TypeError.
    with pytest.raises(TypeError):
        logger.configure(handlers=[{}], extra={}, atomic=True)


# ---------------------------------------------------------------------------
# The original bug: a later new file fails while the old receivers are live
# ---------------------------------------------------------------------------


def test_atomic_failed_second_file_keeps_old_receivers_and_extra(tmp_path):
    old_file = tmp_path / "old-audit.log"
    old_id = logger.add(old_file, format="{extra[env]}:{message}")
    logger.configure(extra={"env": "old"})

    logger.info("before-failure")
    assert old_file.read_text() == "old:before-failure\n"

    first_new = tmp_path / "new-first.log"
    blocker = tmp_path / "a-regular-file-blocking-a-directory"
    blocker.write_text("not a directory")
    second_bad = blocker / "new-second.log"

    with pytest.raises(OSError):
        logger.configure(
            handlers=[
                {"sink": first_new, "format": "{message}"},
                {"sink": second_bad, "format": "{message}"},
            ],
            extra={"env": "new"},
            atomic=True,
        )

    # The old handler id and default extra are still the live configuration.
    assert old_id in logger._core.handlers
    assert logger._core.extra == {"env": "old"}

    logger.info("after-failure")
    assert old_file.read_text() == "old:before-failure\nold:after-failure\n"

    # The first new file was opened during preparation but rolled back: it
    # exists, is empty and was never published to receive logs.
    assert first_new.exists()
    assert first_new.read_bytes() == b""

    # The old id remains removable through the regular API.
    logger.remove(old_id)
    assert old_id not in logger._core.handlers


def test_atomic_failure_releases_prepared_files_and_queue_threads(tmp_path):
    old_lines = []
    old_id = logger.add(
        lambda message: old_lines.append(str(message)),
        format="{message}",
        enqueue=True,
    )
    _wait_for_writer_threads(1)

    staged_queue_lines = []
    staged_file = tmp_path / "staged-file.log"
    opened_fds = []
    blocker = tmp_path / "blocker-file"
    blocker.write_text("x")
    failing_path = blocker / "cannot-open.log"

    with pytest.raises(OSError):
        logger.configure(
            handlers=[
                {
                    "sink": lambda message: staged_queue_lines.append(str(message)),
                    "format": "{message}",
                    "enqueue": True,
                },
                {
                    "sink": staged_file,
                    "format": "{message}",
                    "opener": _tracking_opener(opened_fds),
                },
                {"sink": failing_path, "format": "{message}"},
            ],
            extra={},
            atomic=True,
        )

    # The queue started for the first prepared handler was stopped (its writer
    # thread joined); only the pre-existing old handler queue remains.
    _wait_for_writer_threads(1)

    # The file opened for the second prepared handler was closed by rollback,
    # which also closes the descriptor returned by the custom opener.
    assert len(opened_fds) == 1
    for fd in opened_fds:
        with pytest.raises(OSError):
            os.fstat(fd)

    # No log ever reached a staged handler.
    assert staged_queue_lines == []

    # The old enqueued receiver keeps delivering through its own queue.
    logger.info("old-still-delivering")
    logger.complete()
    assert old_lines == ["old-still-delivering\n"]
    assert old_id in logger._core.handlers

    logger.remove(old_id)
    _wait_for_writer_threads(0)


def test_atomic_failure_keeps_old_enqueued_queue_delivering(tmp_path):
    old_lines = []
    old_id = logger.add(
        lambda message: old_lines.append(str(message)),
        format="{message}",
        enqueue=True,
    )

    with pytest.raises(ValueError):
        logger.configure(
            handlers=[{"sink": tmp_path / "bad-level.log", "level": "BOGUS_LEVEL"}],
            extra={},
            atomic=True,
        )

    logger.info("queued-after-failure")
    logger.complete()

    assert old_lines == ["queued-after-failure\n"]
    assert old_id in logger._core.handlers
    logger.remove(old_id)


# ---------------------------------------------------------------------------
# Preparation must not block the old configuration
# ---------------------------------------------------------------------------


def test_atomic_blocking_opener_does_not_block_old_logging(tmp_path):
    old_lines = []
    logger.add(lambda message: old_lines.append(str(message)), format="{extra[gen]}|{message}")
    logger.configure(extra={"gen": "old"})

    entered = threading.Event()
    release = threading.Event()

    def blocking_opener(path, flags):
        entered.set()
        if not release.wait(10):  # pragma: no cover - safety timeout
            raise RuntimeError("blocking opener was never released")
        return os.open(path, flags)

    outcome = {}

    def switch():
        try:
            outcome["ids"] = logger.configure(
                handlers=[
                    {"sink": tmp_path / "block-1.log", "format": "{message}"},
                    {
                        "sink": tmp_path / "block-2.log",
                        "format": "{message}",
                        "opener": blocking_opener,
                    },
                ],
                extra={"gen": "new"},
                atomic=True,
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome["error"] = exc

    switch_thread = threading.Thread(target=switch, daemon=True)
    switch_thread.start()

    try:
        assert entered.wait(5)
        # Preparation is stuck inside the new file opener; a log call aimed at
        # the old synchronous receiver must still complete immediately.
        logger.info("during-preparation")
        assert "old|during-preparation\n" in old_lines

        release.set()
        switch_thread.join(10)
        assert not switch_thread.is_alive()
        assert "error" not in outcome, outcome.get("error")
        assert len(outcome["ids"]) == 2

        # After the successful swap only the new configuration receives logs.
        logger.info("after-switch")
        assert (tmp_path / "block-1.log").read_text() == "after-switch\n"
        assert (tmp_path / "block-2.log").read_text() == "after-switch\n"
        assert all(line.startswith("old|") for line in old_lines)
    finally:
        release.set()
        switch_thread.join(5)
        logger.remove()


# ---------------------------------------------------------------------------
# Successful switch semantics
# ---------------------------------------------------------------------------


def test_atomic_switch_returns_ordered_ids_and_replaces_configuration(writer, tmp_path):
    old_id = logger.add(writer, format="{extra[svc]}:{message}")
    logger.configure(extra={"svc": "old"})

    logger.info("old-message")
    assert writer.read() == "old:old-message\n"

    new_file = tmp_path / "new-receiver.log"
    filtered_lines = []

    new_ids = logger.configure(
        handlers=[
            {"sink": new_file, "format": "{extra[svc]}:{message}", "level": "INFO"},
            {
                "sink": lambda message: filtered_lines.append(str(message)),
                "format": "{extra[svc]}:{message}",
                "filter": lambda record: record["extra"].get("Audit", False),
            },
        ],
        extra={"svc": "new"},
        atomic=True,
    )

    assert len(new_ids) == 2
    assert new_ids == sorted(new_ids)
    assert all(new_id != old_id for new_id in new_ids)

    # The previous identifier is no longer an active handler id.
    with pytest.raises(ValueError):
        logger.remove(old_id)

    logger.info("plain")
    logger.bind(Audit=True).info("audited")
    logger.complete()

    # Each new handler applies its own level / filter / format.
    assert new_file.read_text() == "new:plain\nnew:audited\n"
    assert filtered_lines == ["new:audited\n"]

    # The retired old receiver received nothing after the swap.
    assert writer.read() == "old:old-message\n"


def test_atomic_complete_drains_messages_in_retired_old_queue(tmp_path):
    old_queue = []

    def slow_old_sink(message):
        time.sleep(0.02)  # Give the completion barrier something to wait for.
        old_queue.append(str(message))

    old_id = logger.add(slow_old_sink, format="{message}", enqueue=True)
    logger.info("old-before-1")
    logger.info("old-before-2")

    new_queue = []
    new_ids = logger.configure(
        handlers=[
            {
                "sink": lambda message: new_queue.append(str(message)),
                "format": "{message}",
                "enqueue": True,
            }
        ],
        extra={"generation": "v2"},
        atomic=True,
    )

    logger.info("new-after")

    # complete() must flush both the current queue and the retired old queue,
    # including messages whose logging calls returned before complete started.
    logger.complete()

    assert old_queue == ["old-before-1\n", "old-before-2\n"]
    assert new_queue == ["new-after\n"]

    with pytest.raises(ValueError):
        logger.remove(old_id)

    # Removing every handler also stops the retired queue threads.
    logger.remove()
    _wait_for_writer_threads(0)
    assert len(new_ids) == 1 and isinstance(new_ids[0], int) and new_ids[0] != old_id


# ---------------------------------------------------------------------------
# Overlapping writes: one consistent generation per log, no loss/dup/split
# ---------------------------------------------------------------------------


def test_atomic_switch_overlapping_writes_are_routed_exactly_once(tmp_path):
    old_file = tmp_path / "overlap-old.log"
    new_file = tmp_path / "overlap-new.log"
    old_queue = []
    new_queue = []

    logger.configure(
        handlers=[
            {"sink": old_file, "format": "{extra[gen]}:{message}"},
            {
                "sink": lambda message: old_queue.append(str(message).strip()),
                "format": "{extra[gen]}:{message}",
                "enqueue": True,
            },
        ],
        extra={"gen": "old"},
    )

    message_count = 200

    def producer():
        for index in range(message_count):
            logger.info("msg-%04d" % index)
            if index % 25 == 0:
                time.sleep(0.002)

    producer_thread = threading.Thread(target=producer)
    producer_thread.start()
    # Let some writes reach the old generation before the switch.
    time.sleep(0.02)

    logger.configure(
        handlers=[
            {"sink": new_file, "format": "{extra[gen]}:{message}"},
            {
                "sink": lambda message: new_queue.append(str(message).strip()),
                "format": "{extra[gen]}:{message}",
                "enqueue": True,
            },
        ],
        extra={"gen": "new"},
        atomic=True,
    )

    producer_thread.join(10)
    assert not producer_thread.is_alive()

    # Drain current and retired queues before inspecting outputs.
    logger.complete()

    old_file_lines = [line.strip() for line in old_file.read_text().splitlines()]
    new_file_lines = [line.strip() for line in new_file.read_text().splitlines()]
    all_lines = old_file_lines + old_queue + new_file_lines + new_queue

    # Every logging call was dispatched to exactly the two handlers of its
    # generation (one file + one queued callable).
    assert len(all_lines) == 2 * message_count

    counts = {}
    prefixes = {}
    for line in all_lines:
        prefix, message = line.split(":", 1)
        counts[message] = counts.get(message, 0) + 1
        prefixes.setdefault(message, set()).add(prefix)

    assert len(counts) == message_count
    for index in range(message_count):
        message = "msg-%04d" % index
        assert counts[message] == 2, (message, counts[message])
        # The default extra and the whole handler group come from one generation.
        assert prefixes[message] == {"old"} or prefixes[message] == {"new"}

    # Each receiver group only ever sees its own generation's prefix.
    assert all(line.startswith("old:") for line in old_file_lines + old_queue)
    assert all(line.startswith("new:") for line in new_file_lines + new_queue)

    # File and queue copies of a generation agree on the number of messages.
    assert len(old_file_lines) == len(old_queue)
    assert len(new_file_lines) == len(new_queue)
    assert len(old_file_lines) + len(new_file_lines) == message_count

    logger.remove()
    _wait_for_writer_threads(0)


# ---------------------------------------------------------------------------
# Audit receiver switching with the audit_holds persistence store
# ---------------------------------------------------------------------------


def test_atomic_switch_audit_receiver_keeps_hold_readable(tmp_path):
    old_audit_path = tmp_path / "audit-v1.log"
    new_audit_path = tmp_path / "audit-v2.log"

    old_id = logger.configure(
        handlers=[
            {
                "sink": old_audit_path,
                "format": "{extra[service]} {message}",
                "audit_holds": True,
                "enqueue": True,
            }
        ],
        extra={"service": "billing"},
    )[0]

    logger.info("audit-before-hold")
    logger.complete()
    assert logger.audit_hold(old_id, "switch-token") is True
    held_bytes = logger.audit_read(old_id, "switch-token")
    assert held_bytes == b"billing audit-before-hold\n"

    # Switch the audit receiver atomically; the new receiver is a plain file
    # (audit_holds is intentionally unavailable inside atomic mode).
    new_ids = logger.configure(
        handlers=[
            {"sink": new_audit_path, "format": "{extra[service]} {message}", "enqueue": True}
        ],
        extra={"service": "billing"},
        atomic=True,
    )
    assert len(new_ids) == 1

    logger.info("audit-after-switch")
    logger.complete()

    assert new_audit_path.read_bytes() == b"billing audit-after-switch\n"
    with pytest.raises(ValueError):
        logger.remove(old_id)

    # Shut everything down: this stops the retired audit handler and releases
    # its exclusive store lock.
    logger.remove()
    _wait_for_writer_threads(0)

    # The hold snapshot persisted independently of the receiver switch and is
    # readable again through a brand-new audit handler on the old path.
    reopened_id = logger.add(old_audit_path, format="{message}", audit_holds=True)
    try:
        assert logger.audit_read(reopened_id, "switch-token") == held_bytes
    finally:
        logger.remove(reopened_id)
