"""Seal an audit-log archive and verify it during handoff.

This example demonstrates the complete workflow described in the audit seal
interface:

1. Generate a fresh 32-byte key and keep it outside the archive.
2. Add a one-shot sealed file sink with ``serialize=True`` and the restricted
   append-only configuration.
3. Write the audit records and call ``logger.seal(handler_id)`` to close the
   receiver and obtain a compact receipt (at most 256 bytes).
4. Collect every file left by the stream (including empty and ``.gz`` files).
5. Simulate transport/rename by copying the files to a receiver directory with
   unrelated names and reversing the path list.
6. Verify the renamed/reordered bundle with ``logger.verify_seal``.
7. Show that a corrupted receipt is rejected with ``ValueError``.

Run from the repository root with the local package on ``PYTHONPATH``::

    PYTHONPATH=. python3 examples/audit_seal_handoff.py

In a real deployment, transfer the archive directory and ``receipt.bin`` to
the receiver through the archive channel, and transfer ``key`` through a
separate secret channel (for example a KMS, secret manager, or encrypted key
file).  The key must never be stored next to the logs.
"""

import os
import secrets
import shutil
import tempfile
from pathlib import Path

from loguru import logger


def collect_stream_files(archive_dir):
    """Return all regular files produced by the dedicated stream directory."""
    archive_dir = Path(archive_dir)
    return sorted(
        path for path in archive_dir.iterdir() if path.is_file() and not path.name.startswith(".")
    )


def main():
    # The example uses a fresh temporary handoff workspace.  In production this
    # is normally a fixed directory owned by the logging process and delivered as
    # a single archive bundle.
    workspace = Path(tempfile.mkdtemp(prefix="loguru-audit-seal-handoff-"))
    archive_dir = workspace / "audit-stream"
    stream_path = archive_dir / "events.log"
    bundle_dir = workspace / "handoff-bundle"
    receiver_dir = workspace / "received-files"
    bundle_dir.mkdir()
    receiver_dir.mkdir()

    # A 32-byte key is required by the seal API.  Do not hard-code a production
    # key; load it from a secret store or a mode-0600 key file.
    key = secrets.token_bytes(32)

    # Start from an empty logger for this standalone demonstration (the package
    # normally adds a stderr handler at import time).
    logger.remove()

    handler_id = logger.add(
        stream_path,
        format="{message}",
        serialize=True,  # One unambiguous JSON record per output line.
        enqueue=True,  # Seal marker is ordered after all queued records.
        rotation=256,  # Small limit in the demo; use a size/time policy in prod.
        compression="gz",  # Only None or "gz" is accepted by seal mode.
        seal_key=key,
    )

    events = [
        ("user.login", "alice", "success"),
        ("user.login", "bob", "failure"),
        ("policy.change", "carol", "approved"),
        ("data.export", "alice", "requested"),
        ("data.export", "alice", "completed"),
    ]
    for event_type, actor, outcome in events:
        logger.bind(actor=actor, outcome=outcome).info(
            "audit event: {} by {} ({})", event_type, actor, outcome
        )

    # Closes this receiver, flushes/rotates/compresses all preceding writes,
    # and returns the HMAC-authenticated receipt.  The handler id is consumed.
    receipt = logger.seal(handler_id)
    assert len(receipt) <= 256

    stream_files = collect_stream_files(archive_dir)
    print("Sealed stream directory :", archive_dir)
    print("Final stream files      :", [path.name for path in stream_files])
    print("Receipt size            :", len(receipt), "bytes")

    # The receipt travels with the archive manifest; the key travels out of band.
    receipt_path = bundle_dir / "receipt.bin"
    receipt_path.write_bytes(receipt)
    key_path = bundle_dir / "seal-key.hex"
    key_path.write_text(key.hex(), encoding="ascii")
    os.chmod(key_path, 0o600)

    # Simulate the receiver copying every delivered file, renaming them without
    # preserving extensions, and passing the list in reverse order.
    receiver_paths = []
    for index, source in enumerate(reversed(stream_files)):
        target = receiver_dir / ("audit-package-%03d.dat" % index)
        shutil.copy2(source, target)
        receiver_paths.append(str(target))

    record_count = logger.verify_seal(receiver_paths, receipt, key=key)
    assert record_count == len(events)
    print("Verified records        :", record_count)
    print("Renamed/reordered files :", len(receiver_paths))

    # A receiver in another process can perform exactly the same call using
    # only the files, receipt and key.  The implementation decompresses gzip
    # members from their magic bytes, so file extensions are irrelevant.

    # Integrity failures are always reported as ValueError.
    corrupted_receipt = receipt[:-1] + bytes([receipt[-1] ^ 0xFF])
    try:
        logger.verify_seal(receiver_paths, corrupted_receipt, key=key)
    except ValueError as exc:
        print("Corrupt receipt rejected:", exc)
    else:
        raise AssertionError("Corrupt receipt was accepted")

    try:
        logger.verify_seal(receiver_paths, receipt, key=b"0" * 32)
    except ValueError as exc:
        print("Wrong key rejected      :", exc)
    else:
        raise AssertionError("Wrong key was accepted")

    print("\nHandoff bundle prepared  :", bundle_dir)
    print("Receiver files copied to :", receiver_dir)
    print("Example completed successfully. Workspace:", workspace)
    print(
        "For a real cross-process check, run:\n"
        "  python examples/verify_audit_seal.py --key-hex <key> "
        "--receipt %s <files...>" % receipt_path
    )


if __name__ == "__main__":
    main()
