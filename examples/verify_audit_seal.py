"""Command-line receiver for a Loguru sealed audit archive.

Example
-------
From the repository root::

    PYTHONPATH=. python3 examples/verify_audit_seal.py \
        --key-hex "$(cat handoff-bundle/seal-key.hex)" \
        --receipt handoff-bundle/receipt.bin \
        audit-stream/events.log audit-stream/events.*.log.gz

The file list may include empty files, rotated plain files and gzip archives.
Names and order do not matter; gzip content is decompressed automatically.
The command prints the authenticated record count and exits non-zero when
verification fails.
"""

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loguru import logger  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify a Loguru sealed audit archive against its receipt."
    )
    key_group = parser.add_mutually_exclusive_group(required=True)
    key_group.add_argument(
        "--key-hex",
        help="The 32-byte seal key encoded as 64 hexadecimal characters.",
    )
    key_group.add_argument(
        "--key-file",
        help="A file containing the raw 32-byte seal key.",
    )
    parser.add_argument("--receipt", required=True, help="Path to the binary receipt.")
    parser.add_argument(
        "paths",
        nargs="+",
        help="All final files in the sealed stream (renamed paths are accepted).",
    )
    return parser.parse_args(argv)


def load_key(args):
    if args.key_hex is not None:
        try:
            key = bytes.fromhex(args.key_hex)
        except ValueError as exc:
            raise SystemExit("--key-hex must contain 64 hexadecimal characters") from exc
    else:
        key = pathlib.Path(args.key_file).read_bytes()

    if len(key) != 32:
        raise SystemExit("The seal key must be exactly 32 bytes")
    return key


def main(argv=None):
    args = parse_args(argv)
    key = load_key(args)
    receipt = pathlib.Path(args.receipt).read_bytes()

    try:
        record_count = logger.verify_seal(args.paths, receipt, key=key)
    except ValueError as exc:
        print("Seal verification failed: %s" % exc, file=sys.stderr)
        return 1

    print("Verified %d audit record(s)" % record_count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
