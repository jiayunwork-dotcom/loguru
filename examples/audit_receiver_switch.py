"""Demonstrate an atomic, rollback-safe switch of the audit log receiver.

The scenario mirrors a service that must replace its audit sink while it is
running:

1. The generation-1 receiver is an ``audit_holds=True`` file with an
   ``enqueue=True`` writer queue. A point-in-time hold is taken before the
   switch.
2. A first ``configure(atomic=True)`` attempt fails while opening the second
   new sink. The preparation is discarded: the old receiver, its queue and the
   old default ``extra`` keep working, and the files/queues opened for the
   failed attempt are closed.
3. A second ``configure(atomic=True)`` publishes the generation-2 receivers
   (a new append-only audit file plus a synchronous SIEM-forwarding function)
   and the new default ``extra`` in one swap. The old handler id becomes
   invalid for ``logger.remove()``.
4. ``logger.complete()`` flushes every log call that had already returned,
   including messages still sitting in the retired generation-1 queue.
5. The audit hold taken before the switch remains readable from the persistent
   audit store, even through a freshly re-opened audit handler on the old path.

Run from the repository root with the local package on ``PYTHONPATH``::

    PYTHONPATH=. python3 examples/audit_receiver_switch.py
"""
import os
import tempfile

from loguru import logger


def main():
    workdir = tempfile.mkdtemp(prefix="loguru-audit-switch-")
    old_audit_path = os.path.join(workdir, "audit-v1.log")
    new_audit_path = os.path.join(workdir, "audit-v2.log")
    broken_path = os.path.join(workdir, "audit-broken.log")

    # Start from an empty logger (the package auto-adds a stderr handler).
    logger.remove()

    # ------------------------------------------------------------------
    # Generation 1: the current audit receiver, with a point-in-time hold.
    # ------------------------------------------------------------------
    old_id = logger.configure(
        handlers=[
            {
                "sink": old_audit_path,
                "format": "{time:HH:mm:ss} {extra[service]} {level} {message}",
                "audit_holds": True,
                "enqueue": True,
            }
        ],
        extra={"service": "billing-audit", "generation": "v1"},
    )[0]

    logger.info("audit event #1: invoice created")
    logger.info("audit event #2: payment received")
    logger.complete()  # Order the hold marker after the two writes.

    hold_token = "switch-demo-hold"
    assert logger.audit_hold(old_id, hold_token) is True
    held_before_switch = logger.audit_read(old_id, hold_token)
    print("Old audit receiver :", old_audit_path)
    print("Hold snapshot      :", held_before_switch.decode().strip().replace("\n", " | "))

    # ------------------------------------------------------------------
    # First atomic switch attempt: the second replacement sink cannot open.
    # ------------------------------------------------------------------
    def failing_opener(path, flags):
        raise OSError("simulated failure while opening the replacement receiver")

    try:
        logger.configure(
            handlers=[
                {"sink": new_audit_path, "format": "{time:HH:mm:ss} {message}"},
                {
                    "sink": broken_path,
                    "format": "{message}",
                    "opener": failing_opener,
                },
            ],
            extra={"service": "billing-audit", "generation": "v2"},
            atomic=True,
        )
    except OSError as exc:
        print("Failed switch rolled back:", exc)

    # The old configuration is still live and keeps its default extra.
    logger.info("audit event #3: rollback verified")
    logger.complete()

    # This message enters the old enqueued queue just before the real switch;
    # it must still be delivered when complete() runs after the swap.
    logger.info("audit event #4: last event on the v1 queue")

    # ------------------------------------------------------------------
    # Successful atomic switch to generation 2.
    # ------------------------------------------------------------------
    siem_events = []

    def forward_to_siem(message):
        # A synchronous function receiver: the formatted message (with the
        # generation-2 default extra) is forwarded to the SIEM endpoint.
        siem_events.append(str(message).strip())

    new_ids = logger.configure(
        handlers=[
            {
                "sink": new_audit_path,
                "format": "{time:HH:mm:ss} {extra[service]} {extra[generation]} {level} {message}",
                "enqueue": True,
            },
            {
                "sink": forward_to_siem,
                "format": "{extra[service]} {extra[generation]} {message}",
            },
        ],
        extra={"service": "billing-audit", "generation": "v2"},
        atomic=True,
    )
    print("New handler ids    :", new_ids)

    try:
        logger.remove(old_id)
    except ValueError as exc:
        print("Old handler id now invalid:", exc)

    logger.info("audit event #5: invoice updated")
    logger.info("audit event #6: audit receiver switched")

    # Drains the new queues AND the retired generation-1 queue (event #4).
    logger.complete()

    old_bytes = open(old_audit_path, "rb").read()
    new_bytes = open(new_audit_path, "rb").read()

    print("\n--- v1 audit file (old receiver, drained through retirement) ---")
    print(old_bytes.decode(), end="")
    print("--- v2 audit file (new receiver) ---")
    print(new_bytes.decode(), end="")
    print("--- SIEM forwarder (synchronous new receiver) ---")
    for event in siem_events:
        print(event)

    # ------------------------------------------------------------------
    # Assertions proving the switch guarantees.
    # ------------------------------------------------------------------
    assert b"audit event #1" in old_bytes
    assert b"audit event #2" in old_bytes
    assert b"audit event #3" in old_bytes
    assert b"audit event #4" in old_bytes  # Delivered from the retired queue.
    assert b"audit event #5" not in old_bytes
    assert b"audit event #6" not in old_bytes

    assert b"audit event #5" in new_bytes
    assert b"audit event #6" in new_bytes
    assert b"v2" in new_bytes
    assert len(siem_events) == 2
    assert all("billing-audit v2" in event for event in siem_events)

    # The failed attempt's first sink was opened then closed by rollback and
    # never received anything.
    assert os.path.exists(new_audit_path)  # Reused by the successful switch.
    assert not os.path.exists(broken_path)

    # Release the active handlers and the retired old audit controller.
    logger.remove()

    # The point-in-time hold survived the receiver switch and is still readable
    # through a fresh audit handler attached to the original path.
    reopened_id = logger.add(old_audit_path, format="{message}", audit_holds=True)
    try:
        recovered = logger.audit_read(reopened_id, hold_token)
    finally:
        logger.remove(reopened_id)
    assert recovered == held_before_switch
    print("\nAudit hold survived the switch:", recovered.decode().strip().replace("\n", " | "))
    print("Example completed successfully. Workdir:", workdir)


if __name__ == "__main__":
    main()
