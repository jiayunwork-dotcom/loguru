"""
Sensitive-field disclosure scopes and one-time permits.

An :class:`ExtraDisclosure` scope names the top-level keys of ``record["extra"]`` that are
considered sensitive. Handlers added with ``logger.add(sink, disclosure=scope)`` normally
receive records from which those keys have been removed. A one-time permit, created with
``scope.permit()`` and attached to a single logging call through
``logger.opt(disclosure_permit=permit)``, authorizes exactly one log record to be delivered
to the sinks of the scope with the sensitive keys kept.

Usage:

.. code-block:: python

    import sys
    from loguru import ExtraDisclosure, logger

    # 1. Declare which "extra" keys are sensitive.
    scope = ExtraDisclosure(["password", "token"])

    # 2. Wire the (possibly several) external sinks to the scope. They share each approval.
    logger.add(sys.stderr, disclosure=scope)
    logger.add(send_to_remote, disclosure=scope, enqueue=True)

    # 3. Regular logs are delivered with the sensitive keys removed.
    logger.bind(password="hunter2").info("Login failed")

    # 4. Obtain a permit and spend it on the single log that may carry the sensitive keys.
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(password="hunter2").info("Login failed")
"""

import threading


class DisclosurePermit:
    """A one-time approval to disclose the sensitive keys of an :class:`ExtraDisclosure` scope.

    Permits are created with :meth:`ExtraDisclosure.permit` and attached to a logging call
    with ``logger.opt(disclosure_permit=permit)``. A permit belongs to exactly one scope and
    can be consumed at most once, even under concurrency: it is spent by the first log record
    for which at least one handler of the scope passes the level and filter checks. The
    permit is spent before any formatting or writing takes place, and it is not refunded if
    the sink later fails.
    """

    __slots__ = ("_scope", "_lock", "_spent")

    def __init__(self, scope):
        self._scope = scope
        self._lock = threading.Lock()
        self._spent = False

    @property
    def scope(self):
        """The :class:`ExtraDisclosure` scope this permit belongs to."""
        return self._scope

    @property
    def spent(self):
        """``True`` if the permit has already been consumed by a log record."""
        with self._lock:
            return self._spent

    def _try_consume(self, scope):
        """Atomically spend the permit on behalf of ``scope``.

        Returns ``True`` exactly once, for the scope that owns the permit, and ``False``
        afterwards or if ``scope`` is not the owning scope.
        """
        if scope is not self._scope:
            return False
        with self._lock:
            if self._spent:
                return False
            self._spent = True
            return True

    def __copy__(self):
        # A permit is a one-time token: copying it must not create a second chance to
        # disclose the sensitive keys, so copies refer to the same token.
        return self

    def __deepcopy__(self, memo):
        return self

    def __getstate__(self):
        return {"scope": self._scope, "spent": self.spent}

    def __setstate__(self, state):
        self._scope = state["scope"]
        self._lock = threading.Lock()
        self._spent = state["spent"]

    def __repr__(self):
        return "<DisclosurePermit scope=%r spent=%r>" % (self._scope, self.spent)


class ExtraDisclosure:
    """A scope designating sensitive top-level keys of ``record["extra"]``.

    Parameters
    ----------
    keys : |list| or |tuple| of |str|
        The non-empty names of the sensitive top-level ``record["extra"]`` keys guarded by
        this scope. It must be a non-empty list or tuple of non-empty, distinct strings,
        otherwise a ``ValueError`` is raised.

    Handlers added with ``logger.add(sink, disclosure=scope)`` receive records stripped of
    those keys, unless the logging call carries a valid, unspent permit of the same scope
    (see :meth:`permit`). Handlers added without ``disclosure`` (or with ``None``) are
    unaffected and keep receiving the full record.
    """

    __slots__ = ("_keys", "_key_set")

    def __init__(self, keys):
        if not isinstance(keys, (list, tuple)) or len(keys) == 0:
            raise ValueError(
                "Invalid disclosure keys, it should be a non-empty list or tuple of "
                "strings, not: %r" % (keys,)
            )
        seen = set()
        for key in keys:
            if not isinstance(key, str) or not key:
                raise ValueError(
                    "Invalid disclosure key, it should be a non-empty string, not: %r" % (key,)
                )
            if key in seen:
                raise ValueError("Duplicate disclosure key: %r" % (key,))
            seen.add(key)
        self._keys = tuple(keys)
        self._key_set = frozenset(self._keys)

    @property
    def keys(self):
        """The tuple of sensitive top-level ``record["extra"]`` keys guarded by this scope."""
        return self._keys

    def permit(self):
        """Create a new one-time permit for this scope.

        Returns
        -------
        :class:`DisclosurePermit`
            A permit that authorizes a single log record, passed with
            ``logger.opt(disclosure_permit=permit)``, to keep the sensitive keys of this
            scope on the handlers wired to it.
        """
        return DisclosurePermit(self)

    def _strip(self, record):
        """Return a copy of ``record`` with the sensitive keys removed from its ``extra``."""
        stripped = dict(record)
        stripped["extra"] = {
            key: value for key, value in record["extra"].items() if key not in self._key_set
        }
        return stripped

    def __repr__(self):
        return "<ExtraDisclosure keys=%r>" % (self._keys,)
