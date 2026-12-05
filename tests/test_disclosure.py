import copy
import json
import logging
import pickle
import re
import sys
import threading

import pytest

from loguru import DisclosurePermit, ExtraDisclosure, logger


def make_sink(messages=None):
    records = []

    def sink(message):
        records.append(message.record)
        if messages is not None:
            messages.append(str(message))

    sink.records = records
    return sink


def test_scope_keys_valid():
    scope = ExtraDisclosure(["a", "b"])
    assert scope.keys == ("a", "b")
    scope = ExtraDisclosure(("a",))
    assert scope.keys == ("a",)


@pytest.mark.parametrize(
    "keys",
    [
        [],
        (),
        None,
        "secret",
        42,
        [""],
        [None],
        [42],
        ["a", ""],
        ["a", "a"],
        ("a", "a"),
        ["a", 1],
    ],
)
def test_scope_keys_invalid(keys):
    with pytest.raises(ValueError):
        ExtraDisclosure(keys)


def test_permit_belongs_to_scope():
    scope = ExtraDisclosure(["a"])
    permit = scope.permit()
    assert isinstance(permit, DisclosurePermit)
    assert permit.scope is scope
    assert permit.spent is False


def test_add_invalid_disclosure_type(writer):
    with pytest.raises(ValueError, match="Invalid 'disclosure'"):
        logger.add(writer, disclosure="not-a-scope")


def test_add_disclosure_requires_catch():
    scope = ExtraDisclosure(["a"])
    with pytest.raises(ValueError, match="catch"):
        logger.add(lambda m: None, disclosure=scope, catch=False)


def test_add_disclosure_rejects_path_sink(tmp_path):
    scope = ExtraDisclosure(["a"])
    with pytest.raises(ValueError, match="synchronous function sinks"):
        logger.add(str(tmp_path / "file.log"), disclosure=scope)


def test_add_disclosure_rejects_stream_sink():
    scope = ExtraDisclosure(["a"])
    with pytest.raises(ValueError, match="synchronous function sinks"):
        logger.add(sys.stderr, disclosure=scope)


def test_add_disclosure_rejects_coroutine_sink():
    scope = ExtraDisclosure(["a"])

    async def sink(message):
        pass

    with pytest.raises(ValueError, match="synchronous function sinks"):
        logger.add(sink, disclosure=scope)


def test_add_disclosure_accepts_function_and_logging_handler():
    scope = ExtraDisclosure(["a"])
    handler_id_1 = logger.add(lambda m: None, disclosure=scope)
    handler_id_2 = logger.add(logging.NullHandler(), disclosure=scope)
    handler_id_3 = logger.add(lambda m: None, disclosure=scope, enqueue=True)
    logger.remove(handler_id_1)
    logger.remove(handler_id_2)
    logger.remove(handler_id_3)


def test_add_without_disclosure_unchanged(writer):
    logger.add(writer, format="{message}")
    logger.bind(secret="s3cr3t").info("hello")
    assert writer.read() == "hello\n"


def test_opt_invalid_permit_type():
    with pytest.raises(ValueError, match="Invalid 'disclosure_permit'"):
        logger.opt(disclosure_permit="nope")


def test_opt_valid_permit():
    scope = ExtraDisclosure(["a"])
    logger.opt(disclosure_permit=scope.permit())


def test_keys_stripped_without_permit():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")
    logger.bind(secret="s3cr3t", other="ok").info("hello")
    assert sink.records[-1]["extra"] == {"other": "ok"}


def test_keys_disclosed_with_permit():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("hello")
    assert sink.records[-1]["extra"] == {"secret": "s3cr3t", "other": "ok"}
    assert permit.spent is True


def test_permit_consumed_only_once():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("first")
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("second")
    assert sink.records[-2]["extra"] == {"secret": "s3cr3t"}
    assert sink.records[-1]["extra"] == {}


def test_permit_from_other_scope_not_consumed():
    scope = ExtraDisclosure(["secret"])
    other_scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")
    permit = other_scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")
    assert sink.records[-1]["extra"] == {}
    assert permit.spent is False


def test_handlers_of_same_scope_share_decision():
    scope = ExtraDisclosure(["secret"])
    sink_1 = make_sink()
    sink_2 = make_sink()
    logger.add(sink_1, disclosure=scope, format="{message}")
    logger.add(sink_2, disclosure=scope, format="{message}")

    logger.bind(secret="s3cr3t").info("redacted")
    assert sink_1.records[-1]["extra"] == {}
    assert sink_2.records[-1]["extra"] == {}

    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("disclosed")
    assert sink_1.records[-1]["extra"] == {"secret": "s3cr3t"}
    assert sink_2.records[-1]["extra"] == {"secret": "s3cr3t"}


def test_scopes_are_independent():
    scope_1 = ExtraDisclosure(["a"])
    scope_2 = ExtraDisclosure(["b"])
    sink_1 = make_sink()
    sink_2 = make_sink()
    logger.add(sink_1, disclosure=scope_1, format="{message}")
    logger.add(sink_2, disclosure=scope_2, format="{message}")

    permit = scope_1.permit()
    logger.opt(disclosure_permit=permit).bind(a=1, b=2).info("hello")
    assert sink_1.records[-1]["extra"] == {"a": 1, "b": 2}
    assert sink_2.records[-1]["extra"] == {"a": 1}


def test_handler_without_disclosure_sees_full_record():
    scope = ExtraDisclosure(["secret"])
    disclosed = make_sink()
    plain = make_sink()
    logger.add(disclosed, disclosure=scope, format="{message}")
    logger.add(plain, format="{message}")
    logger.bind(secret="s3cr3t").info("hello")
    assert disclosed.records[-1]["extra"] == {}
    assert plain.records[-1]["extra"] == {"secret": "s3cr3t"}


def test_filter_only_sees_stripped_record():
    scope = ExtraDisclosure(["secret"])
    seen = []

    def filter_(record):
        seen.append(dict(record["extra"]))
        return True

    logger.add(make_sink(), disclosure=scope, filter=filter_, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("hello")
    assert seen == [{"other": "ok"}]


def test_filter_mutation_does_not_leak():
    scope = ExtraDisclosure(["secret"])

    def filter_(record):
        record["extra"]["injected"] = "nope"
        record["extra"]["other"] = "mutated"
        return True

    sink = make_sink()
    logger.add(sink, disclosure=scope, filter=filter_, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("hello")
    assert sink.records[-1]["extra"] == {"secret": "s3cr3t", "other": "ok"}


def test_permit_not_consumed_when_level_too_low():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, level="ERROR", format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")
    assert sink.records == []
    assert permit.spent is False

    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").error("hello")
    assert sink.records[-1]["extra"] == {"secret": "s3cr3t"}


def test_permit_not_consumed_when_filtered_out():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, filter=lambda r: False, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")
    assert sink.records == []
    assert permit.spent is False


def test_permit_consumed_once_per_scope_per_record():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, filter=lambda r: False, format="{message}")
    logger.add(sink, disclosure=scope, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")
    # The second handler passed the checks and consumed the permit alone.
    assert sink.records[-1]["extra"] == {"secret": "s3cr3t"}
    assert permit.spent is True


def test_concurrent_permit_consumed_by_single_record():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}", enqueue=True)
    permit = scope.permit()
    n_threads = 8
    n_logs = 25
    barrier = threading.Barrier(n_threads)

    def work():
        barrier.wait()
        for _ in range(n_logs):
            logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")

    threads = [threading.Thread(target=work) for _ in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    logger.complete()

    disclosed = [r for r in sink.records if r["extra"].get("secret") == "s3cr3t"]
    assert len(sink.records) == n_threads * n_logs
    assert len(disclosed) == 1
    assert permit.spent is True


def test_sensitive_keys_from_bind_contextualize_and_patcher():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")

    logger.bind(secret="bound").info("bind")
    assert sink.records[-1]["extra"] == {}

    with logger.contextualize(secret="contextualized"):
        logger.info("contextualize")
    assert sink.records[-1]["extra"] == {}

    def patcher(record):
        record["extra"]["secret"] = "patched"

    logger.patch(patcher).info("patch")
    assert sink.records[-1]["extra"] == {}

    logger.info("kwargs", secret="kwarg")
    assert sink.records[-1]["extra"] == {}

    permit = scope.permit()
    logger.opt(disclosure_permit=permit).patch(patcher).info("patch disclosed")
    assert sink.records[-1]["extra"] == {"secret": "patched"}


def test_serialize_uses_decision():
    scope = ExtraDisclosure(["secret"])
    messages = []
    logger.add(messages.append, disclosure=scope, serialize=True)

    logger.bind(secret="s3cr3t", other="ok").info("redacted")
    assert json.loads(messages[-1])["record"]["extra"] == {"other": "ok"}

    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("disclosed")
    assert json.loads(messages[-1])["record"]["extra"] == {"secret": "s3cr3t", "other": "ok"}


def test_format_template_uses_decision():
    scope = ExtraDisclosure(["secret"])
    messages = []
    logger.add(messages.append, disclosure=scope, format="{extra[other]} {message}")

    logger.bind(secret="s3cr3t", other="ok").info("redacted")
    assert messages[-1] == "ok redacted\n"

    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("disclosed")
    assert messages[-1] == "ok disclosed\n"


def test_dynamic_format_uses_decision_and_cannot_leak():
    scope = ExtraDisclosure(["secret"])
    messages = []
    seen = []

    def format_(record):
        seen.append(dict(record["extra"]))
        record["extra"]["injected"] = "nope"
        return "{extra[other]} {message}\n"

    logger.add(messages.append, disclosure=scope, format=format_)

    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("disclosed")
    assert seen[-1] == {"secret": "s3cr3t", "other": "ok"}
    assert messages[-1] == "ok disclosed\n"

    logger.bind(secret="s3cr3t", other="ok").info("redacted")
    assert seen[-1] == {"other": "ok"}
    assert messages[-1] == "ok redacted\n"


def test_logging_handler_sink_uses_decision():
    scope = ExtraDisclosure(["secret"])

    class ListHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    handler = ListHandler()
    logger.add(handler, disclosure=scope, format="{message}")

    logger.bind(secret="s3cr3t", other="ok").info("redacted")
    assert handler.records[-1].extra == {"other": "ok"}

    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t", other="ok").info("disclosed")
    assert handler.records[-1].extra == {"secret": "s3cr3t", "other": "ok"}


def test_enqueue_uses_decision():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}", enqueue=True)

    logger.bind(secret="s3cr3t").info("redacted")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("disclosed")
    logger.complete()

    assert sink.records[-2]["extra"] == {}
    assert sink.records[-1]["extra"] == {"secret": "s3cr3t"}


def test_error_diagnostic_strips_sensitive_keys(capsys):
    scope = ExtraDisclosure(["secret"])

    def broken_sink(message):
        raise ValueError("sink is broken")

    logger.add(broken_sink, disclosure=scope, format="{message}", catch=True)
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")

    out, err = capsys.readouterr()
    assert out == ""
    assert "Logging error in Loguru Handler" in err
    assert "sink is broken" in err
    assert "s3cr3t" not in err
    assert "secret" not in err
    # The permit is not refunded even though the sink failed.
    assert permit.spent is True


def test_filter_error_diagnostic_strips_sensitive_keys(capsys):
    scope = ExtraDisclosure(["secret"])

    def broken_filter(record):
        raise RuntimeError("filter is broken")

    sink = make_sink()
    logger.add(sink, disclosure=scope, filter=broken_filter, format="{message}", catch=True)
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")

    out, err = capsys.readouterr()
    assert out == ""
    assert "filter is broken" in err
    assert "s3cr3t" not in err
    assert "secret" not in err
    # The failing handler did not pass the checks, the permit is not consumed.
    assert permit.spent is False
    assert sink.records == []


def test_enqueue_error_diagnostic_strips_sensitive_keys(capsys):
    scope = ExtraDisclosure(["secret"])

    def broken_sink(message):
        raise ValueError("queued sink is broken")

    logger.add(broken_sink, disclosure=scope, format="{message}", enqueue=True, catch=True)
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("hello")
    logger.complete()

    out, err = capsys.readouterr()
    assert out == ""
    assert "queued sink is broken" in err
    assert "s3cr3t" not in err
    assert "secret" not in err
    assert permit.spent is True


def test_blocking_filter_does_not_block_other_decisions():
    scope_1 = ExtraDisclosure(["a"])
    scope_2 = ExtraDisclosure(["b"])
    entered = threading.Event()
    release = threading.Event()

    def blocking_filter(record):
        if record["message"] == "one":
            entered.set()
            release.wait(5)
        return True

    sink_1 = make_sink()
    sink_2 = make_sink()
    logger.add(sink_1, disclosure=scope_1, filter=blocking_filter, format="{message}")
    logger.add(sink_2, disclosure=scope_2, format="{message}")

    permit_1 = scope_1.permit()
    thread = threading.Thread(
        target=lambda: logger.opt(disclosure_permit=permit_1).bind(a=1, b=2).info("one")
    )
    thread.start()
    assert entered.wait(5)

    # While the first record is blocked in scope_1's filter, another record can still
    # make its disclosure decision on the other scope.
    permit_2 = scope_2.permit()
    logger.opt(disclosure_permit=permit_2).bind(a=1, b=2).info("two")
    assert sink_2.records[-1]["extra"] == {"a": 1, "b": 2}

    release.set()
    thread.join(5)
    assert not thread.is_alive()
    one_records = [r for r in sink_1.records if r["message"] == "one"]
    assert one_records[-1]["extra"] == {"a": 1, "b": 2}


def test_decision_made_before_sink_failure_no_rollback():
    scope = ExtraDisclosure(["secret"])
    calls = []

    def flaky_sink(message):
        calls.append(message.record)
        if len(calls) == 1:
            raise ValueError("boom")

    logger.add(flaky_sink, disclosure=scope, format="{message}", catch=True)
    permit = scope.permit()
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("first")
    logger.opt(disclosure_permit=permit).bind(secret="s3cr3t").info("second")
    assert calls[0]["extra"] == {"secret": "s3cr3t"}
    assert calls[1]["extra"] == {}


def test_raw_and_record_options():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")
    permit = scope.permit()
    logger.opt(disclosure_permit=permit, record=True).bind(secret="s3cr3t").info(
        "{record[extra]}"
    )
    assert sink.records[-1]["extra"] == {"secret": "s3cr3t"}
    assert "s3cr3t" in sink.records[-1]["message"]


def test_repr():
    scope = ExtraDisclosure(["secret"])
    assert re.match(r"<ExtraDisclosure keys=\('secret',\)>", repr(scope))
    permit = scope.permit()
    assert "spent=False" in repr(permit)


def test_configure_with_disclosure():
    scope = ExtraDisclosure(["secret"])
    sink = make_sink()
    logger.configure(handlers=[dict(sink=sink, disclosure=scope, format="{message}")])
    logger.bind(secret="s3cr3t").info("hello")
    assert sink.records[-1]["extra"] == {}


def test_scope_and_permit_pickling():
    scope = ExtraDisclosure(["secret"])
    permit = scope.permit()
    restored_scope = pickle.loads(pickle.dumps(scope))
    assert restored_scope.keys == ("secret",)
    restored_permit = pickle.loads(pickle.dumps(permit))
    assert restored_permit.scope.keys == ("secret",)
    assert restored_permit.spent is False


def test_logger_with_permit_pickling_and_deepcopy():
    scope = ExtraDisclosure(["secret"])
    permit = scope.permit()
    permitted = logger.opt(disclosure_permit=permit)
    pickle.loads(pickle.dumps(permitted))

    # Copying a logger does not duplicate the one-time permit.
    copied = copy.deepcopy(permitted)
    assert copied._options[-1] is permit

    sink = make_sink()
    logger.add(sink, disclosure=scope, format="{message}")
    copied_sink = make_sink()
    copied.add(copied_sink, disclosure=scope, format="{message}")

    copied.bind(secret="s3cr3t").info("from copy")
    permitted.bind(secret="s3cr3t").info("from original")
    assert copied_sink.records[-1]["extra"] == {"secret": "s3cr3t"}
    assert sink.records[-1]["extra"] == {}
