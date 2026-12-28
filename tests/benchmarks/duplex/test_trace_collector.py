# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Test the optional observer contract without requiring a GPU or the model plugins."""

import json
from queue import Full
from threading import Event
from types import SimpleNamespace

import pytest

from vllm_omni.benchmarks.duplex.trace_collector import DuplexTraceCollector, TraceCounts, summarize_export

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def hooks():
    return SimpleNamespace(on_receipt_trace=None), SimpleNamespace(on_append_mapping=None)


@pytest.mark.parametrize("perf", [(1, -2), None])
def test_drains_interleaved_sessions_and_filters_fields(tmp_path, perf):
    path = tmp_path / "worker.jsonl"
    c = DuplexTraceCollector(path, "run")
    a, ma = hooks()
    b, mb = hooks()
    try:
        with c.observe(a, ma), c.observe(b, mb):

            def receipt(sid):
                return SimpleNamespace(session_id=sid, unit_seq=12, audio_end_us=12000000, private="private")

            def mapping(sid):
                return SimpleNamespace(session_id=sid, unit_seq=12, epoch=1, chunk_seq=1, perf_chunk=perf)

            a.on_receipt_trace(receipt("A"))
            mb.on_append_mapping(mapping("B"))
            ma.on_append_mapping(mapping("A"))
            b.on_receipt_trace(receipt("B"))
    finally:
        c.close()
    c.close()
    assert a.on_receipt_trace is None and ma.on_append_mapping is None
    assert b.on_receipt_trace is None and mb.on_append_mapping is None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["session_id"] for r in rows] == ["A", "B", "A", "B"]
    assert c.written == 4 and c.dropped == 0
    result = summarize_export(c)
    assert result.status == "paired"
    assert result.receipt == result.mapping == TraceCounts(2, 0, 0)
    assert all(r["v"] == 1 and r["run_id"] == "run" and "private" not in r for r in rows)
    assert rows[1]["perf_chunk"] == (list(perf) if perf else None)


def test_never_replaces_another_sink(tmp_path):
    c = DuplexTraceCollector(tmp_path / "worker.jsonl", "run")
    a, m = hooks()
    m.on_append_mapping = object()
    try:
        with pytest.raises(RuntimeError), c.observe(a, m):
            pytest.fail("occupied")
        assert a.on_receipt_trace is None
        m.on_append_mapping = None
        replacement = object()
        with c.observe(a, m):
            a.on_receipt_trace = replacement
        assert a.on_receipt_trace is replacement and m.on_append_mapping is None
    finally:
        c.close()


def test_slow_sink_does_not_block_the_session_loop(tmp_path, monkeypatch):
    release = Event()
    write = DuplexTraceCollector._write

    def delayed(self):
        assert release.wait(5)
        write(self)

    monkeypatch.setattr(DuplexTraceCollector, "_write", delayed)
    c = DuplexTraceCollector(tmp_path / "worker.jsonl", "run", capacity=1)
    a, m = hooks()
    try:
        with c.observe(a, m):
            row = SimpleNamespace(session_id="x", unit_seq=1, audio_end_us=1)
            a.on_receipt_trace(row)
            with pytest.raises(Full):
                a.on_receipt_trace(row)
    finally:
        release.set()
        c.close()
    assert (c.written, c.dropped) == (1, 1)
    result = summarize_export(c)
    assert result.status == "incomplete"
    assert result.receipt == TraceCounts(1, 1, 1)
    assert result.mapping == TraceCounts(0, 0, 0)


def test_existing_file_is_not_overwritten(tmp_path):
    path = tmp_path / "worker.jsonl"
    path.write_text("prior")
    c = DuplexTraceCollector(path, "run")
    with pytest.raises(RuntimeError, match="incomplete"):
        c.close()
    assert path.read_text() == "prior"


def sample(i=1):
    return SimpleNamespace(session_id="s", unit_seq=i, audio_end_us=i, epoch=2, chunk_seq=i, perf_chunk=(2, -i))


@pytest.mark.parametrize("size", [0, 1, 255, 256, 257, 513])
def test_shutdown_drains_once(tmp_path, size):
    p = tmp_path / "trace"
    c = DuplexTraceCollector(p, "run")
    a, m = hooks()
    with c.observe(a, m):
        for i in range(size):
            (a.on_receipt_trace if i % 2 else m.on_append_mapping)(sample(i))
    c.close()
    c.close()
    assert [json.loads(line)["unit_seq"] for line in p.read_bytes().splitlines()] == list(range(size))
    assert c.written_by_kind == {"receipt": size // 2, "mapping": (size + 1) // 2}
    assert c.dropped == 0
    with pytest.raises(RuntimeError), c.observe(a, m):
        pytest.fail("closed")


def test_backlog_does_not_sleep_between_batches(tmp_path, monkeypatch):
    started, release, done = Event(), Event(), Event()
    original = DuplexTraceCollector._write

    def delayed(self):
        started.set()
        assert release.wait(5)
        original(self)

    monkeypatch.setattr(DuplexTraceCollector, "_write", delayed)
    c = DuplexTraceCollector(tmp_path / "out", "run", capacity=513)
    waits = []

    def wait(timeout):
        waits.append(c.written)
        if len(waits) == 1:
            return False
        done.set()
        return True

    try:
        assert started.wait(5)
        monkeypatch.setattr(c._finish, "wait", wait)
        a, m = hooks()
        with c.observe(a, m):
            for i in range(513):
                a.on_receipt_trace(sample(i))
            for send in [a.on_receipt_trace, m.on_append_mapping, m.on_append_mapping]:
                with pytest.raises(Full):
                    send(sample())
    finally:
        release.set()
        c.close()
    assert done.is_set() and waits == [0, 513]
    assert c.dropped_by_kind == {"receipt": 1, "mapping": 2}


@pytest.mark.parametrize("fault", ["short", "disk", "bad_row"])
def test_failed_batch_and_backlog_counted_once(tmp_path, fault):
    gate = Event()

    class Sink:
        calls = 0

        def open(self, *args, **kwargs):
            assert gate.wait(5)
            from contextlib import nullcontext

            return nullcontext(self)

        def write(self, data):
            self.calls += 1
            if self.calls == 1:
                return len(data)
            if fault == "disk":
                raise OSError("disk full")
            return len(data) - 1

    c = DuplexTraceCollector(Sink(), "run")
    a, m = hooks()
    with c.observe(a, m):
        try:
            for i in range(514):
                row = object() if fault == "bad_row" and i == 256 else sample(i)
                (a.on_receipt_trace if i % 2 else m.on_append_mapping)(row)
        finally:
            gate.set()
        c._writer.join(5)
        assert not c._writer.is_alive()
        a.on_receipt_trace(sample())
    for _ in range(2):
        with pytest.raises(RuntimeError, match="incomplete"):
            c.close()
        assert c.written_by_kind == {"receipt": 128, "mapping": 128}
        assert c.dropped_by_kind == {"receipt": 130, "mapping": 129}


@pytest.mark.parametrize("run_id,capacity", [("", 1), ("test", 0)])
def test_invalid_config(tmp_path, run_id, capacity):
    with pytest.raises(ValueError):
        DuplexTraceCollector(tmp_path / "trace", run_id, capacity=capacity)


def test_empty_is_not_paired(tmp_path):
    c = DuplexTraceCollector(tmp_path / "out", "run")
    try:
        with pytest.raises(RuntimeError, match="close"):
            summarize_export(c)
    finally:
        c.close()
    assert summarize_export(c).status == "empty"


def test_unique_peers_only_and_per_kind_orphans(tmp_path):
    c = DuplexTraceCollector(tmp_path / "out", "run")
    a, m = hooks()
    with c.observe(a, m):
        for kind, sid, seq in [
            ("mapping", "b", 1),
            ("receipt", "a", 1),
            ("mapping", "a", 2),
            ("receipt", "a", 2),
            ("receipt", "a", 3),
            ("receipt", "a", 3),
            ("mapping", "a", 3),
            ("mapping", "a", 4),
            ("mapping", "a", 4),
            ("receipt", "a", 4),
            ("receipt", "a", 5),
        ]:
            row = sample(seq)
            row.session_id = sid
            (a.on_receipt_trace if kind == "receipt" else m.on_append_mapping)(row)
    c.close()
    result = summarize_export(c)
    assert result.status == "incomplete"
    assert result.receipt == TraceCounts(6, 0, 5)
    assert result.mapping == TraceCounts(5, 0, 4)


def test_perfect_prefix_does_not_hide_failed_export(tmp_path, monkeypatch):
    gate = Event()
    original = DuplexTraceCollector._write

    def delay(self):
        assert gate.wait(5)
        original(self)

    monkeypatch.setattr(DuplexTraceCollector, "_write", delay)
    c = DuplexTraceCollector(tmp_path / "out", "run")
    a, m = hooks()
    try:
        with c.observe(a, m):
            for i in range(129):
                a.on_receipt_trace(sample(i))
                m.on_append_mapping(sample(i) if i < 128 else object())
    finally:
        gate.set()
    with pytest.raises(RuntimeError, match="incomplete"):
        c.close()
    result = summarize_export(c)
    assert result.status == "writer_error"
    assert result.receipt == result.mapping == TraceCounts(128, 1, None)


@pytest.mark.parametrize("damage", ["truncated", "foreign", "invalid", "bad_id", "missing"])
def test_reject_inconsistent_exports(tmp_path, damage):
    c = DuplexTraceCollector(tmp_path / "out", "run")
    a, m = hooks()
    with c.observe(a, m):
        a.on_receipt_trace(sample())
        m.on_append_mapping(sample())
    c.close()
    lines = c.path.read_bytes().splitlines(keepends=True)
    if damage == "missing":
        c.path.unlink()
    elif damage == "truncated":
        c.path.write_bytes(lines[0])
    elif damage == "invalid":
        c.path.write_bytes(b"{\n")
    else:
        row = json.loads(lines[1])
        if damage == "foreign":
            row["run_id"] = "another"
        else:
            row["unit_seq"] = True
        c.path.write_bytes(lines[0] + json.dumps(row).encode() + b"\n")
    result = summarize_export(c)
    assert result.status == "invalid_export"
    assert result.receipt == result.mapping == TraceCounts(1, 0, None)


def test_symmetric_drops_do_not_look_complete(tmp_path, monkeypatch):
    gate = Event()
    original = DuplexTraceCollector._write

    def delay(self):
        assert gate.wait(5)
        original(self)

    monkeypatch.setattr(DuplexTraceCollector, "_write", delay)
    c = DuplexTraceCollector(tmp_path / "out", "run", capacity=2)
    a, m = hooks()
    try:
        with c.observe(a, m):
            for send in (a.on_receipt_trace, m.on_append_mapping):
                send(sample(1))
            for send in (a.on_receipt_trace, m.on_append_mapping):
                with pytest.raises(Full):
                    send(sample(2))
    finally:
        gate.set()
        c.close()
    result = summarize_export(c)
    assert result.status == "incomplete"
    assert result.receipt == result.mapping == TraceCounts(1, 1, 0)
