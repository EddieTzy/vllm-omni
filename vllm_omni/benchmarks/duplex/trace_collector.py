# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded, server-side export of duplex trace metadata for benchmarks."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any

import msgspec

_FIELDS = {
    "receipt": ("session_id", "unit_seq", "audio_end_us"),
    "mapping": ("session_id", "unit_seq", "epoch", "chunk_seq", "perf_chunk"),
}


class _TraceWriter:
    """One per benchmark process. Attach/detach on the session loop, close after producers stop.

    Records are immutable. Only the writer thread formats rows or touches the file.
    The caller supplies an exclusive output path and a shared run ID.
    """

    _fields: dict[str, tuple[str, ...]]

    def __init__(self, path: Path, run_id: str, *, capacity: int = 4096, source: str = "server"):
        if capacity < 1 or not run_id:
            raise ValueError("positive capacity and a nonempty run ID required")
        self.run_id = run_id
        self.source = source
        self.path = path
        self._queue: Queue[tuple[str, Any]] = Queue(capacity)
        self._error: Exception | None = None
        self._closed = False
        self._drained = False
        self._finish = threading.Event()
        self._offered = dict.fromkeys(self._fields, 0)
        self.written_by_kind = dict.fromkeys(self._fields, 0)
        self.dropped_by_kind = dict.fromkeys(self._fields, 0)
        self._writer = threading.Thread(target=self._write, name="duplex-trace", daemon=True)
        self._writer.start()

    @property
    def written(self) -> int:
        return sum(self.written_by_kind.values())

    @property
    def dropped(self) -> int:
        return sum(self.dropped_by_kind.values())

    def _offer(self, kind: str, record: Any) -> None:
        self._offered[kind] += 1
        if self._closed or self._error is not None:
            self.dropped_by_kind[kind] += 1
            return
        try:
            self._queue.put_nowait((kind, record))
        except Full:
            self.dropped_by_kind[kind] += 1
            raise

    def _write(self) -> None:
        try:
            encode = msgspec.json.Encoder().encode
            with self.path.open("xb", buffering=0) as stream:
                while True:
                    closing = self._finish.wait(0.005)
                    while True:
                        data = bytearray()
                        counts = dict.fromkeys(self._fields, 0)
                        for _ in range(256):
                            try:
                                kind, obj = self._queue.get_nowait()
                            except Empty:
                                break
                            row = {field: getattr(obj, field) for field in self._fields[kind]}
                            row.update(v=1, kind=kind, run_id=self.run_id, source=self.source)
                            data.extend(encode(row))
                            data.append(10)
                            counts[kind] += 1
                        if data:
                            if stream.write(data) != len(data):
                                raise OSError("short duplex trace write")
                            for kind, count in counts.items():
                                self.written_by_kind[kind] += count
                        if sum(counts.values()) < 256:
                            break
                    if closing:
                        return
        except Exception as exc:
            self._error = exc

    def close(self) -> None:
        """After detaching producers, drain outside the serving loop.

        Final drops include queued and in-flight records without a confirmed full
        batch write. Discard the file on any error, including a partial write.
        """
        self._closed = True
        self._finish.set()
        self._writer.join()
        for kind, offered in self._offered.items():
            self.dropped_by_kind[kind] = offered - self.written_by_kind[kind]
        self._drained = True
        if self._error is not None:
            raise RuntimeError("duplex trace export incomplete") from self._error


class DuplexTraceCollector(_TraceWriter):
    """Export paired receipts and mappings from one session loop."""

    _fields = _FIELDS

    @contextmanager
    def observe(self, clock: Any, model: Any) -> Iterator[None]:
        """Bind independent trace hooks without replacing another observer."""
        if self._closed or clock.on_receipt_trace is not None or model.on_append_mapping is not None:
            raise RuntimeError("closed collector or occupied trace hook")

        def receipt(row: Any) -> None:
            self._offer("receipt", row)

        def mapping(row: Any) -> None:
            self._offer("mapping", row)

        clock.on_receipt_trace = receipt
        try:
            model.on_append_mapping = mapping
            yield
        finally:
            if clock.on_receipt_trace is receipt:
                clock.on_receipt_trace = None
            if model.on_append_mapping is mapping:
                model.on_append_mapping = None


@dataclass(frozen=True)
class TraceCounts:
    """Unmatched counts exported rows without a unique peer, or None if the file is unusable."""

    exported: int
    dropped: int
    unmatched: int | None


@dataclass(frozen=True)
class TraceSummary:
    """File-local receipt/mapping coverage only. This cannot detect events never offered."""

    status: str
    receipt: TraceCounts
    mapping: TraceCounts


def _count_pairs(path: Path, run_id: str, source: str, expected: dict[str, int]) -> int:
    keys: dict[str, Counter[tuple[str, int]]] = {kind: Counter() for kind in _FIELDS}
    with path.open("rb") as stream:
        for line in stream:
            row = msgspec.json.decode(line)
            if not isinstance(row, dict) or not line.endswith(b"\n"):
                raise ValueError("invalid trace row")
            kind = row.get("kind")
            session = row.get("session_id")
            unit = row.get("unit_seq")
            if (
                type(row.get("v")) is not int
                or row["v"] != 1
                or row.get("run_id") != run_id
                or row.get("source") != source
                or not isinstance(kind, str)
                or kind not in keys
                or not isinstance(session, str)
                or not session
                or type(unit) is not int
                or not row.keys() >= set(_FIELDS[kind])
            ):
                raise ValueError("invalid trace identity")
            keys[kind][session, unit] += 1
    if any(sum(counts.values()) != expected[kind] for kind, counts in keys.items()):
        raise ValueError("trace length differs from drained counts")
    return sum(n == 1 and keys["mapping"][key] == 1 for key, n in keys["receipt"].items())


def summarize_export(collector: DuplexTraceCollector) -> TraceSummary:
    """Read one drained worker file off the serving loop, after all producers detach.

    Match only unique (session_id, unit_seq) keys within this run. A null perf_chunk
    still identifies a unit but cannot be used in a later stage join. Missing or
    ambiguous peers count against their own kind. Failed files have no usable
    denominator, even if the surviving prefix happens to pair perfectly.
    """
    if not collector._drained:
        raise RuntimeError("close the collector before summarizing")
    pairs = None
    status = "writer_error"
    if collector._error is None:
        try:
            pairs = _count_pairs(collector.path, collector.run_id, collector.source, collector.written_by_kind)
        except (OSError, ValueError, msgspec.DecodeError):
            status = "invalid_export"
        else:
            if collector.dropped or collector.written != 2 * pairs:
                status = "incomplete"
            else:
                status = "paired" if pairs else "empty"

    def counts(kind: str) -> TraceCounts:
        exported = collector.written_by_kind[kind]
        return TraceCounts(exported, collector.dropped_by_kind[kind], None if pairs is None else exported - pairs)

    return TraceSummary(status, counts("receipt"), counts("mapping"))
