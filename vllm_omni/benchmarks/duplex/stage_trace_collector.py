# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional benchmark-side coverage checks for the stage-step observer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import msgspec

from vllm_omni.benchmarks.duplex.trace_collector import _TraceWriter


class _Step(Protocol):
    @property
    def session_id(self) -> str: ...

    @property
    def stage_id(self) -> int: ...

    @property
    def record_seq(self) -> int: ...

    @property
    def token_ids(self) -> tuple[int, ...]: ...

    @property
    def spans(self) -> tuple[tuple[int, int, int, int], ...]: ...


@dataclass(frozen=True, slots=True)
class _StepId:
    session_id: str
    stage_id: int
    record_seq: int


@dataclass(frozen=True)
class StageCoverage:
    """Sequence zero is valid. None means this stream has no written record."""

    last_offered: int
    last_written: int | None
    tail_missing: int
    earlier_missing: int
    duplicates: int


class StageStepCollector(_TraceWriter):
    """Write stage identifiers in a separate file from the paired collector.

    Set include_payload=True only for trusted offline analysis. Raw token IDs
    can reveal generated content. The runner supplies immutable records; the
    writer preserves all spans in order, including those from earlier chunks.
    Save coverage() after close to retain the last offered sequence for each
    session/stage. The JSONL alone cannot reveal a missing final record.

    Attach before the first step and keep attached across epochs. A runner
    numbers offers consecutively from zero per session and stage, including
    refused offers. Close off the session loop after all observers detach.
    """

    _fields = {"stage_step": ("session_id", "stage_id", "record_seq")}

    def __init__(
        self, path: Path, run_id: str, *, capacity: int = 4096, source: str = "server", include_payload: bool = False
    ):
        if type(include_payload) is not bool:
            raise TypeError("include_payload must be a bool")
        self._include_payload = include_payload
        if include_payload:
            self._fields = {"stage_step": (*self._fields["stage_step"], "token_ids", "spans")}
        self._last: dict[tuple[str, int], int] = {}
        self._invalid: set[tuple[str, int]] = set()
        super().__init__(path, run_id, capacity=capacity, source=source)

    def _record(self, step: _Step) -> None:
        sid, stage, seq = step.session_id, step.stage_id, step.record_seq
        if not isinstance(sid, str) or not sid or type(stage) is not int or stage < 0:
            raise ValueError("invalid stage identity")
        if type(seq) is not int or seq != self._last.get((sid, stage), -1) + 1:
            self._invalid.add((sid, stage))
            raise ValueError("expected consecutive stage records from zero")
        self._last[sid, stage] = seq
        self._offer("stage_step", step if self._include_payload else _StepId(sid, stage, seq))

    @contextmanager
    def observe(self, runner: Any) -> Iterator[None]:
        """Never replace another observer or detach its replacement."""
        if self._closed or runner.on_stage_step is not None:
            raise RuntimeError("closed collector or occupied stage hook")
        callback = self._record
        runner.on_stage_step = callback
        try:
            yield
        finally:
            if runner.on_stage_step is callback:
                runner.on_stage_step = None

    def coverage(self) -> dict[tuple[str, int], StageCoverage | None]:
        """Read the drained file offline on this instance, before discarding it.

        A nonconsecutive producer is unmeasurable (None) for that stream only.
        A writer failure or corrupt file invalidates the export. No record
        means no evidence for a stream that never called the observer.
        """
        if not self._drained:
            raise RuntimeError("close the collector before checking coverage")
        if self._error is not None:
            raise RuntimeError("untrustworthy stage export") from self._error
        sequences: dict[tuple[str, int], Counter[int]] = {key: Counter() for key in self._last}
        with self.path.open("rb") as stream:
            for line in stream:
                row = msgspec.json.decode(line)
                if not isinstance(row, dict) or not line.endswith(b"\n"):
                    raise ValueError("invalid stage row")
                sid, stage, seq = row.get("session_id"), row.get("stage_id"), row.get("record_seq")
                if (
                    type(row.get("v")) is not int
                    or row["v"] != 1
                    or row.get("kind") != "stage_step"
                    or row.get("run_id") != self.run_id
                    or row.get("source") != self.source
                    or not isinstance(sid, str)
                    or type(stage) is not int
                    or type(seq) is not int
                    or not 0 <= seq <= self._last.get((sid, stage), -1)
                ):
                    raise ValueError("invalid stage identity")
                if self._include_payload:
                    msgspec.convert(row.get("token_ids"), type=tuple[int, ...])
                    spans = msgspec.convert(row.get("spans"), type=tuple[tuple[int, int, int, int], ...])
                    if not spans or any(duration < 0 for _, _, _, duration in spans):
                        raise ValueError("invalid stage spans")
                sequences[sid, stage][seq] += 1
        result: dict[tuple[str, int], StageCoverage | None] = dict.fromkeys(self._invalid)
        for key, counts in sequences.items():
            if key in self._invalid:
                continue
            last = self._last[key]
            top = max(counts, default=-1)
            result[key] = StageCoverage(
                last, top if counts else None, last - top, top + 1 - len(counts), sum(counts.values()) - len(counts)
            )
        return result
