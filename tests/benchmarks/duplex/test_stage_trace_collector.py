# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the stage observer without importing the serving stack."""

import json
from queue import Full
from threading import Event
from types import SimpleNamespace

import pytest

from vllm_omni.benchmarks.duplex.stage_trace_collector import StageCoverage, StageStepCollector

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def step(seq, session="a", stage=0):
    return SimpleNamespace(session_id=session, stage_id=stage, record_seq=seq, token_ids=(42,), spans=())


def test_final_refusal_with_interleaved_stages(tmp_path, monkeypatch):
    gate = Event()
    original = StageStepCollector._write

    def delayed(self):
        assert gate.wait(5)
        original(self)

    monkeypatch.setattr(StageStepCollector, "_write", delayed)
    c = StageStepCollector(tmp_path / "trace", "r", capacity=1)
    a, b = SimpleNamespace(on_stage_step=None), SimpleNamespace(on_stage_step=None)
    try:
        with c.observe(a), c.observe(b):
            a.on_stage_step(step(0))
            for row in (step(1), step(2), step(0, stage=1), step(0, "b")):
                with pytest.raises(Full):
                    (b if row.session_id == "b" else a).on_stage_step(row)
            with pytest.raises(RuntimeError, match="close"):
                c.coverage()
    finally:
        gate.set()
        c.close()
    c.close()
    assert a.on_stage_step is b.on_stage_step is None
    assert c.written == 1 and c.dropped == 4
    assert c.coverage() == {
        ("a", 0): StageCoverage(2, 0, 2, 0, 0),
        ("a", 1): StageCoverage(0, None, 1, 0, 0),
        ("b", 0): StageCoverage(0, None, 1, 0, 0),
    }
    assert json.loads(c.path.read_text()) == dict(
        v=1, source="server", kind="stage_step", run_id="r", session_id="a", stage_id=0, record_seq=0
    )


@pytest.mark.parametrize(
    "kept,expected",
    [
        ([0, 1, 2], StageCoverage(2, 2, 0, 0, 0)),
        ([2, 0, 1], StageCoverage(2, 2, 0, 0, 0)),
        ([0, 1], StageCoverage(2, 1, 1, 0, 0)),
        ([0, 2], StageCoverage(2, 2, 0, 1, 0)),
        ([0, 0, 2], StageCoverage(2, 2, 0, 1, 1)),
        ([], StageCoverage(2, None, 3, 0, 0)),
    ],
)
def test_check_drained_file(tmp_path, kept, expected):
    c = StageStepCollector(tmp_path / "trace", "r")
    a = SimpleNamespace(on_stage_step=None)
    with c.observe(a):
        for i in range(3):
            a.on_stage_step(step(i))
            a.on_stage_step(step(i, stage=1))
    c.close()
    lines = c.path.read_bytes().splitlines(keepends=True)
    c.path.write_bytes(b"".join(lines[2 * i] for i in kept) + b"".join(lines[1::2]))
    assert c.coverage() == {("a", 0): expected, ("a", 1): StageCoverage(2, 2, 0, 0, 0)}


def test_late_attachment_is_not_a_queue_drop(tmp_path):
    c = StageStepCollector(tmp_path / "trace", "r")
    a = SimpleNamespace(on_stage_step=None)
    with c.observe(a):
        with pytest.raises(ValueError):
            a.on_stage_step(step(4))
        a.on_stage_step(step(0, stage=1))
    c.close()
    assert c.coverage() == {("a", 0): None, ("a", 1): StageCoverage(0, 0, 0, 0, 0)}


def test_binding_and_teardown(tmp_path):
    c = StageStepCollector(tmp_path / "trace", "r")
    a = SimpleNamespace(on_stage_step=None)
    replacement = object()
    with c.observe(a):
        with pytest.raises(RuntimeError), c.observe(a):
            pytest.fail("replaced an occupied hook")
        a.on_stage_step = replacement
    c.close()
    assert a.on_stage_step is replacement and c.coverage() == {}


def test_writer_failure_is_not_an_empty_run(tmp_path):
    p = tmp_path / "trace"
    p.write_bytes(b"existing")
    c = StageStepCollector(p, "r")
    with pytest.raises(RuntimeError):
        c.close()
    with pytest.raises(RuntimeError):
        c.coverage()
    assert p.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "key,value", [("run_id", "foreign"), ("session_id", "other"), ("stage_id", False), ("record_seq", 1)]
)
def test_invalid_file_identity(tmp_path, key, value):
    c = StageStepCollector(tmp_path / "trace", "r")
    a = SimpleNamespace(on_stage_step=None)
    with c.observe(a):
        a.on_stage_step(step(0))
    c.close()
    row = json.loads(c.path.read_text())
    row[key] = value
    c.path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        c.coverage()
