"""SPEC-08 §08.1 acceptance tests: atomic state, writer lock, hash-chained journal."""

import json
import multiprocessing as mp

import pytest

from quantfund.core.persist import AtomicJSON, ConcurrentWriter, CorruptStateError, Journal, StaleGeneration, WriterLock
from quantfund.risk.killswitch import KillLevel, KillSwitch


def test_atomic_json_roundtrip_generation_and_cas(tmp_path):
    a = AtomicJSON(tmp_path / "s.json")
    assert a.load() is None
    assert a.save({"x": 1}) == 1
    assert a.save({"x": 2}, expected_generation=1) == 2
    assert a.load() == ({"x": 2}, 2)
    with pytest.raises(StaleGeneration):
        a.save({"x": 3}, expected_generation=1)
    assert oct((tmp_path / "s.json").stat().st_mode & 0o777) == "0o600"
    assert not list(tmp_path.glob(".s.json.*.tmp"))  # no temp debris


@pytest.mark.parametrize("damage", ["truncate", "tamper", "garbage"])
def test_ac_08_1_4_corrupt_state_fails_closed(tmp_path, damage):
    p = tmp_path / "s.json"
    AtomicJSON(p).save({"level": 3})
    raw = p.read_text()
    if damage == "truncate":
        p.write_text(raw[: len(raw) // 2])
    elif damage == "tamper":
        env = json.loads(raw)
        env["payload"]["level"] = 0
        p.write_text(json.dumps(env))
    else:
        p.write_text("not json")
    with pytest.raises(CorruptStateError):
        AtomicJSON(p).load()


def test_ac_08_1_5_killswitch_uses_atomic_state(tmp_path):
    ks = KillSwitch(tmp_path / "killswitch.json")
    ks.trip(KillLevel.FLATTEN, "drill")
    env = json.loads((tmp_path / "killswitch.json").read_text())
    assert {"generation", "sha256", "payload"} <= set(env)
    env["payload"]["level"] = 0  # someone hand-edits the latch to clear it
    (tmp_path / "killswitch.json").write_text(json.dumps(env))
    with pytest.raises(CorruptStateError):
        _ = KillSwitch(tmp_path / "killswitch.json").level


def _hold_lock(d, started, release):
    with WriterLock(d):
        started.set()
        release.wait(10)


def test_ac_08_1_2_second_writer_refused(tmp_path):
    started, release = mp.Event(), mp.Event()
    p = mp.Process(target=_hold_lock, args=(str(tmp_path), started, release))
    p.start()
    try:
        assert started.wait(10)
        with pytest.raises(ConcurrentWriter), WriterLock(tmp_path):
            pass
    finally:
        release.set()
        p.join(10)
    with WriterLock(tmp_path):  # free again once the holder exits
        pass


def test_journal_chain_and_since(tmp_path):
    j = Journal(tmp_path / "j.jsonl")
    for i in range(5):
        j.append("e", i=i)
    seq, head = j.validate()
    assert seq == 5 and len(head) == 64
    assert [r["payload"]["i"] for r in j.since(3)] == [3, 4]
    assert len(j.events("e")) == 5


@pytest.mark.parametrize("damage", ["edit", "delete", "reorder", "truncate"])
def test_ac_08_1_3_journal_tamper_detected(tmp_path, damage):
    p = tmp_path / "j.jsonl"
    j = Journal(p)
    for i in range(4):
        j.append("order_intent", coid=f"c{i}", qty=100)
    lines = p.read_text().splitlines()
    if damage == "edit":
        rec = json.loads(lines[1])
        rec["payload"]["qty"] = 999
        lines[1] = json.dumps(rec, sort_keys=True)
    elif damage == "delete":
        del lines[2]
    elif damage == "reorder":
        lines[1], lines[2] = lines[2], lines[1]
    else:
        lines[-1] = lines[-1][:20]
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptStateError):
        Journal(p).validate()
