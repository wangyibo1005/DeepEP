import csv
import json
import sys

from experiments.megamoe.scripts import ep8_aiv_windows as windows


def event(name, start, end, core=1, phase="forward", rank=0, **metadata):
    return dict(
        ph="X",
        tid="group0/AIV0",
        ts=start,
        dur=end - start,
        args=dict(event_family=name, core_id=core, phase=phase, rank=rank, **metadata),
    )


def test_forward_wait_fragments():
    events = [
        event("KERNEL_TIMING", 0, 100),
        event("AIV_GMM1_WAIT", 10, 50, wave_id=3),
        event("AIV_DISPATCH", 0, 12, core=2),
        event("AIV_SWIGLU", 14, 20),
        event("AIV_SHARED_SWIGLU", 10, 50, core=4),
        event("AIV_COMBINE", 28, 40, core=2),
        event("AIV_COMBINE_DRAIN", 30, 44, core=5),
        event("AIV_SYNC_WAIT", 49, 52, core=7),
        event("AIV_GMM2_WAIT", 3, 14, core=2),
        event("AIV_GMM2_WAIT", 60, 65, core=2),
    ]
    raw, rows = windows.screen(events, "forward", 0, min_us=5)
    assert raw == {"GMM1": [40], "GMM2_tail": [5]}
    assert [(r["site"], r["start_us"], r["end_us"]) for r in rows] == [
        ("GMM1", 20, 28),
        ("GMM1", 44, 49),
        ("GMM2_tail", 60, 65),
    ]
    assert rows[0]["wave"] == 3 and rows[0]["wait_us"] == 40
    assert rows[-1]["aiv"] == 1


def test_forward_ag_is_busy_on_other_cores():
    events = [event("AIV_GMM1_WAIT", 1, 5), event("AIV_AG_PUT_S4", 2, 4, core=2)]
    _, rows = windows.screen(events, "forward", 0)
    assert [(row["start_us"], row["end_us"]) for row in rows] == [(1, 2), (4, 5)]


def test_backward_flags_and_exclusions():
    events = [
        event("AIV_PIPELINE_WAIT", 10, 20, pipeline_section=3),
        event("AIV_PIPELINE_WAIT", 20, 30, pipeline_section=1),
        event("AIV_PIPELINE_WAIT", 30, 40),
        event("AIV_PIPELINE_WAIT", 40, 50, core=5, pipeline_section=7, producer_worker=6),
        event("AIV_BW_REDISPATCH_X_WAIT", 8, 22, core=2),
        event("AIV_BW_COMBINE_WAIT", 35, 42),
        event("AIV_SYNC_WAIT", 49, 70, core=4),
    ]
    for e in events:
        e["args"]["phase"] = "backward"
    raw, rows = windows.screen(events, "backward", 0)
    assert raw == {"DB_SEQUENCE": [10], "DW_DONE": [10]}
    assert len(rows) == 1
    row = rows[0]
    assert (row["site"], row["group"], row["aiv"], row["worker"]) == ("DW_DONE", 1, 1, 6)
    assert (row["start_us"], row["duration_us"]) == (42, 7)


def test_merged_hccl_by_rank_and_phase(tmp_path, monkeypatch, capsys):
    events = [
        event("AIV_GMM1_WAIT", 0, 12),
        event("AIV_DISPATCH", 0, 12, rank=1),
        event("AIV_BW_DP_REDUCE", 0, 12, phase="backward"),
        dict(ph="X", tid="01 HCCL", ts=0, dur=3, args=dict(rank=0, phase="forward")),
    ]
    path = tmp_path / "merged.json"
    path.write_text(json.dumps({"traceEvents": events}))
    monkeypatch.setattr(sys, "argv", ["windows", str(path)])
    windows.main()
    assert "DW_DONE not observed" in capsys.readouterr().out
    with (tmp_path / "aiv_windows.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert float(row["duration_us"]) == 9


def test_directory_does_not_count_merged_twice(tmp_path, monkeypatch):
    data = json.dumps({"traceEvents": [event("AIV_GMM1_WAIT", 0, 10)]})
    for name in ["rank_0_forward_detail_trace.json", "all_rank_forward_trace.json"]:
        (tmp_path / name).write_text(data)
    monkeypatch.setattr(sys, "argv", ["windows", str(tmp_path)])
    windows.main()
    with (tmp_path / "aiv_windows.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 1
