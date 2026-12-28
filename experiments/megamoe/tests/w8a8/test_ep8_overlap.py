"""Host-only checks for launch order, msprof pairing and merged Timer traces."""

import argparse
import csv
import json
from types import SimpleNamespace

import pytest

from experiments.megamoe.scripts import ep8_overlap_report as report
from experiments.megamoe.tests.w8a8.ep8_overlap import wrap_launch


@pytest.mark.parametrize("concurrent", [True, False])
def test_native_order(concurrent):
    calls = []
    phases = []

    def submit(phase):
        names = ["ag1", "ag2", "ag3"] if phase == "forward" else ["ag1", "ag2", "ag3", "ag4"]
        calls.extend(names)
        return [SimpleNamespace(wait=lambda: calls.append("wait")) for _ in names]

    for phase in report.KERNELS:
        wrapped = wrap_launch(
            lambda x: calls.append(x) or x,
            phase,
            submit=submit,
            concurrent=concurrent,
            rendezvous=lambda: calls.append("barrier"),
            launches=phases,
        )
        assert wrapped(phase) == phase
    assert phases == ["forward", "backward"]
    expected = []
    for phase, count in zip(phases, [3, 4], strict=True):
        expected.extend(["barrier", *[f"ag{i + 1}" for i in range(count)]])
        waits = ["wait"] * count
        expected += [phase, *waits] if concurrent else [*waits, phase]
    assert calls == expected


def test_pairing_and_offset():
    mm = report.span("1750000000000123.125", "23.5")
    ag = report.span("1750000000000122.500", "9")
    assert report.metrics(mm, [ag]) == dict(ag_us=9, ag_lead_us=0.625, overlap_us=8.375)
    assert report.metrics(mm, [report.span(1, 2)])["overlap_us"] == 0
    assert report.metrics(mm, None)["overlap_us"] is None
    kernels = [(report.span(500, 30), "forward"), (report.span(1000, 30), "backward")]
    assert report.pair_gathers(kernels, [report.span(460, 50)]) is None
    assert report.pair_gathers(kernels, [report.span(450, 100), report.span(480, 30)]) is None


def make_run(root, loops, *, multi=False, serial=False, fourth=False):
    for case in report.CASES:
        folder = root / case
        concurrent = case == "overlap"
        traces = folder / "traces"
        traces.mkdir(parents=True)
        ranks = []
        for rank in range(report.RANKS):
            ranks.append(
                dict(
                    rank=rank,
                    measured_pairs=loops,
                    timer_pairs=1,
                    timer_exact=True,
                    all_gather_per_phase=int(concurrent),
                    all_gather_input_mib=21,
                    timer_all_gather_input_mib={"forward": 31.5, "backward": 105},
                    pair_sha256=["ok"],
                )
            )
            if multi:
                ranks[-1].update(extra_all_gather_input_mib=[10, 5], all_gather_per_phase=3 if concurrent else 0)
            if serial:
                ranks[-1].update(all_gather_per_phase=3, all_gather_schedule="overlap" if concurrent else "serial")
            if fourth:
                ranks[-1].update(
                    all_gather_per_phase={"forward": 3, "backward": 4},
                    extra_all_gather_input_mib={"forward": [10, 5], "backward": [10, 5, 10]},
                )
            path = folder / "msprof" / f"rank_{rank}"
            path.mkdir(parents=True)
            events = [
                dict(ph="M", name="process_name", pid=1, args=dict(name="Communication")),
                dict(ph="M", name="process_name", pid=2, args=dict(name="CANN Runtime")),
                dict(ph="X", name="HcomAllGather", pid=1, ts=10, dur=4),
            ]
            with (path / "op_summary_0.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Op Name", "Task Start Time(us)", "Task Duration(us)"])
                for i in range(loops + 1):
                    for j, (phase, kernel) in enumerate(report.KERNELS.items()):
                        t = 10000 * (i + 1) + 5000 * j
                        # Make the final diagnostic obviously different from the measured rounds.
                        dur = 3500 if i == loops else 1000 + rank + 200 * concurrent
                        writer.writerow([kernel + "_shared", t, dur])
                        if concurrent or serial:
                            anchor = t if concurrent else t - 875
                            if multi:
                                # Leave real gaps between device spans to catch overcounting.
                                for offset, duration in [(400, 200), (650, 100)]:
                                    events.append(
                                        dict(name="HcomAllGather", ph="X", pid=1, ts=anchor + offset, dur=duration)
                                    )
                            if fourth and phase == "backward":
                                events.append(dict(name="HcomAllGather", ph="X", pid=1, ts=anchor + 775, dur=80))
                            for pid in (1, 2):
                                events.append(
                                    dict(
                                        name=f"hcom_allGather__{i}",
                                        ph="X",
                                        pid=pid,
                                        ts=anchor - 125,
                                        dur=500 if pid == 1 else 1,
                                    )
                                )
            report.write_trace(path / "msprof_0.json", events)
            for phase in report.KERNELS:
                start = 0 if phase == "forward" else 8500
                report.write_trace(
                    traces / f"rank_{rank}_{phase}_detail_trace.json",
                    [dict(args=dict(event_family="KERNEL_TIMING"), ts=start)],
                )
                report.write_trace(
                    traces / f"rank_{rank}_{phase}_trace.json",
                    [dict(name="tile", ts=start + 10, dur=25, pid=f"rank{rank}", tid="aiv", ph="X")],
                )
        (folder / "report.json").write_text(json.dumps(dict(config=dict(loops=loops), passed=True, ep=8, ranks=ranks)))


def test_full_experiment(tmp_path):
    make_run(tmp_path, 100)
    report.analyze(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    for phase in report.KERNELS:
        assert result["comparison"][phase]["delta_us"] == 200
        assert result["baseline"][phase]["rank_max"]["mean_us"] == 1007
        stats = result["overlap"][phase]
        assert stats["observed"] == stats["with_overlap"] == 800
        assert stats["ag_mean_us"] == 500
        assert stats["overlap_mean_us"] == 375
        assert stats["timer_overlap_us_by_rank"] == [375] * 8
        trace = tmp_path / "overlap" / "traces" / f"all_rank_{phase}_trace.json"
        events = json.loads(trace.read_text())["traceEvents"]
        size = 31.5 if phase == "forward" else 105
        assert stats["timer_ag_input_mib"] == size
        assert events[1]["name"] == f"AllGather {size} MiB"
        assert events[1]["args"]["ag_input_mib"] == size
        assert len(events) == 24
        assert [(e["ts"], e["dur"]) for e in events[:3]] == [(125, 3500), (0, 500), (135, 25)]
    with (tmp_path / "overlap" / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == 1616
    assert sum(r["timer"] == "False" for r in samples) == 1600
    assert {r["ag_input_mib"] for r in samples if r["timer"] == "False"} == {"21"}
    assert {r["ag_input_mib"] for r in samples if r["timer"] == "True"} == {"31.5", "105"}
    events = json.loads((tmp_path / "overlap/traces/performance_trace.json").read_text())["traceEvents"]
    assert len(events) == 3200
    assert {e["name"] for e in events if e["tid"] == "01 HCCL"} == {"AllGather 21 MiB"}


def test_three_collectives_per_phase(tmp_path):
    make_run(tmp_path, 2, multi=True)
    report.analyze(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["schedule"]["baseline"] == "megamoe_only"
    assert "phase_reduction_pct" not in result["comparison"]["forward"]
    folder = tmp_path / "overlap"
    for phase, first in (("forward", 31.5), ("backward", 105)):
        stats = result["overlap"][phase]
        assert stats["ag_sizes_mib"] == [21, 10, 5]
        assert stats["ag_input_mib"] == 36
        assert stats["observed"] == stats["with_overlap"] == 16
        assert stats["ag_mean_us"] == 800
        assert stats["overlap_mean_us"] == 675
        assert stats["timer_overlap_us_by_rank"] == [675] * 8
        assert stats["timer_ag_sizes_mib"] == [first, 10, 5]
        events = json.loads((folder / f"traces/all_rank_{phase}_trace.json").read_text())["traceEvents"]
        assert len(events) == 8 * 5
        comm = events[1:4]
        assert [e["name"] for e in comm] == [f"AllGather {mib} MiB" for mib in [first, 10, 5]]
        assert [e["args"]["ag_index"] for e in comm] == [1, 2, 3]
        assert [e["args"]["overlap_us"] for e in comm] == [375, 200, 100]
        assert [e["ts"] for e in comm] == [0, 525, 775]
    events = json.loads((folder / "traces/performance_trace.json").read_text())["traceEvents"]
    assert len(events) == 8 * 2 * 2 * 4
    assert [e["args"]["ag_input_mib"] for e in events[:4]] == [36, 21, 10, 5]
    with (folder / "samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 * 3 * 2
    assert {r["ag_count"] for r in rows} == {"3"}
    assert {r["ag_input_mib"] for r in rows if r["timer"] == "True"} == {"46.5", "120"}


def test_serial_vs_overlap(tmp_path):
    make_run(tmp_path, 2, multi=True, serial=True)
    report.analyze(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["schedule"] == {"baseline": "serial", "overlap": "overlap"}
    for phase in report.KERNELS:
        base = result["baseline"][phase]
        assert base["with_overlap"] == 0 and base["observed"] == 16
        assert base["timer_overlap_us_by_rank"] == [0] * 8
        assert base["phase_rank_max"]["mean_us"] == 2007
        assert result["overlap"][phase]["phase_rank_max"]["mean_us"] == 1332
        assert result["comparison"][phase]["phase_saved_us"] == 675
        assert result["comparison"][phase]["phase_reduction_pct"] == pytest.approx(675 / 2007 * 100)
        trace = tmp_path / f"baseline/traces/all_rank_{phase}_trace.json"
        events = json.loads(trace.read_text())["traceEvents"]
        assert [e["ts"] for e in events[:4]] == [1000, 0, 525, 775]
        assert events[0]["args"]["phase_us"] == 4500
    with (tmp_path / "baseline/rounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["forward_phase_rank_max_us"] == "2007.0"
    assert report.phase_us(report.span(100, 20), [report.span(110, 50)]) == 60


def test_extra_backward_gather_in_both_cases(tmp_path):
    make_run(tmp_path, 2, multi=True, serial=True, fourth=True)
    report.analyze(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    for case in report.CASES:
        assert result[case]["forward"]["ag_sizes_mib"] == [21, 10, 5]
        backward = result[case]["backward"]
        assert backward["ag_sizes_mib"] == [21, 10, 5, 10]
        assert backward["timer_ag_sizes_mib"] == [105, 10, 5, 10]
        assert backward["ag_mean_us"] == 880
        assert backward["overlap_mean_us"] == (755 if case == "overlap" else 0)
        traces = tmp_path / case / "traces"
        events = json.loads((traces / "all_rank_backward_trace.json").read_text())["traceEvents"]
        assert [e["args"]["ag_index"] for e in events[1:5]] == [1, 2, 3, 4]
        assert events[4]["name"] == "AllGather 10 MiB"
        events = json.loads((traces / "performance_trace.json").read_text())["traceEvents"]
        assert len(events) == 8 * 2 * (4 + 5)
        assert [e["args"]["ag_input_mib"] for e in events[:9]] == [36, 21, 10, 5, 46, 21, 10, 5, 10]
        with (tmp_path / case / "samples.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [(r["ag_count"], r["ag_input_mib"]) for r in rows[:6]] == [
            ("3", "36"),
            ("4", "46"),
            ("3", "36"),
            ("4", "46"),
            ("3", "46.5"),
            ("4", "130"),
        ]


@pytest.mark.parametrize(("fourth", "last_start"), [(False, 24775), (True, 24900)])
def test_serial_rejects_timer_overlap(tmp_path, fourth, last_start):
    make_run(tmp_path, 1, multi=True, serial=True, fourth=fourth)
    path = tmp_path / "baseline/msprof/rank_0/msprof_0.json"
    events = json.loads(path.read_text())["traceEvents"]
    next(e for e in events if e.get("ts") == last_start)["dur"] = 300
    report.write_trace(path, events)
    with pytest.raises(ValueError, match="Serial baseline rank 0, backward iteration 2"):
        report.analyze(tmp_path)


def test_missing_serial_spans_do_not_produce_phase_comparison(tmp_path):
    make_run(tmp_path, 1, multi=True, serial=True)
    report.write_trace(tmp_path / "baseline/msprof/rank_0/msprof_0.json", [])
    with pytest.raises(ValueError, match="Missing communication spans"):
        report.analyze(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert "phase_reduction_pct" not in result["comparison"]["forward"]


def test_old_timer_preserves_21_mib(tmp_path):
    make_run(tmp_path, 1)
    path = tmp_path / "overlap/report.json"
    data = json.loads(path.read_text())
    for row in data["ranks"]:
        del row["timer_all_gather_input_mib"]
    path.write_text(json.dumps(data))
    report.analyze(tmp_path)
    for phase in report.KERNELS:
        trace = tmp_path / f"overlap/traces/all_rank_{phase}_trace.json"
        assert json.loads(trace.read_text())["traceEvents"][1]["name"] == "AllGather 21 MiB"


def test_missing_communication_never_fabricates_overlap(tmp_path):
    make_run(tmp_path, 2)
    path = tmp_path / "overlap/msprof/rank_0"
    report.write_trace(path / "msprof_0.json", [])
    rows, _, source = report.read_rank(path, 2, 3)
    assert source is None and all(not ag for _, _, ag in rows)
    with pytest.raises(ValueError, match="alternating"):
        report.read_rank(path, 3, 3)


def test_missing_middle_gather_rejects_shifted_groups(tmp_path):
    make_run(tmp_path, 2, multi=True)
    path = tmp_path / "overlap/msprof/rank_0/msprof_0.json"
    events = json.loads(path.read_text())["traceEvents"]
    # An extra startup AllGather still leaves enough records after a mid-run loss.
    report.write_trace(path, [e for e in events if e.get("ts") != 20400])
    rows, _, source = report.read_rank(path.parent, 2, 3)
    assert source is None and all(not group for _, _, group in rows)


@pytest.mark.parametrize("case", ["baseline", "overlap"])
@pytest.mark.parametrize("custom", [False, True])
def test_100_pairs_then_one_timer_pair(monkeypatch, tmp_path, case, custom):
    from contextlib import nullcontext
    import sys
    from unittest.mock import MagicMock, call

    from experiments.megamoe.tests.w8a8.ep8_overlap import add_ag_arguments, run_experiment

    torch = MagicMock()
    dist = torch.distributed
    dist.get_rank.return_value = 0
    dist.get_world_size.return_value = 8

    class Buffer:
        def __init__(self, elements, storage=None):
            self.elements = elements
            self.storage = storage or object()

        def __getitem__(self, key):
            assert key.start is None and 0 < key.stop <= self.elements
            return Buffer(key.stop, self.storage)

        def new_empty(self, shape):
            return Buffer(shape[0])

        def view(self, ranks, width):
            assert (ranks, width) == (8, -1)
            view = MagicMock()
            view.__getitem__.return_value.contiguous.return_value.cpu.return_value.tolist.return_value = list(range(8))
            return view

    torch.full.side_effect = lambda shape, *a, **kw: Buffer(shape[0])
    capture = MagicMock()
    capture.__enter__.return_value = capture
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    modules = {
        "torch": torch,
        "torch.distributed": dist,
        "deep_ep_experimental.megamoe.timer.bf16.capture": SimpleNamespace(TimerCapture=lambda op: capture),
        "deep_ep_experimental.megamoe.timer.bf16.trace_parser": SimpleNamespace(export_rank=MagicMock()),
        "experiments.megamoe.tests.training_kernel_benchmark": SimpleNamespace(
            finish_previous=MagicMock(), device_entry=lambda mode: nullcontext()
        ),
        "experiments.megamoe.tests.w8a8.dispatch_rebuild": SimpleNamespace(digest=str),
    }
    for key, value in modules.items():
        monkeypatch.setitem(sys.modules, key, value)
    calls = []

    class Plan:
        def training_forward(self):
            calls.append(("forward", capture.__enter__.called))
            return "y", "counts"

        def backward(self, y):
            calls.append(("backward", capture.__enter__.called))
            return ("dx",)

    op = SimpleNamespace(
        _plan=Plan(), _w8a8_backward_plan=Plan(), prepare=MagicMock(), _prepare_w8a8_backward=MagicMock()
    )
    parser = argparse.ArgumentParser()
    add_ag_arguments(parser)
    options = "--fwd-first-mib 34.5 --fwd-last-mib 3 --bwd-first-mib 18 --bwd-last-mib 7" if custom else ""
    args = parser.parse_args(
        options.split(),
        namespace=SimpleNamespace(ep8_overlap=case, loops=100, seq=4096, kernel_gap_ms=2, output=tmp_path),
    )

    result = run_experiment(
        args,
        op,
        SimpleNamespace(device="npu:0"),
        None,
        lambda with_counts: op._plan.training_forward(),
        lambda y: op._w8a8_backward_plan.backward(y),
    )
    assert calls == [(phase, i == 100) for i in range(101) for phase in ("forward", "backward")]
    assert result["timer_exact"] and result["measured_pairs"] == 100
    assert result["all_gather_schedule"] == ("overlap" if case == "overlap" else "serial")
    assert result["all_gather_per_phase"] == {"forward": 3, "backward": 4}
    fwd = [34.5, 10, 3] if custom else [21, 10, 5]
    bwd = [18, 10, 5, 7] if custom else [21, 10, 5, 10]
    timer = fwd + bwd if custom else [31.5, 10, 5, 105, 10, 5, 10]
    assert result["all_gather_input_mib"] == {"forward": fwd[0], "backward": bwd[0]}
    assert result["timer_all_gather_input_mib"] == {"forward": timer[0], "backward": timer[3]}
    assert result["extra_all_gather_input_mib"] == {"forward": fwd[1:], "backward": bwd[1:]}
    actual = dist.all_gather_into_tensor.call_args_list
    for c, size in zip(actual, (fwd + bwd) * 100 + timer, strict=True):
        out, x = c.args
        assert c.kwargs == {"async_op": True}
        assert x.elements * 2 == size * (1 << 20)
        assert out.elements == 8 * x.elements
    for i in range(0, len(actual), 7):
        for group in (actual[i : i + 3], actual[i + 3 : i + 7]):
            assert len({c.args[0].storage for c in group}) == len(group)
    assert torch.npu.stream.call_args_list == [call(torch.npu.Stream.return_value)] * 202
    assert dist.all_gather_into_tensor.return_value.wait.call_count == 707


def test_custom_sizes_in_both_traces(tmp_path):
    make_run(tmp_path, 1, multi=True, serial=True, fourth=True)
    for case in report.CASES:
        path = tmp_path / case / "report.json"
        data = json.loads(path.read_text())
        for row in data["ranks"]:
            row["all_gather_input_mib"] = row["timer_all_gather_input_mib"] = {"forward": 34.5, "backward": 18}
            row["extra_all_gather_input_mib"] = {"forward": [10, 3], "backward": [10, 5, 7]}
        path.write_text(json.dumps(data))
    report.analyze(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    for case in report.CASES:
        for phase, sizes in (("forward", [34.5, 10, 3]), ("backward", [18, 10, 5, 7])):
            assert result[case][phase]["ag_sizes_mib"] == sizes
            path = tmp_path / case / "traces" / f"all_rank_{phase}_trace.json"
            events = json.loads(path.read_text())["traceEvents"]
            assert [e["args"]["ag_input_mib"] for e in events if e["tid"] == "01 HCCL"] == sizes * 8
