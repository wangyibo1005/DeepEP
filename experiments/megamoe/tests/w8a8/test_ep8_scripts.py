"""Exercise the EP8 shell entry points without an NPU or SSH connection."""

from array import array
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiments.megamoe.tests.bf16.test_training_timer import put_event, raw_buffer
from experiments.megamoe.tests.bf16.test_training_timer import timer as timer_fixture  # noqa: F401
from experiments.megamoe.tests.w8a8.run_training import trace_once


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "experiments/megamoe/scripts"


def preview(*args):
    return subprocess.run(
        ["bash", str(SCRIPTS / "run_w8a8_ep8_trace.sh"), "--dry-run", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        text=True,
        capture_output=True,
    )


def test_single_pair_preview():
    result = preview()
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Namespace(") == 1
    for value in ("loops=1,", "warmup=0,", "trace_once=True", "timer=True", "kernel_benchmark=None",
                  "microbatches=0"):
        assert value in result.stdout
    assert "ag_size" not in result.stdout


@pytest.mark.parametrize("args", [
    ("--overlap",), ("--loops", "2"), ("--forward-ag", "1"), ("--backward-ag", "both"),
    ("--ag-size", "0"), ("--forward-ag-size", "10"), ("--backward-ag-size", "20"),
])
def test_reject_invalid_or_retired_options(args):
    assert preview(*args).returncode != 0


def test_scp_only_two_traces_and_matching_report(tmp_path):
    script = tmp_path / "experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPTS / script.name, script)
    dest = tmp_path / "dest"
    dest.mkdir()
    mock = tmp_path / "scp"
    mock.write_text("""#!/usr/bin/env bash
set -eu
echo called >> "$DEST/../calls"
[[ $# == 4 && $4 == root@10.83.40.120:/home/wyb00939310/ ]]
cp -L "$1" "$2" "$3" "$DEST/"
""")
    mock.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin", "DEST": str(dest)}

    def run(*args):
        return subprocess.run(["bash", str(script), *args], env=env, cwd=tmp_path, capture_output=True)

    def report(name):
        return json.dumps(dict(run=name, ep=8, passed=True))

    for name in ("old", "new"):
        folder = tmp_path / f"results/w8a8-ep8-{name}"
        traces = folder / "traces"
        traces.mkdir(parents=True)
        (traces / "performance_trace.json").write_text("not requested")
        (folder / "report.json").write_text(report(name))
        (folder / "extra.json").write_text("not requested")
        for phase in ("forward", "backward"):
            (traces / f"all_rank_{phase}_trace.json").write_text(f"{name} {phase}")
        if name == "old":
            os.utime(folder, (100, 100))

    assert run().returncode == 0
    assert {p.name: p.read_text() for p in dest.iterdir()} == {
        "w8a8-ep8-new_forward.json": "new forward",
        "w8a8-ep8-new_backward.json": "new backward",
        "w8a8-ep8-new_report.json": report("new"),
    }
    (folder / "report.json").unlink()
    assert run().returncode != 0
    (folder / "report.json").write_text("")
    assert run().returncode != 0
    (folder / "report.json").write_text(report("new"))
    (folder / "traces/all_rank_backward_trace.json").write_text("")
    assert run().returncode != 0
    assert (tmp_path / "calls").read_text().splitlines() == ["called"]
    assert run("results/w8a8-ep8-old").returncode == 0
    assert (dest / "w8a8-ep8-old_report.json").read_text() == report("old")
    assert len(list(dest.iterdir())) == 6


@pytest.mark.parametrize("corrupt", [False, True])
def test_trace_one_graph(tmp_path, monkeypatch, corrupt):
    calls = []
    args = SimpleNamespace(output=tmp_path, seq=4096, expert_per_rank=8)
    timer = tmp_path / "timer"
    timer.mkdir()
    op = object()

    class Capture:
        def __init__(self, owner):
            assert owner is op

        def __enter__(self):
            calls.append("enter")
            return self

        def __exit__(self, *unused):
            calls.append("exit")

        def export(self, directory, *, parse):
            calls.append("export")
            assert directory == timer and not parse

    def step(*, with_counts):
        assert with_counts
        calls.extend(["forward", "backward"])
        return dict(counts=SimpleNamespace(cpu=lambda: array("i", [4096] * 8)))

    def barrier(stage):
        calls.append(stage)
        if stage == "trace-checked":
            local = json.loads((timer / "rank_0_check.json").read_text())
            for r in range(1, 8):
                peer = dict(local, rank=r)
                if corrupt and r == 7:
                    peer.update(expert_rows=[4095, 4097] + [4096] * 6, routing_exact=False)
                (timer / f"rank_{r}_check.json").write_text(json.dumps(peer))

    group = SimpleNamespace(rank=lambda: 0, size=lambda: 8, barrier=barrier)
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe.timer.bf16.capture",
                        SimpleNamespace(TimerCapture=Capture))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: calls.append("sync"))))
    with pytest.raises(RuntimeError, match="mismatch") if corrupt else nullcontext():
        trace_once(args, op, group, step)
    assert calls == [
        "sync", "trace-ready", "enter", "forward", "backward", "exit", "sync", "export",
        "trace-checked",
    ] + ([] if corrupt else ["trace-reported"])
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] is not corrupt
    assert len(report["ranks"]) == 8
    assert report["ep"] == 8
    assert report["ranks"][0]["expert_rows"] == [4096] * 8
    assert report["ranks"][7]["routing_exact"] is not corrupt
    assert "ag_size" not in json.dumps(report)


# Archived Timer buffers can still be exported without loading the old operator.
def ag_raw(timer, rank, phase, size=20 << 20, core=2):
    template, _ = raw_buffer(timer, phase=int(phase == "backward"), with_waves=True)
    layout = timer.p.layout(3, 32, with_waves=True)
    raw = array("q", [0]) * layout["elements"]
    raw[:18] = template[:18]
    raw[3] = 32
    raw[layout["waves"]:] = array("q", [-1]) * (layout["elements"] - layout["waves"])
    name = "AIV_FORWARD_STAGE"
    family = timer.p.DYNAMIC_NAMES.index(name)
    peers = [(rank + i) % 8 for i in range(1, 8)] if size else []
    stages = [(0x1120, -1)] + [(0x1121, p) for p in peers] + [(0x1124, -1)]
    stages += [(0x1122, p) for p in peers] + [(0x1123, -1)]
    for i, (tag, peer) in enumerate(stages):
        t = 101000 + i * 1000
        put_event(timer, raw, layout, name, i, t, t + 500, core=core, m=0, flags=((peer + 1) << 32) | tag)
        raw[layout["metadata"] + ((core * raw[6] + family) * layout["capacity"] + i) * 7 + 4] = size
    if phase == "backward":
        put_event(timer, raw, layout, "AIV_BW_DP_SEND", 0, 120000, 120500, core=2, flags=0x4303)
    return raw


@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_ag_parser_checks_owner_size_and_phase_order(timer_fixture, tmp_path, phase):  # noqa: F811
    timer = timer_fixture
    for size in (0, 20 << 20):
        path = tmp_path / f"rank_3_{phase}_time.bin"
        path.write_bytes(ag_raw(timer, 3, phase, size).tobytes())
        (tmp_path / "rank_3_capture.json").write_text(json.dumps({f"{phase}_ag_size": size}))
        trace = timer.export_rank(tmp_path, 3, include_wait=True)
        puts = [e for e in trace if "AG_PUT" in e["name"]]
        assert len(puts) == (7 if size else 0)
        assert all(e["args"]["transfer_bytes"] == size for e in puts)
        events, info = timer.decode(path, 3)
        timer.validate_udma_ag(3, events, info, size)
        dispatch = "AIV_DISPATCH" if phase == "forward" else "AIV_BW_REDISPATCH_X_WAIT"
        late = dict(name=dispatch, end_cycle=102500)
        with pytest.raises(ValueError, match="Redispatch"):
            timer.validate_udma_ag(3, [*events, late], info, size)
        bad = dict(name="AIV_COMBINE" if phase == "forward" else "AIV_BW_COMBINE_PUT", start_cycle=100999)
        with pytest.raises(ValueError, match="before"):
            timer.validate_udma_ag(3, [*events, bad], info, size)
        if phase == "backward":
            staged, = [e for e in events if e["name"] == "AIV_BW_DP_UDMA"]
            assert staged["task"] == {"route_rows": 66}
            with pytest.raises(ValueError, match="MTE"):
                timer.validate_udma_ag(3, [*events, dict(name="AIV_BW_COMBINE_MTE")], info, size)
        if size:
            with pytest.raises(ValueError, match="coverage"):
                timer.validate_udma_ag(3, events, info, size // 2)
        path.write_bytes(ag_raw(timer, 3, phase, size, 1).tobytes())
        with pytest.raises(ValueError, match="sender"):
            timer.validate_udma_ag(3, timer.decode(path, 3)[0], info, size)


def test_single_launch_and_real_timer_export(timer_fixture, tmp_path):  # noqa: F811
    """Stub only the NPU launch. Run the shell and offline parser on 16 real-format buffers."""
    train = tmp_path / "experiments/megamoe/tests/w8a8/run_training.py"
    train.parent.mkdir(parents=True)
    train.touch()
    source = tmp_path / "raw"
    source.mkdir()
    for rank in range(8):
        raw, layout = raw_buffer(timer_fixture, with_waves=True)
        put_event(timer_fixture, raw, layout, "AIV_SWIGLU_WAIT", 0, 101000, 102000, core=1, wave=0, flags=0x1106)
        put_event(timer_fixture, raw, layout, "AIV_FORWARD_STAGE", 0, 102000, 103000, core=1, wave=0, flags=0x1107)
        put_event(timer_fixture, raw, layout, "AIV_SWIGLU", 0, 103000, 104000, core=1, wave=0)
        put_event(timer_fixture, raw, layout, "AIV_COMBINE_WAIT", 0, 104000, 105000, core=2, wave=0, flags=0x1108)
        put_event(timer_fixture, raw, layout, "AIV_COMBINE", 0, 105000, 106000, core=2, wave=0)
        (source / f"rank_{rank}_forward_time.bin").write_bytes(raw.tobytes())
        raw, layout = raw_buffer(timer_fixture, phase=1, with_waves=True)
        put_event(timer_fixture, raw, layout, "AIV_BW_DISPATCH", 0, 107000, 109000, core=2, flags=0x2000)
        (source / f"rank_{rank}_backward_time.bin").write_bytes(raw.tobytes())
        manifest = dict(rank=rank, world_size=8, phases=["forward", "backward"])
        (source / f"rank_{rank}_capture.json").write_text(json.dumps(manifest))

    timeout = tmp_path / "timeout"
    timeout.write_text("""#!/usr/bin/env bash
set -eu
echo "$@" >> "$STUB/launches"
cp -R "$STUB/raw" timer
""")
    timeout.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", STUB=str(tmp_path),
               PYTHON=sys.executable, PYTHONPATH=f"{ROOT}/experiments/megamoe/python:{ROOT}")
    script = SCRIPTS / "run_w8a8_ep8_trace.sh"
    subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, check=True)
    launch, = (tmp_path / "launches").read_text().splitlines()
    assert "torch.distributed.run --standalone --nproc-per-node=8" in launch
    assert "ag-size" not in launch
    assert "--trace-once --timer --skip precision --warmup 0 --loops 1" in launch
    out, = (tmp_path / "results").iterdir()
    for phase, markers in (("forward", ("AIV_GMM1_WAIT", "AIV_GMM2_WAIT", "AIV_COMBINE")),
                           ("backward", ("AIV_BW_REDISPATCH_X",))):
        events = json.loads((out / f"traces/all_rank_{phase}_trace.json").read_bytes())["traceEvents"]
        assert not any("_AG_" in e["name"] for e in events)
        for marker in markers:
            assert {e["args"]["rank"] for e in events if marker in e["name"]} == set(range(8))
    subprocess.run(["bash", str(script), "--export-only", str(source)], cwd=tmp_path, env=env, check=True)
    assert (tmp_path / "launches").read_text().splitlines() == [launch]
