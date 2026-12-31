"""Exercise the EP8 shell entry points without an NPU or SSH connection."""

from array import array
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from experiments.megamoe.tests.bf16.test_training_timer import put_event, raw_buffer
from experiments.megamoe.tests.bf16.test_training_timer import timer as timer_fixture  # noqa: F401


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
                  "microbatches=0", "ag_size=20"):
        assert value in result.stdout
    for size in (0, 1, 32):
        result = preview("--ag-size", str(size))
        assert result.returncode == 0, result.stderr
        assert f"ag_size={size}," in result.stdout


@pytest.mark.parametrize("options,forward,backward", [
    ([], 20, 20),
    (["--ag-size", "8"], 8, 8),
    (["--forward-ag-size", "0"], 0, 20),
    (["--backward-ag-size", "0", "--ag-size", "7"], 7, 0),
    (["--ag-size", "0", "--backward-ag-size", "30"], 0, 30),
    (["--forward-ag-size", "10", "--backward-ag-size", "30"], 10, 30),
])
def test_independent_phase_overrides(options, forward, backward):
    result = preview(*options)
    assert result.returncode == 0, result.stderr
    assert f"forward_ag_size={forward}," in result.stdout
    assert f"backward_ag_size={backward}," in result.stdout


@pytest.mark.parametrize("args", [("--overlap",), ("--loops", "2"), ("--forward-ag", "1"),
                                  ("--backward-ag", "both"), ("--ag-size", "nan"),
                                  ("--ag-size", "-1"), ("--ag-size", "4096"),
                                  ("--forward-ag-size", "-1"), ("--backward-ag-size", "4096")])
def test_reject_invalid_or_retired_options(args):
    assert preview(*args).returncode != 0


def test_scp_only_two_traces_and_matching_ag_report(tmp_path):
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
        return json.dumps(dict(run=name, ag_size_bytes=20 << 20, remote_bytes_per_rank_per_phase=140 << 20))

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
        path = tmp_path / "test.bin"
        path.write_bytes(ag_raw(timer, 3, phase, size).tobytes())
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


@pytest.mark.parametrize("forward,backward", [(20, 20), (10, 30), (0, 12), (9, 0)])
def test_single_launch_and_real_timer_export(timer_fixture, tmp_path, forward, backward):  # noqa: F811
    """Stub only the NPU launch. Run the shell and wheel's offline parser on 16 real-format buffers."""
    train = tmp_path / "experiments/megamoe/tests/w8a8/run_training.py"
    train.parent.mkdir(parents=True)
    train.touch()
    source = tmp_path / "raw"
    source.mkdir()
    for rank in range(8):
        for phase in ("forward", "backward"):
            raw = ag_raw(timer_fixture, rank, phase, (forward if phase == "forward" else backward) << 20)
            (source / f"rank_{rank}_{phase}_time.bin").write_bytes(raw.tobytes())
        manifest = (dict(ag_size=20 << 20) if forward == backward else
                    dict(forward_ag_size=forward << 20, backward_ag_size=backward << 20))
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
    options = ["--forward-ag-size", str(forward), "--backward-ag-size", str(backward)]
    subprocess.run(["bash", str(script), *options], cwd=tmp_path, env=env, check=True)
    launch, = (tmp_path / "launches").read_text().splitlines()
    assert "torch.distributed.run --standalone --nproc-per-node=8" in launch
    assert "--ag-size 20" in launch
    assert " ".join(options) in launch
    assert "--trace-once --timer --skip precision --warmup 0 --loops 1" in launch
    out, = (tmp_path / "results").iterdir()
    for phase, marker in (("forward", "AIV_AG_PUT"), ("backward", "AIV_BW_AG_PUT")):
        events = json.loads((out / f"traces/all_rank_{phase}_trace.json").read_bytes())["traceEvents"]
        size = forward if phase == "forward" else backward
        puts = [e["args"] for e in events if marker in e["name"]]
        assert {e["rank"] for e in puts} == (set(range(8)) if size else set())
        assert all(e["transfer_bytes"] == size << 20 for e in puts)
    subprocess.run(["bash", str(script), "--export-only", str(source)], cwd=tmp_path, env=env, check=True)
    assert (tmp_path / "launches").read_text().splitlines() == [launch]
