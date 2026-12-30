"""Exercise the EP8 shell entry points without an NPU or SSH connection."""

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
                  "microbatches=0", "forward_ag=31", "backward_ag='both'"):
        assert value in result.stdout
    result = preview("--forward-ag", "2,5", "--backward-ag", "tail", "--backward-ag-limit", "3")
    assert result.returncode == 0, result.stderr
    assert "forward_ag=18" in result.stdout and "backward_ag='tail'" in result.stdout
    assert "backward_ag_limit=3" in result.stdout
    result = preview("--forward-ag", "off", "--backward-ag", "off")
    assert result.returncode == 0 and "forward_ag=0" in result.stdout and "backward_ag='off'" in result.stdout


@pytest.mark.parametrize("args", [("--overlap",), ("--loops", "2"), ("--forward-ag", "2,2"),
                                  ("--backward-ag", "grouped"), ("--forward-ag-limit", "29"),
                                  ("--backward-ag-limit", "0"), ("--bwd-first-mib", "20")])
def test_reject_invalid_or_retired_options(args):
    assert preview(*args).returncode != 0


def test_scp_only_two_traces_and_matching_tile_report(tmp_path):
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
        return json.dumps(dict(run=name, ranks=[dict(rank=0, forward_tile_counts=[1, 2, 0, 0, 0],
                                                    backward_tile_counts=[3, 4])]))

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


def test_single_launch_and_real_timer_export(timer_fixture, tmp_path):  # noqa: F811
    """Stub only the NPU launch. Run the shell and wheel's offline parser on 16 real-format buffers."""
    train = tmp_path / "experiments/megamoe/tests/w8a8/run_training.py"
    train.parent.mkdir(parents=True)
    train.touch()
    source = tmp_path / "raw"
    source.mkdir()
    for rank in range(8):
        for phase, name, core, tag in (("forward", "AIV_FORWARD_STAGE", 1, 0x1111),
                                       ("backward", "AIV_BW_DP_SEND", 2, 0x4301)):
            raw, layout = raw_buffer(timer_fixture, phase=int(phase == "backward"), with_waves=True)
            flags = ((((rank + 1) % 8) + 1) << 32) | tag
            put_event(timer_fixture, raw, layout, name, 0, 101000, 102000, core=core, m=0, flags=flags)
            family = timer_fixture.p.DYNAMIC_NAMES.index(name)
            raw[layout["metadata"] + (core * raw[6] + family) * layout["capacity"] * 7 + 4] = 16384
            (source / f"rank_{rank}_{phase}_time.bin").write_bytes(raw.tobytes())
        manifest = dict(forward_ag=dict(tile_counts=[1, 0, 0, 0, 0], retire_cycles=[122000, 124000]),
                        backward_ag=dict(tile_counts=[1, 0]))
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
    assert "--trace-once --timer --skip precision --warmup 0 --loops 1" in launch
    out, = (tmp_path / "results").iterdir()
    for phase, marker in (("forward", "AIV_AG_PUT_S1"), ("backward", "AIV_BW_AG_MIDDLE")):
        events = json.loads((out / f"traces/all_rank_{phase}_trace.json").read_bytes())["traceEvents"]
        assert {e["args"]["rank"] for e in events if marker in e["name"]} == set(range(8))
    subprocess.run(["bash", str(script), "--export-only", str(source)], cwd=tmp_path, env=env, check=True)
    assert (tmp_path / "launches").read_text().splitlines() == [launch]
