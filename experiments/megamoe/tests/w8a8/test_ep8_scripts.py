"""Exercise the EP8 shell entry points without an NPU or SSH connection."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "experiments/megamoe/scripts"


def preview(*args):
    return subprocess.run(
        ["bash", str(SCRIPTS / "run_w8a8_ep8_trace.sh"), "--dry-run", "--overlap", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        text=True,
        capture_output=True,
    )


def test_ag_preview():
    result = preview("--bwd-last-mib", "12.5", "--fwd-first-mib", "25")
    assert result.returncode == 0, result.stderr
    assert "loops=100" in result.stdout
    assert "'forward': [25, 10, 5], 'backward': [21, 10, 5, 12.5]" in result.stdout
    assert "'forward': [25, 10, 5], 'backward': [105, 10, 5, 12.5]" in result.stdout
    result = preview(
        "1", "--fwd-first-mib", "32", "--fwd-last-mib", "8", "--bwd-first-mib", "64", "--bwd-last-mib", "9"
    )
    assert result.returncode == 0, result.stderr
    assert "loops=1" in result.stdout
    assert result.stdout.count("'forward': [32, 10, 8], 'backward': [64, 10, 5, 9]") == 2


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", "abc"])
def test_bad_size(bad):
    assert preview("--bwd-first-mib", bad).returncode != 0


def test_scp_four_distinct_files(tmp_path):
    script = tmp_path / "experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPTS / script.name, script)
    dest = tmp_path / "dest"
    dest.mkdir()
    mock = tmp_path / "scp"
    mock.write_text("""#!/usr/bin/env bash
set -eu
[[ $# == 5 && $5 == root@10.83.40.120:/home/wyb00939310/ ]]
cp -L "$1" "$2" "$3" "$4" "$DEST/"
""")
    mock.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin", "DEST": str(dest)}

    def run(*args):
        return subprocess.run(["bash", str(script), *args], env=env, cwd=tmp_path, capture_output=True)

    for name in ("old", "new"):
        folder = tmp_path / f"results/w8a8-ep8-{name}"
        for group in ("baseline", "overlap"):
            traces = folder / group / "traces"
            traces.mkdir(parents=True)
            (traces / "performance_trace.json").write_text("not requested")
            for phase in ("forward", "backward"):
                (traces / f"all_rank_{phase}_trace.json").write_text(f"{name} {group} {phase}")
        if name == "old":
            os.utime(folder, (100, 100))

    assert run().returncode == 0
    assert {p.name: p.read_text() for p in dest.iterdir()} == {
        f"w8a8-ep8-new_{g}_{p}.json": f"new {g} {p}" for g in ("baseline", "overlap") for p in ("forward", "backward")
    }
    (folder / "overlap/traces/all_rank_backward_trace.json").write_text("")
    assert run().returncode != 0
    assert len(list(dest.iterdir())) == 4
    assert run("results/w8a8-ep8-old").returncode == 0
    assert len(list(dest.iterdir())) == 8
