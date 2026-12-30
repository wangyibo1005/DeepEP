"""Host-only tests for the EP8 backward AG probe."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from experiments.megamoe.tests.bf16.test_training_timer import put_event, raw_buffer
from experiments.megamoe.tests.bf16.test_training_timer import timer as timer_fixture  # noqa: F401
from experiments.megamoe.tests.w8a8 import backward_ag as ag


ROOT = Path(__file__).resolve().parents[4]


def test_ag_mapping_and_abi(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("needs a C++17 compiler")
    binary = tmp_path / "mapping"
    source = r"""
#include "mega_moe_w8a8_backward_params.hpp"
#include <cassert>
using namespace MegaMoeTrainW8A8;
int main() {
    static_assert(Ag::kBytes == 4194304 && Ag::kTileBytes == 16384);
    for (unsigned src = 0; src < 8; ++src) {
        bool written[8][Ag::kSlots]{};
        for (unsigned i = 0; i < 2*Ag::kMaxPerWindow; ++i) {
            const auto target = Ag::Destination(src, i);
            assert(target.rank < 8 && target.rank != src && target.slot == i / 7);
            assert(!written[target.rank][target.slot]);
            written[target.rank][target.slot] = true;
        }
    }
}
"""
    include = ROOT / "experiments/megamoe/csrc/kernels/mega_moe/common"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(include), "-x", "c++", "-", "-o", str(binary)],
        input=source,
        check=True,
        text=True,
    )
    subprocess.run([str(binary)], check=True)


def test_receive_validation_including_unwritten_slots():
    # For destination 0, source 7 sends ordinal 0 and 7, source 1 would need 7 sends.
    counts = [[0, 0] for _ in range(8)]
    counts[7] = [1, 7]
    counts[1] = [3, 3]
    buf = bytearray(8 * ag.SLOTS * ag.TILE_BYTES)
    for i in [*range(32), 7 * 32, 7 * 32 + 1]:
        buf[i * ag.TILE_BYTES : (i + 1) * ag.TILE_BYTES] = bytes((i + 1 + a) % 256 for a in range(ag.TILE_BYTES))
    assert ag.check_receive(0, counts, buf)
    buf[-1] = 42
    assert not ag.check_receive(0, counts, buf)
    buf[-1] = 0
    counts[7] = [1, 6]
    assert not ag.check_receive(0, counts, buf)


def test_tile_timer_decode(timer_fixture, tmp_path):  # noqa: F811
    timer = timer_fixture
    raw, layout = raw_buffer(timer, phase=1, with_waves=True)
    family = timer.p.DYNAMIC_NAMES.index("AIV_BW_DP_SEND")
    for index in range(2):
        put_event(
            timer,
            raw,
            layout,
            "AIV_BW_DP_SEND",
            index,
            102000 + index * 4000,
            104000 + index * 4000,
            m=index,
            core=2,
            flags=((index + 2) << 32) | (0x4301 + index),
        )
        off = layout["metadata"] + ((2 * raw[6] + family) * layout["capacity"] + index) * 7
        raw[off + 4] = ag.TILE_BYTES
    (tmp_path / "rank_0_backward_time.bin").write_bytes(raw.tobytes())
    manifest = tmp_path / "rank_0_capture.json"
    manifest.write_text(json.dumps(dict(backward_ag=dict(tile_counts=[1, 1]))))
    trace = timer.export_rank(tmp_path, 0, include_wait=True)
    assert [e["name"] for e in trace] == ["AIV_BW_AG_MIDDLE", "AIV_BW_AG_TAIL"]
    assert [e["dur"] for e in trace] == [2, 2]
    manifest.write_text(json.dumps(dict(backward_ag=dict(tile_counts=[2, 0]))))
    with pytest.raises(ValueError, match="backward AG Timer"):
        timer.export_rank(tmp_path, 0, include_wait=True)
