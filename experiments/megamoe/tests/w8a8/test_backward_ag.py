"""Offline compatibility with the original backward Timer format."""
import json

import pytest

from experiments.megamoe.tests.bf16.test_training_timer import put_event, raw_buffer
from experiments.megamoe.tests.bf16.test_training_timer import timer as timer_fixture  # noqa: F401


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
        raw[off + 4] = 16384
    (tmp_path / "rank_0_backward_time.bin").write_bytes(raw.tobytes())
    manifest = tmp_path / "rank_0_capture.json"
    manifest.write_text(json.dumps(dict(backward_ag=dict(tile_counts=[1, 1]))))
    trace = timer.export_rank(tmp_path, 0, include_wait=True)
    assert [e["name"] for e in trace] == ["AIV_BW_AG_MIDDLE", "AIV_BW_AG_TAIL"]
    assert [e["dur"] for e in trace] == [2, 2]
    manifest.write_text(json.dumps(dict(backward_ag=dict(tile_counts=[2, 0]))))
    with pytest.raises(ValueError, match="backward AG Timer"):
        timer.export_rank(tmp_path, 0, include_wait=True)
