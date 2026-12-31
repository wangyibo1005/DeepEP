"""Offline compatibility with the original forward Timer format."""
import json

import pytest

from experiments.megamoe.tests.bf16.test_training_timer import put_event, raw_buffer
from experiments.megamoe.tests.bf16.test_training_timer import timer as timer_fixture  # noqa: F401


@pytest.mark.parametrize("site", [1, 2, 3, 4, 5])
def test_forward_ag_trace(timer_fixture, tmp_path, site):  # noqa: F811
    timer = timer_fixture
    raw, layout = raw_buffer(timer, with_waves=True)
    core = 2 if site == 4 else 1
    flags = (2 << 32) | (0x1110 + site)
    put_event(timer, raw, layout, "AIV_FORWARD_STAGE", 0, 101000, 102000, core=core, m=0, flags=flags, wave=3)
    family = timer.p.DYNAMIC_NAMES.index("AIV_FORWARD_STAGE")
    offset = layout["metadata"] + (core * raw[6] + family) * layout["capacity"] * 7
    raw[offset + 4] = 16384
    (tmp_path / "rank_0_forward_time.bin").write_bytes(raw.tobytes())
    counts = [int(i == site) for i in range(1, 6)]
    manifest = tmp_path / "rank_0_capture.json"
    meta = dict(tile_counts=counts, retire_cycles=[122000, 124000])
    manifest.write_text(json.dumps(dict(forward_ag=meta)))
    events = timer.export_rank(tmp_path, 0)
    (put,) = [e for e in events if "AG_PUT" in e["name"]]
    assert put["args"]["ag_site"] == site and put["args"]["peer_rank"] == 1
    assert put["args"]["tile_index"] == 0 and put["args"]["tile_bytes"] == 16384
    assert put["args"]["timing"] == "submission"
    (retire,) = [e for e in events if e["name"] == "AIV_AG_RETIRE"]
    assert retire["args"]["tile_counts"] == counts and retire["dur"] == 2
    counts[site - 1] += 1
    manifest.write_text(json.dumps(dict(forward_ag=meta)))
    with pytest.raises(ValueError, match="submissions differ"):
        timer.export_rank(tmp_path, 0)
