"""CPU checks for a single EP8 forward/backward trace."""

from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.megamoe.tests.w8a8 import tile_ag


ROOT = Path(__file__).resolve().parents[4]


def test_send_conditions_with_device_stubs(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++17")
    kernel = ROOT / "experiments/megamoe/csrc/kernels/mega_moe"
    schedule = (kernel / "stage/mega_moe_w8a8_schedule_backward.hpp").read_text()
    body = schedule[
        schedule.index("__aicore__ inline void FusedTrain::ReplayGroup") : schedule.index(
            "__aicore__ inline void FusedTrain::ConsumeGradientTiles"
        )
    ]
    source = (
        r"""
#include <cassert>
#include "mega_moe_w8a8_ag.hpp"
using namespace MegaMoeTrainW8A8;
#define __gm__
#define __aicore__
#define DEEPEP_MEGAMOE_UDMA
namespace AscendC { void AtomicAdd(int* x,int v){*x+=v;} }
enum {DB_SEQUENCE, DW_DONE, DW1_ESTIMATED_END, REPLAY_READY};
namespace MegaMoeTrainTimer {enum {AIV_BW_DISPATCH, AIV_BW_DP_SEND};}
struct MegaMoeTrainTimerPassiveScope {template<class... Args> MegaMoeTrainTimerPassiveScope(Args...){}};
struct FusedTrain {
    int progress=0, ready=0, sends=0, publications=0, replays=0;
    uint64_t deadline=2000;
    struct Args{ unsigned agMode, agLimit, rank; uint64_t agProgress, agOffset; } a{7,64,7,(uint64_t)&progress,0};
    unsigned agMiddle_=0, agTail_=0;
    struct Pending{int peer=-1;} pendingDx_[4];
    int timer_=0;
    unsigned GetBlockNum(){return 32;}
    unsigned VCore(){return 1;}
    unsigned Rows(unsigned e){return e%2;}
    void ReplaySourceRows(unsigned,unsigned,unsigned e,bool){assert(e%2); ++replays;}
    void PublishFlag(unsigned,unsigned,unsigned,unsigned value){assert(value==unsigned(++publications));}
    uint64_t FlagAddress(unsigned s,unsigned,unsigned){return s==DW1_ESTIMATED_END?(uint64_t)&deadline:(uint64_t)&ready;}
    template<class T> T ReadGmByPassDCache(T* x){return *x;}
    bool CanPaceDxReads(){return true;}
    uint64_t GetSystemCycle(){return 1;}
    uint64_t Peer(unsigned rank,uint64_t off){return uint64_t(rank)*Ag::kBytes+off;}
    void Copy(uint64_t dst,uint64_t src,uint32_t bytes){
        assert(bytes==16384 && dst/Ag::kBytes==sends%7 && src/Ag::kBytes==7);
        assert(dst%Ag::kBytes==src%Ag::kBytes);
        if(++sends==3) ready=1;
    }
    void ReplayGroup(unsigned);
    void TryAgTiles(unsigned,unsigned,unsigned,unsigned);
};
"""
        + body
        + r"""
int main() {
    FusedTrain op;
    op.ReplayGroup(0); op.ReplayGroup(4);
    assert(op.progress==1 && op.publications==8 && op.replays==4);
    auto middle=[&](){ op.TryAgTiles(DB_SEQUENCE, 4, 0, 1); };
    middle(); assert(!op.sends);
    op.progress=65; middle(); assert(!op.sends);
    op.progress=32; op.pendingDx_[3].peer=4; middle(); assert(!op.sends);
    op.pendingDx_[3].peer=-1; middle(); assert(op.agMiddle_==3);
    middle(); assert(op.sends==3);
    op.ready=0; op.TryAgTiles(DW_DONE,0,1,1); assert(!op.agTail_);
    op.deadline=4000; op.TryAgTiles(DW_DONE,0,1,1);
    assert(op.agTail_==64 && op.sends==67);
}
"""
    )
    binary = tmp_path / "schedule"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(kernel / "common"), "-x", "c++", "-", "-o", str(binary)],
        input=source,
        text=True,
        check=True,
    )
    subprocess.run([str(binary)], timeout=5, check=True)


@pytest.mark.parametrize("enabled,corrupt", [(False, False), (True, False), (True, True)])
def test_trace_one_graph(tmp_path, monkeypatch, enabled, corrupt):
    calls = []
    args = SimpleNamespace(output=tmp_path, forward_ag=31 if enabled else 0,
                           backward_ag="both" if enabled else "off", forward_ag_limit=7,
                           backward_ag_limit=64, seq=4096, expert_per_rank=8)
    timer = tmp_path / "timer"
    timer.mkdir()
    fwd = np.full((8, 5, 4, 4096), -1, dtype=np.int32)
    fwd[7, 0, 0] = np.arange(4096) + 7 * 5 * 4 * 4096
    bwd = np.zeros((8, 32, 16384), dtype=np.uint8)
    bwd[0] = np.arange(16384) + np.arange(1, 33)[:, None]
    bwd[7, 0] = np.arange(16384) + 7 * 32 + 1
    if corrupt:
        bwd[7, 0, -1] ^= 1
    op = SimpleNamespace()
    if enabled:
        op._plan = SimpleNamespace(reset_ag_receive=lambda: calls.append("reset"),
                                   read_ag_receive=lambda: SimpleNamespace(numpy=lambda: fwd))
        op._w8a8_backward_plan = SimpleNamespace(ag_snapshot=lambda: SimpleNamespace(numpy=lambda: bwd))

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
            for r in range(8):
                manifest = dict(rank=r, world_size=8, phases=["forward", "backward"])
                if enabled:
                    manifest.update(forward_ag=dict(tile_counts=[1, 0, 0, 0, 0]),
                                    backward_ag=dict(tile_counts=[0, 1]))
                (timer / f"rank_{r}_capture.json").write_text(json.dumps(manifest))

    def step(*, with_counts):
        assert with_counts
        calls.extend(["forward", "backward"])
        return dict(counts=SimpleNamespace(cpu=lambda: np.full(8, 4096)))

    def barrier(stage):
        calls.append(stage)
        if stage == "trace-checked":
            local = json.loads((timer / "rank_0_check.json").read_text())
            for r in range(1, 8):
                (timer / f"rank_{r}_check.json").write_text(json.dumps(dict(local, rank=r)))

    group = SimpleNamespace(rank=lambda: 0, barrier=barrier)
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe.timer.bf16.capture",
                        SimpleNamespace(TimerCapture=Capture))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: calls.append("sync"))))
    with pytest.raises(RuntimeError, match="validation failed") if corrupt else nullcontext():
        tile_ag.trace_once(args, op, group, step)
    assert calls == (["reset"] if enabled else []) + [
        "sync", "trace-ready", "enter", "forward", "backward", "exit", "sync", "export",
        "trace-captured", "trace-checked",
    ] + ([] if corrupt else ["trace-reported"])
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] is not corrupt
    assert len(report["ranks"]) == 8
    local = report["ranks"][0]
    assert local["forward_sent_bytes"] == local["backward_sent_bytes"] == (16384 if enabled else 0)
    assert local["backward_receive_exact"] is not corrupt
