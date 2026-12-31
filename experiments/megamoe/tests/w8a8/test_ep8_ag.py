"""CPU tests for the EP8 bulk UDMA schedule. No Ascend runtime is required."""

from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.megamoe.tests.w8a8 import ep8_ag


ROOT = Path(__file__).resolve().parents[4]
KERNEL = ROOT / "experiments/megamoe/csrc/kernels/mega_moe"


def compile_and_run(tmp_path, program):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("needs C++17")
    binary = tmp_path / "test_kernel"
    subprocess.run([compiler, "-std=c++17", "-pthread", "-I", str(KERNEL / "common"), "-x", "c++", "-", "-o",
                    str(binary)], input=program, check=True, text=True)
    subprocess.run([str(binary)], check=True, timeout=20)


def test_bulk_ag_protocol(tmp_path):
    """Compile the actual sender. Model asynchronous writes by copying only at quiet."""
    sender = (KERNEL / "stage/mega_moe_w8a8_ag.hpp").read_text()
    body = sender[sender.index("namespace MegaMoeImpl {"):]
    program = r"""
#include "mega_moe_w8a8_backward_params.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <thread>
#include <vector>
#include <atomic>
#define __gm__
#define __aicore__
namespace AscendC {
inline void WriteGmByPassDCache(int32_t *p, int32_t x) { __atomic_store_n(p,x,__ATOMIC_SEQ_CST); }
inline int32_t ReadGmByPassDCache(int32_t *p) { std::this_thread::yield(); return __atomic_load_n(p,__ATOMIC_SEQ_CST); }
}
namespace MegaMoeTrainTimer {
enum class AivStage {AIV_AG_READY_WAIT,AIV_AG_BARRIER_WAIT,AIV_AG_PUT,AIV_AG_WAIT};
constexpr int AIV_FORWARD_STAGE = 0;
}
struct MegaMoeTrainTimerDevice {};
struct MegaMoeTrainTimerPassiveScope { template<class... T> MegaMoeTrainTimerPassiveScope(T...) {} };
using MegaMoeAivStageScope = MegaMoeTrainTimerPassiveScope;
namespace {
using namespace MegaMoeImpl;
AgArgs args[8]{};
thread_local unsigned rank, owner;
struct Request { uint8_t *source, *target; unsigned bytes; };
thread_local Request pending[8]{};
std::atomic<unsigned> arrived{}, retired{};
unsigned parties;
}
namespace MegaMoeUrma {
template<bool Wait>
void PutSpan(uint8_t *dst, uint8_t *src, unsigned bytes, unsigned peer, unsigned queue) {
    static_assert(!Wait);
    assert(arrived == parties && queue == owner && peer != rank && !pending[peer].source);
    auto &a = args[rank];
    const auto offset = uint64_t(dst) - a.peers[rank];
    assert(src == dst && bytes > 0 && offset >= kAgDataOffset + rank*a.bytes);
    assert(offset + bytes <= kAgDataOffset + (rank+1)*a.bytes);
    pending[peer] = {src, reinterpret_cast<uint8_t*>(a.peers[peer]+offset), bytes};
}
}
void aclshmemx_udma_qp_quiet(unsigned peer, unsigned queue) {
    auto& req = pending[peer];
    assert(queue == owner && req.source);
    memcpy(req.target, req.source, req.bytes);
    req = {};
    ++retired;
}
""" + body + r"""
int main() {
    for (unsigned workers: {1U, 7U, 32U, 64U}) {
        const unsigned size = 20U << 20;
        unsigned cursor = 0;
        for (unsigned w=0; w<workers; ++w) {
            const auto stripe = AgPartition(size, w, workers);
            assert(stripe.offset == cursor && stripe.bytes % 512 == 0 && stripe.bytes);
            if (workers == 32) assert(stripe.bytes == 640U * 1024);
            cursor += stripe.bytes;
        }
        assert(cursor == size);
    }
    constexpr unsigned workers=3;
    parties = 8*workers;
    std::vector<uint32_t> memory[8];
    for (unsigned r=0; r<8; ++r) memory[r].resize(AgReserveBytes(4096)/4);
    for (unsigned s=0; s<8; ++s) {
        args[s].rank=s;
        for(unsigned r=0; r<8; ++r) args[s].peers[r]=uint64_t(memory[r].data());
    }
    for (unsigned size: {4096U, 0U, 4096U}) {
        retired=0; arrived=0;
        std::vector<std::thread> threads;
        for(unsigned r=0; r<8; ++r) {
            args[r].bytes=size;
            auto* data = memory[r].data()+kAgDataOffset/4;
            std::fill(data, data+8*size/4, 0xffffffffU);
            for (unsigned i=0; i<size/4; ++i) data[r*size/4+i]=r*65536+i;
        }
        for(unsigned r=0; r<8; ++r) for(unsigned w=0; w<workers; ++w) {
            threads.emplace_back([=] {
                rank=r; owner=w;
                AgSender sender{args[r], w, workers, w, nullptr};
                ++arrived;
                sender.Issue();
                for(unsigned p=0; p<8; ++p) assert(bool(pending[p].source) == (size && p!=r));
                std::this_thread::yield();
                sender.Retire();
                assert(retired == (size ? parties*7 : 0));
            });
        }
        for(auto& t: threads) t.join();
        for (auto& mem: memory) for(unsigned r=0; r<8; ++r)
            for(unsigned i=0; i<size/4; ++i) assert(mem[kAgDataOffset/4+r*size/4+i] == r*65536+i);
    }
}
"""
    compile_and_run(tmp_path, program)


@pytest.mark.parametrize("forward,backward,corrupt", [
    (0, 0, False), (512, 512, False), (0, 1024, False), (512, 0, False), (512, 1024, False), (512, 1024, True),
])
def test_trace_one_graph(tmp_path, monkeypatch, forward, backward, corrupt):
    calls = []
    args = SimpleNamespace(output=tmp_path, seq=4096, expert_per_rank=8)
    timer = tmp_path / "timer"
    timer.mkdir()

    def snapshot(rank, is_backward):
        size = backward if is_backward else forward
        assert size
        seed = ((rank + (9 if is_backward else 1)) * 0x9E3779B1) & 0xFFFFFFFF
        buf = np.arange(size // 4, dtype=np.uint32) ^ np.uint32(seed)
        if corrupt and rank == 7 and is_backward:
            buf[-1] ^= 1
        return SimpleNamespace(numpy=lambda: buf.view(np.int32))

    op = SimpleNamespace(forward_ag_size=forward, backward_ag_size=backward,
                         _plan=SimpleNamespace(ag_snapshot=lambda r: snapshot(r, False)),
                         _w8a8_backward_plan=SimpleNamespace(ag_snapshot=lambda r: snapshot(r, True)))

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
    with pytest.raises(RuntimeError, match="mismatch") if corrupt else nullcontext():
        ep8_ag.trace_once(args, op, group, step)
    assert calls == [
        "sync", "trace-ready", "enter", "forward", "backward", "exit", "sync", "export",
        "trace-captured", "trace-checked",
    ] + ([] if corrupt else ["trace-reported"])
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] is not corrupt
    assert len(report["ranks"]) == 8
    for phase, size in (("forward", forward), ("backward", backward)):
        assert report[f"{phase}_ag_size_bytes"] == size
        assert report[f"{phase}_remote_bytes_per_rank"] == 7 * size
        assert report[f"{phase}_gathered_bytes_per_rank"] == 8 * size
        expected = (not corrupt or phase == "forward") if size else None
        assert report["ranks"][0][f"{phase}_receive_exact"] is expected
    if forward == backward:
        assert report["remote_bytes_per_rank_per_phase"] == 7 * forward
        assert report["gathered_bytes_per_rank_per_phase"] == 8 * forward
    else:
        assert "ag_size_bytes" not in report
    assert report["ranks"][0]["backward_mismatched_sources"] == ([7] if corrupt else [])


def test_backward_staged_dp_scatter(tmp_path):
    """Exercise the AIV1 drain with mixed destinations, partial batches and both dP widths."""
    source = (KERNEL / "stage/mega_moe_w8a8_send_backward.hpp").read_text()
    start = source.index("__aicore__ inline void FusedTrain::SendStagedDp()")
    body = source[start:source.index("\n#endif", start)]
    program = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#define __aicore__
enum class HardEvent {S_MTE2, MTE2_S};
template<HardEvent> void SyncFunc() {}
using std::min;
#define Min min
namespace MegaMoeTrainTimer { constexpr int AIV_BW_DP_SEND = 1; }
struct MegaMoeTrainTimerPassiveScope { template<class... T> MegaMoeTrainTimerPassiveScope(T...) {} };
constexpr unsigned N=1031, workers=5, me=3, prefix=128;
uint8_t staged[N*4], memory[8][prefix+N*4];
unsigned owner, pending[8], sent[N], width;
unsigned dest(unsigned i) { return (i*5+2)%8; }
unsigned route(unsigned i) { return (i*37)%N; }
namespace MegaMoeUrma {
template<bool Wait>
void PutSpan(uint8_t *dst, uint8_t *src, unsigned bytes, unsigned rank, unsigned qp) {
    static_assert(!Wait);
    uint32_t i = (src-staged)/width;
    assert(i<N && width==bytes && qp==owner && (i/8)%workers==owner);
    assert(rank==dest(i) && rank!=me && dst==memory[me]+prefix+route(i)*width);
    assert(!sent[i]++);
    ++pending[rank];
    memcpy(memory[rank]+(dst-memory[me]),src,bytes);
}
}
void aclshmemx_udma_qp_quiet(unsigned rank,unsigned qp) {
    assert(qp==owner && pending[rank] && pending[rank]<=32);
    pending[rank]=0;
}
struct FusedTrain {
    struct { unsigned topkWeightType, rank=me, world=8, topk=8, mapStride=8; uint64_t agDp=uint64_t(staged); } a;
    struct { unsigned dp=prefix; } peer;
    struct Map { unsigned *p; unsigned GetValue(unsigned i) const { return p[i]; } };
    unsigned buffer[8*8], timer_=0;
    Map DpMapSlot(unsigned slot) { assert(slot==0); return {buffer}; }
    void LoadDpMaps(unsigned first, unsigned count, Map map) {
        assert(count<=8 && first+count<=N);
        for (unsigned j=0;j<count;++j) {
            unsigned i=first+j;
            map.p[j*8]=dest(i);
            map.p[j*8+1]=route(i)/8;
            map.p[j*8+2]=route(i)%8;
        }
    }
    unsigned Total() { return N; }
    unsigned VCore() { return owner*2+1; }
    unsigned BackwardUdmaQueue() { return owner; }
    unsigned GetBlockNum() { return workers; }
    uint8_t *Addr(uint64_t address) { return reinterpret_cast<uint8_t*>(address); }
    uint8_t *Peer(unsigned rank,unsigned offset) { return memory[rank]+offset; }
    void SendStagedDp();
};
""" + body + r"""
int main() {
    for(unsigned w: {2U,4U}) {
        width=w;
        std::fill(sent,sent+N,0);
        for(unsigned i=0;i<N*width;++i) staged[i]=uint8_t(i+7);
        FusedTrain op{};
        op.a.topkWeightType=w==4;
        for(owner=0;owner<workers;++owner) {
            op.SendStagedDp();
            for (auto n: pending) assert(n==0);
        }
        for(unsigned i=0;i<N;++i) {
            assert(sent[i]==unsigned(dest(i)!=me));
            if(sent[i]) assert(!memcmp(memory[dest(i)]+prefix+route(i)*width,staged+i*width,width));
        }
    }
}
"""
    compile_and_run(tmp_path, program)


def test_forward_staged_routes(tmp_path):
    """Route indices must complete before publishing the count, even on an empty expert."""
    source = (KERNEL / "stage/mega_moe_send_mask.hpp").read_text()
    start = source.index("__aicore__ inline void PublishUdmaRoute(")
    body = source[start:source.index("\n#endif", start)]
    program = r"""
#include "mega_moe_w8a8_ag.hpp"
#include <cassert>
#include <cstring>
#include <initializer_list>
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
using namespace MegaMoeImpl;
static_assert(AgReserveBytes(20U<<20) == (162U<<20));
static_assert(AgReserveBytes(0) == (2U<<20));
alignas(512) uint8_t scratch[kAgDataOffset], window[512 + 64*kAgRouteBytes];
struct SendMaskConfig {
    uint64_t routeStage=uint64_t(scratch+kAgRouteOffset), routeIndexWinOffset=512,
             routeIndexAlignSize=kAgRouteBytes, expertCountWinOffset=0;
    unsigned routeQp=10;
};
void WriteGmByPassDCache(int32_t* p, int32_t x) { memcpy(p,&x,sizeof(x)); }
unsigned rows, expert, slot, calls;
namespace MegaMoeUrma {
template<bool Wait=true>
void PutSpan(uint8_t* dst, uint8_t* src, unsigned bytes, unsigned rank, unsigned qp) {
    static_assert(Wait);
    assert(rank==expert/8 && qp==10);
    auto base=scratch+kAgRouteOffset+expert*kAgRouteStride;
    if (rows && !calls) {
        assert(dst==window+512+slot*kAgRouteBytes && bytes==4*rows && src==base);
    } else {
        assert(calls==unsigned(rows!=0) && dst==window+slot*4 && bytes==4 && src==base+kAgRouteBytes);
        unsigned value;
        memcpy(&value,src,4);
        assert(value==(0xdf000000U|rows));
    }
    ++calls;
}
}
""" + body + r"""
int main() {
    for (expert=0;expert<64;++expert) for (unsigned n: {0U,1U,512U,4096U}) {
        rows=n;
        slot=(expert%8)*8+(expert/8+1)%8;
        calls=0;
        PublishUdmaRoute(SendMaskConfig{},window,expert,expert/8,slot,int32_t(0xdf000000U|rows));
        assert(calls==1+unsigned(n!=0));
    }
}
"""
    compile_and_run(tmp_path, program)
