"""CPU protocol and driver tests for the EP8 forward AG experiment."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from experiments.megamoe.tests.bf16.test_training_timer import put_event, raw_buffer
from experiments.megamoe.tests.bf16.test_training_timer import timer as timer_fixture  # noqa: F401
from experiments.megamoe.tests.w8a8 import forward_ag as ag


ROOT = Path(__file__).resolve().parents[4]
KERNEL = ROOT / "experiments/megamoe/csrc/kernels/mega_moe"


@pytest.mark.parametrize("sites", ["", "1,1", "0,2", "6", "-2", "1,"])
def test_invalid_sites(sites):
    with pytest.raises(argparse.ArgumentTypeError):
        ag.parse_sites(sites)


def test_receiver_check():
    data = np.full((8, 5, 4, 4096), -1, dtype=np.int32)
    sent = [[0] * 5 for _ in range(8)]
    sent[7] = [8, 0, 0, 0, 1]
    sent[1] = [6, 0, 0, 0, 0]
    source = np.arange(data.size, dtype=np.int32).reshape(data.shape)
    data[7, 0, :2] = source[7, 0, :2]
    data[7, 4, 0] = source[7, 4, 0]
    assert ag.check_receive(0, sent, data, 17, 8)
    assert not ag.check_receive(0, sent, data, 1, 8)
    assert not ag.check_receive(0, sent, data, 17, 7)
    data[1, 0, 0, 0] = 0
    assert not ag.check_receive(0, sent, data, 17, 8)
    data[1, 0, 0, 0] = -1
    data[7, 0, 1, -1] ^= 1
    assert not ag.check_receive(0, sent, data, 17, 8)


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


@pytest.mark.parametrize("timer_enabled", [False, True])
def test_sender_with_host_stubs(tmp_path, timer_enabled):
    """Run actual poll/submit code against a fake GM flag and a checked nonblocking PUT."""
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("needs C++17")
    source = (KERNEL / "stage/mega_moe_ag_tiles.hpp").read_text()
    # Replace device-only SDK dependencies. Keep both the real layout and sender body.
    sender = source[source.index("namespace MegaMoeImpl {") :]
    program = (
        r"""
#include "mega_moe_ag_tiles.hpp"
#include <cassert>
#define __aicore__
#define __gm__
namespace MegaMoeTrainTimer {
enum class AivStage { AIV_AG_PUT_S1=0x1111 };
enum { AIV_FORWARD_STAGE };
}
struct MegaMoeTrainTimerDevice {
    struct MetadataContext {};
    unsigned events=0;
    MetadataContext SaveMetadataContext(){return {};}
    void RestoreMetadataContext(MetadataContext){}
    void SetScopedTask(int,unsigned,unsigned,unsigned,unsigned bytes,unsigned,unsigned tag){
        assert(bytes==16384 && tag>=0x1111 && tag<=0x1115);
    }
    void SetTaskContext(unsigned peer,unsigned){assert(peer<8);}
    int BeginPassiveInterval(int,int,int){return 0;}
    void EndPassiveInterval(int,int){++events;}
};
static unsigned drained[2]{};
void aclshmemx_udma_qp_quiet(unsigned peer, unsigned qp) {drained[qp-32]|=1U<<peer;}
namespace AscendC {
static int reads, ready;
inline int ReadGmByPassDCache(int* p) {return p ? *p : ++reads >= ready ? 1 : 0;}
template<class T> inline void WriteGmByPassDCache(T* dst, T v) {*dst=v;}
inline unsigned GetSystemCycle(){static unsigned t; return ++t;}
}
using namespace MegaMoeImpl;
constexpr unsigned GM_FLAG_POLL_BACKOFF_CYCLES=2;
static unsigned srcRank, site, n;
static unsigned char tx[kAgInputBytes], rx[kAgReceiveBytes];
namespace MegaMoeUrma {
template<bool Wait> void PutSpan(unsigned char* d, unsigned char* s, unsigned bytes, unsigned peer, unsigned qp) {
    static_assert(!Wait);
    assert(bytes==16384 && peer==(srcRank+1+n%7)%8 && peer!=srcRank);
    assert(qp==32+(site==3));
    assert(s==tx+(site*4+n/7)*bytes && d==rx+srcRank*kAgInputBytes+(s-tx));
    ++n;
}
}
"""
        + sender
        + r"""
int main(){
    int progress[6*kAgStride]{};
    for(srcRank=0;srcRank<8;++srcRank) for(site=0;site<5;++site){
        AgTileArgs a{(uint64_t)tx,(uint64_t)rx,(uint64_t)progress,0,1u<<site,28,srcRank,32};
        MegaMoeTrainTimerDevice timer;
        AgTileSender s{a,&timer};
        n=0;
        AscendC::reads=0; AscendC::ready=2;
        s.DuringWait(site,nullptr,1); assert(n==0);
        AscendC::ready=1000;
        s.DuringWait((site+1)%5,nullptr,1); assert(n==0);
        s.DuringWait<true>(site,nullptr,1); assert(n==28);
        s.Publish(site==3);
        assert(progress[site*kAgStride]==28);
#ifdef DEEPEP_MEGAMOE_TIMER
        assert(timer.events==28);
#endif
    }
    uint64_t stats[7]{};
    AgTileArgs a{0,0,(uint64_t)progress,(uint64_t)stats,31,28,7,32};
    unsigned counts[5]={2,9,1,3,5};
    for(unsigned i=0;i<5;++i) progress[i*kAgStride]=counts[i];
    RetireAgTiles(a);
    assert(drained[0]==127 && drained[1]==7);
    for(unsigned i=0;i<5;++i) assert(stats[i]==counts[i]);
    assert(stats[6]>stats[5]);
}
"""
    )
    if timer_enabled:
        program = "#define DEEPEP_MEGAMOE_TIMER 1\n" + program
    exe = tmp_path / "test_ag"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(KERNEL / "common"), "-x", "c++", "-", "-o", str(exe)],
        input=program,
        text=True,
        check=True,
    )
    subprocess.run([str(exe)], check=True, timeout=10)
