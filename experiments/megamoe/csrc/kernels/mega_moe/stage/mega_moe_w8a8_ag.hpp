#pragma once
#include "../common/mega_moe_w8a8_ag.hpp"
#include "../timer/ascend_timer_device.hpp"
#include "../../mega_moe_urma/mega_moe_combine.hpp"

namespace MegaMoeImpl {
// Only AIV1 enters these barriers. A full SyncAll here would also wait for
// AIV0, which may still be computing or waiting on a producer in this phase.
struct AgSender {
    const AgArgs& ag;
    uint32_t worker, workers, qp;
    MegaMoeTrainTimerDevice* timer;

    // Each cache line has a single writer. The two phases have independent
    // monotonically increasing generations, including on graph replay.
    __aicore__ inline void Fence(uint32_t phase) const
    {
        using namespace AscendC;
        const uint32_t offset = phase * kAgPhaseBytes;
        auto* flags = reinterpret_cast<__gm__ int32_t*>(ag.peers[ag.rank] + offset);
        auto* own = flags + worker * 16U;
        const int32_t generation = ReadGmByPassDCache(own) + 1;
        WriteGmByPassDCache(own, generation);
        for (uint32_t i = 0; i < workers; ++i) {
            while (ReadGmByPassDCache(flags + i * 16U) < generation) {}
        }
        // Publish only after every local owner has finished Dispatch / quiet.
        for (uint32_t peer = worker; peer < kAgWorld; peer += workers) {
            auto* remote = reinterpret_cast<__gm__ int32_t*>(ag.peers[peer] + offset);
            WriteGmByPassDCache(remote + (kAgOwners + ag.rank) * 16U, generation);
        }
        for (uint32_t peer = 0; peer < kAgWorld; ++peer) {
            while (ReadGmByPassDCache(flags + (kAgOwners + peer) * 16U) < generation) {}
        }
    }

    __aicore__ inline void Issue() const
    {
        {
            MegaMoeAivStageScope ready(timer, MegaMoeTrainTimer::AivStage::AIV_AG_READY_WAIT);
            Fence(0);
        }
        if (!ag.bytes) return;
        const auto stripe = AgPartition(ag.bytes, worker, workers);
        const uint64_t offset = kAgDataOffset + uint64_t(ag.rank) * ag.bytes + stripe.offset;
        auto* src = reinterpret_cast<__gm__ uint8_t*>(ag.peers[ag.rank] + offset);
        for (uint32_t step = 0; step < kAgWorld - 1; ++step) {
            const auto peer = AgPeer(ag.rank, worker, step);
            MegaMoeTrainTimerPassiveScope post(timer, MegaMoeTrainTimer::AIV_FORWARD_STAGE, 0, stripe.offset,
                                                1, UINT32_MAX, 1, 1, 0, stripe.bytes,
                                                static_cast<uint32_t>(MegaMoeTrainTimer::AivStage::AIV_AG_PUT), peer);
            // Symmetric destination at the same offset in the peer's window.
            MegaMoeUrma::PutSpan<false>(src, src, stripe.bytes, peer, qp);
        }
    }

    __aicore__ inline void Retire() const
    {
        if (ag.bytes) {
            const auto stripe = AgPartition(ag.bytes, worker, workers);
            for (uint32_t step = 0; step < kAgWorld - 1; ++step) {
                const auto peer = AgPeer(ag.rank, worker, step);
                MegaMoeTrainTimerPassiveScope wait(timer, MegaMoeTrainTimer::AIV_FORWARD_STAGE, 0, stripe.offset,
                                                    1, UINT32_MAX, 1, 1, 0, stripe.bytes,
                                                    static_cast<uint32_t>(MegaMoeTrainTimer::AivStage::AIV_AG_WAIT), peer);
                aclshmemx_udma_qp_quiet(peer, qp);
            }
        }
        MegaMoeAivStageScope done(timer, MegaMoeTrainTimer::AivStage::AIV_AG_BARRIER_WAIT);
        Fence(1);
    }
};
}  // namespace MegaMoeImpl
