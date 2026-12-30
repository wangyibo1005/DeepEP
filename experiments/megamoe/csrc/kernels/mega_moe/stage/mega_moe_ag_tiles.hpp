#pragma once

#include "../common/mega_moe_ag_tiles.hpp"
#include "../common/mega_moe_utils.hpp"
#include "../timer/ascend_timer_device.hpp"
#include "../../mega_moe_urma/mega_moe_combine.hpp"

namespace MegaMoeImpl {

// Diagnostic only. Group zero's two AIVs never share a QP with Dispatch,
// Combine, each other or backward. No collective, quiet or retry on this path.
struct AgTileSender {
    AgTileArgs args;
    MegaMoeTrainTimerDevice* timer;
    uint32_t sent[kAgSites]{};

    __aicore__ inline bool Enabled(uint32_t site) const
    {
        return (args.sites & (1U << site)) && sent[site] < args.limit;
    }

    __aicore__ inline __gm__ int32_t* Progress(uint32_t slot) const
    {
        return reinterpret_cast<__gm__ int32_t*>(args.progress) + slot * kAgStride;
    }

    __aicore__ inline void Post(uint32_t site)
    {
        const uint32_t index = sent[site];
        const uint32_t peer = (args.rank + 1U + index % 7U) % 8U;
        const uint32_t offset = (site * kAgFragments + index / 7U) * kAgBytes;
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(args.receive) + args.rank * kAgInputBytes + offset;
        auto* src = reinterpret_cast<__gm__ uint8_t*>(args.input) + offset;
        const uint32_t qp = args.qpBase + (site == 3U ? 1U : 0U);
#ifdef DEEPEP_MEGAMOE_TIMER
        MegaMoeTrainTimerDevice::MetadataContext before{};
        int slot = -1;
        if (timer) {
            before = timer->SaveMetadataContext();
            const uint32_t tag = static_cast<uint32_t>(MegaMoeTrainTimer::AivStage::AIV_AG_PUT_S1) + site;
            timer->SetScopedTask(0, index, 1, 0, kAgBytes, 0, tag);
            timer->SetTaskContext(peer, tag);
            slot = timer->BeginPassiveInterval(MegaMoeTrainTimer::AIV_FORWARD_STAGE, 0, 256);
        }
#endif
        MegaMoeUrma::PutSpan<false>(dst, src, kAgBytes, peer, qp);
#ifdef DEEPEP_MEGAMOE_TIMER
        if (timer) {
            timer->EndPassiveInterval(MegaMoeTrainTimer::AIV_FORWARD_STAGE, slot);
            timer->RestoreMetadataContext(before);
        }
#endif
        ++sent[site];
    }

    // Enter only after useful work has been exhausted. Require the dependency
    // to stay unresolved for at least one normal poll interval before each PUT.
    template <bool Equal = false>
    __aicore__ inline void DuringWait(uint32_t site, __gm__ int32_t* flag, int32_t target)
    {
        while (Enabled(site)) {
            int32_t value = AscendC::ReadGmByPassDCache(flag);
            if (Equal ? value == target : value >= target) break;
            const auto start = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {
            }
            value = AscendC::ReadGmByPassDCache(flag);
            if (Equal ? value == target : value >= target) break;
            Post(site);
        }
    }

    __aicore__ inline void Publish(uint32_t lane)
    {
        for (uint32_t i = 0; i < kAgSites; ++i) {
            if ((i == 3U ? 1U : 0U) == lane) AscendC::WriteGmByPassDCache(Progress(i), int32_t(sent[i]));
        }
    }
};

// Ordered on the launch stream after forward. Both QPs are private to this
// experiment, and each site's destinations form a prefix of the same rotation.
__aicore__ inline void RetireAgTiles(const AgTileArgs& ag)
{
    using namespace AscendC;
    auto* progress = reinterpret_cast<__gm__ int32_t*>(ag.progress);
    auto* stats = reinterpret_cast<__gm__ uint64_t*>(ag.counts);
    const uint64_t start = GetSystemCycle();
    uint32_t peers[2]{};
    uint32_t counts[MegaMoeImpl::kAgSites]{};
    for (uint32_t i = 0; i < MegaMoeImpl::kAgSites; ++i) {
        counts[i] = ReadGmByPassDCache(progress + i * MegaMoeImpl::kAgStride);
        const uint32_t lane = i == 3U ? 1U : 0U;
        if (counts[i] > peers[lane]) peers[lane] = counts[i];
    }
    for (uint32_t lane = 0; lane < 2; ++lane) {
        for (uint32_t j = 0; j < 7U && j < peers[lane]; ++j)
            aclshmemx_udma_qp_quiet((ag.rank + 1U + j) % 8U, ag.qpBase + lane);
    }
    const uint64_t end = GetSystemCycle();
    for (uint32_t i = 0; i < MegaMoeImpl::kAgSites; ++i) WriteGmByPassDCache(stats + i, uint64_t(counts[i]));
    WriteGmByPassDCache(stats + 5, start);
    WriteGmByPassDCache(stats + 6, end);
}

}  // namespace MegaMoeImpl
