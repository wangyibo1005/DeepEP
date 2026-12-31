// Shared EP8 AllGather layout. A rank owns its in-place source slice for the
// entire launch. The two directions have separate symmetric allocations.
#pragma once
#include <cstdint>
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGAMOE_AG_HD __host_aicore__
#else
#define MEGAMOE_AG_HD
#endif

namespace MegaMoeImpl {
constexpr uint32_t kAgWorld = 8, kAgOwners = 64, kAgAlign = 512;
constexpr uint32_t kAgPhaseBytes = (kAgOwners + kAgWorld) * 64;
// One local staging slot per routed expert. Keep route IDs and the
// epoch-tagged count out of the AG data and its barrier cache lines.
constexpr uint32_t kAgRouteOffset = 2 * kAgPhaseBytes;
constexpr uint32_t kAgRouteBytes = 4096 * sizeof(int32_t);
constexpr uint32_t kAgRouteStride = kAgRouteBytes + kAgAlign;
constexpr uint32_t kAgDataOffset = kAgRouteOffset + 64 * kAgRouteStride;
constexpr uint64_t kAgReserveAlign = 2ULL << 20;

struct AgArgs {
    uint64_t peers[kAgWorld];
    uint32_t rank, bytes;
};

constexpr uint64_t AgReserveBytes(uint32_t bytes)
{
    return ((kAgDataOffset + uint64_t(bytes) * kAgWorld + kAgReserveAlign - 1) / kAgReserveAlign) * kAgReserveAlign;
}

struct AgRange {
    uint32_t offset, bytes;
};

// All AIV1s partition the *same* input across each destination. Never
// multiply the requested payload by the number of workers.
MEGAMOE_AG_HD constexpr AgRange AgPartition(uint32_t bytes, uint32_t worker, uint32_t workers)
{
    const uint64_t blocks = bytes / kAgAlign;
    const uint32_t begin = uint32_t(blocks * worker / workers) * kAgAlign;
    const uint32_t end = uint32_t(blocks * (worker + 1) / workers) * kAgAlign;
    return {begin, end - begin};
}

MEGAMOE_AG_HD constexpr uint32_t AgPeer(uint32_t rank, uint32_t worker, uint32_t step)
{
    return (rank + 1U + (worker + step) % (kAgWorld - 1U)) % kAgWorld;
}
}  // namespace MegaMoeImpl
#undef MEGAMOE_AG_HD
