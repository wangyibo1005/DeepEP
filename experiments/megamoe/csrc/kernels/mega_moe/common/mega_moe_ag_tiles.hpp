#pragma once
#include <cstdint>

// EP8 diagnostic. One sender per sub-block type, each with its own additional QP.
// Each local fragment is sent to seven different remote ranks, never to self.
namespace MegaMoeImpl {
constexpr uint32_t kAgBytes = 16U * 1024U;
constexpr uint32_t kAgFragments = 4U;
constexpr uint32_t kAgSites = 5U;
constexpr uint32_t kAgInputBytes = kAgSites * kAgFragments * kAgBytes;
constexpr uint32_t kAgReceiveBytes = 8U * kAgInputBytes;
// The following backward window retains the original 2 MiB alignment.
constexpr uint32_t kAgAlignment = 2U << 20;
constexpr uint32_t kAgReserveBytes = (kAgReceiveBytes + kAgAlignment - 1) / kAgAlignment * kAgAlignment;
static_assert(kAgInputBytes * 8U <= kAgReserveBytes && kAgReserveBytes % kAgAlignment == 0);
constexpr uint32_t kAgStride = 16U;  // int32 words, one cache line per writer
struct AgTileArgs {
    uint64_t input, receive, progress, counts;
    uint32_t sites, limit, rank, qpBase;
};
}  // namespace MegaMoeImpl
