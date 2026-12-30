// Experimental EP8 backward traffic probe. Host and device use the same slot layout.
#pragma once
#include <cstdint>

namespace MegaMoeTrainW8A8::Ag {
constexpr uint32_t kGrouped = 1U, kMiddle = 2U, kTail = 4U;
constexpr uint32_t kWorld = 8, kGroupSize = 4, kTileBytes = 16 * 1024;
constexpr uint32_t kMaxPerWindow = 64, kSlots = 32;
constexpr uint32_t kStride = kSlots * kTileBytes, kBytes = kWorld * kStride;
static_assert(2 * kMaxPerWindow <= (kWorld - 1) * kSlots);

struct Target {
    uint32_t rank, slot;
};

// Each block of seven submissions replicates one local tile to all other ranks.
// A partial block never reuses a (source, destination, slot) in the same call.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
inline constexpr Target Destination(uint32_t rank, uint32_t ordinal)
{
    return {(rank + 1 + ordinal % (kWorld - 1)) % kWorld, ordinal / (kWorld - 1)};
}
}  // namespace MegaMoeTrainW8A8::Ag
