// Host-only storage and deterministic input for the EP8 training trace.
#pragma once
#include "check.hpp"
#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_ag.hpp"

namespace deepep::megamoe {
inline void InitAg(MegaMoeImpl::AgArgs& ag, uintptr_t base, int64_t size, uint32_t rank, uint32_t workers, bool backward)
{
    using namespace MegaMoeImpl;
    TORCH_CHECK(rank < kAgWorld && workers >= kAgWorld && workers <= kAgOwners && size >= 0 && size <= UINT32_MAX &&
                    (!size || (size % kAgAlign == 0 && size >= int64_t(workers) * kAgAlign)),
                "AG needs a 512-byte aligned input with at least one stripe per AIV1, or zero bytes");
    ag.rank = rank;
    ag.bytes = static_cast<uint32_t>(size);
    FillPeerAddresses(ag.peers, reinterpret_cast<void*>(base), kAgWorld);
    const uint64_t reserve = AgReserveBytes(ag.bytes);
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<void*>(base), reserve, 0, kAgRouteOffset));
    if (!size) return;
    // Poison every receive slice. Generate only the local source; no CPU
    // reconstruction of the other seven ranks' outputs.
    const auto data = base + kAgDataOffset;
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<void*>(data), reserve - kAgDataOffset, 0xff, size * kAgWorld));
    std::vector<uint32_t> source(size / 4);
    const uint32_t seed = ((backward ? 9U : 1U) + rank) * 0x9e3779b1U;
    for (size_t i = 0; i < source.size(); ++i) source[i] = seed ^ uint32_t(i);
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(reinterpret_cast<void*>(data + rank * size), size, source.data(), size,
                                       ACL_MEMCPY_HOST_TO_DEVICE));
}

inline torch::Tensor AgSnapshot(const MegaMoeImpl::AgArgs& ag, uint32_t source)
{
    TORCH_CHECK(ag.bytes && source < MegaMoeImpl::kAgWorld, "Invalid AG source");
    auto result = torch::empty({ag.bytes / 4}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32));
    const auto address = ag.peers[ag.rank] + MegaMoeImpl::kAgDataOffset + uint64_t(source) * ag.bytes;
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(result.data_ptr(), ag.bytes, reinterpret_cast<void*>(address), ag.bytes,
                                       ACL_MEMCPY_DEVICE_TO_HOST));
    return result;
}
}  // namespace deepep::megamoe
