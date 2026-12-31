"""Isolate compute from mixed communication headers at benchmark build time.

Include unmodified training headers wherever possible. For functions sharing a
class with SHMEM transport, retain named source ranges, substitute dense row
metadata and omit transport waits. Keep the generated headers in the build
directory so a change to the production schedule is reviewable.
"""

from pathlib import Path

KERNEL = Path(__file__).resolve().parents[3] / "csrc/kernels/mega_moe"


def text(name):
    return (KERNEL / name).read_text(encoding="utf8")


def write(root, name, value):
    if value.count("{") != value.count("}"):
        raise ValueError(f"unbalanced training fragment in {name}")
    (root / name).write_bytes(value.encode())


def segment(source, start, stop, occurrence=0):
    i = source.index(start, occurrence)
    return source[i : source.index(stop, i + len(start))]


def patch(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"expected one training anchor: {before!r}")
    return source.replace(before, after)


def cut(src, start, stop):
    return patch(src, segment(src, start, stop), "")


def fn(name):
    return "__aicore__ inline void FusedTrain::" + name + "("


def forward(root):
    g = text("stage/mega_moe_gmm2_combine.hpp")
    # Preserve the license, generic GMM2 input, scheduler, FIX and wrapper.
    s = g[: g.index("#ifndef MEGA_MOE_GMM2_COMBINE_H")]
    s += "namespace MegaMoeImpl {\nusing namespace AscendC;\n"
    s += segment(
        g,
        "// Prefetch, FIX batching",
        "template <typename ElementC, typename MakeLayoutC, typename Scheduler, typename TensorC, typename Config>",
    )
    s += segment(
        g,
        "template <uint8_t CombineQuantMode, typename BlockMmad, typename ElementC, bool IsLayered = false,",
        "template <typename ElementC, bool IsShared, bool IsLayered, bool NotifyCombineTileReady, bool TokenCombine,",
    )
    s += segment(g, "}  // namespace GmmKernel", "\n}\n") + "\n}\n"
    if s.count("inline void RunGmm2Generic") != 1:
        raise ValueError("GMM2 wrapper changed")
    write(root, "fwd_down.hpp", s + "} // namespace MegaMoeImpl\n")


def backward(root):
    h = text("mega_moe_w8a8_backward.hpp")
    s = text("stage/mega_moe_w8a8_schedule_backward.hpp")
    v = text("stage/mega_moe_w8a8_vector_backward.hpp")
    shared = text("stage/mega_moe_shared_bf16.hpp")
    header = h[: h.index("__aicore__ inline void FusedTrain::Copy(")]
    # Replay reads raw declarations before the wheel compiler expands the optional inlining attribute.
    header = header.replace("__aicore__ DEEPEP_W8A8_STAGE inline", "__aicore__ inline")
    header = cut(
        header, '#include "epilogue/topk_grad_reduce.hpp"', '#include "stage/mega_moe_staged_wave_backward.hpp"'
    )
    header = cut(
        header, '#include "stage/mega_moe_unpermute_bf16.hpp"', '#include "stage/mega_moe_shared_bf16.hpp"'
    )
    header = cut(header, "// Flag 6", "class FusedTrain")
    header = patch(
        header,
        "    __aicore__ inline void Backward();",
        """    __aicore__ inline void Replay(uint32_t mode);
    bool live_ = false;
    uint32_t mode_ = 0;
""",
    )
    header = cut(header, "    __aicore__ inline bool WaitDzAtCube", "    __aicore__ inline GM_ADDR Addr")
    header = cut(header, "    __aicore__ inline GM_ADDR Peer", "    uint32_t cachedOffsets_")
    header = cut(
        header, "    __aicore__ inline void InitExpertOffsetCache()", "    __aicore__ inline uint32_t Begin"
    )
    header = cut(header, "    __aicore__ inline uint32_t Begin", "    __aicore__ inline uint64_t DqData")
    header = patch(
        header,
        "    __aicore__ inline uint64_t DqData",
        """    __aicore__ inline uint32_t Begin(uint32_t e) const {return e * ReplayShape::rows;}
    __aicore__ inline uint32_t Rows(uint32_t) const {return ReplayShape::rows;}
    __aicore__ inline uint32_t Total() const {return ReplayShape::total;}
    __aicore__ inline uint64_t DqData""",
    )
    header = cut(header, "    __aicore__ inline uint32_t TokenPitch", "    template <bool WaitForVector = true>")
    header = patch(
        header,
        "    template <bool WaitForVector = true>",
        """    __aicore__ inline uint32_t TokenPitch(uint32_t) const {return ReplayShape::rows;}
    __aicore__ inline uint32_t PadBegin(uint32_t e) const {return e * ReplayShape::rows;}
    template <bool WaitForVector = true>""",
    )
    header = cut(
        header,
        "    __aicore__ inline void PublishDy",
        "    __aicore__ inline void ComputeStreamedSharedGradients",
    )
    header = cut(header, "    __aicore__ inline void DispatchDy", "    __aicore__ inline void GradientTile")
    header = cut(
        header,
        "    __aicore__ inline void TokenQuantRange",
        "    template <uint32_t TokenRows>\n    __aicore__ inline void TokenQuantUb",
    )
    header = cut(header, "#ifdef DEEPEP_MEGAMOE_UDMA", "    __aicore__ inline uint32_t RowFlagCount")
    header = cut(header, "    struct ExpertPeerEnds", "    __aicore__ inline WavePlan LoadWavePlan")
    header = patch(
        header,
        "    __aicore__ inline WavePlan LoadWavePlan(uint32_t expert, uint32_t rows, uint32_t precedingTiles) const;",
        """    __aicore__ inline WavePlan LoadWavePlan(uint32_t expert, uint32_t rows, uint32_t precedingTiles) const
    {
        return WavePlan(rows, a.ffn, GetBlockNum(), a.rank * (rows / a.world), precedingTiles, ReplayShape::chunk);
    }""",
    )
    header += (
        segment(h, "template <bool WaitForVector>\n" + fn("LoadBFMatrix"), fn("PublishDy"))
        + v[: v.index("// Across independent rows,")]
        + segment(v, "// Token-direction MX quantization", fn("TokenQuantRange"))
        + segment(v, fn("TokenQuantRows"), fn("DecodeRange"))
    )
    # Two levels of publication, same as training: dHp releases per AIC and
    # shared row; dZ, Hp release by stripe, expert, shared group and lane.
    header += s[: s.index("__aicore__ inline bool FusedTrain::PeerwiseSourceReady(")]
    out = segment(s, fn("ComputeOutputExpert"), "__aicore__ inline bool FusedTrain::SendNextDxRowGroup(")
    out = patch(
        out,
        "    if (!dzChecked) WaitWorkers(DZ_DONE, e, VCores());",
        "    if (live_ && !dzChecked) WaitWorkers(DZ_DONE, e, VCores());",
    )
    out = patch(out, "a.packedY +", "a.output +")
    out = cut(out, "    uint32_t pendTiles[8];", "    const uint32_t firstDxJob")
    out = cut(out, "        pendTiles[pendCnt++] =", "    if (pendingDy) WaitWorkers")
    out = patch(
        out,
        "    if (pendingDy) WaitWorkers(D_WGRAD_READY, e, GetBlockNum());",
        "        // dX is terminal in this communication-free probe.\n    }",
    )
    header += out + segment(
        s,
        "__aicore__ inline Gemm::Params FusedTrain::MakeDw2Params(",
        "__aicore__ inline bool FusedTrain::CanBorrowDw2(",
    )
    db = segment(s, fn("ComputeDBTiles"), fn("ConsumeGradientTiles"))
    db = cut(
        db,
        "                    // Never withhold",
        "                    MegaMoeTrainTimerPassiveScope timer(",
    )
    db = cut(
        db,
        "                            const uint32_t nextRows =",
        "                            cubeGemm->PrefetchNext(params, 0, nextRow",
    )
    db = patch(db, "true, nextReady", "true, true")
    db = patch(db, "                        ++sequence;", "                        if (!live_) continue;\n                        ++sequence;")
    db = cut(
        db,
        "        } else {\n            {\n                MegaMoeTrainTimerPassiveScope wait",
        "    }\n    retireDhp();\n}\n\n__aicore__ inline void FusedTrain::ConsumeGradientTile",
    )
    db = patch(
        db,
        "            precedingTiles += plan.tiles;\n",
        "            precedingTiles += plan.tiles;\n        }\n",
    )
    header += db
    grad = segment(s, fn("ConsumeGradientTiles"), "        // SwiGLUGrad reads the saved activation")
    grad = cut(grad, "    ReplayWindow prefetched;", "    for (uint32_t e = 0;")
    grad = cut(grad, "        ReplayWindow window", "        const auto consume")
    # No X redispatch to assist. Both vector lanes consume their own halves.
    grad = patch(grad, "helpFirst && sequence <= 4U", "false")
    grad = cut(
        grad,
        "                                   if (sub && combineExpert",
        "                               });",
    )
    header += grad + "    }\n}\n"
    dw = segment(s, "// Cursor state is private to each Cube.", fn("PrepareXExpert"))
    dw = cut(dw, "                if (!dw1XReady_) {", "                return true;")
    dw = cut(dw, "    if (e == hotExpert_) {", "\n}\n\n__aicore__ inline void FusedTrain::ComputeEarlyDw2")
    dw = patch(
        dw,
        "\n}\n\n__aicore__ inline void FusedTrain::ComputeEarlyDw2",
        "    if (live_) waitProducers(DZ_DONE, VCores());\n    return live_;\n}\n\n"
        "__aicore__ inline void FusedTrain::ComputeEarlyDw2",
    )
    dw += segment(s, fn("ComputeWgrad"), fn("ComputeSharedDhp"))
    # No dX Combine consumer or Unpermute reader in the isolated replay.
    dw = patch(dw, "            if (a.world == 8U && e + 1U == a.experts) PublishFlag(DX_DONE, 0, GetBlockIdx(), 1);", "")
    dw = patch(dw, "bool estimateEnd = CanPaceDxReads();", "bool estimateEnd = false;")
    dw = patch(
        dw,
        "        WaitWorkers(WGRAD_READY, dw1Expert_, GetBlockNum());",
        "        // X (feature and token axes) is ready on entry.",
    )
    dw = patch(dw, "    PublishFlag(DW_DONE, 0, GetBlockIdx(), 1);", "")
    header += dw

    header += segment(s, fn("PrepareSharedGradientInputs"), fn("ComputeStreamedSharedGradients"))
    stream = segment(s, fn("ComputeStreamedSharedGradients"), fn("BackwardPipeline"))
    stream = stream.replace("if (s.mxDy.data) {", "if (mode_ <= 3U || mode_ == 5U) {", 1)
    stream = patch(
        stream,
        "                    MegaMoeImpl::WaitUntilGmFlagAtLeast",
        "                    if (live_) MegaMoeImpl::WaitUntilGmFlagAtLeast",
    )
    stream = stream[: stream.index("    } else {\n        for (uint32_t side")]
    stream += """    }
    if(mode_ == 5U) return;
    if(live_) WaitWorkers(SHARED_VECTOR, 0, workers);
    auto *vectorReady = live_ ? reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, 0)) : nullptr;
    auto& gemm = *sharedGemm;
    constexpr bool DxAlreadyComputed = true;
    constexpr uint32_t kTokenDzReady = MegaMoeSharedBF16::kTokenDzReady;
"""
    stream += segment(
        shared,
        "    const uint32_t pad = (s.m + 63)",
        "    }\n    for (uint32_t i = 0; i < 2; ++i)",
        shared.index("void BackwardGradientsWithGemm("),
    )
    stream = patch(stream, "    gemm.RunWeight(dw2Params", "    if (mode_ != 6U) gemm.RunWeight(dw2Params")
    stream = patch(stream, "    if (jointDw1) {", "    if (jointDw1 && mode_ != 7U) {")
    stream += "    }\n}\n"
    header += stream
    pre = segment(
        s, "        KernelGemm persistentGemm", "            ComputeStreamedSharedGradients(&persistentGemm)"
    )
    pre = patch(pre, "if (sharedUsesPersistentGemm)", "if (mode <= 4U)")
    pre = patch(
        pre,
        "                    SyncFunc<HardEvent::FIX_S>();",
        "                    if (live_) {\n                        SyncFunc<HardEvent::FIX_S>();",
    )
    pre = patch(
        pre,
        "                    AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);",
        "                        AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);\n                    }",
    )
    header += (
        """
__aicore__ inline void FusedTrain::Replay(uint32_t mode) {
    live_ = mode == 2U || mode == 3U;
    mode_ = mode;
    bool routed = mode == 1U || mode == 2U;
    if constexpr (g_coreType == AIV) {
        if (live_) {
            const auto old = GetCtrlSpr<60,60>();
            if (old != 0) SetCtrlSpr<60,60>(0);
            if ((VCore() & 1U) == 0U) PrepareSharedGradientInputs();
            if (routed) {
                uint32_t x = 0, y = 0;
                ConsumeGradientTiles(x, y, false);
            }
            PipeBarrier<PIPE_ALL>();
            if (old != 0) {
                SyncFunc<HardEvent::V_S>();
                SetCtrlSpr<60,60>(old);
            }
        }
    } else {
"""
        + pre
        + """        }
        if (mode != 4U) ComputeStreamedSharedGradients(&persistentGemm);
        if (routed) {
"""
        + segment(s, "        dw1Phase_ = Dw1RotationPhase", "        CubeWait();")
        + """
        }
        SyncFunc<HardEvent::FIX_S>();
    }
}
} // namespace MegaMoeTrainW8A8
"""
    )
    header = cut(header, "#else\n    for (uint32_t base = 0; base < rows;", "#endif")
    write(root, "bwd_train.hpp", header)
