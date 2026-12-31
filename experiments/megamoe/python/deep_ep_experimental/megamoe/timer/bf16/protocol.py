# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""BF16 training Timer protocol; matrix coordinates are stage-specific."""

MAGIC = 0x44455054524E5431
VERSION = 1
FORWARD_WAVE_VERSION = 2
BACKWARD_WAVE_VERSION = 3
HEADER_WORDS = 16
METADATA_WORDS = 7
CYCLE_TO_US = 1000.0
FIXED_NAMES = [
    "KERNEL_TIMING",
    "AIV_INPUT_CROSS_RANK_SYNC",
    "AIV_INIT_ROUTING",
    "AIV_GATHER_TOPK_WEIGHTS",
    "AIV_BUFFER_INIT",
    "AIV_COUNT_EXCHANGE",
    "AIV_SAVE_STATE",
    "AIV_FINAL_CROSS_RANK_WAIT",
    "AIV_UNPERMUTE",
    "AIV_BW_GATHER",
    "AIV_BW_RESTORE_TABLE",
    "AIV_BW_UNPERMUTE",
    "AIV_BW_DP_REDUCE",
    "AIV_BW_TOPK_UNPERMUTE",
    "AIV_RESET",
    "AIV_SAVE_DISPATCH_WEIGHTS",
    "AIC_SHARED_GATE_UP",
    "AIV_SHARED_SWIGLU",
    "AIC_SHARED_DOWN",
    "AIV_SHARED_ADD",
    "AIV_BW_REDISPATCH_X",
    "AIC_BW_SHARED_INPUTS",
    "AIV_BW_SHARED_SWIGLU",
    "AIC_BW_SHARED_GRADS",
    "AIV_BW_SHARED_ADD",
    "AIC_BW_SHARED_DW2",
    "AIC_BW_SHARED_DW1_GATE",
    "AIC_BW_SHARED_DX_GATE",
    "AIC_BW_SHARED_DW1_UP",
    "AIC_BW_SHARED_DX_UP",
]
DYNAMIC_NAMES = [
    "AIV_DISPATCH",
    "AIC_GMM1_WAIT",
    "AIC_GMM1_UB_WAIT",
    "AIC_GMM1",
    "AIV_SWIGLU_WAIT",
    "AIV_SWIGLU",
    "AIV_SAVE_GATE_UP",
    "AIC_GMM2_WAIT",
    "AIC_GMM2_UB_WAIT",
    "AIC_GMM2",
    "AIV_COMBINE_WAIT",
    "AIV_COMBINE",
    "AIV_BW_DISPATCH",
    "AIC_BW_RECOMPUTE",
    "AIC_BW_DHP_WAIT",
    "AIC_BW_DHP_UB_WAIT",
    "AIC_BW_DHP",
    "AIV_BW_SWIGLU_GRAD_WAIT",
    "AIV_BW_SWIGLU_GRAD",
    "AIV_BW_DECODE_GATE_UP",
    "AIC_BW_DX_WAIT",
    "AIC_BW_DO_REUSE_WAIT",
    "AIC_BW_DX_UB_WAIT",
    "AIC_BW_DX",
    "AIV_BW_COMBINE_WAIT",
    "AIV_BW_COMBINE",
    "AIC_BW_DW1",
    "AIC_BW_DW2_WAIT",
    "AIC_BW_DW2",
    "AIV_BW_DP_SEND",
    "AIV_SYNC_WAIT",
    "AIC_SYNC_WAIT",
    "AIC_PIPELINE_WAIT",
    "AIV_PIPELINE_WAIT",
    "AIC_PIPELINE_PUBLISH",
    "AIV_PIPELINE_PUBLISH",
    "AIV_FORWARD_STAGE",
]

# The optional four pipeline families precede the new forward family.
# Captures made before AIV_FORWARD_STAGE ended at 32 or 36 families.
DYNAMIC_SCHEMAS = {
    32: DYNAMIC_NAMES[:32],
    33: DYNAMIC_NAMES[:32] + DYNAMIC_NAMES[-1:],
    36: DYNAMIC_NAMES[:36],
    37: DYNAMIC_NAMES,
}

AIV_FORWARD_STAGES = {
    0x1101: "AIV_INPUT_QUANT",
    0x1102: "AIV_RESET",
    0x1103: "AIV_INPUT_SYNC_WAIT",
    0x1104: "AIV_SHARED_GATE_UP_WAIT",
    0x1105: "AIV_COUNT_READY_WAIT",
    0x1106: "AIV_GMM1_WAIT",
    0x1107: "AIV_SWIGLU_MTE2",
    0x1108: "AIV_GMM2_WAIT",
    0x1109: "AIV_SCRATCH_WAIT",
    0x110A: "AIV_COMBINE_DRAIN",
    0x110B: "AIV_FINAL_SYNC_WAIT",
    0x110C: "AIV_EXPORT_COUNTS",
    0x1111: "AIV_AG_PUT_S1",
    0x1112: "AIV_AG_PUT_S2",
    0x1113: "AIV_AG_PUT_S3",
    0x1114: "AIV_AG_PUT_S4",
    0x1115: "AIV_AG_PUT_S5",
    0x1120: "AIV_AG_READY_WAIT",
    0x1121: "AIV_AG_PUT",
    0x1122: "AIV_AG_WAIT",
    0x1123: "AIV_AG_BARRIER_WAIT",
    0x1124: "AIV_AG_COMPUTE_WAIT",
}


def layout(cores, capacity, *, with_waves=False, fixed_count=len(FIXED_NAMES), dynamic_count=len(DYNAMIC_NAMES)):
    if not 0 < cores <= 192 or cores % 3 or not 0 < capacity <= 16384:
        raise ValueError("invalid training Timer lane count or capacity")
    if dynamic_count not in DYNAMIC_SCHEMAS:
        raise ValueError("unsupported training Timer dynamic family count")
    items = fixed_count + dynamic_count * capacity
    stride = (items * 2 + 15) // 16 * 16
    count_stride = (dynamic_count + 15) // 16 * 16
    counts = HEADER_WORDS + cores * stride
    metadata = counts + cores * count_stride
    waves = metadata + cores * dynamic_count * capacity * METADATA_WORDS
    wave_stride = (items + 15) // 16 * 16
    return dict(
        cores=cores,
        capacity=capacity,
        stride=stride,
        count_stride=count_stride,
        counts=counts,
        metadata=metadata,
        waves=waves,
        wave_stride=wave_stride,
        elements=waves + (cores * wave_stride if with_waves else 0),
    )
