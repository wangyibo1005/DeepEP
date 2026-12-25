"""Single-node HCCL AllGather on eight Ascend NPUs with 21 MiB of BF16 input per rank.

python3 -m torch.distributed.run --standalone --nproc-per-node=8 experiments/bench_all_gather.py
"""

import argparse
import os
from statistics import mean


RANKS = 8
TOTAL = 100
WARMUP = 10
INPUT_MIB = 21
MIB = 1 << 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if int(os.getenv("WORLD_SIZE", "0")) != RANKS or int(os.getenv("LOCAL_WORLD_SIZE", "0")) != RANKS:
        parser.error("Launch on one node with torchrun --standalone --nproc-per-node=8")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401  Register the NPU device and HCCL backend.

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device("npu", local_rank)
    dist.init_process_group("hccl")
    try:
        rank = dist.get_rank()
        elements = INPUT_MIB * MIB // 2  # BF16 uses two bytes per element.
        x = torch.full((elements,), rank, device=device, dtype=torch.bfloat16)
        out = x.new_empty((RANKS * elements,))
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)

        for _ in range(WARMUP):
            dist.all_gather_into_tensor(out, x)
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()

        # One event pair for all 90 calls, without per-call host synchronization.
        start.record()
        for _ in range(TOTAL - WARMUP):
            dist.all_gather_into_tensor(out, x)
        end.record()
        torch.npu.synchronize()
        local_us = start.elapsed_time(end) * 1000 / (TOTAL - WARMUP)

        # Collect the eight means outside the timed region without a 101st AllGather.
        times = torch.zeros(RANKS, device=device, dtype=torch.float32)
        times[rank] = local_us
        dist.all_reduce(times, op=dist.ReduceOp.SUM)
        if rank == 0:
            per_rank = times.cpu().tolist()
            avg_us = mean(per_rank)
            size_mib = x.numel() * x.element_size() / MIB
            print(f"BF16 per rank: input {size_mib:.3f} MiB, output {RANKS * size_mib:.3f} MiB")
            print("Rank 0-7 mean (us):", " ".join(f"{t:.2f}" for t in per_rank))
            print(f"AllGather mean (calls {WARMUP + 1}-{TOTAL}, all ranks): {avg_us:.2f} us")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
