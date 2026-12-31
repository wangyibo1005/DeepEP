"""Single EP8 forward/backward trace. Verify the two in-place UDMA AllGathers."""

import json


def mismatched_sources(plan, size, backward):
    """Read one source at a time, so host memory does not scale with EP."""
    if not size:
        return []
    import numpy as np

    indices = np.arange(size // 4, dtype=np.uint32)
    bad = []
    for rank in range(8):
        seed = np.uint32((((9 if backward else 1) + rank) * 0x9E3779B1) & 0xFFFFFFFF)
        received = plan.ag_snapshot(rank).numpy().view(np.uint32)
        if not np.array_equal(received, indices ^ seed):
            bad.append(rank)
    return bad


def trace_once(args, op, group, step):
    import torch
    from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

    rank = group.rank()
    timer = args.output / "timer"
    sizes = {"forward": op.forward_ag_size, "backward": op.backward_ag_size}
    torch.npu.synchronize()
    group.barrier("trace-ready")
    with TimerCapture(op) as capture:
        result = step(with_counts=True)
    torch.npu.synchronize()
    capture.export(timer, parse=False)
    group.barrier("trace-captured")

    rows = result["counts"].cpu().tolist()
    check = dict(rank=rank, expert_rows=rows, routing_exact=rows == [args.seq] * args.expert_per_rank)
    for phase, plan in (("forward", op._plan), ("backward", op._w8a8_backward_plan)):
        size = sizes[phase]
        bad = mismatched_sources(plan, size, phase == "backward")
        check[phase + "_mismatched_sources"] = bad
        check[phase + "_receive_exact"] = not bad if size else None
    (timer / f"rank_{rank}_check.json").write_text(json.dumps(check))
    group.barrier("trace-checked")
    if rank == 0:
        ranks = [json.loads((timer / f"rank_{r}_check.json").read_bytes()) for r in range(8)]
        passed = all(r["routing_exact"] and not r["forward_mismatched_sources"]
                     and not r["backward_mismatched_sources"] for r in ranks)
        report = dict(passed=passed, ep=8, transport="udma", config=vars(args), ranks=ranks)
        for phase, size in sizes.items():
            report[f"{phase}_ag_size_bytes"] = size
            report[f"{phase}_remote_bytes_per_rank"] = 7 * size
            report[f"{phase}_gathered_bytes_per_rank"] = 8 * size
            print(f"EP8 {phase} per rank: input={size} remote writes={7*size} output={8*size} bytes", flush=True)
        if op.forward_ag_size == op.backward_ag_size:
            # Preserve the single-size fields for existing symmetric runs.
            common = op.forward_ag_size
            report.update(ag_size_bytes=common, remote_bytes_per_rank_per_phase=7 * common,
                          gathered_bytes_per_rank_per_phase=8 * common)
        path = args.output / "report.json"
        path.write_text(json.dumps(report, indent=2, default=str))
        if not passed:
            raise RuntimeError(f"EP8 routing or AllGather data mismatch. See {path}")
        status = ", ".join(f"{phase} AG {'verified' if size else 'disabled'}" for phase, size in sizes.items())
        print(f"EP8 routing OK. {status}.", flush=True)
    group.barrier("trace-reported")
