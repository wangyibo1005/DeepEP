"""Capture a single EP8 training graph and check its in-kernel tile transfers."""

import json

from experiments.megamoe.tests.w8a8 import backward_ag, forward_ag


def _read_ranks(timer, kind):
    return [json.loads((timer / f"rank_{r}_{kind}.json").read_bytes()) for r in range(forward_ag.WORLD)]


def _check_transfers(args, op, rank, timer):
    # The eight local workers already wrote their counts into the Timer manifests.
    manifests = _read_ranks(timer, "capture")
    for r, manifest in enumerate(manifests):
        if (manifest["rank"] != r or manifest["world_size"] != forward_ag.WORLD
                or manifest["phases"] != ["forward", "backward"]):
            raise RuntimeError(f"Invalid EP8 Timer manifest for rank {r}")

    fwd = [0] * len(forward_ag.SITES)
    bwd = [0] * len(backward_ag.WINDOWS)
    forward_ok = backward_ok = True
    if args.forward_ag:
        sent = [m["forward_ag"]["tile_counts"] for m in manifests]
        fwd = sent[rank]
        forward_ok = forward_ag.check_receive(
            rank, sent, op._plan.read_ag_receive().numpy(), args.forward_ag, args.forward_ag_limit
        )
    if args.backward_ag != "off":
        sent = [m["backward_ag"]["tile_counts"] for m in manifests]
        bwd = sent[rank]
        backward_ok = all(backward_ag.valid_pair(row, args.backward_ag, args.backward_ag_limit) for row in sent)
        backward_ok = backward_ok and backward_ag.check_receive(
            rank, sent, op._w8a8_backward_plan.ag_snapshot().numpy().tobytes()
        )
    return dict(rank=rank, forward_tile_counts=fwd, backward_tile_counts=bwd,
                forward_sent_bytes=sum(fwd) * forward_ag.TILE, backward_sent_bytes=sum(bwd) * backward_ag.TILE_BYTES,
                forward_receive_exact=forward_ok, backward_receive_exact=backward_ok)


def trace_once(args, op, group, step):
    import torch
    from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

    rank = group.rank()
    timer = args.output / "timer"
    if args.forward_ag:
        op._plan.reset_ag_receive()
    # BackwardPlan seeds its slots during construction. All peers must be ready
    # before the first remote write, and finished before anyone reads the slots.
    torch.npu.synchronize()
    group.barrier("trace-ready")
    with TimerCapture(op) as capture:
        result = step(with_counts=True)
    torch.npu.synchronize()
    capture.export(timer, parse=False)
    group.barrier("trace-captured")

    check = _check_transfers(args, op, rank, timer)
    check["expert_rows"] = result["counts"].cpu().tolist()
    check["routing_exact"] = check["expert_rows"] == [args.seq] * args.expert_per_rank
    (timer / f"rank_{rank}_check.json").write_text(json.dumps(check))
    group.barrier("trace-checked")
    if rank == 0:
        ranks = _read_ranks(timer, "check")
        passed = all(r["routing_exact"] and r["forward_receive_exact"] and r["backward_receive_exact"] for r in ranks)
        report = dict(passed=passed, ep=len(ranks), tile_bytes=forward_ag.TILE,
                      forward_sites=forward_ag.SITES, backward_windows=backward_ag.WINDOWS,
                      config=vars(args), ranks=ranks)
        (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str))
        for r in ranks:
            print(f"Rank {r['rank']} tiles: forward={r['forward_tile_counts']} backward={r['backward_tile_counts']}",
                  flush=True)
        if not passed:
            raise RuntimeError(f"EP8 routing or tile validation failed. See {args.output / 'report.json'}")
    group.barrier("trace-reported")
