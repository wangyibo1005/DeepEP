"""One msprof process per local rank and a two-stream W8A8 experiment."""

from contextlib import ExitStack
import os
from pathlib import Path
import shlex
import subprocess
import sys
from unittest.mock import patch


def profile_rank(output, application):
    # Keep device/communication timelines isolated, including on remapped devices.
    rank = int(os.environ["RANK"])
    path = Path(output) / "msprof" / f"rank_{rank}"
    path.mkdir(parents=True)
    subprocess.run(
        ["msprof", f"--output={path}", "--task-time=on", f"--application={shlex.join([sys.executable, *application])}"],
        check=True,
    )
    if not (Path(output) / "timer" / f"rank_{rank}_backward_time.bin").is_file():
        raise RuntimeError(f"rank {rank} did not complete the Timer pair (see run.log)")


def wrap_launch(method, phase, *, rendezvous, submit, launches):
    def launch(*args, **kwargs):
        # Complete prior work, including framework quantization, BEFORE issuing HCCL.
        rendezvous()
        work = submit(phase) if submit else None
        result = method(*args, **kwargs)
        # Only join after the native launch. Never put a wait between AG and MegaMoE.
        if work is not None:
            work.wait()
        launches.append(phase)
        return result

    return launch


def run_experiment(args, op, dy, report_group, forward, backward):
    import torch
    import torch.distributed as dist

    from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture
    from deep_ep_experimental.megamoe.timer.bf16.trace_parser import export_rank
    from experiments.bench_all_gather import INPUT_MIB, MIB, RANKS
    from experiments.megamoe.tests.training_kernel_benchmark import device_entry, finish_previous
    from experiments.megamoe.tests.w8a8.dispatch_rebuild import digest

    rank = dist.get_rank()
    if dist.get_world_size() != RANKS or int(os.environ["LOCAL_WORLD_SIZE"]) != RANKS:
        raise ValueError("Expected one node with 8 ranks")
    concurrent = args.ep8_overlap == "overlap"
    op.prepare(args.seq)
    op._prepare_w8a8_backward(dy)
    # Allocate the same buffers in both cases, including on the first measured call.
    stream = torch.npu.Stream()
    timer_mib = {"forward": INPUT_MIB * 1.5, "backward": INPUT_MIB * 5}

    def allocate(mib):
        elements = int(mib * MIB) // 2
        x = torch.full((elements,), rank, dtype=torch.bfloat16, device=dy.device)
        return x, x.new_empty((elements * RANKS,))

    buffers = dict.fromkeys(timer_mib, allocate(INPUT_MIB))
    launches = []

    def submit(phase):
        x, out = buffers[phase]
        with torch.npu.stream(stream):
            return dist.all_gather_into_tensor(out, x, async_op=True)

    def rendezvous():
        finish_previous(report_group, args.kernel_gap_ms)

    def pair(check):
        y, counts = forward(with_counts=True)
        grads = backward(y)
        if check:
            torch.npu.synchronize()
            return [digest(t) for t in (y, counts, *grads)]

    # As in grouped_timing.aligned_native_launches, intercept only the native
    # plan methods, after framework preparation, including on the autograd thread.
    with ExitStack() as stack:
        stack.enter_context(device_entry("device"))
        for plan, method, phase in (
            (op._plan, "training_forward", "forward"),
            (op._w8a8_backward_plan, "backward", "backward"),
        ):
            cls = type(plan)
            wrapper = wrap_launch(
                getattr(cls, method),
                phase,
                rendezvous=rendezvous,
                submit=submit if concurrent else None,
                launches=launches,
            )
            stack.enter_context(patch.object(cls, method, wrapper))
        for i in range(args.loops):
            plain = pair(i == args.loops - 1)
        # The final measured pair is synchronized. Reuse one larger allocation
        # across the two Timer launches, which are separated by finish_previous.
        buffers.clear()
        x, out = allocate(timer_mib["backward"])
        n = int(timer_mib["forward"] * MIB) // 2
        buffers["forward"] = (x[:n], out[: n * RANKS])
        buffers["backward"] = (x, out)
        with TimerCapture(op) as capture:
            timed = pair(True)

    if launches != ["forward", "backward"] * (args.loops + 1):
        raise RuntimeError("Unexpected native launch count/order")
    if concurrent:
        # Check the final receive buffer outside the measured launches.
        samples = out.view(RANKS, -1)[:, 0].contiguous().cpu().tolist()
        if samples != list(range(RANKS)):
            raise RuntimeError(f"Unexpected AllGather samples: {samples}")
    timer = args.output / "timer"
    capture.export(timer, parse=False)
    export_rank(timer, rank, include_wait=True, output_dir=args.output / "traces")
    return dict(
        timer_exact=plain == timed,
        pair_sha256=plain,
        measured_pairs=args.loops,
        timer_pairs=1,
        all_gather_per_phase=int(concurrent),
        all_gather_input_mib=INPUT_MIB,
        timer_all_gather_input_mib=timer_mib,
    )


if __name__ == "__main__":
    profile_rank(sys.argv[1], sys.argv[2:])
