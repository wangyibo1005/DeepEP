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


def wrap_launch(method, phase, *, rendezvous, submit, concurrent, launches):
    def join(works):
        # submit() has restored the caller's compute stream. Order its subsequent
        # work after HCCL without inserting a device-wide host synchronization.
        for work in works:
            work.wait()

    def launch(*args, **kwargs):
        # Complete prior work, including framework quantization, BEFORE issuing HCCL.
        rendezvous()
        works = submit(phase)
        if not concurrent:
            join(works)
        result = method(*args, **kwargs)
        if concurrent:
            join(works)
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
    extra_mib = [10, 5]
    backward_extra_mib = [10]

    def allocate(mib):
        elements = int(mib * MIB) // 2
        x = torch.full((elements,), rank, dtype=torch.bfloat16, device=dy.device)
        return x, x.new_empty((elements * RANKS,))

    # Separate receive buffers for outstanding collectives. Reuse across phases
    # only after finish_previous has synchronized the preceding launches.
    shared = [allocate(size) for size in extra_mib]
    backward_only = [allocate(size) for size in backward_extra_mib]
    extra = {"forward": shared, "backward": shared + backward_only}

    def prepare_buffers(sizes):
        largest = max(sizes.values())
        x, out = allocate(largest)
        result = {}
        for phase, size in sizes.items():
            n = int(size * MIB) // 2
            first = (x, out) if size == largest else (x[:n], out[: n * RANKS])
            result[phase] = [first, *extra[phase]]
        return result

    buffers = prepare_buffers(dict.fromkeys(timer_mib, INPUT_MIB))
    launches = []

    def submit(phase):
        with torch.npu.stream(stream):
            return [dist.all_gather_into_tensor(out, x, async_op=True) for x, out in buffers[phase]]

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
                submit=submit,
                concurrent=concurrent,
                launches=launches,
            )
            stack.enter_context(patch.object(cls, method, wrapper))
        for i in range(args.loops):
            plain = pair(i == args.loops - 1)
        # The final measured pair is synchronized. Reuse one larger allocation
        # across the two Timer launches, which are separated by finish_previous.
        buffers.clear()
        buffers = prepare_buffers(timer_mib)
        with TimerCapture(op) as capture:
            timed = pair(True)

    if launches != ["forward", "backward"] * (args.loops + 1):
        raise RuntimeError("Unexpected native launch count/order")
    # The two phases share storage. Check every final receive buffer.
    for index, (_, received) in enumerate(buffers["backward"], 1):
        samples = received.view(RANKS, -1)[:, 0].contiguous().cpu().tolist()
        if samples != list(range(RANKS)):
            raise RuntimeError(f"Unexpected AllGather {index} samples: {samples}")
    timer = args.output / "timer"
    capture.export(timer, parse=False)
    export_rank(timer, rank, include_wait=True, output_dir=args.output / "traces")
    return dict(
        timer_exact=plain == timed,
        pair_sha256=plain,
        measured_pairs=args.loops,
        timer_pairs=1,
        all_gather_schedule="overlap" if concurrent else "serial",
        all_gather_per_phase={phase: len(pairs) for phase, pairs in buffers.items()},
        all_gather_input_mib=INPUT_MIB,
        timer_all_gather_input_mib=timer_mib,
        extra_all_gather_input_mib={"forward": extra_mib, "backward": [*extra_mib, *backward_extra_mib]},
    )


if __name__ == "__main__":
    profile_rank(sys.argv[1], sys.argv[2:])
