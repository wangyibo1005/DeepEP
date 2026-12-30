"""Screen explicit MegaMoE waits. This cannot establish DMA quiescence or safe deadlines."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path


# Conservatively exclude whole communication and synchronization scopes, even if
# only some instructions inside them use the link. Async tails can be invisible.
BUSY = (
    "AIV_AG_",
    "AIV_BW_AG_",
    "AIV_DISPATCH",
    "AIV_COMBINE",
    "AIV_COUNT_EXCHANGE",
    "AIV_COUNT_READY_WAIT",
    "AIV_INPUT_SYNC_WAIT",
    "AIV_FINAL_SYNC_WAIT",
    "AIV_SYNC_WAIT",
    "AIV_SCRATCH_WAIT",
    "AIV_BW_DISPATCH",
    "AIV_BW_REDISPATCH",
    "AIV_BW_COMBINE",
    "AIV_BW_DP_",
    "AIV_BW_DX_QUIET",
)
SITES = {"forward": ("GMM1", "GMM2_tail"), "backward": ("DW_DONE", "DB_SEQUENCE")}
FIELDS = (
    "phase",
    "rank",
    "group",
    "aiv",
    "site",
    "wave",
    "expert",
    "worker",
    "wait_start_us",
    "wait_us",
    "start_us",
    "end_us",
    "duration_us",
)


def merge(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((start, end))
    return result


def subtract(start, end, blocks):
    index = max(0, bisect_left(blocks, (start,)) - 1)
    while index < len(blocks) and blocks[index][0] < end:
        left, right = blocks[index]
        if left > start:
            yield start, left
        start = max(start, right)
        index += 1
    if start < end:
        yield start, end


def screen(events, phase, rank, min_us=0):
    busy, waits = [], []
    work = defaultdict(list)
    dispatch_end = None
    for event in events:
        args = event["args"]
        name = args.get("event_family", "")
        start = event["ts"]
        end = start + event["dur"]
        if event["tid"] == "01 HCCL":
            busy.append((start, end))
            continue
        if not name.startswith("AIV_"):
            continue
        core = args["core_id"]
        if name.startswith(BUSY) or "CROSS_RANK" in name:
            busy.append((start, end))
        if name == "AIV_DISPATCH":
            dispatch_end = max(end, dispatch_end) if dispatch_end is not None else end
        if not name.endswith("_WAIT"):
            work[core].append((start, end))
        if phase == "forward":
            site = {"AIV_GMM1_WAIT": "GMM1", "AIV_GMM2_WAIT": "GMM2_tail"}.get(name)
        elif name == "AIV_PIPELINE_WAIT":
            site = {7: "DW_DONE", 3: "DB_SEQUENCE"}.get(args.get("pipeline_section"))
        else:
            site = None
        if site:
            waits.append((site, core, start, end, args))

    busy = merge(busy)
    blocked = {}
    raw = defaultdict(list)
    rows = []
    for site, core, start, end, args in waits:
        # GMM2 also waits for scratch reuse mid-dispatch. Only inspect waits
        # starting after the last observed Dispatch, never a clipped mid-wave.
        if site == "GMM2_tail" and (dispatch_end is None or start < dispatch_end):
            continue
        raw[site].append(end - start)
        if core not in blocked:
            blocked[core] = merge(busy + work[core])
        group, lane = divmod(core, 3)
        for left, right in subtract(start, end, blocked[core]):
            length = round(right - left, 6)
            if length <= 0 or length < min_us:
                continue
            rows.append(
                dict(
                    phase=phase,
                    rank=rank,
                    group=group,
                    aiv=lane - 1,
                    site=site,
                    wave=args.get("wave_id", -1),
                    expert=args.get("expert_id", ""),
                    worker=args.get("producer_worker", ""),
                    wait_start_us=start,
                    wait_us=round(end - start, 6),
                    start_us=round(left, 6),
                    end_us=round(right, 6),
                    duration_us=length,
                )
            )
    return raw, sorted(rows, key=lambda row: -row["duration_us"])


def analyze(path, writer, min_us):
    grouped = defaultdict(list)
    for event in json.loads(path.read_bytes())["traceEvents"]:
        args = event.get("args", {})
        if event["ph"] == "X" and args.get("phase") in SITES and "rank" in args:
            grouped[args["phase"], args["rank"]].append(event)
    if not grouped:
        raise ValueError(f"{path}: expected training Timer events with phase and rank")
    for (phase, rank), events in sorted(grouped.items()):
        raw, rows = screen(events, phase, rank, min_us)
        writer.writerows(rows)
        for site in SITES[phase]:
            prefix = f"{phase} rank={rank} {site}"
            if not raw[site]:
                print(prefix, "not observed")
                continue
            lengths = [row["duration_us"] for row in rows if row["site"] == site]
            print(
                prefix,
                f"waits={len(raw[site])} raw_max={max(raw[site]):.3f} us",
                f"fragments={len(lengths)} max={max(lengths, default=0):.3f} us",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="plain EP8 traces directory or one Timer trace JSON")
    parser.add_argument("--min-us", type=float, default=0, help="minimum remaining contiguous duration")
    parser.add_argument("-o", "--output", type=Path, help="CSV path (default next to input JSON)")
    args = parser.parse_args()
    source = args.source
    if source.is_dir():
        files = sorted(source.glob("rank_*_*_detail_trace.json"))
        if not files:
            parser.error("no per-rank detail traces found. Pass one merged JSON explicitly if needed")
        print("Using per-rank details only. External HCCL tracks in merged files are not included.")
    else:
        files = [source]
    output = args.output or files[0].with_name("aiv_windows.csv")
    if output.suffix != ".csv":
        parser.error("output must be a .csv file")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for path in files:
            analyze(path, writer, args.min_us)
    print("Missing waits are not evidence of zero slack. Backward requires TIMER_DETAIL=ON and --include-wait.")
    print(f"Candidates only (asynchronous traffic may be invisible): {output}")


if __name__ == "__main__":
    main()
