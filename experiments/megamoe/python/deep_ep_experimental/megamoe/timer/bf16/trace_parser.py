# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""Decode actual training coordinates and emit rank-local Chrome/Perfetto traces."""

from array import array
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
import sys

from deep_ep._timer import core_info, merge_intervals, validate_event_lane, write_summary

from . import protocol as p


# Offline compatibility for EP8 experiments. These tags are absent from the device schema.
_LEGACY_AG_STAGES = {
    **{0x1110 + site: f"AIV_AG_PUT_S{site}" for site in range(1, 6)},
    0x1120: "AIV_AG_READY_WAIT",
    0x1121: "AIV_AG_PUT",
    0x1122: "AIV_AG_WAIT",
    0x1123: "AIV_AG_BARRIER_WAIT",
    0x1124: "AIV_AG_COMPUTE_WAIT",
}


# The device reuses existing Timer slots for local shared work and asynchronous transfers.
_BACKWARD_TASK_NAMES = {
    ("AIC_BW_DHP", 0x4120): "AIC_BW_SHARED_DHP",
    ("AIC_BW_DX", 0x4110): "AIC_BW_SHARED_DX_GATE",
    ("AIC_BW_DX", 0x4111): "AIC_BW_SHARED_DX_UP",
    ("AIV_BW_SWIGLU_GRAD", 0x4100): "AIV_BW_SHARED_SWIGLU_GRAD",
    ("AIV_BW_SWIGLU_GRAD", 0x4101): "AIV_BW_SHARED_DZ_QUANT",
    ("AIV_BW_DISPATCH", 0x2050): "AIV_BW_REDISPATCH_X_SUBMIT",
    ("AIV_BW_DISPATCH", 0x2051): "AIV_BW_REDISPATCH_X_WAIT",
    ("AIV_BW_DISPATCH", 0x2052): "AIV_BW_REDISPATCH_X_READY",
    ("AIV_BW_COMBINE", 0x4230): "AIV_BW_COMBINE_PUT",
    ("AIV_BW_COMBINE", 0x4232): "AIV_BW_COMBINE_LOCAL",
    ("AIV_BW_COMBINE", 0x4233): "AIV_BW_COMBINE_MTE",
    ("AIV_BW_DP_SEND", 0x4301): "AIV_BW_AG_MIDDLE",
    ("AIV_BW_DP_SEND", 0x4302): "AIV_BW_AG_TAIL",
    ("AIV_BW_DP_SEND", 0x4303): "AIV_BW_DP_UDMA",
}


def decode(path, rank):
    path = Path(path)
    raw = array("q")
    if path.stat().st_size < p.HEADER_WORDS * 8 or path.stat().st_size % 8:
        raise ValueError(f"{path}: truncated training Timer")
    with path.open("rb") as stream:
        raw.fromfile(stream, path.stat().st_size // 8)
    if sys.byteorder != "little":
        raw.byteswap()
    header = list(raw[: p.HEADER_WORDS])
    wave_phase = {p.FORWARD_WAVE_VERSION: 0, p.BACKWARD_WAVE_VERSION: 1}
    with_waves = header[1] in wave_phase
    if header[0] != p.MAGIC or (header[1] != p.VERSION and wave_phase.get(header[1]) != header[4]):
        raise ValueError(f"{path}: unsupported training Timer protocol")
    fixed_count = header[5]
    if (
        header[4] not in (0, 1)
        or fixed_count
        not in (
            p.FIXED_NAMES.index("AIV_RESET") + 1,
            p.FIXED_NAMES.index("AIV_SAVE_DISPATCH_WEIGHTS") + 1,
            p.FIXED_NAMES.index("AIV_BW_SHARED_ADD") + 1,
            len(p.FIXED_NAMES),
        )
        or header[6] not in p.DYNAMIC_SCHEMAS
        or header[7] != p.METADATA_WORDS
    ):
        raise ValueError(f"{path}: inconsistent training Timer event schema")
    layout = p.layout(header[2], header[3], with_waves=with_waves, fixed_count=fixed_count, dynamic_count=header[6])
    if len(raw) != layout["elements"]:
        raise ValueError(f"{path}: training Timer size differs from header")
    phase = "forward" if header[4] == 0 else "backward"
    dynamic_names = p.DYNAMIC_SCHEMAS[header[6]]
    events = []
    for core in range(layout["cores"]):
        group, engine, sub = core_info(core)
        slots = [(name, i, None, None) for i, name in enumerate(p.FIXED_NAMES[:fixed_count])]
        for family, name in enumerate(dynamic_names):
            count = raw[layout["counts"] + core * layout["count_stride"] + family]
            if not 0 <= count <= layout["capacity"]:
                raise ValueError(f"rank={rank} core={core} {name}: Timer overflow ({count})")
            slots.extend((name, fixed_count + family * layout["capacity"] + i, family, i) for i in range(count))
        for name, slot, family, index in slots:
            offset = p.HEADER_WORDS + core * layout["stride"] + slot * 2
            start, end = raw[offset : offset + 2]
            if start == end == 0:
                continue
            if not 0 < start <= end:
                raise ValueError(f"rank={rank} core={core} {name}: invalid timestamp pair")
            validate_event_lane(name, core, engine, start, end)
            task = {}
            if family is not None:
                offset = (
                    layout["metadata"]
                    + ((core * header[6] + family) * layout["capacity"] + index) * p.METADATA_WORDS
                )
                first, second, tile, depth, columns, context, parent = raw[offset : offset + p.METADATA_WORDS]
                mask = (1 << 32) - 1
                if first or second:
                    task = dict(
                        expert_id=(first >> 32) - 1,
                        row_start=first & mask,
                        row_count=second & mask,
                        n_tile=(second >> 32) - 1,
                        tile_m=tile >> 32,
                        tile_n=tile & mask,
                        k_start=depth >> 32,
                        k_count=depth & mask,
                        n_start=columns >> 32,
                        n_count=columns & mask,
                        peer_rank=(context >> 32) - 1,
                        task_flags=context & mask,
                        parent_family=(parent >> 32) - 1,
                        parent_slot=(parent & mask) - 1,
                    )
                    if task["expert_id"] < 0 or task["row_count"] <= 0:
                        raise ValueError(f"rank={rank} core={core}: invalid task coordinates")
                    task["m_tile"] = task["row_start"] // task["tile_m"] if task["tile_m"] else None
                    task["coordinate_system"] = (
                        "weight_gradient" if name in ("AIC_BW_DW1", "AIC_BW_DW2") else "expert_rows"
                    )
                if name in ("AIC_SYNC_WAIT", "AIV_SYNC_WAIT"):
                    task = {}
            if name == "AIV_FORWARD_STAGE" and 0x1120 <= task.get("task_flags", 0) <= 0x1124:
                name = _LEGACY_AG_STAGES[task["task_flags"]]
                if phase == "backward":
                    name = name.replace("AIV_AG_", "AIV_BW_AG_")
                if task["task_flags"] in (0x1121, 0x1122):
                    task = dict(peer_rank=task["peer_rank"], offset_bytes=task["row_start"],
                                transfer_bytes=task["n_count"], timing="submission" if name.endswith("PUT") else "quiet")
                else:
                    task = {}
            elif phase == "forward" and "AIV_FORWARD_STAGE" in dynamic_names and name in (
                "AIV_FORWARD_STAGE", "AIV_SWIGLU_WAIT", "AIV_COMBINE_WAIT"
            ):
                tag = task.get("task_flags")
                stage = p.AIV_FORWARD_STAGES.get(tag) or _LEGACY_AG_STAGES.get(tag)
                if stage:
                    name = stage
                    if name.startswith("AIV_AG_PUT_S"):
                        site = int(name[-1])
                        ordinal = task["row_start"]
                        task = dict(ag_site=site, tile_index=ordinal, peer_rank=task["peer_rank"],
                                    fragment=ordinal // 7, tile_bytes=task["n_count"], timing="submission")
                    elif name not in ("AIV_GMM1_WAIT", "AIV_GMM2_WAIT", "AIV_SWIGLU_MTE2"):
                        # Standalone intervals have no expert or matrix coordinates.
                        task = {}
                elif name == "AIV_FORWARD_STAGE":
                    raise ValueError(f"rank={rank} core={core}: unknown AIV forward stage")
            if name.endswith("WAIT") and (
                "AIV_PIPELINE_WAIT" in dynamic_names or name in ("AIV_GMM1_WAIT", "AIV_GMM2_WAIT", "AIV_SCRATCH_WAIT")
            ):
                task["wait_tile_detail"] = True
                if name in ("AIC_GMM1_WAIT", "AIC_GMM2_WAIT"):
                    task["producer_plane"] = "dispatch_rows" if name == "AIC_GMM1_WAIT" else "activation_rows"
            if "PIPELINE_" in name and task:
                flags = task["task_flags"]
                task.update(coordinate_system="pipeline_flag", pipeline_section=flags & 255,
                            producer_worker=(flags >> 8) & 255, flag_value=(flags >> 16) & 65535)
            if name == "AIV_SWIGLU" and task.get("task_flags") == 0x1000:
                name = "AIV_SHARED_SWIGLU"
                task["coordinate_system"] = "local_tokens"
                task.pop("expert_id")
            if name == "AIV_BW_DISPATCH" and task.get("task_flags") == 0x2000:
                name = "AIV_BW_REDISPATCH_X"
            name = _BACKWARD_TASK_NAMES.get((name, task.get("task_flags")), name)
            if name == "AIV_BW_DP_UDMA":
                task = dict(route_rows=task["row_count"])
            if name in ("AIV_BW_AG_MIDDLE", "AIV_BW_AG_TAIL"):
                ordinal = task["row_start"]
                task = dict(coordinate_system="ag_tile", tile_index=ordinal, fragment=ordinal // 7,
                            tile_bytes=task["n_count"], peer_rank=task["peer_rank"], timing="mte_completion",
                            window="middle" if name.endswith("_MIDDLE") else "tail")
            if "_BW_SHARED_" in name and "expert_id" in task:
                task.pop("expert_id")
                task["coordinate_system"] = "local_tokens"
            wave = {}
            if with_waves:
                wave_id = raw[layout["waves"] + core * layout["wave_stride"] + slot]
                drain = name == "AIV_COMBINE" and task.get("task_flags") == 2
                scheduled = name in ("AIV_DISPATCH", "AIC_GMM1", "AIV_SWIGLU", "AIC_GMM2", "AIV_COMBINE") and not drain
                if wave_id < -1 or (wave_id == -1 and scheduled) or ((family is None or drain) and wave_id != -1):
                    raise ValueError(f"rank={rank} core={core} {name}: invalid Wave ID {wave_id}")
                wave = {"wave_id": wave_id}
            events.append(
                dict(
                    name=name,
                    rank=rank,
                    phase=phase,
                    core_id=core,
                    group_id=group,
                    core_type=engine,
                    sub_id=sub,
                    start_cycle=start,
                    end_cycle=end,
                    slot=index,
                    **wave,
                    task=task,
                )
            )
    if not any(e["name"] == "KERNEL_TIMING" for e in events):
        raise ValueError(f"{path}: no recorded kernel interval")
    return events, dict(
        protocol_version=header[1],
        phase=phase,
        lanes=header[2],
        capacity=header[3],
        bytes=len(raw) * 8,
        max_recv_tokens=header[8],
        M=header[9],
        H=header[10],
        F=header[11],
        experts_per_rank=header[12],
        topk=header[13],
        topk_weight_dtype="fp32" if header[14] else "bf16",
        path_flags=header[15],
    )


def chrome_events(events, origin, *, include_wait=True):
    # Remove time spent in dependency waits or in a Combine called by replay.
    waits = defaultdict(list)
    replay_interruptions = defaultdict(list)
    for event in events:
        core = event["core_id"]
        span = (event["start_cycle"], event["end_cycle"])
        if event["name"].endswith("WAIT"):
            waits[core].append(span)
        elif event["name"] in ("AIV_BW_COMBINE_PUT", "AIV_BW_COMBINE_LOCAL", "AIV_BW_COMBINE_MTE"):
            replay_interruptions[core].append(span)
    waits = {core: merge_intervals(spans) for core, spans in waits.items()}
    replay_interruptions = {
        core: merge_intervals([*spans, *waits.get(core, ())]) for core, spans in replay_interruptions.items()
    }
    result = []
    for event in events:
        name = event["name"]
        is_wait = name.endswith("WAIT")
        if is_wait and not include_wait:
            continue
        intervals = [(event["start_cycle"], event["end_cycle"])]
        if event["slot"] is not None and not is_wait:
            core = event["core_id"]
            excluded = waits.get(core, ())
            if name == "AIV_BW_REDISPATCH_X":
                excluded = replay_interruptions.get(core, excluded)
            for left, right in excluded:
                if left >= event["end_cycle"]:
                    break
                if right <= event["start_cycle"]:
                    continue
                intervals = [(a, min(b, left)) for a, b in intervals if a < left] + [
                    (max(a, right), b) for a, b in intervals if b > right
                ]
        for start, end in intervals:
            if end <= start:
                continue
            task = event["task"]
            label = name
            if "row_start" in task:
                if "expert_id" in task:
                    label += f" e{task['expert_id']}"
                label += f" m{task['row_start']} n{task['n_start']}"
            if name == "AIC_BW_DW2" and event.get("wave_id", -1) >= 0:
                label = label.replace(name, name + "_EARLY", 1)
            if event.get("wave_id", -1) >= 0:
                label = f"wave_{event['wave_id']}_{label}"
            result.append(
                dict(
                    name=label,
                    cat="wait" if is_wait else "stage",
                    ph="X",
                    pid=event["rank"],
                    tid=f"group{event['group_id']}/{event['core_type']}{event['sub_id']}",
                    ts=(start - origin) / p.CYCLE_TO_US,
                    dur=(end - start) / p.CYCLE_TO_US,
                    args=dict(
                        event_family=name,
                        phase=event["phase"],
                        rank=event["rank"],
                        core_id=event["core_id"],
                        task_id=event["slot"],
                        start_cycle=start,
                        end_cycle=end,
                        **({"wave_id": event["wave_id"]} if "wave_id" in event else {}),
                        **task,
                    ),
                )
            )
    return result


def expert_events(events, origin, *, include_wait=False):
    """One expert-stage interval per physical lane, using the existing trace naming."""
    wait_ends = {}
    for event in events:
        task = event["task"]
        parent, slot = task.get("parent_family", -1), task.get("parent_slot", -1)
        if event["name"].endswith("WAIT") and parent >= 0 and slot >= 0:
            key = (event["phase"], event["core_id"], p.DYNAMIC_NAMES[parent], slot)
            wait_ends[key] = max(wait_ends.get(key, 0), event["end_cycle"])

    grouped = defaultdict(list)
    for event in events:
        name = event["name"]
        if name == "KERNEL_TIMING" or name.endswith("WAIT"):
            continue
        if name in ("AIV_SAVE_GATE_UP", "AIV_BW_DECODE_GATE_UP"):
            continue
        start = event["start_cycle"]
        if event["slot"] is not None:
            # Recorded tile dependencies precede the matrix/activation/copy
            # operation. Preparation before those waits stays in the detail view.
            start = max(start, wait_ends.get((event["phase"], event["core_id"], name, event["slot"]), start))
        if start >= event["end_cycle"]:
            continue
        expert = event["task"].get("expert_id", -1)
        grouped[(event["phase"], event["core_id"], name, expert)].append(dict(event, start_cycle=start))

    result = []
    for (_, _, name, expert), values in grouped.items():
        event = values[0]
        start = min(value["start_cycle"] for value in values)
        end = max(value["end_cycle"] for value in values)
        args = dict(
            rank=event["rank"],
            phase=event["phase"],
            group_id=event["group_id"],
            core_type=event["core_type"],
            core_id=event["core_id"],
            sub_id=event["sub_id"],
            event_family=name,
            start_cycle=start,
            end_cycle=end,
            is_wait=False,
        )
        if expert >= 0:
            args.update(expert_id=expert, granularity="expert", recorded_tasks=len(values))
        result.append(
            dict(
                ph="X",
                cat="aic_op" if event["core_type"] == "AIC" else "aiv_op",
                pid=f"rank{event['rank']}",
                tid=f"group_{event['group_id']}_{event['core_type']}_{event['sub_id']}",
                name=f"{name}_{expert}" if expert >= 0 else name,
                ts=(start - origin) / p.CYCLE_TO_US,
                dur=(end - start) / p.CYCLE_TO_US,
                args=args,
            )
        )
    if include_wait:
        first_slots = {
            (phase, core, name, expert): min(value["slot"] for value in values if value["slot"] is not None)
            for (phase, core, name, expert), values in grouped.items()
            if any(value["slot"] is not None for value in values)
        }
        for event in chrome_events(events, origin):
            if event["cat"] != "wait":
                continue
            core = event["args"]["core_id"]
            group, engine, sub = core_info(core)
            family = event["args"]["event_family"]
            if family.endswith("_UB_WAIT"):
                continue
            expert = event["args"].get("expert_id", -1)
            parent = event["args"].get("parent_family", -1)
            if parent >= 0:
                key = (event["args"]["phase"], core, p.DYNAMIC_NAMES[parent], expert)
                if event["args"].get("parent_slot") != first_slots.get(key):
                    continue
            event.update(
                pid=f"rank{event['args']['rank']}",
                tid=f"group_{group}_{engine}_{sub}",
                name=f"{family}_{expert}" if expert >= 0 else family,
                cat="dependency_wait",
            )
            event["args"]["is_wait"] = True
            event["args"]["wait_scope"] = "expert_entry" if expert >= 0 else "shared_stage"
            result.append(event)
    return sorted(result, key=lambda event: (event["args"]["core_id"], event["ts"], event["name"]))


def wave_events(detail, *, include_wait=False):
    """Keep measured work fragments on their physical lane, including gaps between successive tiles."""
    counters = defaultdict(int)
    labels = {}
    result = []
    for event in detail:
        args = event["args"]
        family = args["event_family"]
        is_wait = event["cat"] == "wait"
        if family in ("KERNEL_TIMING", "AIV_SAVE_GATE_UP") or (
            is_wait and (not include_wait or family.endswith("_UB_WAIT"))
        ):
            continue
        core, wave, slot = args["core_id"], args["wave_id"], args["task_id"]
        group, engine, sub = core_info(core)
        label = family
        if wave >= 0:
            key = (core, wave, family)
            task = (*key, slot)
            if task not in labels:
                labels[task] = counters[key]
                counters[key] += 1
            if is_wait and labels[task] != 0 and not args.get("wait_tile_detail"):
                continue
            label = f"wave_{wave}_{family}_{labels[task]}"
        elif family == "AIV_COMBINE" and args.get("task_flags") == 2:
            label = "AIV_COMBINE_DRAIN"
        result.append(
            dict(
                event,
                name=label,
                pid=f"rank{args['rank']}",
                tid=f"group_{group}_{engine}_{sub}",
                cat="dependency_wait" if is_wait else ("aic_op" if engine == "AIC" else "aiv_op"),
                args=dict(args, is_wait=is_wait),
            )
        )
    return sorted(result, key=lambda event: (event["args"]["core_id"], event["ts"], event["name"]))


def backward_events(detail, *, include_wait=False):
    """Show consecutive expert work as a stage and keep Wave work on its measured tiles."""
    # ReduceAndRouteTopkGrad records one outer interval per AIV. Its per-peer
    # sends are available with their original timestamps in the detail trace.
    staged_dp = any(e["args"]["event_family"] == "AIV_BW_DP_UDMA" for e in detail)
    dp_stages = {e["args"]["core_id"]: e["args"] for e in detail if e["args"]["event_family"] == "AIV_BW_DP_REDUCE"}
    parents = {
        "AIC_BW_SHARED_DHP": "AIC_BW_SHARED_INPUTS",
        "AIC_BW_SHARED_DX_GATE": "AIC_BW_SHARED_GRADS",
        "AIC_BW_SHARED_DX_UP": "AIC_BW_SHARED_GRADS",
        "AIV_BW_SHARED_SWIGLU_GRAD": "AIV_BW_SHARED_SWIGLU",
        "AIV_BW_SHARED_DZ_QUANT": "AIV_BW_SHARED_SWIGLU",
    }
    shared_stages = {(e["args"]["core_id"], e["args"]["event_family"]): e["args"] for e in detail
                     if e["args"]["event_family"] in parents.values() and e["args"]["task_id"] is None}
    result = []
    for event in detail:
        args = event["args"]
        family = args["event_family"]
        wait = event["cat"] == "wait"
        if family in ("KERNEL_TIMING", "AIV_BW_DECODE_GATE_UP"):
            continue
        # Keep the enclosing stage on one lane in the overview. The detail view
        # retains each actual shared compute tile and its local-token coordinates.
        enclosing = shared_stages.get((args["core_id"], parents.get(family)))
        if enclosing and enclosing["start_cycle"] <= args["start_cycle"] and args["end_cycle"] <= enclosing["end_cycle"]:
            continue
        if family == "AIV_BW_DP_SEND":
            stage = dp_stages.get(args["core_id"])
            if stage and stage["start_cycle"] <= args["start_cycle"] and args["end_cycle"] <= stage["end_cycle"]:
                continue
        wave = args.get("wave_id", -1)
        expert = args.get("expert_id", -1)
        early = family == "AIC_BW_DW2" and wave >= 0
        label = family + ("_EARLY" if early else "")
        if family == "AIV_BW_DP_REDUCE" and not staged_dp:
            label += "_SEND"
        if expert >= 0:
            label += f"_E{expert}"
        if wave >= 0:
            label = f"wave_{wave}_{label}"
        group, engine, sub = core_info(args["core_id"])
        result.append(
            dict(
                event,
                name=label,
                pid=f"rank{args['rank']}",
                tid=f"group_{group}_{engine}_{sub}",
                cat="dependency_wait" if wait else ("aic_op" if engine == "AIC" else "aiv_op"),
                args=dict(args, is_wait=wait, early_dw2=early),
            )
        )
    result.sort(key=lambda e: (e["args"]["core_id"], e["ts"], e["name"]))
    expert_stages = {
        "AIC_BW_RECOMPUTE",
        "AIC_BW_DHP",
        "AIV_BW_SWIGLU_GRAD",
        "AIV_BW_DISPATCH",
        "AIC_BW_DW1",
        "AIC_BW_DW2",
        "AIC_BW_DX",
        "AIV_BW_COMBINE",
    }
    overview = []
    # Group before hiding waits so both views preserve the same interruptions.
    for _, run in groupby(result, key=lambda e: (e["tid"], e["name"])):
        first = next(run)
        args = first["args"]
        if args["is_wait"] and not include_wait:
            continue
        if args["event_family"] not in expert_stages or args.get("wave_id", -1) >= 0 or args.get("expert_id", -1) < 0:
            overview.append(first)
            overview.extend(run)
            continue
        parts = [first, *run]
        end = parts[-1]["args"]["end_cycle"]
        span = {k: args[k] for k in ("event_family", "phase", "rank", "core_id", "expert_id", "is_wait", "early_dw2")}
        if "wave_id" in args:
            span["wave_id"] = args["wave_id"]
        span.update(
            granularity="expert",
            start_cycle=args["start_cycle"],
            end_cycle=end,
            recorded_fragments=len(parts),
            active_us=sum(e["dur"] for e in parts),
        )
        overview.append(dict(first, args=span, dur=(end - args["start_cycle"]) / p.CYCLE_TO_US))
    return overview


def write_trace(path, events):
    # Chrome uses the display unit when deciding if one slice encloses another.
    # Event timestamps and durations are still expressed in trace-format microseconds.
    path.write_text(json.dumps({"displayTimeUnit": "ns", "traceEvents": events}, ensure_ascii=False), encoding="utf-8")


def validate_udma_ag(rank, events, info, size):
    """Check coverage and order on this rank only. Raw clock origins differ across ranks."""
    workers = info["lanes"] // 3
    prefix = "AIV_AG_" if info["phase"] == "forward" else "AIV_BW_AG_"
    owners = defaultdict(list)
    for event in events:
        if event["name"] == "AIV_BW_COMBINE_MTE":
            raise ValueError(f"rank={rank}: unexpected remote MTE Combine")
        if event["name"].startswith(prefix):
            if event["core_type"] != "AIV" or event["sub_id"] != 1:
                raise ValueError(f"rank={rank}: unexpected AG sender on core {event['core_id']}")
            owners[event["group_id"]].append(event)
    if set(owners) != set(range(workers)):
        raise ValueError(f"rank={rank}: missing AG owners")
    issued, completed = [], []
    for owner, stages in owners.items():
        stages.sort(key=lambda e: e["start_cycle"])
        peers = [(rank + 1 + (owner + step) % 7) % 8 for step in range(7)] if size else []
        names = ["READY_WAIT", *(["PUT"] * len(peers)), "COMPUTE_WAIT",
                 *(["WAIT"] * len(peers)), "BARRIER_WAIT"]
        if [e["name"] for e in stages] != [prefix + name for name in names]:
            raise ValueError(f"rank={rank} owner={owner}: invalid AG stage order")
        begin = size // 512 * owner // workers * 512
        end = size // 512 * (owner + 1) // workers * 512
        for suffix in ("PUT", "WAIT"):
            actual = [e["task"] for e in stages if e["name"] == prefix + suffix]
            if [(t["peer_rank"], t["offset_bytes"], t["transfer_bytes"]) for t in actual] != [
                (peer, begin, end - begin) for peer in peers
            ]:
                raise ValueError(f"rank={rank} owner={owner}: invalid AG {suffix} coverage")
        issued.append(stages[1]["start_cycle"])
        # A fast lane can leave the fence before the other lanes record
        # their fence end. Each must have entered it after its last quiet.
        completed.append(stages[-1]["start_cycle"])
    dispatch = [e["end_cycle"] for e in events if e["name"] in ("AIV_DISPATCH", "AIV_BW_DISPATCH")
                or e["name"].startswith("AIV_BW_REDISPATCH_X")]
    if dispatch and max(dispatch) > min(issued):
        raise ValueError(f"rank={rank}: AG started before Dispatch or Redispatch completed")
    combine = [e["start_cycle"] for e in events if e["name"] in (
        "AIV_COMBINE", "AIV_BW_COMBINE_PUT", "AIV_BW_COMBINE_LOCAL", "AIV_BW_COMBINE_MTE", "AIV_BW_DP_UDMA"
    )]
    if combine and min(combine) < max(completed):
        raise ValueError(f"rank={rank}: Combine started before all AIV1s retired AG")


# Pre-v2 captures may still carry per-site counts and a separate retirement record.
def validate_ag_capture(rank, puts, counts):
    if len(counts) != 5 or any(not 0 <= n <= 28 for n in counts):
        raise ValueError(f"rank={rank}: invalid AG tile_counts")
    expected = [(s, i, (rank + 1 + i % 7) % 8, 16384) for s, n in enumerate(counts, 1) for i in range(n)]
    actual = sorted((t["ag_site"], t["tile_index"], t["peer_rank"], t["tile_bytes"]) for t in puts)
    if expected != actual:
        raise ValueError(f"rank={rank}: AG Timer submissions differ from completed tile_counts")


def validate_backward_ag_capture(rank, events, counts):
    if len(counts) != 2 or any(type(n) is not int or not 0 <= n <= 64 for n in counts):
        raise ValueError(f"rank={rank}: invalid backward AG tile_counts")
    actual = []
    for event in events:
        if event["name"].startswith("AIV_BW_AG_"):
            t = event["task"]
            actual.append((t["tile_index"], t["window"], t["peer_rank"], t["fragment"], t["tile_bytes"], event["core_id"]))
    expected = [(i, "middle" if i < counts[0] else "tail", (rank + 1 + i % 7) % 8, i // 7, 16384, 2)
                for i in range(sum(counts))]
    if sorted(actual) != expected:
        raise ValueError(f"rank={rank}: backward AG Timer copies differ from completed tile_counts")


def export_rank(directory, rank, *, include_wait=False, output_dir=None):
    directory = Path(directory)
    output = Path(output_dir) if output_dir is not None else directory
    output.mkdir(parents=True, exist_ok=True)
    phases = {}
    for phase in ("forward", "backward"):
        path = directory / f"rank_{rank}_{phase}_time.bin"
        if path.exists():
            events, info = decode(path, rank)
            if info["phase"] != phase:
                raise ValueError(f"{path}: phase does not match filename")
            manifest = directory / f"rank_{rank}_capture.json"
            capture = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
            ag_size = capture.get(f"{phase}_ag_size", capture.get("ag_size"))
            if ag_size is not None:
                validate_udma_ag(rank, events, info, ag_size)
            metadata = capture.get(f"{phase}_ag")
            if phase == "backward" and metadata:
                validate_backward_ag_capture(rank, events, metadata["tile_counts"])
            if phase == "forward":
                if metadata:
                    puts = [e["task"] for e in events if e["name"].startswith("AIV_AG_PUT_S")]
                    validate_ag_capture(rank, puts, metadata["tile_counts"])
                    start, end = metadata["retire_cycles"]
                    if not 0 < start <= end:
                        raise ValueError(f"rank={rank}: invalid AG retirement interval")
                    events.append(dict(name="AIV_AG_RETIRE", phase="forward", rank=rank, core_id=1,
                                       group_id=0, core_type="AIV", sub_id=0, slot=None, wave_id=-1,
                                       start_cycle=start, end_cycle=end,
                                       task=dict(tile_counts=metadata["tile_counts"], timing="completion check")))
            phases[phase] = events
            (output / f"rank_{rank}_{phase}_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            with (output / f"rank_{rank}_{phase}_parsed.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                columns = ["rank", "core", "phase", "event", "start_cycle", "end_cycle", "task"]
                has_waves = info["protocol_version"] in (p.FORWARD_WAVE_VERSION, p.BACKWARD_WAVE_VERSION)
                writer.writerow(columns + (["wave_id"] if has_waves else []))
                writer.writerows(
                    (rank, e["core_id"], phase, e["name"], e["start_cycle"], e["end_cycle"], json.dumps(e["task"]))
                    + ((e["wave_id"],) if has_waves else ())
                    for e in events
                )
    if not phases:
        raise ValueError(f"rank={rank}: no raw training Timer files")
    all_events = [e for events in phases.values() for e in events]
    origin = min(e["start_cycle"] for e in all_events if e["name"] == "KERNEL_TIMING")
    detail = chrome_events(all_events, origin)
    combined = []
    for phase, events in phases.items():
        phase_detail = [event for event in detail if event["args"]["phase"] == phase]
        if phase == "backward":
            combined.extend(backward_events(phase_detail, include_wait=include_wait))
        elif "wave_id" in events[0]:
            combined.extend(wave_events(phase_detail, include_wait=include_wait))
        else:
            combined.extend(expert_events(events, origin, include_wait=include_wait))
    for phase in phases:
        selected = [event for event in combined if event["args"]["phase"] == phase]
        selected_detail = [event for event in detail if event["args"]["phase"] == phase]
        summary_events = [
            dict(
                rank=rank,
                name=e["args"]["event_family"],
                start_cycle=e["args"]["start_cycle"],
                end_cycle=e["args"]["end_cycle"],
            )
            for e in selected_detail
        ]
        write_summary(summary_events, output / f"rank_{rank}_{phase}_summary.csv")
        lanes = defaultdict(lambda: defaultdict(list))
        for event in selected_detail:
            lanes[event["args"]["event_family"]][event["args"]["core_id"]].append(
                (event["args"]["start_cycle"], event["args"]["end_cycle"])
            )
        breakdown = {
            name: dict(
                max_lane_active_us=max(
                    sum(b - a for a, b in merge_intervals(intervals)) / p.CYCLE_TO_US for intervals in by_core.values()
                )
            )
            for name, by_core in lanes.items()
        }
        (output / f"rank_{rank}_{phase}_breakdown.json").write_text(json.dumps(breakdown, indent=2), encoding="utf-8")
        write_trace(output / f"rank_{rank}_{phase}_trace.json", selected)
        write_trace(
            output / f"rank_{rank}_{phase}_detail_trace.json",
            [e for e in selected_detail if include_wait or e["cat"] != "wait"],
        )
    write_trace(output / f"rank_{rank}_trace.json", combined)
    return combined
