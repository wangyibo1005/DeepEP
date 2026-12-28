"""Compare two EP8 msprof runs and overlay the extra pair on the device Timer traces."""

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import statistics


KERNELS = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}
CASES = ("baseline", "overlap")
RANKS = 8


@dataclass(frozen=True, order=True)
class Span:
    # Keep absolute timestamps exact until after subtraction (large epoch values).
    start: Decimal
    duration: Decimal

    @property
    def end(self):
        return self.start + self.duration


def span(start, duration):
    result = Span(Decimal(str(start).strip()), Decimal(str(duration).strip()))
    if not result.start.is_finite() or not result.duration.is_finite() or result.duration <= 0:
        raise ValueError(f"Invalid msprof time {result}")
    return result


def ag_name(name):
    return bool(re.match(r"^(?:hcom|hccl)?_?all_?gather(?:[^a-z]|$)", name, re.I))


def read_csv_rows(directory, pattern):
    kernels, gathers = [], []
    for path in sorted(directory.rglob(pattern)):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                fields = {k.strip().lower(): v.strip() for k, v in row.items() if k and v}
                name = fields.get("op name") or fields.get("name") or fields.get("task name", "")
                phase = next((p for p, tag in KERNELS.items() if tag in name.lower()), None)
                if not phase and not ag_name(name):
                    continue
                start = fields.get("task start time(us)") or fields.get("start time(us)")
                dur = fields.get("task duration(us)") or fields.get("duration(us)")
                if not start or not dur or start in ("N/A", "--") or dur in ("N/A", "--", "0"):
                    continue
                if phase:
                    kernels.append((span(start, dur), phase))
                elif pattern.startswith("op_summary"):
                    gathers.append(span(start, dur))
    return sorted(kernels), sorted(gathers)


def read_timeline(directory):
    # Only accept complete device operations. Host HcclAllGather/API calls can
    # have the same name but measure submission, not communication.
    kernels, gathers, processes = [], [], {}
    for path in sorted(directory.rglob("msprof_*.json")):
        data = json.loads(path.read_bytes(), parse_float=Decimal)
        events = data if isinstance(data, list) else data.get("traceEvents", [])
        processes.update(
            {
                e["pid"]: str(e["args"]["name"]).lower()
                for e in events
                if e.get("ph") == "M" and e.get("name") == "process_name"
            }
        )
        for e in events:
            if e.get("ph") != "X" or not e.get("dur"):
                continue
            proc = processes.get(e.get("pid"), "")
            name = e.get("name", "")
            if any(label in proc for label in ("api", "host", "runtime")):
                continue
            if ("communication" in proc or "hccl" in proc) and ag_name(name):
                gathers.append(span(e["ts"], e["dur"]))
            if "ascend hardware" in proc or str(e.get("args", {}).get("Task Type", "")).startswith("KERNEL"):
                for phase, tag in KERNELS.items():
                    if tag in name.lower():
                        kernels.append((span(e["ts"], e["dur"]), phase))
    return sorted(kernels), sorted(gathers)


def by_phase(value):
    # Older reports used a single count and list of extra sizes for both phases.
    if not isinstance(value, dict):
        return dict.fromkeys(KERNELS, value)
    if value.keys() != KERNELS.keys():
        raise ValueError("Expected both forward and backward AllGather configuration")
    return value


def pair_gathers(kernels, candidates, per_phase=1):
    # Plan preparation uses small HCCL all_gather_object calls. After setup
    # only the experiment issues HCCL gathers. Report collection uses Gloo.
    counts = by_phase(per_phase)
    total = sum(counts[phase] for _, phase in kernels)
    if len(candidates) < total:
        return None
    chosen = candidates[-total:]
    if any(ag.start >= kernels[0][0].start for ag in candidates[:-total]):
        return None
    # A single communication stream issues all gathers in submission order.
    if any(a.end > b.start for a, b in zip(chosen, chosen[1:])):
        return None
    groups = []
    offset = 0
    for i, (_, phase) in enumerate(kernels):
        group = chosen[offset : offset + counts[phase]]
        offset += counts[phase]
        if i and group[0].start < kernels[i - 1][0].end:
            return None
        if i + 1 < len(kernels) and group[-1].end > kernels[i + 1][0].start:
            return None
        groups.append(group)
    return groups


def read_rank(directory, loops, per_phase):
    expected = list(KERNELS) * (loops + 1)
    kernels, csv_ag = read_csv_rows(directory, "op_summary*.csv")
    source = "op_summary"
    timeline = None
    if [p for _, p in kernels] != expected:
        kernels, _ = read_csv_rows(directory, "task_time*.csv")
        source = "task_time"
    if [p for _, p in kernels] != expected:
        timeline = read_timeline(directory)
        kernels, source = timeline[0], "msprof JSON"
    if [p for _, p in kernels] != expected:
        raise ValueError(
            f"{directory}: expected {loops + 1} alternating forward/backward pairs, "
            f"found {len(kernels)} matching tasks in {source}. Check msprof exports and kernel names."
        )
    ags, ag_source = [()] * len(kernels), None
    counts = by_phase(per_phase)
    total = sum(counts[phase] for phase in expected)
    if total:
        if timeline is None:
            timeline = read_timeline(directory)
        for label, candidates in (("Communication", timeline[1]), ("op_summary", csv_ag)):
            paired = pair_gathers(kernels, candidates, counts)
            if paired:
                ags, ag_source = paired, label
                break
        if not ag_source:
            print(
                f"WARNING {directory}: cannot pair {total} HCCL spans "
                f"(timeline={len(timeline[1])}, op_summary={len(csv_ag)}). Overlap is unknown."
            )
    return [(phase, mm, ag) for (mm, phase), ag in zip(kernels, ags, strict=True)], source, ag_source


def metrics(mm, gathers):
    if not gathers:
        return dict(ag_us=None, ag_lead_us=None, overlap_us=None)
    # Disjoint device intervals. Do not count gaps as communication.
    overlap = sum(max(0, min(mm.end, ag.end) - max(mm.start, ag.start)) for ag in gathers)
    return dict(
        ag_us=float(sum(ag.duration for ag in gathers)),
        ag_lead_us=float(mm.start - gathers[0].start),
        overlap_us=float(overlap),
    )


def phase_us(mm, gathers):
    if not gathers:
        return None
    return float(max(mm.end, gathers[-1].end) - min(mm.start, gathers[0].start))


def tracks(rank, phase, index, mm, gathers, origin, capture, sizes):
    def event(lane, name, task, **details):
        return dict(
            ph="X",
            pid=f"rank{rank}",
            tid=lane,
            cat="msprof",
            name=name,
            ts=float(task.start - origin),
            dur=float(task.duration),
            args=dict(rank=rank, phase=phase, iteration=index, timer=capture, **details),
        )

    yield event(
        "00 MegaMoE",
        f"MegaMoE {phase}",
        mm,
        ag_input_mib=sum(sizes) or None,
        phase_us=phase_us(mm, gathers),
        **metrics(mm, gathers),
    )
    for i, ag in enumerate(gathers):
        yield event(
            "01 HCCL",
            f"AllGather {sizes[i]} MiB",
            ag,
            ag_index=i + 1,
            ag_input_mib=sizes[i],
            **metrics(mm, [ag]),
        )


def write_trace(path, events):
    path.write_text(json.dumps(dict(displayTimeUnit="ns", traceEvents=events), separators=(",", ":")))


def overlay(directory, phase, captures, loops, ag_mib):
    # Align each rank/phase separately. Timer cycles do not have the msprof epoch.
    # Preserve all observed durations. Do not stretch the kernel or AIV/AIC spans.
    combined = []
    for rank, mm, ag in captures:

        def trace(suffix):
            path = directory / "traces" / f"rank_{rank}_{phase}_{suffix}trace.json"
            return json.loads(path.read_bytes())["traceEvents"]

        anchor = min(e["ts"] for e in trace("detail_") if e["args"]["event_family"] == "KERNEL_TIMING")
        origin = min(mm.start, ag[0].start) if ag else mm.start
        offset = float(mm.start - origin) - anchor
        combined.extend(tracks(rank, phase, loops + 1, mm, ag, origin, True, ag_mib))
        for event in trace(""):
            event["ts"] += offset
            combined.append(event)
    write_trace(directory / "traces" / f"all_rank_{phase}_trace.json", combined)


def stats(values):
    ordered = sorted(values)
    return dict(
        mean_us=statistics.mean(values),
        p50_us=statistics.median(values),
        p95_us=ordered[math.ceil(len(ordered) * 0.95) - 1],
        max_us=max(ordered),
    )


def phase_maxima(rows, loops):
    result = []
    for i in range(loops):
        values = [lane[i]["phase_us"] for lane in rows]
        result.append(None if None in values else max(values))
    return result


def summarize(rows, loops, totals):
    # Matrix [iteration, rank]. Do not include the last instrumented pair.
    durations = [[rows[rank][i]["megamoe_us"] for rank in range(RANKS)] for i in range(loops)]
    slowest = [max(row) for row in durations]
    result = dict(pairs=loops, rank_max=stats(slowest), all_samples=stats([v for row in durations for v in row]))
    if None not in totals:
        result["phase_rank_max"] = stats(totals)
    if loops > 10:
        result["rank_max_after_10"] = stats(slowest[10:])
    samples = [r for lane in rows for r in lane[:loops] if r["ag_us"] is not None]
    if samples:
        result.update(
            observed=len(samples),
            with_overlap=sum(r["overlap_us"] > 0 for r in samples),
            ag_mean_us=statistics.mean(r["ag_us"] for r in samples),
            overlap_mean_us=statistics.mean(r["overlap_us"] for r in samples),
            ag_started_first=sum(r["ag_lead_us"] >= 0 for r in samples),
        )
    return result


def analyze_case(directory, loops, ranks):
    counts = by_phase(ranks[0]["all_gather_per_phase"])
    has_ag = any(counts.values())
    measured, timer = by_phase(()), by_phase(())
    if has_ag:
        # Old runs have no extra gathers and may use the measured size throughout.
        extra = by_phase(ranks[0].get("extra_all_gather_input_mib", []))
        first = by_phase(ranks[0]["all_gather_input_mib"])
        timer_first = by_phase(ranks[0].get("timer_all_gather_input_mib", first))
        measured = {p: [first[p], *extra[p]] for p in KERNELS}
        timer = {p: [timer_first[p], *extra[p]] for p in KERNELS}
    captures = {p: [] for p in KERNELS}
    lanes = {p: [] for p in KERNELS}
    performance, samples = [], []
    for rank in range(RANKS):
        tasks, source, ag_source = read_rank(directory / "msprof" / f"rank_{rank}", loops, counts)
        origin = min(t.start for t in (tasks[0][1], *tasks[0][2]))
        for phase in KERNELS:
            lanes[phase].append([])
        for i, (phase, mm, ag) in enumerate(tasks):
            step = i // 2 + 1
            capture = step > loops
            sizes = timer[phase] if capture else measured[phase]
            if directory.name == "baseline" and ag and ag[-1].end > mm.start:
                raise ValueError(
                    f"Serial baseline rank {rank}, {phase} iteration {step}: last AllGather ended "
                    f"{ag[-1].end - mm.start} us after MegaMoE started. Check msprof pairing and stream waits."
                )
            row = dict(
                rank=rank,
                phase=phase,
                iteration=step,
                timer=capture,
                megamoe_us=float(mm.duration),
                phase_us=phase_us(mm, ag),
                ag_input_mib=sum(sizes) or None,
                ag_count=len(sizes),
                **metrics(mm, ag),
                mm_start_us=str(mm.start),
                ag_start_us=str(ag[0].start) if ag else None,
                mm_source=source,
                ag_source=ag_source,
            )
            samples.append(row)
            lanes[phase][rank].append(row)
            if capture:
                captures[phase].append((rank, mm, ag))
            else:
                performance.extend(tracks(rank, phase, step, mm, ag, origin, False, sizes))
    with (directory / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=samples[0])
        writer.writeheader()
        writer.writerows(samples)
    totals = {p: phase_maxima(lanes[p], loops) for p in KERNELS}
    with (directory / "rounds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "forward_rank_max_us",
                "backward_rank_max_us",
                "forward_phase_rank_max_us",
                "backward_phase_rank_max_us",
            ]
        )
        for i in range(loops):
            writer.writerow(
                [
                    i + 1,
                    *(max(lane[i]["megamoe_us"] for lane in lanes[p]) for p in KERNELS),
                    *(totals[p][i] for p in KERNELS),
                ]
            )
    write_trace(directory / "traces" / "performance_trace.json", performance)
    result = {}
    for phase in KERNELS:
        overlay(directory, phase, captures[phase], loops, timer[phase])
        result[phase] = summarize(lanes[phase], loops, totals[phase])
        if has_ag:
            result[phase]["ag_input_mib"] = sum(measured[phase])
            result[phase]["ag_sizes_mib"] = measured[phase]
            result[phase]["timer_ag_input_mib"] = sum(timer[phase])
            result[phase]["timer_ag_sizes_mib"] = timer[phase]
            result[phase]["timer_overlap_us_by_rank"] = [metrics(mm, ag)["overlap_us"] for _, mm, ag in captures[phase]]
    return result


def analyze(root):
    reports = {c: json.loads((root / c / "report.json").read_bytes()) for c in CASES}
    loops = reports["baseline"]["config"]["loops"]
    # Historical baseline captures launched MegaMoE alone. They can still be
    # re-exported, but cannot provide a serial-vs-parallel phase comparison.
    serial = any(any(by_phase(r["all_gather_per_phase"]).values()) for r in reports["baseline"]["ranks"])
    schedule = {"baseline": "serial" if serial else "megamoe_only", "overlap": "overlap"}
    sizes = ("all_gather_input_mib", "extra_all_gather_input_mib", "timer_all_gather_input_mib")
    hashes = {}
    for case, report in reports.items():
        rows = report["ranks"]
        has_ag = case == "overlap" or serial
        extra = by_phase(rows[0].get("extra_all_gather_input_mib", [])) if rows else {}
        counts = {p: 1 + len(v) if has_ag else 0 for p, v in extra.items()}
        if (
            not report["passed"]
            or report["ep"] != RANKS
            or {r["rank"] for r in rows} != set(range(RANKS))
            or not all(
                r["measured_pairs"] == loops
                and r["timer_exact"]
                and r["timer_pairs"] == 1
                and by_phase(r["all_gather_per_phase"]) == counts
                and r.get("all_gather_schedule", schedule[case]) == schedule[case]
                and all(r.get(key) == rows[0].get(key) for key in sizes)
                for r in rows
            )
        ):
            raise ValueError(f"{case}: incomplete run or Timer mismatch")
        hashes[case] = {r["rank"]: r["pair_sha256"] for r in rows}
    if serial and any(reports["baseline"]["ranks"][0].get(k) != reports["overlap"]["ranks"][0].get(k) for k in sizes):
        raise ValueError("Serial and overlap AllGather sizes differ")
    result = {c: analyze_case(root / c, loops, reports[c]["ranks"]) for c in CASES}
    result["schedule"] = schedule
    result["outputs_equal"] = hashes["baseline"] == hashes["overlap"]
    result["comparison"] = {}
    complete = True
    for phase in KERNELS:
        base, concurrent = (result[c][phase] for c in CASES)
        a, b = (s["rank_max"]["mean_us"] for s in (base, concurrent))
        observed = concurrent.get("observed", 0)
        hits = concurrent.get("with_overlap", 0)
        complete &= observed == RANKS * loops
        result["comparison"][phase] = dict(delta_us=b - a, slowdown_pct=100 * (b / a - 1))
        if serial:
            complete &= base.get("observed", 0) == RANKS * loops
            if "phase_rank_max" in base and "phase_rank_max" in concurrent:
                before, after = (s["phase_rank_max"]["mean_us"] for s in (base, concurrent))
                reduction = 100 * (1 - after / before)
                result["comparison"][phase].update(phase_saved_us=before - after, phase_reduction_pct=reduction)
                print(
                    f"{phase} AllGather + MegaMoE serial -> overlap: "
                    f"{before:.2f} -> {after:.2f} us (time saved {reduction:+.2f}%)"
                )
        print(
            f"{phase} MegaMoE kernel mean of per-round rank maxima: {a:.2f} -> {b:.2f} us ({100 * (b / a - 1):+.2f}%), "
            f"overlap observed in {hits}/{RANKS * loops} samples, {observed} paired"
        )
        print(
            f"  Timer {concurrent['timer_ag_sizes_mib']} MiB overlap (us, rank 0-7): "
            f"{concurrent['timer_overlap_us_by_rank']}"
        )
        if observed:
            print(
                f"  AllGather {concurrent['ag_sizes_mib']} MiB total mean: {concurrent['ag_mean_us']:.2f} us, "
                f"overlap mean: {concurrent['overlap_mean_us']:.2f} us"
            )
        if observed and not hits:
            print(f"WARNING: no measured {phase} overlap. Independent stream launches may have serialized.")
    (root / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["outputs_equal"]:
        raise ValueError("Final uninstrumented output/gradient hashes differ between cases")
    if not complete:
        raise ValueError("Missing communication spans. Inspect samples.csv and msprof timelines.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
