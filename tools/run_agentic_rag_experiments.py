#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import math
import pathlib
import statistics
import sys
import tempfile
import time

import arvm_jit_schedule as jit
import verify_agentic_rag_dataflow as rag


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "workloads" / "agentic_rag" / "experiments"


def update_stage(stages, name, **updates):
    for stage in stages:
        if stage["name"] == name:
            stage.update(updates)
            return
    raise KeyError(f"unknown stage: {name}")


def scenario_stages(top_k, tool_calls, decode_rounds):
    stages = copy.deepcopy(rag.STAGES)

    retrieval_request_flits = max(1, math.ceil(top_k / 2))
    update_stage(
        stages,
        "retrieval_index_probe",
        request_flits=retrieval_request_flits,
        response_flits=top_k,
        cxl_reads=top_k,
    )

    passage_flits = top_k + 2
    update_stage(
        stages,
        "document_fetch",
        request_flits=1,
        response_flits=passage_flits,
        cxl_reads=passage_flits,
    )

    context_flits = max(1, math.ceil(top_k / 2))
    update_stage(
        stages,
        "context_pack",
        request_flits=context_flits,
        response_flits=1,
        cxl_writes=context_flits,
    )

    planner_flits = max(1, decode_rounds)
    update_stage(
        stages,
        "planner_decode",
        request_flits=planner_flits,
        response_flits=planner_flits + 1,
        cxl_reads=planner_flits,
        cxl_writes=planner_flits,
    )

    calls = max(0, tool_calls)
    update_stage(
        stages,
        "tool_dispatch",
        request_flits=max(1, calls),
        response_flits=max(1, calls),
        external_calls=calls,
    )

    result_flits = max(1, calls)
    update_stage(
        stages,
        "tool_result_ingest",
        request_flits=result_flits,
        response_flits=result_flits + 1,
        cxl_reads=result_flits,
        cxl_writes=result_flits,
    )

    answer_flits = max(1, decode_rounds)
    update_stage(
        stages,
        "answer_synthesis",
        request_flits=answer_flits,
        response_flits=answer_flits + 1,
        cxl_reads=answer_flits,
        cxl_writes=answer_flits,
    )

    return stages


def run_scenario(opt, scenario, artifact_root=None):
    stages = scenario_stages(
        scenario["top_k"], scenario["tool_calls"], scenario["decode_rounds"]
    )
    expected = rag.stage_totals(stages)

    if artifact_root is None:
        with tempfile.TemporaryDirectory(prefix=f"damer-{scenario['name']}-") as tmp:
            return run_scenario_in_dir(opt, scenario, stages, expected, pathlib.Path(tmp))
    return run_scenario_in_dir(opt, scenario, stages, expected, artifact_root / scenario["name"])


def run_scenario_in_dir(opt, scenario, stages, expected, out_dir):
    started = time.time()
    paths, spec = rag.write_artifacts(out_dir, stages)
    passes = rag.run_passes(opt, paths["software_mlir"], paths["hardware_mlir"])
    checks = rag.evaluate_passes(passes, expected)
    schedule = jit.schedule(spec)
    elapsed_ms = round((time.time() - started) * 1000.0, 3)

    sw = passes["software"]["summary"]
    hw = passes["hardware"]["summary"]
    row = {
        "name": scenario["name"],
        "top_k": scenario["top_k"],
        "tool_calls": scenario["tool_calls"],
        "decode_rounds": scenario["decode_rounds"],
        "passed": checks["passed"],
        "request_flits": expected["request_flits"],
        "response_flits": expected["response_flits"],
        "software_static_bytes": sw.get("static_bytes", 0),
        "software_loads": sw.get("loads", 0),
        "software_stores": sw.get("stores", 0),
        "cxl_transactions": expected["cxl_transactions"],
        "hardware_boundaries": hw.get("boundaries", 0),
        "hardware_static_bytes": hw.get("static_bytes", 0),
        "hardware_endpoints": hw.get("endpoints", 0),
        "hardware_paths": hw.get("paths", 0),
        "jit_actions": ",".join(schedule["actions"]),
        "baseline_schedule_us": schedule["baseline_us"],
        "arvm_schedule_us": schedule["arvm_us"],
        "modeled_speedup": schedule["modeled_speedup"],
        "overlap_savings_us": schedule["overlap_savings_us"],
        "elapsed_ms": elapsed_ms,
    }
    row["bytes_per_boundary"] = round(
        row["hardware_static_bytes"] / row["hardware_boundaries"], 3
    )
    row["traffic_amplification"] = round(
        row["hardware_boundaries"] / max(1, row["software_loads"] + row["software_stores"]),
        3,
    )
    return row


def scenario_matrix(top_ks, tool_calls, decode_rounds):
    scenarios = []
    for top_k in top_ks:
        for calls in tool_calls:
            for rounds in decode_rounds:
                scenarios.append(
                    {
                        "name": f"k{top_k}_tools{calls}_decode{rounds}",
                        "top_k": top_k,
                        "tool_calls": calls,
                        "decode_rounds": rounds,
                    }
                )
    return scenarios


def write_csv(path, rows):
    fieldnames = [
        "name",
        "top_k",
        "tool_calls",
        "decode_rounds",
        "passed",
        "request_flits",
        "response_flits",
        "software_static_bytes",
        "software_loads",
        "software_stores",
        "cxl_transactions",
        "hardware_boundaries",
        "hardware_static_bytes",
        "hardware_endpoints",
        "hardware_paths",
        "jit_actions",
        "baseline_schedule_us",
        "arvm_schedule_us",
        "modeled_speedup",
        "overlap_savings_us",
        "bytes_per_boundary",
        "traffic_amplification",
        "elapsed_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate(rows):
    passed = [row for row in rows if row["passed"]]
    boundaries = [row["hardware_boundaries"] for row in passed]
    bytes_values = [row["software_static_bytes"] for row in passed]
    speedups = [row["modeled_speedup"] for row in passed]
    return {
        "scenarios": len(rows),
        "passed": len(passed),
        "failed": len(rows) - len(passed),
        "min_hardware_boundaries": min(boundaries) if boundaries else 0,
        "median_hardware_boundaries": statistics.median(boundaries) if boundaries else 0,
        "max_hardware_boundaries": max(boundaries) if boundaries else 0,
        "min_software_static_bytes": min(bytes_values) if bytes_values else 0,
        "median_software_static_bytes": statistics.median(bytes_values)
        if bytes_values
        else 0,
        "max_software_static_bytes": max(bytes_values) if bytes_values else 0,
        "min_modeled_speedup": min(speedups) if speedups else 0,
        "median_modeled_speedup": statistics.median(speedups) if speedups else 0,
        "max_modeled_speedup": max(speedups) if speedups else 0,
    }


def write_markdown(path, rows, summary):
    worst = sorted(rows, key=lambda row: row["hardware_boundaries"], reverse=True)[:6]
    best = sorted(rows, key=lambda row: row["hardware_boundaries"])[:6]

    lines = [
        "# Agentic RAG Experiment Sweep",
        "",
        "This sweep varies the agent retrieval fanout, arVM tool calls, and decode loop length.",
        "Each scenario is generated as software MLIR plus CIRCT HW trace and verified with Damer's CXL data movement passes.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Scenarios | {summary['scenarios']} |",
        f"| Passed | {summary['passed']} |",
        f"| Failed | {summary['failed']} |",
        f"| Hardware boundaries min/median/max | {summary['min_hardware_boundaries']} / {summary['median_hardware_boundaries']} / {summary['max_hardware_boundaries']} |",
        f"| Software bytes min/median/max | {summary['min_software_static_bytes']} / {summary['median_software_static_bytes']} / {summary['max_software_static_bytes']} |",
        f"| Modeled JIT speedup min/median/max | {summary['min_modeled_speedup']}x / {summary['median_modeled_speedup']}x / {summary['max_modeled_speedup']}x |",
        "",
        "## Lowest Boundary Cases",
        "",
        "| Scenario | top-k | tool calls | decode rounds | software bytes | boundaries | JIT speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in best:
        lines.append(
            "| {name} | {top_k} | {tool_calls} | {decode_rounds} | {software_static_bytes} | {hardware_boundaries} | {modeled_speedup}x |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## Highest Boundary Cases",
            "",
            "| Scenario | top-k | tool calls | decode rounds | software bytes | boundaries | JIT speedup |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in worst:
        lines.append(
            "| {name} | {top_k} | {tool_calls} | {decode_rounds} | {software_static_bytes} | {hardware_boundaries} | {modeled_speedup}x |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Retrieval fanout drives document-cache CXL reads and context-pack writes.",
            "- arVM tool calls add explicit host/CXL/device call-response boundaries.",
            "- Longer planner and answer decode loops stress the Concordia row-dataflow backend through repeated read/write stages.",
            "- JIT schedule speedups are model estimates from semantic movement graph costs, not board or end-to-end latency measurements.",
            "- These are compiler/pass-level traffic experiments; routed FPGA timing and board-rate qualification remain separate.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Run an Agentic RAG experiment sweep through Damer's CXL data movement passes."
    )
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--opt", type=pathlib.Path, default=rag.OPT)
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--tool-calls", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--decode-rounds", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Keep per-scenario generated MLIR/JSON artifacts under OUT_DIR/artifacts.",
    )
    args = parser.parse_args()

    if not args.opt.exists():
        print(f"missing cxl-data-movement-opt: {args.opt}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = args.out_dir / "artifacts" if args.keep_artifacts else None
    if artifact_root is not None:
        artifact_root.mkdir(parents=True, exist_ok=True)

    scenarios = scenario_matrix(args.top_k, args.tool_calls, args.decode_rounds)
    rows = [run_scenario(args.opt, scenario, artifact_root) for scenario in scenarios]
    summary = aggregate(rows)

    json_path = args.out_dir / "results.json"
    csv_path = args.out_dir / "results.csv"
    markdown_path = args.out_dir / "EXPERIMENTS.md"

    json_path.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(csv_path, rows)
    write_markdown(markdown_path, rows, summary)

    print(f"scenarios={summary['scenarios']} passed={summary['passed']} failed={summary['failed']}")
    print(f"results={json_path}")
    print(f"csv={csv_path}")
    print(f"markdown={markdown_path}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
