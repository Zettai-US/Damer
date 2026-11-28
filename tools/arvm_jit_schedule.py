#!/usr/bin/env python3
import argparse
import json
import math
import pathlib
import sys

import verify_agentic_rag_dataflow as rag


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_BACKEND = ROOT / "workloads" / "agentic_rag" / "generated" / "agentic_rag_arvm_backend.json"
DEFAULT_OUT = ROOT / "workloads" / "agentic_rag" / "schedules" / "baseline_schedule.json"

HOST_DISPATCH_US = 1.2
CXL_MOVE_SETUP_US = 0.35
CXL_PERSIST_SETUP_US = 0.45
CXL_FLIT_US = 0.08
TOOL_CALL_SETUP_US = 6.0
TOOL_CALL_FLIT_US = 0.35
ROW_DATAFLOW_SETUP_US = 0.8


def edge_flits(edge):
    return max(1, math.ceil(edge.get("bytes", 0) / rag.FLIT_BYTES))


def stage_lookup(spec):
    return {stage["name"]: stage for stage in spec.get("stages", [])}


def infer_signals(spec):
    stages = stage_lookup(spec)
    retrieval = stages.get("retrieval_index_probe", {})
    tool = stages.get("tool_dispatch", {})
    planner = stages.get("planner_decode", {})
    answer = stages.get("answer_synthesis", {})
    totals = spec.get("expected", rag.stage_totals(spec.get("stages", [])))
    top_k = int(retrieval.get("cxl_reads", 0))
    tool_calls = int(tool.get("external_calls", 0))
    decode_rounds = max(
        int(planner.get("cxl_reads", 0)),
        int(answer.get("cxl_reads", 0)),
        1,
    )
    return {
        "retrieval_top_k": top_k,
        "document_cache_pressure": round(min(1.0, top_k / 16.0), 3),
        "tool_call_count": tool_calls,
        "decode_rounds": decode_rounds,
        "cxl_queue_depth": int(totals.get("cxl_transactions", 0)),
        "row_dataflow_backend_ready": True,
    }


def baseline_edge_cost(edge):
    transform = edge.get("transform", "Move")
    flits = edge_flits(edge)
    if transform == "Call":
        return flits * (HOST_DISPATCH_US + TOOL_CALL_SETUP_US + TOOL_CALL_FLIT_US)
    setup = CXL_PERSIST_SETUP_US if transform == "Persist" else CXL_MOVE_SETUP_US
    if edge.get("destination") == "concordia_row_dataflow_qwen35" or edge.get("source") == "concordia_row_dataflow_qwen35":
        setup += ROW_DATAFLOW_SETUP_US
    return HOST_DISPATCH_US + setup + flits * CXL_FLIT_US


def arvm_edge_cost(edge, signals):
    transform = edge.get("transform", "Move")
    flits = edge_flits(edge)
    stage = edge.get("stage", "")

    if transform == "Call":
        calls = max(1, int(signals.get("tool_call_count", flits)))
        setup = TOOL_CALL_SETUP_US
        if calls > 1:
            setup *= 0.62
        if calls >= 1:
            setup *= 0.72
        return 0.35 + setup + flits * TOOL_CALL_FLIT_US * 0.75

    setup = CXL_PERSIST_SETUP_US if transform == "Persist" else CXL_MOVE_SETUP_US
    flit_cost = CXL_FLIT_US

    if stage == "document_fetch" and signals.get("retrieval_top_k", 0) >= 4:
        flit_cost *= 0.70
    if stage == "context_pack":
        setup *= 0.72
    if edge.get("destination") == "concordia_row_dataflow_qwen35" or edge.get("source") == "concordia_row_dataflow_qwen35":
        if signals.get("row_dataflow_backend_ready", False):
            setup += ROW_DATAFLOW_SETUP_US * 0.55
            flit_cost *= 0.65
        else:
            setup += ROW_DATAFLOW_SETUP_US + HOST_DISPATCH_US
    if signals.get("cxl_queue_depth", 0) > 48:
        flit_cost *= 1.08

    return 0.22 + setup + flits * flit_cost


def selected_actions(signals):
    actions = ["pack_context_before_decode"]
    if signals.get("retrieval_top_k", 0) >= 4:
        actions.append("prefetch_passages_to_cxl")
    if signals.get("tool_call_count", 0) > 1:
        actions.append("defer_or_batch_tool_calls")
    if signals.get("tool_call_count", 0) > 0:
        actions.append("solidify_repeated_tool_templates")
    if signals.get("row_dataflow_backend_ready", False):
        actions.append("route_decode_to_concordia_row_dataflow")
    else:
        actions.append("fallback_to_host_when_backend_unavailable")
    if signals.get("cxl_queue_depth", 0) > 48:
        actions.append("throttle_low_priority_prefetch")
    return actions


def schedule(spec, signals=None):
    if signals is None:
        signals = infer_signals(spec)
    graph = spec["semantic_movement_graph"]
    edge_rows = []
    baseline_total = 0.0
    arvm_total = 0.0
    resource_totals = {}
    for edge in graph["edges"]:
        baseline = baseline_edge_cost(edge)
        optimized = arvm_edge_cost(edge, signals)
        baseline_total += baseline
        arvm_total += optimized
        resource = edge_resource(edge)
        resource_totals[resource] = resource_totals.get(resource, 0.0) + optimized
        edge_rows.append(
            {
                "id": edge["id"],
                "stage": edge["stage"],
                "transform": edge["transform"],
                "source": edge["source"],
                "destination": edge["destination"],
                "bytes": edge["bytes"],
                "baseline_us": round(baseline, 3),
                "arvm_us": round(optimized, 3),
                "resource": resource,
            }
        )

    overlap_savings = modeled_overlap_savings(edge_rows, signals)
    arvm_critical_path = max(0.001, arvm_total - overlap_savings)
    return {
        "schema": "arvm-jit-schedule-v1",
        "backend": spec.get("name", "agentic_rag_arvm"),
        "signals": signals,
        "actions": selected_actions(signals),
        "baseline_us": round(baseline_total, 3),
        "arvm_us": round(arvm_critical_path, 3),
        "modeled_speedup": round(baseline_total / arvm_critical_path, 3),
        "overlap_savings_us": round(overlap_savings, 3),
        "resource_totals_us": {
            key: round(value, 3) for key, value in sorted(resource_totals.items())
        },
        "edges": edge_rows,
        "note": "Modeled scheduler cost only; not FPGA routed timing or end-to-end answer latency.",
    }


def edge_resource(edge):
    if edge.get("transform") == "Call":
        return "tool_gateway"
    if edge.get("source") == "concordia_row_dataflow_qwen35" or edge.get("destination") == "concordia_row_dataflow_qwen35":
        return "row_dataflow"
    if edge.get("destination") == "cxl_memory" or edge.get("source") == "cxl_memory":
        return "cxl_memory"
    return "arvm_runtime"


def modeled_overlap_savings(edge_rows, signals):
    savings = 0.0
    if "prefetch_passages_to_cxl" in selected_actions(signals):
        doc_fetch = sum(row["arvm_us"] for row in edge_rows if row["stage"] == "document_fetch")
        savings += min(doc_fetch * 0.25, 2.5)
    if signals.get("decode_rounds", 0) > 1:
        row_dataflow = sum(row["arvm_us"] for row in edge_rows if row["resource"] == "row_dataflow")
        savings += min(row_dataflow * 0.18, 3.0)
    if signals.get("tool_call_count", 0) > 1:
        tool = sum(row["arvm_us"] for row in edge_rows if row["resource"] == "tool_gateway")
        savings += min(tool * 0.15, 2.0)
    return savings


def write_markdown(path, report):
    lines = [
        "# arVM JIT Schedule",
        "",
        f"- Baseline modeled cost: {report['baseline_us']} us",
        f"- arVM modeled cost: {report['arvm_us']} us",
        f"- Modeled speedup: {report['modeled_speedup']}x",
        f"- Actions: {', '.join(report['actions'])}",
        "",
        "| Edge | Stage | Transform | Bytes | Baseline us | arVM us | Resource |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for edge in report["edges"]:
        lines.append(
            "| {id} | {stage} | {transform} | {bytes} | {baseline_us} | {arvm_us} | {resource} |".format(
                **edge
            )
        )
    lines.append("")
    lines.append(report["note"])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Run the arVM JIT scheduler over an Agentic RAG semantic movement graph."
    )
    parser.add_argument("--backend", type=pathlib.Path, default=DEFAULT_BACKEND)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=pathlib.Path)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--tool-calls", type=int)
    parser.add_argument("--decode-rounds", type=int)
    parser.add_argument("--cxl-queue-depth", type=int)
    parser.add_argument("--row-dataflow-ready", choices=["true", "false"], default=None)
    args = parser.parse_args()

    if not args.backend.exists():
        print(f"missing backend spec: {args.backend}", file=sys.stderr)
        return 2

    spec = json.loads(args.backend.read_text(encoding="utf-8"))
    signals = infer_signals(spec)
    if args.top_k is not None:
        signals["retrieval_top_k"] = args.top_k
        signals["document_cache_pressure"] = round(min(1.0, args.top_k / 16.0), 3)
    if args.tool_calls is not None:
        signals["tool_call_count"] = args.tool_calls
    if args.decode_rounds is not None:
        signals["decode_rounds"] = args.decode_rounds
    if args.cxl_queue_depth is not None:
        signals["cxl_queue_depth"] = args.cxl_queue_depth
    if args.row_dataflow_ready is not None:
        signals["row_dataflow_backend_ready"] = args.row_dataflow_ready == "true"

    report = schedule(spec, signals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.markdown, report)

    print(
        "baseline_us={baseline_us} arvm_us={arvm_us} modeled_speedup={modeled_speedup}".format(
            **report
        )
    )
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
