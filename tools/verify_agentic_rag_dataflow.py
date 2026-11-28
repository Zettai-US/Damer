#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[1]
OPT = ROOT / "build" / "tools" / "cxl-data-movement-opt" / "cxl-data-movement-opt"
OUT_DIR = ROOT / "workloads" / "agentic_rag" / "generated"
DATAFLOW_DIR = pathlib.Path("/root/Concordia/fpga/qwen35_iq1s_fused_batch")
DATAFLOW_BUILD = DATAFLOW_DIR / "build_row_dataflow.sh"
DATAFLOW_VERIFY = DATAFLOW_DIR / "verify_row_pipeline.tcl"
DATAFLOW_SOURCE = DATAFLOW_DIR / "qwen35_iq1s_fused_batch.cpp"
FLIT_BYTES = 64


STAGES = [
    {
        "name": "query_embedding",
        "op": "embed_query",
        "backend": "arvm.embedding",
        "request_flits": 1,
        "response_flits": 1,
        "cxl_reads": 1,
        "cxl_writes": 0,
        "external_calls": 0,
        "dataflow_actor": "embedding_actor",
    },
    {
        "name": "retrieval_index_probe",
        "op": "vector_search",
        "backend": "arvm.vector_index",
        "request_flits": 2,
        "response_flits": 4,
        "cxl_reads": 4,
        "cxl_writes": 0,
        "external_calls": 0,
        "dataflow_actor": "retrieval_probe_actor",
    },
    {
        "name": "document_fetch",
        "op": "fetch_passages",
        "backend": "arvm.document_cache",
        "request_flits": 1,
        "response_flits": 6,
        "cxl_reads": 6,
        "cxl_writes": 0,
        "external_calls": 0,
        "dataflow_actor": "passage_fetch_actor",
    },
    {
        "name": "rerank",
        "op": "cross_encoder_rerank",
        "backend": "systolic_array_16x16",
        "request_flits": 1,
        "response_flits": 1,
        "cxl_reads": 1,
        "cxl_writes": 0,
        "external_calls": 0,
        "dataflow_actor": "rerank_tensor_actor",
    },
    {
        "name": "context_pack",
        "op": "pack_context_window",
        "backend": "arvm.context_packer",
        "request_flits": 2,
        "response_flits": 1,
        "cxl_reads": 0,
        "cxl_writes": 2,
        "external_calls": 0,
        "dataflow_actor": "context_pack_actor",
    },
    {
        "name": "planner_decode",
        "op": "plan_next_action",
        "backend": "concordia_row_dataflow_qwen35",
        "request_flits": 1,
        "response_flits": 2,
        "cxl_reads": 1,
        "cxl_writes": 1,
        "external_calls": 0,
        "dataflow_actor": "qwen35_gate_up_down_actor",
    },
    {
        "name": "tool_dispatch",
        "op": "invoke_tool",
        "backend": "arvm.dispatch",
        "request_flits": 1,
        "response_flits": 1,
        "cxl_reads": 0,
        "cxl_writes": 0,
        "external_calls": 1,
        "dataflow_actor": "arvm_call_actor",
    },
    {
        "name": "tool_result_ingest",
        "op": "ingest_tool_result",
        "backend": "arvm.result_adapter",
        "request_flits": 1,
        "response_flits": 2,
        "cxl_reads": 1,
        "cxl_writes": 1,
        "external_calls": 0,
        "dataflow_actor": "tool_result_actor",
    },
    {
        "name": "answer_synthesis",
        "op": "synthesize_answer",
        "backend": "concordia_row_dataflow_qwen35",
        "request_flits": 1,
        "response_flits": 2,
        "cxl_reads": 1,
        "cxl_writes": 1,
        "external_calls": 0,
        "dataflow_actor": "qwen35_decode_actor",
    },
]


def ident(value):
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    if not value:
        return "item"
    if value[0].isdigit():
        return "v_" + value
    return value


def mlir_string(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def file_sha256(path):
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_totals(stages):
    requests = sum(stage["request_flits"] for stage in stages)
    responses = sum(stage["response_flits"] for stage in stages)
    cxl_transactions = sum(
        stage["cxl_reads"] + stage["cxl_writes"] + stage["external_calls"]
        for stage in stages
    )
    return {
        "stages": len(stages),
        "request_flits": requests,
        "response_flits": responses,
        "software_static_bytes": (requests + responses) * FLIT_BYTES,
        "cxl_transactions": cxl_transactions,
        "hardware_boundaries": 4 + 2 * cxl_transactions,
    }


def semantic_movement_graph(stages):
    nodes = [
        {"id": "host", "kind": "host_memory"},
        {"id": "cxl_memory", "kind": "cxl_memory_pool"},
        {"id": "arvm_runtime", "kind": "agent_runtime"},
        {"id": "tool_gateway", "kind": "external_tool_gateway"},
        {"id": "qwen_row_dataflow", "kind": "concordia_row_dataflow_backend"},
    ]
    seen = {node["id"] for node in nodes}
    for stage in stages:
        backend = ident(stage["backend"])
        if backend not in seen:
            nodes.append({"id": backend, "kind": "backend"})
            seen.add(backend)

    edges = []
    edge_id = 0
    for stage in stages:
        backend = ident(stage["backend"])
        alias_set = f"agentic_rag.{stage['name']}"
        read_bytes = stage["cxl_reads"] * FLIT_BYTES
        write_bytes = stage["cxl_writes"] * FLIT_BYTES
        call_bytes = stage["external_calls"] * FLIT_BYTES
        total_rw = read_bytes + write_bytes
        read_write_ratio = (
            "read-only"
            if write_bytes == 0
            else f"{read_bytes}:{write_bytes}"
        )

        if read_bytes:
            edges.append(
                {
                    "id": f"e{edge_id}",
                    "stage": stage["name"],
                    "source": "cxl_memory",
                    "destination": backend,
                    "bytes": read_bytes,
                    "stride": FLIT_BYTES,
                    "reuse_distance": "agent-loop",
                    "read_write_ratio": read_write_ratio,
                    "ordering": "epoch-bounded",
                    "alias_set": alias_set,
                    "ownership": "cxl_memory->arvm",
                    "transform": "Move",
                }
            )
            edge_id += 1

        if write_bytes:
            edges.append(
                {
                    "id": f"e{edge_id}",
                    "stage": stage["name"],
                    "source": backend,
                    "destination": "cxl_memory",
                    "bytes": write_bytes,
                    "stride": FLIT_BYTES,
                    "reuse_distance": "next-agent-step",
                    "read_write_ratio": read_write_ratio,
                    "ordering": "exactly-once-completion",
                    "alias_set": alias_set,
                    "ownership": "arvm->cxl_memory",
                    "transform": "Persist" if total_rw else "Move",
                }
            )
            edge_id += 1

        if call_bytes:
            edges.append(
                {
                    "id": f"e{edge_id}",
                    "stage": stage["name"],
                    "source": backend,
                    "destination": "tool_gateway",
                    "bytes": call_bytes,
                    "stride": FLIT_BYTES,
                    "reuse_distance": "non-reusable",
                    "read_write_ratio": "call-response",
                    "ordering": "exactly-once-completion",
                    "alias_set": alias_set,
                    "ownership": "arvm",
                    "transform": "Call",
                }
            )
            edge_id += 1

    return {
        "schema": "semantic-movement-graph-v1",
        "base": "fabric_ext-style-cross-device-policy",
        "nodes": nodes,
        "edges": edges,
    }


def jit_schedule_policy():
    return {
        "schema": "arvm-jit-schedule-policy-v1",
        "signals": [
            "retrieval_top_k",
            "document_cache_pressure",
            "tool_call_count",
            "decode_rounds",
            "cxl_queue_depth",
            "row_dataflow_backend_ready",
        ],
        "actions": [
            "prefetch_passages_to_cxl",
            "defer_or_batch_tool_calls",
            "pack_context_before_decode",
            "route_decode_to_concordia_row_dataflow",
            "solidify_repeated_tool_templates",
            "fallback_to_host_when_backend_unavailable",
        ],
        "consistency": {
            "telemetry": "eventual",
            "schedule_hints": "bounded-staleness-epoch",
            "context_ownership": "epoch-atomic-handoff",
            "tool_commands": "exactly-once-completion",
        },
    }


def backend_spec(stages):
    totals = stage_totals(stages)
    return {
        "schema": "damer-agentic-rag-backend-v1",
        "name": "agentic_rag_arvm",
        "kind": "arVM-dataflow-backend",
        "abi": {
            "flit_bits": 512,
            "flit_bytes": FLIT_BYTES,
            "command_path": "host->cxl->device",
            "completion_path": "device->cxl->host",
            "software_memory_space": "cxl",
        },
        "dataflow_compiler": {
            "name": "concordia-row-dataflow",
            "source_dir": str(DATAFLOW_DIR),
            "build_script": str(DATAFLOW_BUILD),
            "rtl_cosim_tcl": str(DATAFLOW_VERIFY),
            "production_source": str(DATAFLOW_SOURCE),
            "source_sha256": file_sha256(DATAFLOW_SOURCE),
            "compile_only_env": {
                "QWEN35_IQ1S_COMPILE_ONLY": "1",
                "QWEN35_IQ1S_ROW_DATAFLOW": "1",
            },
        },
        "semantic_movement_graph": semantic_movement_graph(stages),
        "jit_schedule_policy": jit_schedule_policy(),
        "expected": totals,
        "stages": stages,
    }


def emit_software_mlir(stages):
    totals = stage_totals(stages)
    request_count = max(1, totals["request_flits"])
    response_count = max(1, totals["response_flits"])
    lines = [
        "module attributes {",
        '  agentic.schema = "damer-agentic-rag-backend-v1",',
        '  agentic.backend = "agentic_rag_arvm",',
        '  agentic.backend_kind = "arVM-dataflow-backend",',
        f"  agentic.stages = {totals['stages']} : i64,",
        f"  agentic.request_flits = {totals['request_flits']} : i64,",
        f"  agentic.response_flits = {totals['response_flits']} : i64,",
        f"  agentic.expected_static_bytes = {totals['software_static_bytes']} : i64",
        "} {",
        "  func.func @agentic_rag_arvm_software(",
        f"      %cmd: memref<{request_count}xvector<8xi64>, \"cxl\">,",
        f"      %rsp: memref<{response_count}xvector<8xi64>, \"cxl\">,",
        f"      %host_shadow: memref<{response_count}xvector<8xi64>>) {{",
        "    %zero = arith.constant dense<0> : vector<8xi64>",
    ]

    request_index = 0
    response_index = 0
    for stage in stages:
        for _ in range(stage["request_flits"]):
            lines.append(f"    %req{request_index} = arith.constant {request_index} : index")
            lines.append(
                "    memref.store %zero, %cmd[%req{idx}] "
                '{{agentic.stage = "{stage}", agentic.op = "{op}", '
                'agentic.backend = "{backend}", agentic.direction = "request"}} '
                ': memref<{count}xvector<8xi64>, "cxl">'.format(
                    idx=request_index,
                    stage=mlir_string(stage["name"]),
                    op=mlir_string(stage["op"]),
                    backend=mlir_string(stage["backend"]),
                    count=request_count,
                )
            )
            request_index += 1

        for _ in range(stage["response_flits"]):
            lines.append(f"    %rsp{response_index} = arith.constant {response_index} : index")
            lines.append(
                "    %r{idx} = memref.load %rsp[%rsp{idx}] "
                '{{agentic.stage = "{stage}", agentic.op = "{op}", '
                'agentic.backend = "{backend}", agentic.direction = "response"}} '
                ': memref<{count}xvector<8xi64>, "cxl">'.format(
                    idx=response_index,
                    stage=mlir_string(stage["name"]),
                    op=mlir_string(stage["op"]),
                    backend=mlir_string(stage["backend"]),
                    count=response_count,
                )
            )
            lines.append(
                f"    memref.store %r{response_index}, %host_shadow[%rsp{response_index}] "
                f": memref<{response_count}xvector<8xi64>>"
            )
            response_index += 1

    lines.extend(["    return", "  }", "}", ""])
    return "\n".join(lines)


def wire_attrs(stage, role, phase, direction, bytes_value=FLIT_BYTES):
    attrs = [
        f'cxl.hw.role = "{role}"',
        f'agentic.stage = "{mlir_string(stage["name"])}"',
        f'agentic.op = "{mlir_string(stage["op"])}"',
        f'agentic.backend = "{mlir_string(stage["backend"])}"',
        f'agentic.dataflow_actor = "{mlir_string(stage["dataflow_actor"])}"',
        f'agentic.phase = "{mlir_string(phase)}"',
        f'agentic.direction = "{direction}"',
        f"agentic.bytes = {bytes_value} : i64",
    ]
    return ", ".join(attrs)


def emit_hardware_mlir(stages):
    totals = stage_totals(stages)
    lines = [
        "module attributes {",
        '  agentic.schema = "damer-agentic-rag-backend-v1",',
        '  agentic.backend = "agentic_rag_arvm",',
        '  agentic.backend_kind = "arVM-dataflow-backend",',
        '  agentic.dataflow_compiler = "concordia-row-dataflow",',
        f"  agentic.stages = {totals['stages']} : i64,",
        f"  agentic.cxl_transactions = {totals['cxl_transactions']} : i64,",
        f"  agentic.expected_boundaries = {totals['hardware_boundaries']} : i64",
        "} {",
        "  hw.module @agentic_rag_arvm_dataflow(",
        "      in %host_dispatch: i512,",
        "      out host_completion: i512,",
        "      out cxl_observed: i512,",
        "      out device_trace: i512)",
        "      attributes {",
        '        cxl.hw.input_roles = ["host"],',
        '        cxl.hw.output_roles = ["host", "cxl", "device"]',
        "      } {",
        '    %dispatch_cxl = hw.wire %host_dispatch {cxl.hw.role = "cxl", agentic.phase = "dispatch_request"} : i512',
        '    %cursor0 = hw.wire %dispatch_cxl {cxl.hw.role = "device", agentic.phase = "dispatch_decode"} : i512',
    ]

    cursor = "%cursor0"
    last_cxl = "%dispatch_cxl"
    value_index = 1
    for stage in stages:
        for read_index in range(stage["cxl_reads"]):
            cxl_value = f"%e{value_index}"
            value_index += 1
            lines.append(
                f"    {cxl_value} = hw.wire {cursor} "
                f"{{{wire_attrs(stage, 'cxl', f'cxl_load_request_{read_index}', 'load')}}} : i512"
            )
            last_cxl = cxl_value
            device_value = f"%e{value_index}"
            value_index += 1
            lines.append(
                f"    {device_value} = hw.wire {cxl_value} "
                f"{{{wire_attrs(stage, 'device', f'cxl_load_response_{read_index}', 'load')}}} : i512"
            )
            cursor = device_value

        compute_value = f"%e{value_index}"
        value_index += 1
        lines.append(
            f"    {compute_value} = hw.wire {cursor} "
            f"{{{wire_attrs(stage, 'device', 'dataflow_actor', 'compute', 0)}}} : i512"
        )
        cursor = compute_value

        for write_index in range(stage["cxl_writes"]):
            cxl_value = f"%e{value_index}"
            value_index += 1
            lines.append(
                f"    {cxl_value} = hw.wire {cursor} "
                f"{{{wire_attrs(stage, 'cxl', f'cxl_store_request_{write_index}', 'store')}}} : i512"
            )
            last_cxl = cxl_value
            device_value = f"%e{value_index}"
            value_index += 1
            lines.append(
                f"    {device_value} = hw.wire {cxl_value} "
                f"{{{wire_attrs(stage, 'device', f'cxl_store_ack_{write_index}', 'store')}}} : i512"
            )
            cursor = device_value

        for call_index in range(stage["external_calls"]):
            cxl_value = f"%e{value_index}"
            value_index += 1
            lines.append(
                f"    {cxl_value} = hw.wire {cursor} "
                f"{{{wire_attrs(stage, 'cxl', f'arvm_call_request_{call_index}', 'call')}}} : i512"
            )
            last_cxl = cxl_value
            device_value = f"%e{value_index}"
            value_index += 1
            lines.append(
                f"    {device_value} = hw.wire {cxl_value} "
                f"{{{wire_attrs(stage, 'device', f'arvm_call_response_{call_index}', 'call')}}} : i512"
            )
            cursor = device_value

    lines.extend(
        [
            '    %complete_cxl = hw.wire '
            + cursor
            + ' {cxl.hw.role = "cxl", agentic.phase = "completion_encode"} : i512',
            '    %complete_host = hw.wire %complete_cxl {cxl.hw.role = "host", agentic.phase = "completion_response"} : i512',
            f"    hw.output %complete_host, {last_cxl}, {cursor} : i512, i512, i512",
            "  }",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def write_artifacts(out_dir, stages):
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = backend_spec(stages)
    paths = {
        "backend": out_dir / "agentic_rag_arvm_backend.json",
        "software_mlir": out_dir / "agentic_rag_arvm_software.mlir",
        "hardware_mlir": out_dir / "agentic_rag_arvm.circt-trace.mlir",
    }
    paths["backend"].write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    paths["software_mlir"].write_text(emit_software_mlir(stages), encoding="utf-8")
    paths["hardware_mlir"].write_text(emit_hardware_mlir(stages), encoding="utf-8")
    return paths, spec


def run(cmd, cwd=ROOT, env=None):
    proc = subprocess.run(
        [str(arg) for arg in cmd],
        cwd=str(cwd),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    return proc


def parse_summary(output, attr_name):
    match = re.search(re.escape(attr_name) + r" = \{([^}]*)\}", output)
    if not match:
        return {}
    return {
        key: int(value)
        for key, value in re.findall(r"([a-zA-Z_]+) = ([0-9]+) : i64", match.group(1))
    }


def run_passes(opt, software_mlir, hardware_mlir):
    results = {}
    sw = run([opt, "--cxl-sw-data-movement", software_mlir])
    results["software"] = {
        "command": [str(opt), "--cxl-sw-data-movement", str(software_mlir)],
        "returncode": sw.returncode,
        "summary": parse_summary(sw.stdout, "cxl.sw_data_movement_summary"),
        "stderr": sw.stderr,
    }
    hw = run([opt, "--cxl-hw-data-movement", hardware_mlir])
    results["hardware"] = {
        "command": [str(opt), "--cxl-hw-data-movement", str(hardware_mlir)],
        "returncode": hw.returncode,
        "summary": parse_summary(hw.stdout, "cxl.hw_data_movement_summary"),
        "stderr": hw.stderr,
    }
    return results


def evaluate_passes(pass_results, expected):
    sw_summary = pass_results.get("software", {}).get("summary", {})
    hw_summary = pass_results.get("hardware", {}).get("summary", {})
    checks = {
        "software_pass_ran": pass_results.get("software", {}).get("returncode") == 0,
        "hardware_pass_ran": pass_results.get("hardware", {}).get("returncode") == 0,
        "software_loads_match": sw_summary.get("loads") == expected["response_flits"],
        "software_stores_match": sw_summary.get("stores") == expected["request_flits"],
        "software_bytes_match": sw_summary.get("static_bytes")
        == expected["software_static_bytes"],
        "hardware_boundaries_match": hw_summary.get("boundaries")
        == expected["hardware_boundaries"],
    }
    checks["passed"] = all(checks.values())
    return checks


def dataflow_prereqs(build_dir):
    settings = pathlib.Path("/opt/Xilinx/Vitis/2023.1/settings64.sh")
    xrt = pathlib.Path("/opt/xilinx/xrt/setup.sh")
    platform = pathlib.Path(
        os.environ.get(
            "AU250_PLATFORM_XPFM",
            "/opt/xilinx/platforms/xilinx_u250_gen3x16_xdma_4_1_202210_1/"
            "xilinx_u250_gen3x16_xdma_4_1_202210_1.xpfm",
        )
    )
    return {
        "build_dir": str(build_dir),
        "build_script_exists": DATAFLOW_BUILD.exists(),
        "verify_tcl_exists": DATAFLOW_VERIFY.exists(),
        "source_exists": DATAFLOW_SOURCE.exists(),
        "vitis_settings_exists": settings.exists(),
        "xrt_setup_exists": xrt.exists(),
        "platform_exists": platform.exists(),
        "platform": str(platform),
    }


def run_dataflow_compile(build_dir, link_mhz, jobs):
    env = os.environ.copy()
    env.update(
        {
            "QWEN35_IQ1S_COMPILE_ONLY": "1",
            "QWEN35_IQ1S_FB_BUILD_DIR": str(build_dir),
            "QWEN35_IQ1S_LINK_MHZ": str(link_mhz),
            "QWEN35_IQ1S_BUILD_JOBS": str(jobs),
        }
    )
    started = time.time()
    proc = run(["bash", DATAFLOW_BUILD], cwd=DATAFLOW_DIR, env=env)
    return {
        "command": ["bash", str(DATAFLOW_BUILD)],
        "env": {
            "QWEN35_IQ1S_COMPILE_ONLY": env["QWEN35_IQ1S_COMPILE_ONLY"],
            "QWEN35_IQ1S_FB_BUILD_DIR": env["QWEN35_IQ1S_FB_BUILD_DIR"],
            "QWEN35_IQ1S_LINK_MHZ": env["QWEN35_IQ1S_LINK_MHZ"],
            "QWEN35_IQ1S_BUILD_JOBS": env["QWEN35_IQ1S_BUILD_JOBS"],
        },
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - started, 3),
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-40:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-40:]),
    }


def emit_markdown(report, paths):
    expected = report["expected"]
    checks = report["checks"]
    sw = report["passes"].get("software", {}).get("summary", {})
    hw = report["passes"].get("hardware", {}).get("summary", {})

    print("# Agentic RAG Dataflow Verification")
    print()
    print(f"- Backend: `{report['backend']}`")
    print(f"- Result: {'passed' if checks.get('passed') else 'failed'}")
    print(f"- Backend spec: `{paths['backend']}`")
    print(f"- Software MLIR: `{paths['software_mlir']}`")
    print(f"- Hardware MLIR: `{paths['hardware_mlir']}`")
    print()
    print("| Domain | Loads | Stores | Static bytes | Boundaries | Expected check |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    print(
        "| software | {loads} | {stores} | {bytes} | - | {status} |".format(
            loads=sw.get("loads", 0),
            stores=sw.get("stores", 0),
            bytes=sw.get("static_bytes", 0),
            status="ok"
            if checks.get("software_loads_match")
            and checks.get("software_stores_match")
            and checks.get("software_bytes_match")
            else "mismatch",
        )
    )
    print(
        "| hardware | - | - | {bytes} | {boundaries} | {status} |".format(
            bytes=hw.get("static_bytes", 0),
            boundaries=hw.get("boundaries", 0),
            status="ok" if checks.get("hardware_boundaries_match") else "mismatch",
        )
    )
    print()
    print(
        "Expected software traffic: {stores} request FLIT stores, {loads} response FLIT loads, {bytes} bytes.".format(
            stores=expected["request_flits"],
            loads=expected["response_flits"],
            bytes=expected["software_static_bytes"],
        )
    )
    print(
        "Expected hardware traffic: {transactions} CXL/arVM transactions and {boundaries} host/CXL/device boundaries.".format(
            transactions=expected["cxl_transactions"],
            boundaries=expected["hardware_boundaries"],
        )
    )
    compiler = report["dataflow_compiler"]
    print()
    print(
        "Concordia row-dataflow compiler: {status}; build script `{script}`.".format(
            status=compiler["status"],
            script=compiler["build_script"],
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate and verify an arVM Agentic RAG backend through Damer's CXL data movement passes."
    )
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--opt", type=pathlib.Path, default=OPT)
    parser.add_argument("--json", action="store_true", help="Print JSON report.")
    parser.add_argument(
        "--run-dataflow-compiler",
        action="store_true",
        help="Also run Concordia build_row_dataflow.sh in compile-only mode.",
    )
    parser.add_argument(
        "--dataflow-build-dir",
        type=pathlib.Path,
        default=None,
        help="Fresh build snapshot directory for --run-dataflow-compiler.",
    )
    parser.add_argument("--link-mhz", type=int, default=250)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    paths, spec = write_artifacts(args.out_dir, STAGES)
    expected = spec["expected"]

    pass_results = {
        "software": {
            "returncode": None,
            "summary": {},
            "stderr": "skipped: cxl-data-movement-opt is not executable",
        },
        "hardware": {
            "returncode": None,
            "summary": {},
            "stderr": "skipped: cxl-data-movement-opt is not executable",
        },
    }
    if args.opt.exists() and os.access(args.opt, os.X_OK):
        pass_results = run_passes(args.opt, paths["software_mlir"], paths["hardware_mlir"])

    build_dir = args.dataflow_build_dir
    if build_dir is None:
        if args.run_dataflow_compiler:
            build_dir = pathlib.Path(f"/tmp/damer-agentic-rag-row-dataflow-{os.getpid()}")
        else:
            build_dir = pathlib.Path("/tmp/damer-agentic-rag-row-dataflow")
    prereqs = dataflow_prereqs(build_dir)
    compiler = {
        "status": "not-run",
        "build_script": str(DATAFLOW_BUILD),
        "rtl_cosim_tcl": str(DATAFLOW_VERIFY),
        "prerequisites": prereqs,
    }
    if args.run_dataflow_compiler:
        compiler["status"] = "ran"
        compiler["compile_only_result"] = run_dataflow_compile(
            build_dir, args.link_mhz, args.jobs
        )
        if compiler["compile_only_result"]["returncode"] != 0:
            compiler["status"] = "failed"
    elif all(
        prereqs[key]
        for key in [
            "build_script_exists",
            "verify_tcl_exists",
            "source_exists",
            "vitis_settings_exists",
            "xrt_setup_exists",
            "platform_exists",
        ]
    ):
        compiler["status"] = "available"

    report = {
        "schema": "agentic-rag-dataflow-verification-v1",
        "backend": spec["name"],
        "artifacts": {key: str(value) for key, value in paths.items()},
        "expected": expected,
        "passes": pass_results,
        "checks": evaluate_passes(pass_results, expected),
        "dataflow_compiler": compiler,
    }
    report_path = args.out_dir / "agentic_rag_dataflow_verify.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    paths["report"] = report_path

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        emit_markdown(report, paths)

    return 0 if report["checks"].get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
