# Switch command backpressure, 2026-12-01

Boundary: command acceptance and field stability of the generated SystemVerilog
Hardware-JIT modules under a ready/valid interface. Every count below is read
from an Icarus Verilog run in this directory; the Verilator run exercises the
same nine base command generators.

## What generated the modules

`tools/run_switch_protocol_check.py` compiles all 86 single-edge events from the
14 workload specifications in `examples/` with the repository compiler, emits one
SystemVerilog module per event, and adds two further inputs:

- a two-write fetch/eviction switchlet (`fetch_evict_two_write`) that emits one
  command per edge from one event, and
- a retry switchlet with TTL zero (`rejected_retry_zero_ttl`), which the verifier
  rejects.

That is 87 modules and 88 edges. The retry module has `policy_ok = 0` and must
emit no command.

## What was driven

Each module is reset, then receives four event offers. For every command of an
offer, `cmd_ready` is held low for 0, 1, 3, or 8 cycles and then raised for the
handshake. The testbench compares all 16 command fields on every stalled cycle
and at acceptance, and fails if a command remains valid after acceptance or if
the rejected module presents one.

## Measured

- Modules: 87 (86 event modules, one two-write module, one rejected module).
- Edges: 88.
- Expected and observed handshakes: 352 (88 edges x 4 offers).
- Expected and observed stalled samples: 1,056 (88 edges x (0+1+3+8)).
- Field mismatches: 0 across 16 fields.
- Commands from the rejected module: 0.
- Build failures: 0.

`protocol-check.json` lists per-module handshakes, stalled samples and errors.

## Verilator base generators

`verilator-base.log` and `verilator-base/cxl_switch_hwjit_sim_report.json`
record a Verilator 5.032 build and run of the nine base command generators from
`examples/qwen27b/qwen27b_workload.json`; all nine report `ok=true`, one command
each, with transform masks 1 through 128. The generated SystemVerilog, harness
and manifest for each module are under `verilator-base/artifacts/`; the compiled
Verilator objects were removed after the run and are reproduced by the command
below.

## Reproduce

```sh
python3 tools/run_switch_protocol_check.py --output-dir out/rtl-backpressure
python3 tools/run_cxl_switch_hwjit_sim.py examples/qwen27b/qwen27b_workload.json \
  --out-dir out/verilator-base --clean --max-rdma-ops 128
```

Icarus Verilog 12.0 and Verilator 5.032 were used. `files.sha256.json` pins
every archived file except itself.