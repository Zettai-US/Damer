#!/usr/bin/env bash
# What can be established about a GB200 node without one:
#   1. the tier executor builds for aarch64 and passes its tests under qemu-user;
#   2. the CUDA consumer builds for B200 (compute capability 10.0).
# Neither step measures anything. Timing and CUDA behaviour on Grace/B200 are untested.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
prefix=${AARCH64_PREFIX:?set AARCH64_PREFIX, e.g. /opt/toolchain/bin/aarch64-linux-gnu-}
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
cmake=${CMAKE:-/usr/bin/cmake}
out=${1:?usage: check_gb200_readiness.sh OUTPUT_DIRECTORY}
arm=$root/build/fabric-gb200-aarch64
b200=$root/build/fabric-gb200-sm100
host=$root/build/fabric-gb200-host
zlib_version=1.3.1
zlib_sha256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23
mkdir -p "$out" "$arm/zlib"
sysroot=$("${prefix}g++" -print-sysroot)

# The cross toolchain ships no zlib; build the pinned upstream release statically.
if [ ! -f "$arm/zlib/install/lib/libz.a" ]; then
  tarball=$arm/zlib/zlib-$zlib_version.tar.gz
  curl -sSfL -o "$tarball" "https://github.com/madler/zlib/releases/download/v$zlib_version/zlib-$zlib_version.tar.gz"
  echo "$zlib_sha256  $tarball" | sha256sum -c - >/dev/null
  tar xzf "$tarball" -C "$arm/zlib"
  (cd "$arm/zlib/zlib-$zlib_version" && CC="${prefix}gcc" CFLAGS="-O2 -fPIC" \
     ./configure --static --prefix="$arm/zlib/install" >/dev/null && make -j4 install >/dev/null)
fi

"$cmake" -S "$here" -B "$arm" -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER="${prefix}g++" -DZLIB_ROOT="$arm/zlib/install" -DZLIB_USE_STATIC_LIBS=ON \
  -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=NEVER \
  -DDAMER_GPU=OFF >"$out/aarch64-configure.log"
"$cmake" --build "$arm" -j4 >"$out/aarch64-build.log" 2>&1
file "$arm/tier_server" "$arm/tier_probe" "$arm/libcxl_nic_kernels.so" >"$out/aarch64-binaries.txt"
grep -q 'ARM aarch64' "$out/aarch64-binaries.txt"
qemu-aarch64 -L "$sysroot" "$arm/test_nic_compute" >"$out/aarch64-native-test.log"

# An x86 client and x86 reference kernels check the aarch64 server's bytes over the wire.
"$cmake" -S "$here" -B "$host" -DDAMER_GPU=OFF >/dev/null
"$cmake" --build "$host" -j4 >/dev/null
FABRIC_BUILD=$arm FABRIC_TIER_LAUNCHER="qemu-aarch64 -L $sysroot" FABRIC_TIER_NODES=-1 \
  FABRIC_KERNEL_LIBRARY=$host/libcxl_nic_kernels.so \
  python3 "$here/test_hw.py" -k TierProtocol >"$out/aarch64-protocol-tests.log" 2>&1

"$cmake" -S "$here" -B "$b200" -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES=100 \
  >"$out/sm100-configure.log"
# Always recompile so that the log records the device architecture actually requested.
"$cmake" --build "$b200" -j4 --target damer_gpu_consumer --clean-first --verbose >"$out/sm100-build.log" 2>&1
grep -q 'compute_100' "$out/sm100-build.log"

python3 - "$out" "$("${prefix}g++" --version | head -1)" "$(qemu-aarch64 --version | head -1)" \
  "$("$nvcc" --version | grep release)" <<'PY'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
tests = (out / 'aarch64-protocol-tests.log').read_text()
ran = re.search(r'Ran (\d+) tests', tests)
report = {
    'aarch64_cross_build': 'pass',
    'aarch64_native_test_under_qemu_user': (out / 'aarch64-native-test.log').read_text().strip(),
    'aarch64_server_protocol_tests_under_qemu_user': {
        'ran': int(ran[1]), 'ok': bool(re.search(r'^OK', tests, re.M)),
        'client_and_reference_kernels': 'x86-64'},
    'b200_device_code_build': 'pass (compute capability 10.0)',
    'toolchains': {'aarch64': sys.argv[2], 'qemu': sys.argv[3], 'nvcc': sys.argv[4]},
    'not_established': [
        'No instruction ran on a Grace CPU or a B200 GPU',
        'No timing: qemu-user is a functional emulator',
        'NUMA binding and placement reporting are not exercised under qemu-user',
        'The B200 device image was compiled, not executed',
        'The aarch64 CUDA consumer was not built; this toolchain has no aarch64 CUDA'],
}
assert report['aarch64_server_protocol_tests_under_qemu_user']['ok']
(out / 'readiness.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
PY
