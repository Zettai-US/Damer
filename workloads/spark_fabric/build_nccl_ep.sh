#!/usr/bin/env bash
set -euo pipefail
output=${OUTPUT_DIR:-/out}
mkdir -p "$output"
python3 workloads/spark_fabric/prepare_nccl.py
source_dir="$PWD/build/spark-fabric/_deps/nccl-src"
build_dir="$PWD/build/spark-fabric/nccl"
cp "$source_dir/.damer-source.json" "$output/nccl-source.json"
export CUDA_HOME=/usr/local/cuda
gencode='-gencode=arch=compute_121,code=sm_121'
make -C "$source_dir" -j4 src.build BUILDDIR="$build_dir" CUDA_HOME="$CUDA_HOME" NVCC_GENCODE="$gencode" > "$output/nccl-build.log" 2>&1
mpi_home=$(mpicxx --showme:incdirs | python3 -c 'import pathlib,sys;print(pathlib.Path(sys.stdin.read().split()[0]).parent)')
make -C "$source_dir/contrib/nccl_ep" -j4 lib ep_test MPI=1 MPI_HOME="$mpi_home" \
  BUILDDIR="$build_dir" CUDA_HOME="$CUDA_HOME" NVCC_GENCODE="$gencode" \
  LDFLAGS="-L$CUDA_HOME/lib64/stubs" > "$output/nccl-ep-build.log" 2>&1
sha256sum "$build_dir/lib/libnccl.so" "$build_dir/lib/libnccl_ep.so" "$build_dir/test/nccl_ep/ep_test" > "$output/nccl-artifacts.sha256"
