FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git python3 python3-numpy python3-matplotlib \
    iproute2 rdma-core libibverbs-dev ibverbs-utils librdmacm-dev perftest stress-ng \
    ca-certificates curl gpg && \
    curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/3bf863cc.pub \
      | gpg --dearmor -o /usr/share/keyrings/nvidia-cuda.gpg && \
    echo 'deb [signed-by=/usr/share/keyrings/nvidia-cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/ /' \
      > /etc/apt/sources.list.d/nvidia-cuda.list && \
    apt-get update && apt-get install -y --no-install-recommends \
      libnccl2=2.28.9-1+cuda13.0 libnccl-dev=2.28.9-1+cuda13.0 libcublas-dev-13-0 && \
    rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda-13.0/lib64
WORKDIR /repo
