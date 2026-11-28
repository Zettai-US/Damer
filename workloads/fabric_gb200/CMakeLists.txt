cmake_minimum_required(VERSION 3.24)
# Hardware replication of the functional NIC campaigns. Independent of CXLMemSim,
# LLVM, and CIRCT so that it can be built on a GB200 node from this directory.
project(DamerFabricGB200 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

# The same kernel source serves the tier executor and the host reference library.
add_library(cxl_nic_kernels SHARED native/nic_compute.cpp)
target_include_directories(cxl_nic_kernels PUBLIC native)
target_link_libraries(cxl_nic_kernels PUBLIC ZLIB::ZLIB Threads::Threads)

add_executable(tier_server native/tier_server.cpp native/nic_compute.cpp)
target_include_directories(tier_server PRIVATE native)
target_link_libraries(tier_server PRIVATE ZLIB::ZLIB Threads::Threads)

add_executable(tier_probe native/tier_probe.cpp)

add_executable(test_nic_compute native/test_nic_compute.cpp native/nic_compute.cpp)
target_include_directories(test_nic_compute PRIVATE native)
target_link_libraries(test_nic_compute PRIVATE ZLIB::ZLIB Threads::Threads)
enable_testing()
add_test(NAME nic_compute COMMAND test_nic_compute)

# B200 is compute capability 10.0; pass -DCMAKE_CUDA_ARCHITECTURES for other GPUs.
option(DAMER_GPU "Build the CUDA consumer endpoint" ON)
if(DAMER_GPU)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 100)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  # Let the selected compiler supply its runtime rather than an older system libcudart.
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  add_library(damer_gpu_consumer SHARED native/gpu_consumer.cu)
endif()
