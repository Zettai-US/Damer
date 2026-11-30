#pragma once
#include "moe.cuh"
#include <cublas_v2.h>
#define BL(x) do {auto status_=(x);if(status_!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(#x)+": cuBLAS status "+std::to_string(int(status_)));}while(0)
namespace moe {
__global__ void gather_gemm(View v,bool grouped,int forced,int count) {
  int e=grouped?blockIdx.z:forced<0?v.state->current:forced;
  int slot=grouped?e:0,b=v.layout.batch;
  if(threadIdx.x==0&&blockIdx.x==0&&!grouped) {
    uint64_t per=uint64_t(H)*I;
    v.pointers[0]=v.weights+uint64_t(e)*3*per;
    v.pointers[1]=v.weights+(uint64_t(e)*3+1)*per;
    v.pointers[2]=v.weights+(uint64_t(e)*3+2)*per;
    v.pointers[3]=v.compact;v.pointers[4]=v.gates;v.pointers[5]=v.ups;
    v.pointers[6]=v.activated;v.pointers[7]=v.projected;
  }
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<count*H;j+=gridDim.x*blockDim.x) {
    int row=j/H,h=j%H,t=grouped?row:v.tokens[e*b+row];
    v.compact[size_t(slot)*b*H+j]=e==LOCAL?__float2bfloat16(x(v)[size_t(t)*H+h]):
      dispatch(v)[((size_t(v.pipeline?0:t%2)*LOCAL+e)*b+t)*H+h];
  }
}
__global__ void activate_gemm(View v,bool grouped,int count) {
  int slot=grouped?blockIdx.z:0,b=v.layout.batch;
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<count*I;j+=gridDim.x*blockDim.x) {
    size_t k=size_t(slot)*b*I+j;float g=v.gates[k];
    v.activated[k]=__float2bfloat16((g/(1.f+expf(-g)))*v.ups[k]);
  }
}
__global__ void scatter_gemm(View v,bool grouped,int forced,int count) {
  int e=grouped?blockIdx.z:forced<0?v.state->current:forced;
  int slot=grouped?e:0,b=v.layout.batch,global=e==LOCAL?E:v.rank*LOCAL+e;
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<count*H;j+=gridDim.x*blockDim.x) {
    int row=j/H,h=j%H,t=grouped?row:v.tokens[e*b+row];
    output(v)[(size_t(global)*b+t)*H+h]=v.projected[size_t(slot)*b*H+j];
  }
}
inline void allocate_gemm(View& v) {
  if(v.count_skipping) {
    CU(cudaMalloc(&v.activated,size_t(LOCAL+1)*v.layout.batch*I*2));
    v.compact=nullptr;v.gates=nullptr;v.ups=nullptr;v.projected=nullptr;v.pointers=nullptr;
    return;
  }
  size_t slots=v.padded?LOCAL+1:1,b=v.layout.batch;
  CU(cudaMalloc(&v.compact,slots*b*H*2));CU(cudaMalloc(&v.activated,slots*b*I*2));
  CU(cudaMalloc(&v.gates,slots*b*I*4));CU(cudaMalloc(&v.ups,slots*b*I*4));
  CU(cudaMalloc(&v.projected,slots*b*H*4));CU(cudaMalloc(&v.pointers,8*sizeof(void*)));
}
inline void free_gemm(View v) {
  CU(cudaFree(v.compact));CU(cudaFree(v.activated));CU(cudaFree(v.gates));CU(cudaFree(v.ups));
  CU(cudaFree(v.projected));CU(cudaFree(v.pointers));
}
inline void gemm_expert(cublasHandle_t handle,View v,cudaStream_t stream,bool grouped,int forced,int count) {
  gather_gemm<<<dim3(32,1,grouped?LOCAL+1:1),256,0,stream>>>(v,grouped,forced,count);
  float one=1,zero=0;long long per=static_cast<long long>(H)*I;
  if(grouped) {
    for(int matrix=0;matrix<2;++matrix) {
      BL(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,I,count,H,&one,
        v.weights+matrix*per,CUDA_R_16BF,I,3*per,v.compact,CUDA_R_16BF,H,static_cast<long long>(v.layout.batch)*H,
        &zero,matrix?v.ups:v.gates,CUDA_R_32F,I,static_cast<long long>(v.layout.batch)*I,LOCAL+1,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  } else {
    for(int matrix=0;matrix<2;++matrix) {
      BL(cublasGemmBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,I,count,H,&one,
        (const void* const*)(v.pointers+matrix),CUDA_R_16BF,I,(const void* const*)(v.pointers+3),CUDA_R_16BF,H,
        &zero,v.pointers+4+matrix,CUDA_R_32F,I,1,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  }
  activate_gemm<<<dim3(16,1,grouped?LOCAL+1:1),256,0,stream>>>(v,grouped,count);
  if(grouped) {
    BL(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,H,count,I,&one,
      v.weights+2*per,CUDA_R_16BF,H,3*per,v.activated,CUDA_R_16BF,I,static_cast<long long>(v.layout.batch)*I,
      &zero,v.projected,CUDA_R_32F,H,static_cast<long long>(v.layout.batch)*H,LOCAL+1,
      CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  } else {
    BL(cublasGemmBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,H,count,I,&one,
      (const void* const*)(v.pointers+2),CUDA_R_16BF,H,(const void* const*)(v.pointers+6),CUDA_R_16BF,I,
      &zero,v.pointers+7,CUDA_R_32F,H,1,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  scatter_gemm<<<dim3(32,1,grouped?LOCAL+1:1),256,0,stream>>>(v,grouped,forced,count);
}
} // namespace moe
