#pragma once
#include "moe.cuh"
#include <mma.h>

namespace moe {
// Every CTA tests the current count before loading a matrix tile. The last
// nonempty tile masks its rows; empty capacity tiles execute no matrix work.
__global__ void live_up(View v,bool grouped,int forced) {
  using namespace nvcuda;
  int e=grouped?int(blockIdx.z):forced<0?v.state->current:forced;
  int first=int(blockIdx.y)*16,count=v.counts[e],b=v.layout.batch;
  if(first>=count)return;
  if(!threadIdx.x)atomicAdd(reinterpret_cast<unsigned long long*>(&v.state->up_tiles),1ULL);
  int warp=threadIdx.x/32;
  __shared__ __align__(32) __nv_bfloat16 input[256],gate[1024],up[1024];
  __shared__ __align__(32) float gates[1024],ups[1024];
  wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
  wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::row_major> g,u;
  wmma::fragment<wmma::accumulator,16,16,16,float> ag,au;
  wmma::fill_fragment(ag,0.f);wmma::fill_fragment(au,0.f);
  uint64_t per=uint64_t(H)*I;
  for(int k=0;k<H;k+=16) {
    for(int j=threadIdx.x;j<256;j+=blockDim.x) {
      int row=first+j/16,h=k+j%16;
      __nv_bfloat16 value=__float2bfloat16(0.f);
      if(row<count) {
        int t=v.tokens[e*b+row];
        value=e==LOCAL?__float2bfloat16(x(v)[size_t(t)*H+h]):
          dispatch(v)[((size_t(v.pipeline?0:t%2)*LOCAL+e)*b+t)*H+h];
      }
      input[j]=value;
    }
    for(int j=threadIdx.x;j<1024;j+=blockDim.x) {
      int h=k+(j%256)/16,o=int(blockIdx.x)*64+(j/256)*16+j%16;
      gate[j]=v.weights[uint64_t(e)*3*per+size_t(h)*I+o];
      up[j]=v.weights[(uint64_t(e)*3+1)*per+size_t(h)*I+o];
    }
    __syncthreads();
    wmma::load_matrix_sync(a,input,16);
    wmma::load_matrix_sync(g,gate+warp*256,16);
    wmma::load_matrix_sync(u,up+warp*256,16);
    wmma::mma_sync(ag,a,g,ag);wmma::mma_sync(au,a,u,au);
    __syncthreads();
  }
  wmma::store_matrix_sync(gates+warp*256,ag,16,wmma::mem_row_major);
  wmma::store_matrix_sync(ups+warp*256,au,16,wmma::mem_row_major);
  __syncthreads();
  for(int j=threadIdx.x;j<1024;j+=blockDim.x) {
    int row=first+(j%256)/16,o=int(blockIdx.x)*64+(j/256)*16+j%16;
    if(row<count) {
      float value=gates[j];
      v.activated[(size_t(e)*b+row)*I+o]=__float2bfloat16((value/(1.f+expf(-value)))*ups[j]);
    }
  }
}

__global__ void live_down(View v,bool grouped,int forced) {
  using namespace nvcuda;
  int e=grouped?int(blockIdx.z):forced<0?v.state->current:forced;
  int first=int(blockIdx.y)*16,count=v.counts[e],b=v.layout.batch;
  if(first>=count)return;
  if(!threadIdx.x)atomicAdd(reinterpret_cast<unsigned long long*>(&v.state->down_tiles),1ULL);
  int warp=threadIdx.x/32;
  __shared__ __align__(32) __nv_bfloat16 input[256],weight[1024];
  __shared__ __align__(32) float values[1024];
  wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
  wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::row_major> w;
  wmma::fragment<wmma::accumulator,16,16,16,float> acc;
  wmma::fill_fragment(acc,0.f);
  uint64_t offset=(uint64_t(e)*3+2)*uint64_t(H)*I;
  for(int k=0;k<I;k+=16) {
    for(int j=threadIdx.x;j<256;j+=blockDim.x) {
      int row=first+j/16;
      input[j]=row<count?v.activated[(size_t(e)*b+row)*I+k+j%16]:__float2bfloat16(0.f);
    }
    for(int j=threadIdx.x;j<1024;j+=blockDim.x) {
      int i=k+(j%256)/16,h=int(blockIdx.x)*64+(j/256)*16+j%16;
      weight[j]=v.weights[offset+size_t(i)*H+h];
    }
    __syncthreads();
    wmma::load_matrix_sync(a,input,16);wmma::load_matrix_sync(w,weight+warp*256,16);
    wmma::mma_sync(acc,a,w,acc);__syncthreads();
  }
  wmma::store_matrix_sync(values+warp*256,acc,16,wmma::mem_row_major);__syncthreads();
  int global=e==LOCAL?E:v.rank*LOCAL+e;
  for(int j=threadIdx.x;j<1024;j+=blockDim.x) {
    int row=first+(j%256)/16,h=int(blockIdx.x)*64+(j/256)*16+j%16;
    if(row<count) {int t=v.tokens[e*b+row];output(v)[(size_t(global)*b+t)*H+h]=values[j];}
  }
}

inline void live_experts(View v,cudaStream_t stream,bool grouped,int forced,int rows) {
  int tiles=(rows+15)/16,experts=grouped?LOCAL+1:1;
  live_up<<<dim3(I/64,tiles,experts),128,0,stream>>>(v,grouped,forced);
  live_down<<<dim3(H/64,tiles,experts),128,0,stream>>>(v,grouped,forced);
}
} // namespace moe
