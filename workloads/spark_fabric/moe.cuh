#pragma once
#include "rc_transport.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <vector>
namespace moe {
constexpr int H=4096,I=1024,E=512,K=10;
#ifdef SPARK_PIPELINE
constexpr int LOCAL=E;
#else
constexpr int LOCAL=256;
#endif
struct Layout {
  size_t x,dispatch,send,temp,output,flags,bytes;int batch;
  explicit Layout(int b):batch(b) {
    size_t cursor=0;auto reserve=[&](size_t n){size_t p=cursor;cursor=(cursor+n+255)&~size_t(255);return p;};
    x=reserve(size_t(b)*H*4);
    dispatch=reserve(size_t(2)*LOCAL*b*H*2);
    send=reserve(size_t(LOCAL)*b*H*2);
    temp=reserve(size_t(LOCAL+1)*b*I*4);
    output=reserve(size_t(E+1)*b*H*4);
    flags=reserve(16);bytes=cursor;
  }
};
struct State {int step,layer,current,error;uint64_t start,elapsed_ns,weight_bytes,up_tiles,down_tiles;};
struct View {
  char* base;Layout layout;int rank,layers;
  int* routes;int* counts;int* tokens;float* cdf;
  __nv_bfloat16* weights;State* state;spark::Descriptor* queue;
  cudaGraphExec_t* experts;cudaGraphExec_t* phases;
  __nv_bfloat16 *compact,*activated;float *gates,*ups,*projected;void** pointers;bool padded=false;bool pipeline=false;int layer_base=0;
  bool count_skipping=false;
};
__host__ __device__ inline float gate_weight(int e) {return float(e%4+1)/256.f;}
__host__ __device__ inline float up_weight(int e) {return float(e%7+1)/256.f;}
__host__ __device__ inline float down_weight(int e) {return float(e%3+1)/1024.f;}
__host__ __device__ inline uint32_t random_word(uint32_t& state) {state^=state<<13;state^=state>>17;state^=state<<5;return state;}
__host__ __device__ inline int choose(uint32_t& state,const float* cdf) {
  float u=(float(random_word(state)>>8)+.5f)*(1.f/16777216.f);
  int lo=0,hi=E-1;while(lo<hi){int mid=(lo+hi)/2;if(u<cdf[mid])hi=mid;else lo=mid+1;}return lo;
}
__host__ __device__ inline void route(int step,int layer,int token,const float* cdf,int* out) {
  uint32_t random=1234567u+uint32_t(step+1)*1009u+uint32_t(layer+1)*9176u+uint32_t(token+1)*65537u;
  for(int k=0;k<K;++k) {
    bool unique=false;int e=0;
    while(!unique) {e=choose(random,cdf);unique=true;for(int j=0;j<k;++j)if(out[j]==e)unique=false;}
    out[k]=e;
  }
}
inline std::vector<float> zipf_cdf() {
  std::vector<float> cdf(E);double total=0,part=0;
  for(int e=0;e<E;++e)total+=std::pow(double(e+1),-1.2);
  for(int e=0;e<E;++e){part+=std::pow(double(e+1),-1.2);cdf[e]=float(part/total);}cdf.back()=1;return cdf;
}
__device__ inline float* x(View v) {return (float*)(v.base+v.layout.x);}
__device__ inline __nv_bfloat16* dispatch(View v) {return (__nv_bfloat16*)(v.base+v.layout.dispatch);}
__device__ inline float* output(View v) {return (float*)(v.base+v.layout.output);}
__global__ void fill_weights(View v) {
  uint64_t per=uint64_t(H)*I,total=uint64_t(LOCAL+1)*3*per;
  for(uint64_t j=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;j<total;j+=uint64_t(gridDim.x)*blockDim.x) {
    int local=j/(3*per),matrix=(j/per)%3,global=local==LOCAL?E:v.rank*LOCAL+local;
    float f=matrix==0?gate_weight(global):matrix==1?up_weight(global):down_weight(global);
    v.weights[j]=__float2bfloat16(f);
  }
}
__global__ void begin_step(View v) {
  if(threadIdx.x==0&&blockIdx.x==0){++v.state->step;v.state->layer=0;v.state->error=0;v.state->weight_bytes=0;v.state->up_tiles=0;v.state->down_tiles=0;v.state->start=spark::global_ns();}
  __syncthreads();
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<v.layout.batch*H;j+=gridDim.x*blockDim.x)
    x(v)[j]=float(j%H%31+1)/4096.f+float(v.state->step+1)*0.000001f;
}
__global__ void routing(View v) {
  if(threadIdx.x||blockIdx.x)return;
  int b=v.layout.batch;for(int e=0;e<=LOCAL;++e)v.counts[e]=0;
  for(int t=0;t<b;++t) {
    int* r=v.routes+t*K;route(v.state->step,v.state->layer+v.layer_base,t,v.cdf,r);
    for(int k=0;k<K;++k)if(r[k]/LOCAL==v.rank){int e=r[k]%LOCAL;v.tokens[e*b+v.counts[e]++]=t;}
    if(v.pipeline||t%2==v.rank)v.tokens[LOCAL*b+v.counts[LOCAL]++]=t;
  }
  for(int e=0;e<=LOCAL;++e)if(v.padded||v.counts[e])v.state->weight_bytes+=uint64_t(3)*H*I*2;
}
__global__ void pack(View v) {
  int b=v.layout.batch;auto send=(__nv_bfloat16*)(v.base+v.layout.send);
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<b*H;j+=gridDim.x*blockDim.x) {
    int t=j/H,h=j%H;if(!v.pipeline&&t%2!=v.rank)continue;auto value=__float2bfloat16(x(v)[j]);
    for(int k=0;k<K;++k) {
      int e=v.routes[t*K+k],local=e%LOCAL;
      if(e/LOCAL==v.rank)dispatch(v)[((size_t(v.pipeline?0:v.rank)*LOCAL+local)*b+t)*H+h]=value;
      else send[(size_t(local)*b+t)*H+h]=value;
    }
  }
}
__device__ inline void location(View v,bool grouped,bool padded,int forced,int& e,int& token) {
  e=grouped?blockIdx.z:forced<0?v.state->current:forced;
  token=padded?int(blockIdx.y):v.tokens[e*v.layout.batch+blockIdx.y];
}
__global__ void expert_up(View v,bool grouped,bool padded,int forced) {
  int e,t;location(v,grouped,padded,forced,e,t);int o=blockIdx.x*blockDim.x+threadIdx.x;if(o>=I)return;
  int b=v.layout.batch;uint64_t per=uint64_t(H)*I;
  const auto* wg=v.weights+uint64_t(e)*3*per;const auto* wu=wg+per;
  float gate=0,up=0;
  for(int h=0;h<H;++h) {
    float a=e==LOCAL?__bfloat162float(__float2bfloat16(x(v)[size_t(t)*H+h])):
      __bfloat162float(dispatch(v)[((size_t(t%2)*LOCAL+e)*b+t)*H+h]);
    gate+=a*__bfloat162float(wg[size_t(h)*I+o]);up+=a*__bfloat162float(wu[size_t(h)*I+o]);
  }
  ((float*)(v.base+v.layout.temp))[(size_t(e)*b+t)*I+o]=(gate/(1.f+expf(-gate)))*up;
}
__global__ void expert_down(View v,bool grouped,bool padded,int forced) {
  int e,t;location(v,grouped,padded,forced,e,t);int h=blockIdx.x*blockDim.x+threadIdx.x;if(h>=H)return;
  int b=v.layout.batch;const auto* wd=v.weights+(uint64_t(e)*3+2)*uint64_t(H)*I;
  const auto* intermediate=(float*)(v.base+v.layout.temp)+(size_t(e)*b+t)*I;
  float value=0;for(int i=0;i<I;++i)value+=intermediate[i]*__bfloat162float(wd[size_t(i)*H+h]);
  int global=e==LOCAL?E:v.rank*LOCAL+e;output(v)[(size_t(global)*b+t)*H+h]=value;
}
__global__ void combine(View v) {
  int b=v.layout.batch;
  for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<b*H;j+=gridDim.x*blockDim.x) {
    int t=j/H,h=j%H;if(!v.pipeline&&t%2!=v.rank)continue;float sum=0;
    for(int k=0;k<K;++k)sum+=output(v)[(size_t(v.routes[t*K+k])*b+t)*H+h];
    float shared=output(v)[(size_t(E)*b+t)*H+h];x(v)[j]+=.001f*(sum/float(K)+shared);
  }
}
__global__ void end_layer(View v) {
  if(threadIdx.x==0){++v.state->layer;if(v.state->layer==v.layers)v.state->elapsed_ns=spark::global_ns()-v.state->start;}
}
__global__ void exchange_descriptors(View v,bool combining) {
  if(threadIdx.x||blockIdx.x)return;
  int b=v.layout.batch;auto q=v.queue;
  for(int e=0;e<LOCAL;++e) {
    int global=(combining?v.rank:1-v.rank)*LOCAL+e;
    for(int t=0;t<b;++t) {
      if((t%2==v.rank)==combining)continue;
      bool selected=false;for(int k=0;k<K;++k)if(v.routes[t*K+k]==global)selected=true;
      if(!selected)continue;
      size_t src,dst;uint32_t bytes;
      if(combining) {src=dst=v.layout.output+(size_t(global)*b+t)*H*4;bytes=H*4;}
      else {src=v.layout.send+(size_t(e)*b+t)*H*2;dst=v.layout.dispatch+((size_t(v.rank)*LOCAL+e)*b+t)*H*2;bytes=H*2;}
      if(!spark::descriptor(q,src,dst,bytes)){v.state->error=1;return;}
    }
  }
  uint32_t sequence=uint32_t(v.state->step+1)*10000u+uint32_t(v.state->layer)*2u+uint32_t(combining)+1u;
  auto flags=(uint32_t*)(v.base+v.layout.flags);flags[2]=sequence;
  if(!spark::descriptor(q,v.layout.flags+8,v.layout.flags+unsigned(combining)*4,4)||
     !spark::arrival(flags+unsigned(combining),sequence,q))v.state->error=2;
}
__global__ void schedule_expert(View v,bool advance) {
  if(threadIdx.x||blockIdx.x||v.state->error)return;
  int e=advance?v.state->current+1:0;while(e<=LOCAL&&!v.counts[e])++e;v.state->current=e;
  cudaError_t err;
  if(e<=LOCAL)err=cudaGraphLaunch(v.experts[v.counts[e]],cudaStreamGraphTailLaunch);
  else err=cudaGraphLaunch(v.phases[1],cudaStreamGraphTailLaunch);
  if(err!=cudaSuccess)v.state->error=int(err);
}
__global__ void schedule_layer(View v) {
  if(threadIdx.x||blockIdx.x||v.state->error)return;
  if(v.state->layer<v.layers){auto err=cudaGraphLaunch(v.phases[0],cudaStreamGraphTailLaunch);if(err!=cudaSuccess)v.state->error=int(err);}
}
inline float bf16(float value) {
  uint32_t bits;std::memcpy(&bits,&value,4);bits+=0x7fffu+((bits>>16)&1u);bits&=0xffff0000u;std::memcpy(&value,&bits,4);return value;
}
inline void advance_reference(std::vector<float>& values,int batch,int step,int layers,int layer_base,const std::vector<float>& cdf) {
  for(int layer=0;layer<layers;++layer)for(int t=0;t<batch;++t) {
    int routes[K];route(step,layer+layer_base,t,cdf.data(),routes);
    double gs[4]={},us[7]={};
    for(int h=0;h<H;++h){double value=bf16(values[size_t(t)*H+h]);for(int j=0;j<4;++j)gs[j]+=value*double(j+1)/256.0;for(int j=0;j<7;++j)us[j]+=value*double(j+1)/256.0;}
    auto evaluate=[&](int e){float gate=gs[e%4],activation=(gate/(1.f+std::exp(-gate)))*us[e%7],out=0;
      for(int i=0;i<I;++i)out+=bf16(activation)*down_weight(e);return out;};
    float sum=0;for(int k=0;k<K;++k)sum+=evaluate(routes[k]);float shared=evaluate(E);
    for(int h=0;h<H;++h)values[size_t(t)*H+h]+=.001f*(sum/float(K)+shared);
  }
}
inline std::vector<float> reference(int batch,int step,int layers,const std::vector<float>& cdf) {
  std::vector<float> values(size_t(batch)*H);
  for(int t=0;t<batch;++t)for(int h=0;h<H;++h)values[size_t(t)*H+h]=float(h%31+1)/4096.f+float(step+1)*.000001f;
  advance_reference(values,batch,step,layers,0,cdf);return values;
}
} // namespace moe
