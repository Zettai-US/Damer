#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#define CU(x) do { auto cuda_status_=(x); if(cuda_status_!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(cuda_status_)); } while(0)
struct Control {
  int step, route, submission, error;
  unsigned long long begin, total_ns, branches[2], trace;
};
struct View { uint32_t* x; Control* c; int n, steps, dynamic; cudaGraphExec_t* next; };
__host__ __device__ uint32_t transform(uint32_t x,int branch) {
  if(branch) { x^=x<<13; x^=x>>17; x^=x<<5; return x; }
  return x*1664525u+1013904223u;
}
__device__ unsigned long long timer() { unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t; }
__device__ void initialize(View v) {
  if(threadIdx.x==0) { v.c->step=0;v.c->route=0;++v.c->submission;v.c->begin=timer(); }
  __syncthreads();
  for(int i=threadIdx.x;i<v.n;i+=blockDim.x) v.x[i]=uint32_t(i)*2654435761u+uint32_t(v.c->submission)+17u;
  __syncthreads();
}
__device__ void task(View v,int forced) {
  int route=forced<0?v.c->route:forced;
  for(int i=threadIdx.x;i<v.n;i+=blockDim.x) v.x[i]=transform(v.x[i],route);
  __syncthreads();
  if(threadIdx.x==0) {
    ++v.c->branches[route];v.c->trace=v.c->trace*131u+unsigned(route+1);
    ++v.c->step;v.c->route=v.dynamic?int((v.x[0]>>5)&1):0;
    if(v.c->step==v.steps) v.c->total_ns+=timer()-v.c->begin;
  }
  __syncthreads();
}
__global__ void init_kernel(View v) { initialize(v); }
__global__ void task_kernel(View v,int forced) { task(v,forced); }
__global__ void persistent_kernel(View v) { initialize(v);for(int i=0;i<v.steps;++i) task(v,-1); }
__global__ void tail_schedule(View v) {
  if(threadIdx.x==0 && v.c->step<v.steps) {
    auto e=cudaGraphLaunch(v.next[v.c->route],cudaStreamGraphTailLaunch);
    if(e!=cudaSuccess) v.c->error=int(e);
  }
}
__global__ void set_conditions(View v,cudaGraphConditionalHandle loop,cudaGraphConditionalHandle branch) {
  if(threadIdx.x==0) { cudaGraphSetConditional(loop,v.c->step<v.steps);cudaGraphSetConditional(branch,v.c->route); }
}
static double cpu_seconds() { timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9; }
static cudaGraphNode_t add_kernel(cudaGraph_t g,cudaGraphNode_t dep,void* f,void** args,int threads=256) {
  cudaKernelNodeParams p{};p.func=f;p.gridDim=dim3(1);p.blockDim=dim3(threads);p.kernelParams=args;
  cudaGraphNode_t node;CU(cudaGraphAddKernelNode(&node,g,dep?&dep:nullptr,dep?1:0,&p));return node;
}
int main(int argc,char** argv) try {
  std::string mode="persistent",dag="static";int n=4096,steps=32,repeats=20;
  for(int i=1;i<argc;++i) {
    std::string k=argv[i];if(++i==argc) throw std::runtime_error("missing option value");std::string val=argv[i];
    if(k=="--mode") mode=val;else if(k=="--dag") dag=val;
    else { size_t used;int v=std::stoi(val,&used);if(used!=val.size()) throw std::runtime_error("invalid integer");
      if(k=="--n")n=v;else if(k=="--steps")steps=v;else if(k=="--repeats")repeats=v;else throw std::runtime_error("unknown option"); }
  }
  if(mode!="host"&&mode!="graph"&&mode!="conditional"&&mode!="tail"&&mode!="persistent") throw std::runtime_error("invalid mode");
  if(dag!="static"&&dag!="dynamic") throw std::runtime_error("invalid DAG");
  if(n<1||n>1048576||steps<1||steps>4096||repeats<1||repeats>10000) throw std::runtime_error("size out of range");
  CU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
  View v{};v.n=n;v.steps=steps;v.dynamic=dag=="dynamic";
  CU(cudaMalloc(&v.x,size_t(n)*sizeof(uint32_t)));CU(cudaMalloc(&v.c,sizeof(Control)));CU(cudaMalloc(&v.next,2*sizeof(cudaGraphExec_t)));
  cudaStream_t stream;CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  std::vector<cudaGraph_t> graphs;std::vector<cudaGraphExec_t> execs;
  auto create=[&]() {cudaGraph_t g;CU(cudaGraphCreate(&g,0));graphs.push_back(g);return g;};
  auto instantiate=[&](cudaGraph_t g,unsigned long long flags=0) {cudaGraphExec_t e;CU(cudaGraphInstantiate(&e,g,flags));execs.push_back(e);CU(cudaGraphUpload(e,stream));return e;};
  cudaGraphExec_t executable=nullptr;
  void* va[]={&v};int automatic=-1;void* ta[]={&v,&automatic};
  if(mode=="graph") {
    auto g=create();auto node=add_kernel(g,nullptr,(void*)init_kernel,va);
    for(int i=0;i<steps;++i) node=add_kernel(g,node,(void*)task_kernel,ta);
    executable=instantiate(g);
  } else if(mode=="conditional") {
    auto g=create();cudaGraphConditionalHandle loop,branch;
    CU(cudaGraphConditionalHandleCreate(&loop,g,1,cudaGraphCondAssignDefault));
    CU(cudaGraphConditionalHandleCreate(&branch,g,0,cudaGraphCondAssignDefault));
    auto init=add_kernel(g,nullptr,(void*)init_kernel,va);
    cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=loop;p.conditional.type=cudaGraphCondTypeWhile;p.conditional.size=1;
    cudaGraphNode_t wn;CU(cudaGraphAddNode(&wn,g,&init,nullptr,1,&p));auto body=p.conditional.phGraph_out[0];
    cudaGraphNodeParams q{};q.type=cudaGraphNodeTypeConditional;q.conditional.handle=branch;q.conditional.type=cudaGraphCondTypeIf;q.conditional.size=2;
    cudaGraphNode_t bn;CU(cudaGraphAddNode(&bn,body,nullptr,nullptr,0,&q));
    for(int branch_value=0;branch_value<2;++branch_value) {
      void* ba[]={&v,&branch_value};
      add_kernel(q.conditional.phGraph_out[branch_value?0:1],nullptr,(void*)task_kernel,ba);
    }
    void* ca[]={&v,&loop,&branch};add_kernel(body,bn,(void*)set_conditions,ca,1);
    executable=instantiate(g);
  } else if(mode=="tail") {
    cudaGraphExec_t next[2];
    for(int branch=0;branch<2;++branch) {
      auto g=create();void* ba[]={&v,&branch};auto node=add_kernel(g,nullptr,(void*)task_kernel,ba);
      add_kernel(g,node,(void*)tail_schedule,va,1);next[branch]=instantiate(g,cudaGraphInstantiateFlagDeviceLaunch);
    }
    CU(cudaMemcpy(v.next,next,sizeof(next),cudaMemcpyHostToDevice));
    auto root=create();auto node=add_kernel(root,nullptr,(void*)init_kernel,va);add_kernel(root,node,(void*)tail_schedule,va,1);
    executable=instantiate(root,cudaGraphInstantiateFlagDeviceLaunch);
  }
  CU(cudaStreamSynchronize(stream));
  auto reset=[&]() {Control c{};c.submission=-1;CU(cudaMemcpyAsync(v.c,&c,sizeof(c),cudaMemcpyHostToDevice,stream));CU(cudaStreamSynchronize(stream));};
  auto submit=[&]() {
    if(mode=="persistent")persistent_kernel<<<1,256,0,stream>>>(v);
    else if(executable)CU(cudaGraphLaunch(executable,stream));
    else {
      init_kernel<<<1,256,0,stream>>>(v);int route=0;
      for(int i=0;i<steps;++i) {
        task_kernel<<<1,256,0,stream>>>(v,route);
        if(v.dynamic && i+1<steps) {CU(cudaMemcpyAsync(&route,&v.c->route,sizeof(route),cudaMemcpyDeviceToHost,stream));CU(cudaStreamSynchronize(stream));}
      }
    }
    CU(cudaGetLastError());
  };
  reset();submit();CU(cudaStreamSynchronize(stream));reset();
  cudaEvent_t start,stop;CU(cudaEventCreate(&start));CU(cudaEventCreateWithFlags(&stop,cudaEventBlockingSync));
  auto wall=std::chrono::steady_clock::now();double cpu=cpu_seconds();CU(cudaEventRecord(start,stream));
  for(int i=0;i<repeats;++i)submit();
  CU(cudaEventRecord(stop,stream));CU(cudaEventSynchronize(stop));
  double cpu_ms=(cpu_seconds()-cpu)*1000,wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall).count();
  float gpu_ms;CU(cudaEventElapsedTime(&gpu_ms,start,stop));
  Control c{};CU(cudaMemcpy(&c,v.c,sizeof(c),cudaMemcpyDeviceToHost));
  std::vector<uint32_t> actual(n),expected(n);CU(cudaMemcpy(actual.data(),v.x,n*sizeof(uint32_t),cudaMemcpyDeviceToHost));
  unsigned long long trace=0,branches[2]={0,0};
  for(int r=0;r<repeats;++r) {
    for(int i=0;i<n;++i)expected[i]=uint32_t(i)*2654435761u+uint32_t(r)+17u;
    int route=0;
    for(int s=0;s<steps;++s) {
      ++branches[route];trace=trace*131u+unsigned(route+1);
      for(auto& x:expected)x=transform(x,route);
      route=v.dynamic?int((expected[0]>>5)&1):0;
    }
  }
  bool valid=!c.error&&actual==expected&&c.step==steps&&c.submission==repeats-1&&c.trace==trace&&c.branches[0]==branches[0]&&c.branches[1]==branches[1];
  cudaDeviceProp prop{};CU(cudaGetDeviceProperties(&prop,0));int runtime,driver;CU(cudaRuntimeGetVersion(&runtime));CU(cudaDriverGetVersion(&driver));
  unsigned long long calls=mode=="host"?uint64_t(repeats)*(steps+1):repeats;
  std::cout<<std::setprecision(12)<<"{\"experiment\":\"e0\",\"mode\":\""<<mode<<"\",\"dag\":\""<<dag<<"\",\"n\":"<<n
    <<",\"tasks_per_submission\":"<<steps<<",\"repeats\":"<<repeats<<",\"gpu_ms\":"<<gpu_ms<<",\"wall_ms\":"<<wall_ms<<",\"process_cpu_ms\":"<<cpu_ms
    <<",\"device_task_ns\":"<<c.total_ns<<",\"host_submission_calls\":"<<calls<<",\"host_route_readbacks\":"<<(mode=="host"&&v.dynamic?uint64_t(repeats)*(steps-1):0)
    <<",\"branch0\":"<<c.branches[0]<<",\"branch1\":"<<c.branches[1]<<",\"route_trace\":"<<c.trace<<",\"error\":"<<c.error
    <<",\"cuda_runtime\":"<<runtime<<",\"cuda_driver\":"<<driver<<",\"device\":\""<<prop.name<<"\",\"valid\":"<<(valid?"true":"false")<<"}\n";
  for(auto e:execs)CU(cudaGraphExecDestroy(e));for(auto g:graphs)CU(cudaGraphDestroy(g));
  CU(cudaFree(v.x));CU(cudaFree(v.c));CU(cudaFree(v.next));CU(cudaEventDestroy(start));CU(cudaEventDestroy(stop));CU(cudaStreamDestroy(stream));return valid?0:2;
} catch(const std::exception& e) {std::cerr<<"damer_launch: "<<e.what()<<"\n";return 1;}
