#define SPARK_PIPELINE
#include "cublas_moe.cuh"
#include "wmma_moe.cuh"
#include <nccl.h>
#include <array>
#include <iomanip>
#include <iostream>
#include <memory>
#include <map>
#define NC(x) do {auto n_=(x);if(n_!=ncclSuccess)throw std::runtime_error(std::string(#x)+": "+ncclGetErrorString(n_));}while(0)
using namespace moe;
constexpr int M=4;
struct Hop {spark::Descriptor* queue;uint32_t* lock;uint64_t offset;int stage;};
__device__ bool pp_arrival(uint32_t* flag,uint32_t expected,spark::Descriptor* q) {
  auto start=spark::global_ns();
  while(*reinterpret_cast<volatile uint32_t*>(flag)!=expected) {
    if(spark::system_load(&q->error)||spark::global_ns()-start>180000000000ULL)return false;
    __nanosleep(128);
  }
  __threadfence_system();return true;
}
__device__ bool pp_descriptor(Hop hop,uint64_t source,uint64_t destination,uint32_t bytes) {
  auto start=spark::global_ns();
  cuda::atomic_ref<uint32_t,cuda::thread_scope_system> lock(*hop.lock);
  while(lock.exchange(1,cuda::memory_order_acquire)) {
    if(spark::system_load(&hop.queue->error)||spark::global_ns()-start>180000000000ULL)return false;
    __nanosleep(128);
  }
  bool ok=spark::descriptor(hop.queue,hop.offset+source,hop.offset+destination,bytes);
  lock.store(0,cuda::memory_order_release);return ok;
}
__global__ void pp_begin(View v,Hop hop,bool wait) {
  if(threadIdx.x||blockIdx.x)return;
  v.state->step+=M;v.state->layer=0;v.state->error=0;v.state->weight_bytes=0;v.state->up_tiles=0;v.state->down_tiles=0;
  uint32_t ticket=unsigned(v.state->step/M)+1;
  if(wait&&!pp_arrival((uint32_t*)(v.base+v.layout.flags),ticket,hop.queue))v.state->error=11;
  v.state->start=spark::global_ns();
}
__global__ void pp_normalize(View v) {
  if(v.state->step<M||v.state->error)return;
  __shared__ double sums[256];int t=blockIdx.x;double sum=0;
  for(int h=threadIdx.x;h<H;h+=blockDim.x){double value=x(v)[size_t(t)*H+h];sum+=value*value;}
  sums[threadIdx.x]=sum;__syncthreads();
  for(int stride=128;stride;stride/=2){if(threadIdx.x<stride)sums[threadIdx.x]+=sums[threadIdx.x+stride];__syncthreads();}
  float scale=float((1.0/256.0)/sqrt(sums[0]/H+1e-12));
  for(int h=threadIdx.x;h<H;h+=blockDim.x)x(v)[size_t(t)*H+h]*=scale;
}
static void normalize_reference(std::vector<float>& values,int batch) {
  for(int t=0;t<batch;++t){double sum=0;for(int h=0;h<H;++h){double value=values[size_t(t)*H+h];sum+=value*value;}
    float scale=float((1.0/256.0)/std::sqrt(sum/H+1e-12));for(int h=0;h<H;++h)values[size_t(t)*H+h]*=scale;}
}
__global__ void pp_hop(View v,Hop hop) {
  if(threadIdx.x||blockIdx.x||v.state->error)return;
  auto flag=(uint32_t*)(v.base+v.layout.flags);flag[2]=unsigned(v.state->step/M)+1;
  if(!pp_descriptor(hop,v.layout.x,v.layout.x,v.layout.batch*H*4)||
     !pp_descriptor(hop,v.layout.flags+8,v.layout.flags,4)) {v.state->error=12;return;}
  if(hop.stage==0&&!pp_arrival(flag,flag[2],hop.queue))v.state->error=13;
}
__global__ void pp_schedule(View v) {
  if(threadIdx.x||blockIdx.x||v.state->error)return;
  auto e=cudaGraphLaunch(v.phases[v.state->layer<v.layers?0:2],cudaStreamGraphTailLaunch);
  if(e!=cudaSuccess)v.state->error=int(e);
}
__global__ void pp_launch(View v) {
  if(threadIdx.x||blockIdx.x||v.state->error)return;
  auto e=cudaGraphLaunch(v.phases[0],cudaStreamGraphTailLaunch);if(e!=cudaSuccess)v.state->error=int(e);
}
__global__ void clock_start(uint64_t* clock) {if(!threadIdx.x)*clock=spark::global_ns();}
__global__ void clock_stop(uint64_t* clock) {if(!threadIdx.x)clock[1]=spark::global_ns()-clock[0];}
static cudaGraphNode_t node(cudaGraph_t graph,cudaGraphNode_t dependency,void* func,void** args,int blocks=1,int threads=1) {
  cudaKernelNodeParams p{};p.func=func;p.gridDim=dim3(blocks);p.blockDim=dim3(threads);p.kernelParams=args;cudaGraphNode_t n;
  CU(cudaGraphAddKernelNode(&n,graph,dependency?&dependency:nullptr,dependency?1:0,&p));return n;
}
struct Microbatch {
  View view{nullptr,Layout(1),0,15};Hop hop{};cudaStream_t stream{};cudaEvent_t done{};cublasHandle_t blas{};
  void* workspace{};ncclComm_t comm{};cudaGraphExec_t root{};
  std::vector<cudaGraph_t> graphs;std::vector<cudaGraphExec_t> execs;std::vector<int> counts;
  uint64_t submissions=0,readbacks=0,blas_calls=0,nccl_calls=0;
};
int main(int argc,char** argv) try {
  std::map<std::string,std::string> a;
  for(int i=1;i<argc;i+=2){if(i+1==argc)throw std::runtime_error("missing argument");a[argv[i]]=argv[i+1];}
  auto str=[&](const char* k){if(!a.count(k))throw std::runtime_error(std::string("missing ")+k);return a[k];};
  int stage=std::stoi(str("--stage")),stages=std::stoi(str("--stages")),batch=std::stoi(str("--batch")),samples=std::stoi(str("--samples"));
  std::string mode=str("--mode"),backend=a.count("--expert-backend")?a["--expert-backend"]:"auto";
  if(backend=="auto")backend=mode=="b2s"?"wmma":"cublas";
  bool live=backend=="wmma";
  if((backend!="wmma"&&backend!="cublas")||(mode=="b2s"&&!live)||(mode=="b2"&&live))throw std::runtime_error("invalid expert backend");
  bool host_rc=mode=="b1"&&a.count("--transport")&&a["--transport"]=="rc";
  bool use_rc=mode=="d"||mode=="b2s"||host_rc;
  if((stages!=2&&stages!=4)||stage<0||stage>=stages||batch<1||batch>128||samples<1||samples>5||(mode!="b1"&&mode!="b2"&&mode!="b2s"&&mode!="d"))throw std::runtime_error("invalid configuration");
  CU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync|cudaDeviceMapHost));
  Layout layout(batch);size_t arena_bytes=M*layout.bytes;char* arena;
  if(use_rc){CU(cudaHostAlloc(&arena,arena_bytes,cudaHostAllocMapped));std::memset(arena,0,arena_bytes);}
  else {CU(cudaMalloc(&arena,arena_bytes));CU(cudaMemset(arena,0,arena_bytes));}
  std::vector<std::unique_ptr<spark::Bootstrap>> links(stages);
  std::vector<std::unique_ptr<spark::Proxy>> endpoints(stages);
  std::array<ncclUniqueId,M> ids{};if(stage==0&&!use_rc)for(auto& id:ids)NC(ncclGetUniqueId(&id));
  spark::Proxy* outgoing=nullptr;
  for(int edge=0;edge<stages;++edge) {
    int dst=(edge+1)%stages;if(stage!=edge&&stage!=dst)continue;
    bool sender=stage==edge;
    links[edge]=std::make_unique<spark::Bootstrap>(sender?0:1,
      str(sender?"--out-local":"--in-local"),str(sender?"--out-peer":"--in-peer"),19480+edge);
    if(use_rc) {
      endpoints[edge]=std::make_unique<spark::Proxy>(*links[edge],str(sender?"--out-device":"--in-device"),arena,arena_bytes,sender&&!host_rc);
      if(sender)outgoing=endpoints[edge].get();
    } else links[edge]->broadcast(ids.data(),sizeof(ids),sender?0:1);
  }
  auto barrier=[&](){for(auto& link:links)if(link)link->barrier();};
  auto agree=[&](bool value){for(int wave=0;wave<2;++wave)for(auto& link:links)if(link)value=link->exchange(int(value))&&value;return value;};
  uint32_t* lock=nullptr;if(mode=="d"||mode=="b2s"){CU(cudaHostAlloc(&lock,sizeof(uint32_t),cudaHostAllocMapped));*lock=0;}
  auto cdf=zipf_cdf();__nv_bfloat16* weights;CU(cudaMalloc(&weights,uint64_t(LOCAL+1)*3*H*I*2));
  std::array<Microbatch,M> mb;
  for(int m=0;m<M;++m) {
    auto& b=mb[m];b.view=View{arena+m*layout.bytes,layout,0,15};auto& v=b.view;
    v.pipeline=true;v.layer_base=stage*15;v.padded=mode=="b2";v.count_skipping=live;v.weights=weights;
    b.hop={outgoing?outgoing->queue():nullptr,lock,uint64_t(m*layout.bytes),stage};
    CU(cudaStreamCreateWithFlags(&b.stream,cudaStreamNonBlocking));CU(cudaEventCreate(&b.done));
    CU(cudaMalloc(&v.routes,size_t(batch)*K*sizeof(int)));CU(cudaMalloc(&v.counts,(LOCAL+1)*sizeof(int)));
    CU(cudaMalloc(&v.tokens,size_t(LOCAL+1)*batch*sizeof(int)));CU(cudaMalloc(&v.cdf,E*sizeof(float)));CU(cudaMalloc(&v.state,sizeof(State)));
    CU(cudaMemcpy(v.cdf,cdf.data(),E*sizeof(float),cudaMemcpyHostToDevice));allocate_gemm(v);
    CU(cudaMalloc(&v.experts,(batch+1)*sizeof(cudaGraphExec_t)));CU(cudaMalloc(&v.phases,3*sizeof(cudaGraphExec_t)));
    if(m==0){fill_weights<<<4096,256,0,b.stream>>>(v);CU(cudaGetLastError());CU(cudaStreamSynchronize(b.stream));}
    BL(cublasCreate(&b.blas));BL(cublasSetStream(b.blas,b.stream));CU(cudaMalloc(&b.workspace,32*1024*1024));BL(cublasSetWorkspace(b.blas,b.workspace,32*1024*1024));
    if(!use_rc) {
      NC(ncclCommInitRank(&b.comm,stages,ids[m],stage));
      NC(ncclGroupStart());NC(ncclSend(v.base,1,ncclFloat,(stage+1)%stages,b.comm,b.stream));
      NC(ncclRecv(v.base+4,1,ncclFloat,(stage+stages-1)%stages,b.comm,b.stream));NC(ncclGroupEnd());CU(cudaStreamSynchronize(b.stream));
    }
    b.counts.resize(LOCAL+1);
    auto instantiate=[&](cudaGraph_t g,bool device){cudaGraphExec_t e;b.graphs.push_back(g);CU(cudaGraphInstantiate(&e,g,device?cudaGraphInstantiateFlagDeviceLaunch:0));b.execs.push_back(e);CU(cudaGraphUpload(e,b.stream));return e;};
    auto nccl_recv=[&](){NC(ncclRecv(v.base+layout.x,size_t(batch)*H,ncclFloat,(stage+stages-1)%stages,b.comm,b.stream));};
    auto nccl_send=[&](){NC(ncclSend(v.base+layout.x,size_t(batch)*H,ncclFloat,(stage+1)%stages,b.comm,b.stream));};
    if(mode=="b2s") {
      CU(cudaStreamBeginCapture(b.stream,cudaStreamCaptureModeThreadLocal));
      pp_begin<<<1,1,0,b.stream>>>(v,b.hop,stage!=0);if(stage==0)pp_normalize<<<batch,256,0,b.stream>>>(v);
      for(int layer=0;layer<15;++layer) {
        routing<<<1,1,0,b.stream>>>(v);pack<<<128,256,0,b.stream>>>(v);
        live_experts(v,b.stream,true,-1,batch);
        combine<<<128,256,0,b.stream>>>(v);end_layer<<<1,1,0,b.stream>>>(v);
      }
      pp_hop<<<1,1,0,b.stream>>>(v,b.hop);
      cudaGraph_t graph;CU(cudaStreamEndCapture(b.stream,&graph));b.root=instantiate(graph,false);
    } else if(mode=="b2") {
      CU(cudaStreamBeginCapture(b.stream,cudaStreamCaptureModeThreadLocal));
      if(stage)nccl_recv();pp_begin<<<1,1,0,b.stream>>>(v,b.hop,false);if(stage==0)pp_normalize<<<batch,256,0,b.stream>>>(v);
      for(int layer=0;layer<15;++layer) {
        routing<<<1,1,0,b.stream>>>(v);pack<<<128,256,0,b.stream>>>(v);gemm_expert(b.blas,v,b.stream,true,-1,batch);
        combine<<<128,256,0,b.stream>>>(v);end_layer<<<1,1,0,b.stream>>>(v);
      }
      nccl_send();if(stage==0)nccl_recv();cudaGraph_t graph;CU(cudaStreamEndCapture(b.stream,&graph));b.root=instantiate(graph,false);
    } else if(mode=="d") {
      std::vector<cudaGraphExec_t> expert_handles(batch+1);
      for(int count=1;count<=batch;++count) {
        CU(cudaStreamBeginCapture(b.stream,cudaStreamCaptureModeThreadLocal));if(live)live_experts(v,b.stream,false,-1,count);else gemm_expert(b.blas,v,b.stream,false,-1,count);
        schedule_expert<<<1,1,0,b.stream>>>(v,true);cudaGraph_t graph;CU(cudaStreamEndCapture(b.stream,&graph));expert_handles[count]=instantiate(graph,true);
      }
      CU(cudaMemcpy(v.experts,expert_handles.data(),expert_handles.size()*sizeof(cudaGraphExec_t),cudaMemcpyHostToDevice));
      cudaGraphExec_t phases[3];void* va[]={&v};bool no=false;void* schedule_args[]={&v,&no};
      cudaGraph_t first;CU(cudaGraphCreate(&first,0));auto n=node(first,nullptr,(void*)routing,va);n=node(first,n,(void*)pack,va,128,256);node(first,n,(void*)schedule_expert,schedule_args);phases[0]=instantiate(first,true);
      cudaGraph_t last;CU(cudaGraphCreate(&last,0));n=node(last,nullptr,(void*)combine,va,128,256);n=node(last,n,(void*)end_layer,va);node(last,n,(void*)pp_schedule,va);phases[1]=instantiate(last,true);
      cudaGraph_t hop;CU(cudaGraphCreate(&hop,0));void* hop_args[]={&v,&b.hop};node(hop,nullptr,(void*)pp_hop,hop_args);phases[2]=instantiate(hop,true);
      CU(cudaMemcpy(v.phases,phases,sizeof(phases),cudaMemcpyHostToDevice));
      cudaGraph_t root;CU(cudaGraphCreate(&root,0));bool wait=stage!=0;void* begin_args[]={&v,&b.hop,&wait};n=node(root,nullptr,(void*)pp_begin,begin_args);if(stage==0)n=node(root,n,(void*)pp_normalize,va,batch,256);node(root,n,(void*)pp_launch,va);b.root=instantiate(root,true);
    }
    CU(cudaStreamSynchronize(b.stream));
  }
  auto reset=[&](){barrier();for(int m=0;m<M;++m){auto& v=mb[m].view;State s{};s.step=m-M;CU(cudaMemcpy(v.state,&s,sizeof(s),cudaMemcpyHostToDevice));CU(cudaMemset(v.base+layout.flags,0,16));
    if(stage==0){std::vector<float> x(size_t(batch)*H);for(size_t j=0;j<x.size();++j)x[j]=float(j%H%31+1)/4096.f+float(m+1)*.000001f;CU(cudaMemcpy(v.base+layout.x,x.data(),x.size()*4,cudaMemcpyHostToDevice));}}
    barrier();};
  uint64_t* clock;CU(cudaMalloc(&clock,2*sizeof(uint64_t)));cudaEvent_t started;CU(cudaEventCreate(&started));
  int round_index=0;
  auto host_arrival=[&](uint32_t* flag,uint32_t ticket){
    auto begin=std::chrono::steady_clock::now();
    while(__atomic_load_n(flag,__ATOMIC_ACQUIRE)!=ticket)
      spark::require(std::chrono::steady_clock::now()-begin<std::chrono::seconds(60),"host arrival timeout");
    std::atomic_thread_fence(std::memory_order_acquire);
  };
  auto run_round=[&](){
    uint32_t ticket=++round_index;
    clock_start<<<1,1,0,mb[0].stream>>>(clock);CU(cudaEventRecord(started,mb[0].stream));for(int m=1;m<M;++m)CU(cudaStreamWaitEvent(mb[m].stream,started));
    std::array<std::exception_ptr,M> errors{};
    auto submit=[&](int m){try {auto& b=mb[m];auto v=b.view;
      if(b.root){CU(cudaGraphLaunch(b.root,b.stream));++b.submissions;}
      else {
        if(stage&&host_rc)host_arrival((uint32_t*)(v.base+layout.flags),ticket);
        if(stage&&!host_rc){NC(ncclRecv(v.base+layout.x,size_t(batch)*H,ncclFloat,(stage+stages-1)%stages,b.comm,b.stream));++b.nccl_calls;}
        pp_begin<<<1,1,0,b.stream>>>(v,b.hop,false);++b.submissions;
        if(stage==0){pp_normalize<<<batch,256,0,b.stream>>>(v);++b.submissions;}
        for(int layer=0;layer<15;++layer) {
          routing<<<1,1,0,b.stream>>>(v);++b.submissions;
          CU(cudaMemcpyAsync(b.counts.data(),v.counts,(LOCAL+1)*sizeof(int),cudaMemcpyDeviceToHost,b.stream));CU(cudaStreamSynchronize(b.stream));++b.readbacks;
          pack<<<128,256,0,b.stream>>>(v);++b.submissions;
          for(int e=0;e<=LOCAL;++e)if(b.counts[e]){if(live){live_experts(v,b.stream,false,e,b.counts[e]);b.submissions+=2;}else {gemm_expert(b.blas,v,b.stream,false,e,b.counts[e]);b.submissions+=3;b.blas_calls+=3;}}
          combine<<<128,256,0,b.stream>>>(v);end_layer<<<1,1,0,b.stream>>>(v);b.submissions+=2;
        }
        if(host_rc) {
          CU(cudaStreamSynchronize(b.stream));
          auto offset=uint64_t(m*layout.bytes);auto flag=(uint32_t*)(v.base+layout.flags);
          __atomic_store_n(flag+2,ticket,__ATOMIC_RELEASE);
          outgoing->post(offset+layout.x,offset+layout.x,batch*H*4);
          outgoing->post(offset+layout.flags+8,offset+layout.flags,4);
          if(stage==0)host_arrival(flag,ticket);
        } else {
        NC(ncclSend(v.base+layout.x,size_t(batch)*H,ncclFloat,(stage+1)%stages,b.comm,b.stream));++b.nccl_calls;
        if(stage==0){NC(ncclRecv(v.base+layout.x,size_t(batch)*H,ncclFloat,stages-1,b.comm,b.stream));++b.nccl_calls;}
        }
      }
      CU(cudaGetLastError());CU(cudaEventRecord(b.done,b.stream));
    }catch(...){errors[m]=std::current_exception();}};
    if(mode=="b1"){std::array<std::thread,M> workers;for(int m=0;m<M;++m)workers[m]=std::thread(submit,m);for(auto& worker:workers)worker.join();}
    else for(int m=0;m<M;++m)submit(m);
    for(auto error:errors)if(error)std::rethrow_exception(error);
    for(int m=1;m<M;++m)CU(cudaStreamWaitEvent(mb[0].stream,mb[m].done));clock_stop<<<1,1,0,mb[0].stream>>>(clock);CU(cudaStreamSynchronize(mb[0].stream));
  };
  reset();run_round();barrier();reset();round_index=0;
  std::array<std::vector<float>,M> expected;
  for(int m=0;m<M;++m){expected[m].resize(size_t(batch)*H);for(size_t j=0;j<expected[m].size();++j)expected[m][j]=float(j%H%31+1)/4096.f+float(m+1)*.000001f;}
  auto totals=[&](){std::array<uint64_t,4> t{};for(auto& b:mb){t[0]+=b.submissions;t[1]+=b.readbacks;t[2]+=b.blas_calls;t[3]+=b.nccl_calls;}return t;};
  for(int trial=0;trial<samples;++trial) {
    barrier();auto before=totals();auto bytes=outgoing?outgoing->bytes():0,descriptors=outgoing?outgoing->descriptors():0;
    auto policy_before=outgoing?outgoing->policy_stats():spark::PolicyStats{};auto writes_before=outgoing?outgoing->verbs_writes():0;
    double cpu=spark::seconds(CLOCK_PROCESS_CPUTIME_ID),proxy_cpu=outgoing?outgoing->cpu_seconds():0;auto wall=std::chrono::steady_clock::now();
    run_round();double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall).count();
    cpu=spark::seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu;proxy_cpu=outgoing?outgoing->cpu_seconds()-proxy_cpu:0;auto after=totals();uint64_t timer[2];CU(cudaMemcpy(timer,clock,sizeof(timer),cudaMemcpyDeviceToHost));
    bool valid=true;double error=0;uint64_t weight_bytes=0,up_tiles=0,down_tiles=0;int state_error=0;
    for(int m=0;m<M;++m) {
      auto& v=mb[m].view;State state;CU(cudaMemcpy(&state,v.state,sizeof(state),cudaMemcpyDeviceToHost));valid&=state.layer==15&&state.step==trial*M+m&&state.error==0;state_error|=state.error;weight_bytes+=state.weight_bytes;up_tiles+=state.up_tiles;down_tiles+=state.down_tiles;
      std::vector<float> actual(size_t(batch)*H);CU(cudaMemcpy(actual.data(),v.base+layout.x,actual.size()*4,cudaMemcpyDeviceToHost));
      if(trial)normalize_reference(expected[m],batch);
      auto target=expected[m];advance_reference(target,batch,trial*M+m,(stage==0?stages:stage+1)*15,0,cdf);
      for(size_t j=0;j<actual.size();++j){double delta=std::abs(double(actual[j])-target[j]);error=std::max(error,delta);valid&=std::isfinite(actual[j])&&delta<1e-6+1e-3*std::abs(target[j]);}
      advance_reference(expected[m],batch,trial*M+m,stages*15,0,cdf);
    }
    auto policy_after=outgoing?outgoing->policy_stats():spark::PolicyStats{};
    bool all_valid=agree(valid);
    std::cout<<std::setprecision(12)<<"{\"experiment\":\""<<(stages==4?"e2":"e2-smoke")<<"\",\"mode\":\""<<mode<<"\",\"stage\":"<<stage<<",\"stages\":"<<stages<<",\"batch_per_microbatch\":"<<batch<<",\"microbatches\":4,\"layers_per_stage\":15,\"trial\":"<<trial
      <<",\"gemm_backend\":\""<<(live?"wmma-bf16-live-count":"cublas-batched-bf16")<<"\",\"stage0_loop_ns\":"<<(stage==0?std::to_string(timer[1]):"null")<<",\"local_wall_ms\":"<<wall_ms<<",\"process_cpu_seconds\":"<<cpu<<",\"proxy_cpu_seconds\":"<<proxy_cpu<<",\"proxy_core\":"<<(outgoing?outgoing->cpu():-1)
      <<",\"policy_calls\":"<<policy_after.calls-policy_before.calls<<",\"policy_ns\":"<<policy_after.ns-policy_before.ns<<",\"policy_direct\":"<<policy_after.direct-policy_before.direct<<",\"policy_chunked\":"<<policy_after.chunked-policy_before.chunked<<",\"policy_priority_sum\":"<<policy_after.priority_sum-policy_before.priority_sum<<",\"verbs_writes\":"<<(outgoing?outgoing->verbs_writes()-writes_before:0)<<",\"up_tiles\":"<<up_tiles<<",\"down_tiles\":"<<down_tiles<<",\"logical_weight_bytes\":"<<weight_bytes<<",\"local_weight_gbs\":"<<double(weight_bytes)/timer[1]<<",\"host_submission_calls\":"<<after[0]-before[0]<<",\"host_route_readbacks\":"<<after[1]-before[1]<<",\"cublas_host_calls\":"<<after[2]-before[2]<<",\"nccl_send_recv_calls\":"<<after[3]-before[3]
      <<",\"transport\":\""<<(use_rc?"rc":"nccl")<<"\",\"host_driven_transport\":"<<(host_rc?"true":"false")<<",\"rdma_payload_bytes\":"<<(outgoing?std::to_string(outgoing->bytes()-bytes):"null")<<",\"proxy_descriptors\":"<<(outgoing&&!host_rc?outgoing->descriptors()-descriptors:0)<<",\"host_rdma_writes\":"<<(host_rc?outgoing->descriptors()-descriptors:0)<<",\"wire_bytes\":null,\"state_error\":"<<state_error<<",\"max_abs_error\":"<<error<<",\"valid\":"<<(valid&&all_valid?"true":"false")<<"}"<<std::endl;
    if(!all_valid)throw std::runtime_error("pipeline reference validation failed");
  }
  barrier();
  for(auto& b:mb){for(auto e:b.execs)CU(cudaGraphExecDestroy(e));for(auto g:b.graphs)CU(cudaGraphDestroy(g));if(b.comm)NC(ncclCommDestroy(b.comm));free_gemm(b.view);BL(cublasDestroy(b.blas));CU(cudaFree(b.workspace));
    CU(cudaFree(b.view.routes));CU(cudaFree(b.view.counts));CU(cudaFree(b.view.tokens));CU(cudaFree(b.view.cdf));CU(cudaFree(b.view.state));CU(cudaFree(b.view.experts));CU(cudaFree(b.view.phases));CU(cudaEventDestroy(b.done));CU(cudaStreamDestroy(b.stream));}
  endpoints.clear();links.clear();if(lock)CU(cudaFreeHost(lock));CU(cudaFree(weights));CU(cudaFree(clock));CU(cudaEventDestroy(started));if(use_rc)CU(cudaFreeHost(arena));else CU(cudaFree(arena));return 0;
}catch(const std::exception& error){std::cerr<<"pipeline_decode: "<<error.what()<<"\n";return 1;}
