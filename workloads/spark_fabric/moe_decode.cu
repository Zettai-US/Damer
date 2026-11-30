#include "cublas_moe.cuh"
#include "wmma_moe.cuh"
#include <nccl.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#define NC(x) do {auto nccl_status_=(x);if(nccl_status_!=ncclSuccess)throw std::runtime_error(std::string(#x)+": "+ncclGetErrorString(nccl_status_));}while(0)
using namespace moe;
static cudaGraphNode_t kernel(cudaGraph_t g,cudaGraphNode_t dep,void* f,void** args,dim3 grid,dim3 block) {
  cudaKernelNodeParams p{};p.func=f;p.gridDim=grid;p.blockDim=block;p.kernelParams=args;cudaGraphNode_t n;
  CU(cudaGraphAddKernelNode(&n,g,dep?&dep:nullptr,dep?1:0,&p));return n;
}
__global__ void start_phases(View v) {
  if(threadIdx.x==0){auto e=cudaGraphLaunch(v.phases[0],cudaStreamGraphTailLaunch);if(e!=cudaSuccess)v.state->error=int(e);}
}
int main(int argc,char** argv) try {
  std::string mode="b1",backend="auto",local,peer,device;int rank=-1,batch=1,layers=60,samples=5;
  for(int i=1;i<argc;++i) {
    std::string key=argv[i];if(++i==argc)throw std::runtime_error("missing option value");std::string val=argv[i];
    if(key=="--expert-backend")backend=val;else if(key=="--mode")mode=val;else if(key=="--local")local=val;else if(key=="--peer")peer=val;else if(key=="--device")device=val;
    else if(key=="--rank")rank=std::stoi(val);else if(key=="--batch")batch=std::stoi(val);else if(key=="--layers")layers=std::stoi(val);else if(key=="--samples")samples=std::stoi(val);else throw std::runtime_error("unknown option");
  }
  if(backend=="auto")backend=mode=="b2s"?"wmma":"cublas";
  bool live=backend=="wmma",use_rc=mode=="d"||mode=="b2s";
  if((backend!="wmma"&&backend!="cublas")||(mode=="b2s"&&!live))throw std::runtime_error("invalid expert backend");
  if((mode!="b1"&&mode!="b2"&&mode!="b2s"&&mode!="d")||rank<0||rank>1||batch<1||batch>256||layers<1||layers>60||samples<1||samples>100)throw std::runtime_error("invalid configuration");
  CU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync|cudaDeviceMapHost));
  spark::Bootstrap bootstrap(rank,local,peer);
  View v{nullptr,Layout(batch),rank,layers};v.padded=mode=="b2";v.count_skipping=live;
  if(live&&v.padded)throw std::runtime_error("B2 capacity baseline requires cuBLAS");
  allocate_gemm(v);
  if(use_rc) {CU(cudaHostAlloc(&v.base,v.layout.bytes,cudaHostAllocMapped));std::memset(v.base,0,v.layout.bytes);}
  else {CU(cudaMalloc(&v.base,v.layout.bytes));CU(cudaMemset(v.base,0,v.layout.bytes));}
  CU(cudaMalloc(&v.routes,size_t(batch)*K*sizeof(int)));CU(cudaMalloc(&v.counts,(LOCAL+1)*sizeof(int)));
  CU(cudaMalloc(&v.tokens,size_t(LOCAL+1)*batch*sizeof(int)));CU(cudaMalloc(&v.cdf,E*sizeof(float)));CU(cudaMalloc(&v.state,sizeof(State)));
  auto cdf=zipf_cdf();CU(cudaMemcpy(v.cdf,cdf.data(),E*sizeof(float),cudaMemcpyHostToDevice));
  CU(cudaMalloc(&v.weights,uint64_t(LOCAL+1)*3*H*I*sizeof(__nv_bfloat16)));
  CU(cudaMalloc(&v.experts,(batch+1)*sizeof(cudaGraphExec_t)));CU(cudaMalloc(&v.phases,2*sizeof(cudaGraphExec_t)));
  cudaStream_t stream;CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  fill_weights<<<4096,256,0,stream>>>(v);CU(cudaGetLastError());CU(cudaStreamSynchronize(stream));
  std::unique_ptr<spark::Proxy> proxy;ncclComm_t comm=nullptr;
  if(use_rc) {proxy=std::make_unique<spark::Proxy>(bootstrap,device,v.base,v.layout.bytes);v.queue=proxy->queue();}
  else {
    ncclUniqueId id{};if(rank==0)NC(ncclGetUniqueId(&id));bootstrap.broadcast(&id,sizeof(id),rank);NC(ncclCommInitRank(&comm,2,id,rank));
    NC(ncclGroupStart());NC(ncclSend(v.base,1,ncclFloat,1-rank,comm,stream));NC(ncclRecv(v.base+4,1,ncclFloat,1-rank,comm,stream));NC(ncclGroupEnd());CU(cudaStreamSynchronize(stream));
  }
  cublasHandle_t blas;BL(cublasCreate(&blas));BL(cublasSetStream(blas,stream));
  void* blas_workspace;CU(cudaMalloc(&blas_workspace,32*1024*1024));
  BL(cublasSetWorkspace(blas,blas_workspace,32*1024*1024));
  int blas_version;BL(cublasGetVersion(blas,&blas_version));
  std::vector<cudaGraph_t> graphs;std::vector<cudaGraphExec_t> execs;cudaGraphExec_t executable=nullptr;
  auto create=[&](){cudaGraph_t g;CU(cudaGraphCreate(&g,0));graphs.push_back(g);return g;};
  auto instantiate=[&](cudaGraph_t g,bool device_launch){cudaGraphExec_t e;CU(cudaGraphInstantiate(&e,g,device_launch?cudaGraphInstantiateFlagDeviceLaunch:0));execs.push_back(e);CU(cudaGraphUpload(e,stream));return e;};
  auto grouped_experts=[&](){gemm_expert(blas,v,stream,true,-1,batch);};
  auto dense_exchange=[&](bool combining) {
    NC(ncclGroupStart());
    if(!combining) {
      size_t count=size_t(LOCAL)*batch*H;
      NC(ncclSend(v.base+v.layout.send,count,ncclBfloat16,1-rank,comm,stream));
      NC(ncclRecv(v.base+v.layout.dispatch+size_t(1-rank)*count*2,count,ncclBfloat16,1-rank,comm,stream));
    } else {
      size_t count=size_t(LOCAL)*batch*H;
      NC(ncclSend(v.base+v.layout.output+size_t(rank)*count*4,count,ncclFloat,1-rank,comm,stream));
      NC(ncclRecv(v.base+v.layout.output+size_t(1-rank)*count*4,count,ncclFloat,1-rank,comm,stream));
    }
    NC(ncclGroupEnd());
  };
  if(mode=="b2s") {
    CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));begin_step<<<1,256,0,stream>>>(v);
    for(int layer=0;layer<layers;++layer) {
      routing<<<1,1,0,stream>>>(v);pack<<<128,256,0,stream>>>(v);
      exchange_descriptors<<<1,1,0,stream>>>(v,false);
      live_experts(v,stream,true,-1,batch);
      exchange_descriptors<<<1,1,0,stream>>>(v,true);
      combine<<<128,256,0,stream>>>(v);end_layer<<<1,1,0,stream>>>(v);
    }
    cudaGraph_t g;CU(cudaStreamEndCapture(stream,&g));graphs.push_back(g);executable=instantiate(g,false);
  } else if(mode=="b2") {
    CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));begin_step<<<1,256,0,stream>>>(v);
    for(int layer=0;layer<layers;++layer) {
      routing<<<1,1,0,stream>>>(v);pack<<<128,256,0,stream>>>(v);dense_exchange(false);grouped_experts();dense_exchange(true);
      combine<<<128,256,0,stream>>>(v);end_layer<<<1,1,0,stream>>>(v);
    }
    cudaGraph_t g;CU(cudaStreamEndCapture(stream,&g));graphs.push_back(g);executable=instantiate(g,false);
  } else if(mode=="d") {
    bool no=false,yes=true;void* va[]={&v};
    std::vector<cudaGraphExec_t> expert_handles(batch+1);
    for(int count=1;count<=batch;++count) {
      CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
      if(live)live_experts(v,stream,false,-1,count);else gemm_expert(blas,v,stream,false,-1,count);
      schedule_expert<<<1,1,0,stream>>>(v,true);
      cudaGraph_t g;CU(cudaStreamEndCapture(stream,&g));graphs.push_back(g);
      expert_handles[count]=instantiate(g,true);
    }
    CU(cudaMemcpy(v.experts,expert_handles.data(),expert_handles.size()*sizeof(cudaGraphExec_t),cudaMemcpyHostToDevice));
    cudaGraphExec_t phases[2];
    auto first=create();auto n=kernel(first,nullptr,(void*)routing,va,dim3(1),dim3(1));n=kernel(first,n,(void*)pack,va,dim3(128),dim3(256));
    void* dispatch_args[]={&v,&no};n=kernel(first,n,(void*)exchange_descriptors,dispatch_args,dim3(1),dim3(1));
    void* begin_args[]={&v,&no};kernel(first,n,(void*)schedule_expert,begin_args,dim3(1),dim3(1));phases[0]=instantiate(first,true);
    auto last=create();void* combine_args[]={&v,&yes};n=kernel(last,nullptr,(void*)exchange_descriptors,combine_args,dim3(1),dim3(1));
    n=kernel(last,n,(void*)combine,va,dim3(128),dim3(256));n=kernel(last,n,(void*)end_layer,va,dim3(1),dim3(1));kernel(last,n,(void*)schedule_layer,va,dim3(1),dim3(1));phases[1]=instantiate(last,true);
    CU(cudaMemcpy(v.phases,phases,sizeof(phases),cudaMemcpyHostToDevice));
    auto root=create();n=kernel(root,nullptr,(void*)begin_step,va,dim3(1),dim3(256));kernel(root,n,(void*)start_phases,va,dim3(1),dim3(1));executable=instantiate(root,true);
  }
  CU(cudaStreamSynchronize(stream));
  std::vector<int> host_routes(batch*K),host_counts(LOCAL+1);
  uint64_t submissions=0,route_reads=0,nccl_calls=0,blas_calls=0;
  auto sparse_exchange=[&](bool combining) {
    NC(ncclGroupStart());
    for(int e=0;e<E;++e)for(int t=0;t<batch;++t) {
      if(e/LOCAL==t%2)continue;bool selected=false;for(int k=0;k<K;++k)if(host_routes[t*K+k]==e)selected=true;if(!selected)continue;
      bool sending=combining?(e/LOCAL==rank):(t%2==rank);size_t offset;
      ncclDataType_t dtype;size_t count=H;
      if(combining){offset=v.layout.output+(size_t(e)*batch+t)*H*4;dtype=ncclFloat;}
      else {offset=sending?v.layout.send+(size_t(e%LOCAL)*batch+t)*H*2:
        v.layout.dispatch+((size_t(t%2)*LOCAL+e%LOCAL)*batch+t)*H*2;dtype=ncclBfloat16;}
      if(sending)NC(ncclSend(v.base+offset,count,dtype,1-rank,comm,stream));else NC(ncclRecv(v.base+offset,count,dtype,1-rank,comm,stream));++nccl_calls;
    }
    NC(ncclGroupEnd());
  };
  auto submit=[&]() {
    if(executable) {CU(cudaGraphLaunch(executable,stream));++submissions;return;}
    begin_step<<<1,256,0,stream>>>(v);++submissions;
    for(int layer=0;layer<layers;++layer) {
      routing<<<1,1,0,stream>>>(v);++submissions;
      CU(cudaMemcpyAsync(host_routes.data(),v.routes,host_routes.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
      CU(cudaMemcpyAsync(host_counts.data(),v.counts,host_counts.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));CU(cudaStreamSynchronize(stream));route_reads+=2;
      pack<<<128,256,0,stream>>>(v);++submissions;sparse_exchange(false);
      for(int e=0;e<=LOCAL;++e)if(host_counts[e]) {
        if(live){live_experts(v,stream,false,e,host_counts[e]);submissions+=2;}
        else {gemm_expert(blas,v,stream,false,e,host_counts[e]);submissions+=3;blas_calls+=3;}
      }
      sparse_exchange(true);combine<<<128,256,0,stream>>>(v);end_layer<<<1,1,0,stream>>>(v);submissions+=2;
    }
  };
  auto reset=[&](){State s{};s.step=-1;CU(cudaMemcpy(v.state,&s,sizeof(s),cudaMemcpyHostToDevice));CU(cudaMemset(v.base+v.layout.flags,0,16));bootstrap.barrier();};
  reset();submit();CU(cudaStreamSynchronize(stream));reset();
  cudaEvent_t start,stop;CU(cudaEventCreate(&start));CU(cudaEventCreateWithFlags(&stop,cudaEventBlockingSync));
  for(int trial=0;trial<samples;++trial) {
    bootstrap.barrier();uint64_t calls_before=submissions,read_before=route_reads,nccl_before=nccl_calls,blas_before=blas_calls;
    double cpu=spark::seconds(CLOCK_PROCESS_CPUTIME_ID),proxy_cpu=proxy?proxy->cpu_seconds():0;
    uint64_t bytes=proxy?proxy->bytes():0,desc=proxy?proxy->descriptors():0;
    auto policy_before=proxy?proxy->policy_stats():spark::PolicyStats{};auto writes_before=proxy?proxy->verbs_writes():0;
    auto wall=std::chrono::steady_clock::now();CU(cudaEventRecord(start,stream));submit();CU(cudaGetLastError());CU(cudaEventRecord(stop,stream));CU(cudaEventSynchronize(stop));
    double cpu_seconds=spark::seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu,proxy_seconds=proxy?proxy->cpu_seconds()-proxy_cpu:0;
    double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall).count();float gpu_ms;CU(cudaEventElapsedTime(&gpu_ms,start,stop));
    auto policy_after=proxy?proxy->policy_stats():spark::PolicyStats{};
    State state{};CU(cudaMemcpy(&state,v.state,sizeof(state),cudaMemcpyDeviceToHost));
    std::vector<float> actual(size_t(batch)*H);CU(cudaMemcpy(actual.data(),v.base+v.layout.x,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
    auto expected=reference(batch,trial,layers,cdf);double error=0;bool valid=!state.error&&state.layer==layers&&state.step==trial;
    for(int t=0;t<batch;++t)if(t%2==rank)for(int h=0;h<H;++h){size_t j=size_t(t)*H+h;double delta=std::abs(double(actual[j])-expected[j]);error=std::max(error,delta);valid&=std::isfinite(actual[j])&&delta<1e-6+1e-3*std::abs(expected[j]);}
    std::cout<<std::setprecision(12)<<"{\"experiment\":\""<<(layers==60?"e1":"e1-smoke")<<"\",\"mode\":\""<<mode<<"\",\"rank\":"<<rank<<",\"batch\":"<<batch<<",\"layers\":"<<layers<<",\"trial\":"<<trial
      <<",\"gemm_backend\":\""<<(live?"wmma-bf16-live-count":"cublas-batched-bf16")<<"\",\"reference_reduction\":\"fp64-sum-fp32-activation\",\"cublas_version\":"<<blas_version<<",\"logical_weight_bytes\":"<<state.weight_bytes<<",\"effective_weight_gbs\":"<<double(state.weight_bytes)/double(state.elapsed_ns)<<",\"weight_gbps\":"<<double(state.weight_bytes)/double(state.elapsed_ns)<<",\"gpu_ms\":"<<gpu_ms<<",\"device_step_ns\":"<<state.elapsed_ns<<",\"wall_ms\":"<<wall_ms<<",\"process_cpu_seconds\":"<<cpu_seconds<<",\"proxy_cpu_seconds\":"<<proxy_seconds
      <<",\"proxy_core\":"<<(proxy?proxy->cpu():-1)<<",\"proxy_descriptors\":"<<(proxy?proxy->descriptors()-desc:0)<<",\"rdma_payload_bytes\":"<<(proxy?std::to_string(proxy->bytes()-bytes):"null")
      <<",\"policy_calls\":"<<policy_after.calls-policy_before.calls<<",\"policy_ns\":"<<policy_after.ns-policy_before.ns<<",\"policy_direct\":"<<policy_after.direct-policy_before.direct<<",\"policy_chunked\":"<<policy_after.chunked-policy_before.chunked<<",\"policy_priority_sum\":"<<policy_after.priority_sum-policy_before.priority_sum<<",\"verbs_writes\":"<<(proxy?proxy->verbs_writes()-writes_before:0)<<",\"up_tiles\":"<<state.up_tiles<<",\"down_tiles\":"<<state.down_tiles<<",\"cublas_host_calls\":"<<blas_calls-blas_before<<",\"host_submission_calls\":"<<submissions-calls_before<<",\"host_route_readbacks\":"<<route_reads-read_before<<",\"nccl_send_recv_calls\":"<<nccl_calls-nccl_before
      <<",\"wire_bytes\":null,\"state_error\":"<<state.error<<",\"max_abs_error\":"<<error<<",\"valid\":"<<(valid?"true":"false")<<"}"<<std::endl;
    if(!bootstrap.exchange(int(valid))||!valid)throw std::runtime_error("reference validation failed");
  }
  for(auto e:execs)CU(cudaGraphExecDestroy(e));for(auto g:graphs)CU(cudaGraphDestroy(g));
  free_gemm(v);BL(cublasDestroy(blas));CU(cudaFree(blas_workspace));
  proxy.reset();if(comm)NC(ncclCommDestroy(comm));
  CU(cudaFree(v.routes));CU(cudaFree(v.counts));CU(cudaFree(v.tokens));CU(cudaFree(v.cdf));CU(cudaFree(v.state));CU(cudaFree(v.weights));CU(cudaFree(v.experts));CU(cudaFree(v.phases));if(use_rc)CU(cudaFreeHost(v.base));else CU(cudaFree(v.base));CU(cudaEventDestroy(start));CU(cudaEventDestroy(stop));CU(cudaStreamDestroy(stream));return 0;
} catch(const std::exception& e){std::cerr<<"moe_decode: "<<e.what()<<"\n";return 1;}
