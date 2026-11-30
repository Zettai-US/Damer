#include "rc_transport.cuh"
#include <iostream>
#include <memory>
struct Buffer {uint32_t source[2048],received[2048],send_flag,receive_flag,send_ack,receive_ack;};
__global__ void exercise(Buffer* b,spark::Descriptor* q,int rank,int* failures) {
  for(int step=1;step<=64;++step) {
    for(int i=threadIdx.x;i<2048;i+=blockDim.x)b->source[i]=unsigned(step)*12345u+unsigned(rank)*777u+unsigned(i);
    __syncthreads();
    if(threadIdx.x==0) {
      b->send_flag=step;
      if(!spark::descriptor(q,offsetof(Buffer,source),offsetof(Buffer,received),sizeof(b->source)) ||
         !spark::descriptor(q,offsetof(Buffer,send_flag),offsetof(Buffer,receive_flag),4) ||
         !spark::arrival(&b->receive_flag,step,q))atomicAdd(failures,1);
    }
    __syncthreads();
    for(int i=threadIdx.x;i<2048;i+=blockDim.x)if(b->received[i]!=unsigned(step)*12345u+unsigned(1-rank)*777u+unsigned(i))atomicAdd(failures,1);
    __syncthreads();
    if(threadIdx.x==0) {
      b->send_ack=step;
      if(!spark::descriptor(q,offsetof(Buffer,send_ack),offsetof(Buffer,receive_ack),4) ||
         !spark::arrival(&b->receive_ack,step,q))atomicAdd(failures,1);
    }
    __syncthreads();
    if(spark::system_load(&q->error))return;
  }
}
int main(int argc,char** argv) try {
  if(argc!=5)throw std::runtime_error("usage: transport_probe RANK LOCAL_IP PEER_IP DEVICE");
  CU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync|cudaDeviceMapHost));
  int rank=std::stoi(argv[1]);spark::Bootstrap bootstrap(rank,argv[2],argv[3]);
  Buffer* b;CU(cudaHostAlloc(&b,sizeof(Buffer),cudaHostAllocMapped));std::memset(b,0,sizeof(Buffer));
  int* failures;CU(cudaMallocManaged(&failures,sizeof(int)));*failures=0;
  {
    spark::Proxy proxy(bootstrap,argv[4],b,sizeof(Buffer));bootstrap.barrier();
    auto cpu=spark::seconds(CLOCK_PROCESS_CPUTIME_ID),pcpu=proxy.cpu_seconds();
    exercise<<<1,256>>>(b,proxy.queue(),rank,failures);CU(cudaGetLastError());CU(cudaDeviceSynchronize());
    bool valid=*failures==0&&!proxy.queue()->error&&proxy.descriptors()==192;
    std::cout<<"{\"experiment\":\"transport_contract\",\"rank\":"<<rank<<",\"valid\":"<<(valid?"true":"false")
      <<",\"mismatches\":"<<*failures<<",\"proxy_error\":"<<proxy.queue()->error<<",\"descriptors\":"<<proxy.descriptors()
      <<",\"rdma_payload_bytes\":"<<proxy.bytes()<<",\"proxy_core\":"<<proxy.cpu()<<",\"proxy_cpu_seconds\":"<<proxy.cpu_seconds()-pcpu
      <<",\"process_cpu_seconds\":"<<spark::seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu<<"}\n";
    if(!valid)return 2;
  }
  CU(cudaFree(failures));CU(cudaFreeHost(b));return 0;
} catch(const std::exception& e) {std::cerr<<"transport_probe: "<<e.what()<<"\n";return 1;}
