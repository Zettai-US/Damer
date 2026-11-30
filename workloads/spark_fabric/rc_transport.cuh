#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sched.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <mutex>
#include <algorithm>
#include "descriptor_policy_loader.h"

#ifndef CU
#define CU(x) do { auto cuda_status_=(x); if(cuda_status_!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(cuda_status_)); } while(0)
#endif
namespace spark {
inline void require(bool b,const char* message) { if(!b)throw std::runtime_error(std::string(message)+": "+std::strerror(errno)); }
inline double seconds(clockid_t id) { timespec t{};require(clock_gettime(id,&t)==0,"clock");return t.tv_sec+t.tv_nsec*1e-9; }
inline void transfer(int fd,void* p,size_t n,bool sending) {
  char* b=(char*)p;
  while(n) { auto k=sending ? ::send(fd,b,n,MSG_NOSIGNAL) : ::recv(fd,b,n,MSG_WAITALL);require(k>0,"bootstrap transfer");b+=k;n-=k; }
}
class Bootstrap {
  int fd_=-1;
 public:
  Bootstrap(int rank,const std::string& local,const std::string& peer,int port=19473) {
    sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(port);
    if(rank==0) {
      int listener=socket(AF_INET,SOCK_STREAM,0),one=1;require(listener>=0,"socket");
      setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));inet_pton(AF_INET,local.c_str(),&a.sin_addr);
      require(bind(listener,(sockaddr*)&a,sizeof(a))==0,"bind");require(listen(listener,1)==0,"listen");
      fd_=accept(listener,nullptr,nullptr);close(listener);require(fd_>=0,"accept");
    } else {
      inet_pton(AF_INET,peer.c_str(),&a.sin_addr);
      for(int i=0;i<240;++i) {fd_=socket(AF_INET,SOCK_STREAM,0);if(connect(fd_,(sockaddr*)&a,sizeof(a))==0)break;
        close(fd_);fd_=-1;std::this_thread::sleep_for(std::chrono::milliseconds(250));}
      require(fd_>=0,"connect");
    }
    timeval tv{120,0};setsockopt(fd_,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
  }
  ~Bootstrap() {if(fd_>=0)close(fd_);}
  template<class T> T exchange(T x) {T y{};transfer(fd_,&x,sizeof(x),true);transfer(fd_,&y,sizeof(y),false);return y;}
  void broadcast(void* p,size_t n,int rank) {transfer(fd_,p,n,rank==0);}
  void barrier() {require(exchange(1)==1,"barrier");}
};
struct Descriptor {
  uint64_t source_offset,destination_offset;
  uint32_t bytes,produced,consumed,error,stop;
};
__device__ inline uint64_t global_ns() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ inline uint32_t system_load(uint32_t* p) {return cuda::atomic_ref<uint32_t,cuda::thread_scope_system>(*p).load(cuda::memory_order_acquire);}
__device__ inline void system_store(uint32_t* p,uint32_t x) {cuda::atomic_ref<uint32_t,cuda::thread_scope_system>(*p).store(x,cuda::memory_order_release);}
__device__ inline bool descriptor(Descriptor* q,uint64_t source,uint64_t destination,uint32_t bytes) {
  if(system_load(&q->error))return false;
  uint32_t sequence=system_load(&q->produced)+1;
  q->source_offset=source;q->destination_offset=destination;q->bytes=bytes;
  system_store(&q->produced,sequence);
  auto start=global_ns();
  while(system_load(&q->consumed)!=sequence) {
    if(system_load(&q->error))return false;
    if(global_ns()-start>10000000000ULL) {system_store(&q->error,1);return false;}
    __nanosleep(64);
  }
  return true;
}
__device__ inline bool arrival(uint32_t* flag,uint32_t expected,Descriptor* q) {
  auto start=global_ns();
  while(*reinterpret_cast<volatile uint32_t*>(flag)!=expected) {
    if(system_load(&q->error))return false;
    if(global_ns()-start>10000000000ULL) {system_store(&q->error,2);return false;}
    __nanosleep(64);
  }
  __threadfence_system();return true;
}
class Proxy {
  ibv_context* ctx_=nullptr;ibv_pd* pd_=nullptr;ibv_cq* cq_=nullptr;ibv_qp* qp_=nullptr;ibv_mr* mr_=nullptr;
  std::mutex post_mutex_;
  Descriptor* q_=nullptr;std::thread thread_;clockid_t thread_clock_{};
  char* base_;size_t size_;uint64_t remote_;uint32_t rkey_;
  std::atomic<uint64_t> descriptors_{0},bytes_{0};std::atomic<int> pinned_cpu_{-1};
  std::atomic<uint64_t> verbs_writes_{0};DescriptorPolicy policy_;
  void run() {
    cpu_set_t allowed;CPU_ZERO(&allowed);
    if(sched_getaffinity(0,sizeof(allowed),&allowed)!=0) {__atomic_store_n(&q_->error,3,__ATOMIC_RELEASE);return;}
    int cpu=-1;for(int i=0;i<CPU_SETSIZE;++i)if(CPU_ISSET(i,&allowed)){cpu=i;break;}
    cpu_set_t one;CPU_ZERO(&one);if(cpu>=0)CPU_SET(cpu,&one);
    if(cpu<0||pthread_setaffinity_np(pthread_self(),sizeof(one),&one)!=0) {__atomic_store_n(&q_->error,4,__ATOMIC_RELEASE);return;}
    pinned_cpu_=cpu;
    while(!__atomic_load_n(&q_->stop,__ATOMIC_ACQUIRE)) {
      auto produced=__atomic_load_n(&q_->produced,__ATOMIC_ACQUIRE);
      if(produced==__atomic_load_n(&q_->consumed,__ATOMIC_RELAXED)) {std::this_thread::yield();continue;}
      uint64_t src=q_->source_offset,dst=q_->destination_offset;uint32_t n=q_->bytes;
      if(src>size_||dst>size_||n>size_-src||n>size_-dst) {__atomic_store_n(&q_->error,5,__ATOMIC_RELEASE);break;}
      try {post(src,dst,n);}catch(...) {__atomic_store_n(&q_->error,7,__ATOMIC_RELEASE);break;}
      __atomic_store_n(&q_->consumed,produced,__ATOMIC_RELEASE);
    }
  }
 public:
  Proxy(Bootstrap& bootstrap,const std::string& device,void* buffer,size_t size,bool active=true):base_((char*)buffer),size_(size) {
    int count;auto list=ibv_get_device_list(&count);require(list,"verbs list");
    for(int i=0;i<count;++i)if(device==ibv_get_device_name(list[i]))ctx_=ibv_open_device(list[i]);ibv_free_device_list(list);require(ctx_,"verbs device");
    pd_=ibv_alloc_pd(ctx_);require(pd_,"pd");cq_=ibv_create_cq(ctx_,32,nullptr,nullptr,0);require(cq_,"cq");
    ibv_qp_init_attr qa{};qa.qp_type=IBV_QPT_RC;qa.send_cq=cq_;qa.recv_cq=cq_;qa.cap.max_send_wr=32;qa.cap.max_recv_wr=1;qa.cap.max_send_sge=1;qa.cap.max_recv_sge=1;
    qp_=ibv_create_qp(pd_,&qa);require(qp_,"qp");mr_=ibv_reg_mr(pd_,base_,size_,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);require(mr_,"register pinned payload");
    struct Endpoint {uint32_t qpn,rkey;uint64_t address;ibv_gid gid;};Endpoint local{qp_->qp_num,mr_->rkey,uint64_t(base_),{}};
    require(ibv_query_gid(ctx_,1,3,&local.gid)==0,"gid 3");auto peer=bootstrap.exchange(local);remote_=peer.address;rkey_=peer.rkey;
    ibv_qp_attr a{};a.qp_state=IBV_QPS_INIT;a.pkey_index=0;a.port_num=1;a.qp_access_flags=IBV_ACCESS_REMOTE_WRITE;
    require(ibv_modify_qp(qp_,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS)==0,"qp init");
    a={};a.qp_state=IBV_QPS_RTR;a.path_mtu=IBV_MTU_4096;a.dest_qp_num=peer.qpn;a.rq_psn=0;a.max_dest_rd_atomic=1;a.min_rnr_timer=12;
    a.ah_attr.is_global=1;a.ah_attr.port_num=1;a.ah_attr.grh.dgid=peer.gid;a.ah_attr.grh.sgid_index=3;a.ah_attr.grh.hop_limit=1;
    require(ibv_modify_qp(qp_,&a,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER)==0,"qp rtr");
    a={};a.qp_state=IBV_QPS_RTS;a.timeout=14;a.retry_cnt=3;a.rnr_retry=3;a.sq_psn=0;a.max_rd_atomic=1;
    require(ibv_modify_qp(qp_,&a,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC)==0,"qp rts");
    CU(cudaHostAlloc(&q_,sizeof(Descriptor),cudaHostAllocMapped));std::memset(q_,0,sizeof(Descriptor));
    bootstrap.barrier();if(active) {thread_=std::thread([this]{run();});
      require(pthread_getcpuclockid(thread_.native_handle(),&thread_clock_)==0,"proxy clock");}
  }
  void post(uint64_t src,uint64_t dst,uint32_t n) {
    std::lock_guard<std::mutex> guard(post_mutex_);
    require(src<=size_&&dst<=size_&&n<=size_-src&&n<=size_-dst,"RDMA bounds");
    auto decision=policy_.choose(uint64_t(base_)+src,remote_+dst,n);
    uint32_t chunk=decision.path?decision.chunk_bytes:n;
    for(uint64_t offset=0;offset<n;offset+=chunk) {
      auto length=uint32_t(std::min(uint64_t(chunk),uint64_t(n)-offset));
      post_one(src+offset,dst+offset,length);
    }
    ++descriptors_;bytes_+=n;
  }
 private:
  void post_one(uint64_t src,uint64_t dst,uint32_t n) {
    ibv_sge sge{uint64_t(base_+src),n,mr_->lkey};ibv_send_wr wr{},*bad=nullptr;
    wr.sg_list=&sge;wr.num_sge=1;wr.opcode=IBV_WR_RDMA_WRITE;wr.send_flags=IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr=remote_+dst;wr.wr.rdma.rkey=rkey_;
    require(ibv_post_send(qp_,&wr,&bad)==0,"RDMA post");
    auto begin=std::chrono::steady_clock::now();
    for(;;) {
      ibv_wc wc{};int k=ibv_poll_cq(cq_,1,&wc);
      require(k>=0&&(k==0||wc.status==IBV_WC_SUCCESS),"RDMA completion");
      if(k)break;
      require(std::chrono::steady_clock::now()-begin<std::chrono::seconds(8),"RDMA completion timeout");
    }
    ++verbs_writes_;
  }
 public:
  PolicyStats policy_stats() const {return policy_.stats();}
  uint64_t verbs_writes() const {return verbs_writes_.load();}
  Descriptor* queue() const {return q_;}
  double cpu_seconds() const {return thread_.joinable()?seconds(thread_clock_):0;}
  uint64_t descriptors() const {return descriptors_.load();}uint64_t bytes() const {return bytes_.load();}
  int cpu() const {return pinned_cpu_.load();}
  ~Proxy() {
    if(q_)__atomic_store_n(&q_->stop,1,__ATOMIC_RELEASE);if(thread_.joinable())thread_.join();
    if(qp_)ibv_destroy_qp(qp_);if(cq_)ibv_destroy_cq(cq_);if(mr_)ibv_dereg_mr(mr_);if(pd_)ibv_dealloc_pd(pd_);if(ctx_)ibv_close_device(ctx_);if(q_)cudaFreeHost(q_);
  }
};
} // namespace spark
