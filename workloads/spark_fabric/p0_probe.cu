#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CU(x) do { auto e=(x); if(e!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e)); } while(0)
static std::string stage="startup";
struct Allocation { void* p; size_t n; };
static std::vector<Allocation> allocations;
static void* queue_alloc(size_t n, void*) {
  void* p=nullptr;
  if(cudaHostAlloc(&p,n,cudaHostAllocMapped)!=cudaSuccess) return nullptr;
  allocations.push_back({p,n});
  std::memset(p,0,n);
  return p;
}
static void queue_free(void* p,void*) { cudaFreeHost(p); }
static bool pinned(void* p,size_t n) {
  for(auto a:allocations) if(uintptr_t(p)>=uintptr_t(a.p) && uintptr_t(p)+n<=uintptr_t(a.p)+a.n) return true;
  return false;
}
static void check(bool b,const char* s) { if(!b) throw std::runtime_error(std::string(s)+": "+std::strerror(errno)); }
static void transfer(int fd,void* p,size_t n,bool send) {
  char* b=(char*)p;
  while(n) { auto k=send ? ::send(fd,b,n,MSG_NOSIGNAL) : ::recv(fd,b,n,MSG_WAITALL); check(k>0,"bootstrap transfer"); b+=k;n-=k; }
}
template<class T> T exchange(int fd,T x) { T y{};transfer(fd,&x,sizeof(x),true);transfer(fd,&y,sizeof(y),false);return y; }
struct Endpoint { uint32_t qpn,rkey; uint64_t address; ibv_gid gid; };
struct Result { int cq_seen,cq_opcode,received; };
__device__ uint32_t be32(uint32_t x) { return __byte_perm(x,0,0x0123); }
__device__ uint64_t be64(uint64_t x) { return (uint64_t(be32(uint32_t(x)))<<32)|be32(uint32_t(x>>32)); }
__device__ unsigned long long nanos() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void post_write(volatile uint32_t* sq,volatile uint32_t* db,volatile uint64_t* uar,
                           volatile unsigned char* cq,int cqe_size,uint32_t qpn,uint32_t lkey,
                           uint64_t src,uint64_t remote,uint32_t rkey,volatile uint64_t* incoming,
                           uint64_t expected,unsigned long long ticks,Result* out) {
  if(threadIdx.x||blockIdx.x) return;
  for(int i=0;i<16;++i) sq[i]=0;
  sq[0]=be32(0x08); // RDMA_WRITE, WQE counter zero.
  sq[1]=be32((qpn<<8)|3); // Three 16-byte segments.
  sq[2]=be32(0x08); // CQ update in control byte 11.
  *reinterpret_cast<volatile uint64_t*>(sq+4)=be64(remote);
  sq[6]=be32(rkey);
  sq[8]=be32(8); sq[9]=be32(lkey);
  *reinterpret_cast<volatile uint64_t*>(sq+10)=be64(src);
  __threadfence_system();
  db[1]=be32(1);
  __threadfence_system();
  uint64_t bell=*reinterpret_cast<volatile uint64_t*>(sq);
  asm volatile("st.relaxed.mmio.sys.global.u64 [%0], %1;" :: "l"(uar),"l"(bell) : "memory");
  auto start=nanos();
  volatile unsigned char* cqe=cq+cqe_size-64;
  while(nanos()-start<ticks) {
    auto own=cqe[63];
    if((own&1)==0 && (own>>4)!=15) { out->cq_seen=1;out->cq_opcode=own>>4; }
    if(*incoming==expected) out->received=1;
    if(out->cq_seen && out->received) break;
  }
  __threadfence_system();
}
int main(int argc,char** argv) try {
  if(argc!=5) throw std::runtime_error("usage: p0_probe RANK LOCAL_IP PEER_IP DEVICE");
  int rank=std::stoi(argv[1]); std::string local=argv[2],peer=argv[3],name=argv[4];
  CU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync|cudaDeviceMapHost));
  CU(cudaFree(nullptr));
  stage="bootstrap";
  int fd=-1,listener=-1;
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(19471);
  if(rank==0) {
    listener=socket(AF_INET,SOCK_STREAM,0);check(listener>=0,"socket");
    int one=1;setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    inet_pton(AF_INET,local.c_str(),&addr.sin_addr);
    check(bind(listener,(sockaddr*)&addr,sizeof(addr))==0,"bind");check(listen(listener,1)==0,"listen");
    fd=accept(listener,nullptr,nullptr);check(fd>=0,"accept");
  } else {
    inet_pton(AF_INET,peer.c_str(),&addr.sin_addr);
    for(int i=0;i<120;++i) {
      fd=socket(AF_INET,SOCK_STREAM,0);
      if(connect(fd,(sockaddr*)&addr,sizeof(addr))==0) break;
      close(fd);fd=-1;std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    check(fd>=0,"connect");
  }
  timeval tv{30,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
  stage="queues";
  int count;auto devices=ibv_get_device_list(&count);check(devices,"device list");
  ibv_context* ctx=nullptr;
  for(int i=0;i<count;++i) if(name==ibv_get_device_name(devices[i])) ctx=ibv_open_device(devices[i]);
  check(ctx,"open device");
  mlx5dv_ctx_allocators alloc{queue_alloc,queue_free,nullptr};
  check(mlx5dv_set_context_attr(ctx,MLX5DV_CTX_ATTR_BUF_ALLOCATORS,&alloc)==0,"queue allocators");
  auto pd=ibv_alloc_pd(ctx);check(pd,"pd");
  auto cq=ibv_create_cq(ctx,16,nullptr,nullptr,0);check(cq,"cq");
  ibv_qp_init_attr qa{};qa.send_cq=cq;qa.recv_cq=cq;qa.qp_type=IBV_QPT_RC;
  qa.cap.max_send_wr=16;qa.cap.max_recv_wr=1;qa.cap.max_send_sge=1;qa.cap.max_recv_sge=1;
  auto qp=ibv_create_qp(pd,&qa);check(qp,"qp");
  uint64_t* data;CU(cudaHostAlloc(&data,4096,cudaHostAllocMapped));std::memset(data,0,4096);
  data[0]=0x123456789abc0000ULL+rank;
  auto mr=ibv_reg_mr(pd,data,4096,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);check(mr,"register payload");
  Endpoint ep{qp->qp_num,mr->rkey,uint64_t(data+1),{}};
  check(ibv_query_gid(ctx,1,3,&ep.gid)==0,"gid index 3");
  auto other=exchange(fd,ep);
  ibv_qp_attr a{};a.qp_state=IBV_QPS_INIT;a.pkey_index=0;a.port_num=1;a.qp_access_flags=IBV_ACCESS_REMOTE_WRITE;
  check(ibv_modify_qp(qp,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS)==0,"init");
  a={};a.qp_state=IBV_QPS_RTR;a.path_mtu=IBV_MTU_4096;a.dest_qp_num=other.qpn;a.rq_psn=0;
  a.max_dest_rd_atomic=1;a.min_rnr_timer=12;a.ah_attr.is_global=1;a.ah_attr.port_num=1;
  a.ah_attr.grh.dgid=other.gid;a.ah_attr.grh.sgid_index=3;a.ah_attr.grh.hop_limit=1;
  check(ibv_modify_qp(qp,&a,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER)==0,"rtr");
  a={};a.qp_state=IBV_QPS_RTS;a.timeout=14;a.retry_cnt=3;a.rnr_retry=3;a.sq_psn=0;a.max_rd_atomic=1;
  check(ibv_modify_qp(qp,&a,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC)==0,"rts");
  mlx5dv_qp dvq{};mlx5dv_cq dvc{};mlx5dv_obj obj{};obj.qp.in=qp;obj.qp.out=&dvq;obj.cq.in=cq;obj.cq.out=&dvc;
  check(mlx5dv_init_obj(&obj,MLX5DV_OBJ_QP|MLX5DV_OBJ_CQ)==0,"direct verbs");
  bool sq_pinned=pinned(dvq.sq.buf,size_t(dvq.sq.wqe_cnt)*dvq.sq.stride);
  bool cq_pinned=pinned(dvc.buf,size_t(dvc.cqe_cnt)*dvc.cqe_size);
  check(sq_pinned&&cq_pinned,"queues must use cudaHostAlloc");
  stage="doorbell_mapping";
  size_t page=sysconf(_SC_PAGESIZE);void* base=(void*)(uintptr_t(dvq.bf.reg)&~(page-1));
  auto mapping=cudaHostRegister(base,page,cudaHostRegisterIoMemory|cudaHostRegisterMapped);
  std::cerr<<"cudaHostRegister IoMemory|Mapped: "<<int(mapping)<<" "<<cudaGetErrorString(mapping)<<"\n";
  bool mapped=mapping==cudaSuccess;
  void* uar=nullptr;
  if(mapped) CU(cudaHostGetDevicePointer(&uar,base,0));
  int other_mapped=exchange(fd,int(mapped));
  Result result{};
  if(mapped&&other_mapped) {
    stage="gpu_post";
    auto dbbase=(void*)(uintptr_t(dvq.dbrec)&~(page-1));
    bool db_pinned=pinned(dvq.dbrec,8);
    if(!db_pinned) CU(cudaHostRegister(dbbase,page,cudaHostRegisterMapped));
    void *dbdev,*sqdev,*cqdev,*datadev;
    CU(cudaHostGetDevicePointer(&dbdev,dvq.dbrec,0));
    CU(cudaHostGetDevicePointer(&sqdev,dvq.sq.buf,0));
    CU(cudaHostGetDevicePointer(&cqdev,dvc.buf,0));
    CU(cudaHostGetDevicePointer(&datadev,data,0));
    Result* rd;CU(cudaMalloc(&rd,sizeof(Result)));CU(cudaMemset(rd,0,sizeof(Result)));
    
    exchange(fd,1);
    post_write<<<1,1>>>((uint32_t*)sqdev,(uint32_t*)dbdev,
      (uint64_t*)((char*)uar+(uintptr_t(dvq.bf.reg)-uintptr_t(base))),
      (unsigned char*)cqdev,dvc.cqe_size,qp->qp_num,mr->lkey,uint64_t(data),other.address,other.rkey,
      (uint64_t*)datadev+1,0x123456789abc0000ULL+(1-rank),5000000000ULL,rd);
    CU(cudaGetLastError());CU(cudaDeviceSynchronize());CU(cudaMemcpy(&result,rd,sizeof(result),cudaMemcpyDeviceToHost));
    CU(cudaFree(rd));
    if(!db_pinned) CU(cudaHostUnregister(dbbase));
  }
  bool success=mapped&&other_mapped&&result.cq_seen&&result.cq_opcode==0&&result.received;
  std::cout<<"{\"experiment\":\"p0\",\"rank\":"<<rank<<",\"device\":\""<<name
    <<"\",\"sq_cuda_host_alloc\":"<<(sq_pinned?"true":"false")<<",\"cq_cuda_host_alloc\":"<<(cq_pinned?"true":"false")
    <<",\"mapping_cuda_error\":"<<int(mapping)<<",\"mapping_error\":\""<<cudaGetErrorString(mapping)
    <<"\",\"peer_mapped\":"<<other_mapped<<",\"cq_seen\":"<<result.cq_seen<<",\"cq_opcode\":"<<result.cq_opcode
    <<",\"payload_received\":"<<result.received<<",\"gpu_post_success\":"<<(success?"true":"false")<<"}\n";
  if(mapped) CU(cudaHostUnregister(base));
  ibv_dereg_mr(mr);ibv_destroy_qp(qp);ibv_destroy_cq(cq);ibv_dealloc_pd(pd);ibv_close_device(ctx);ibv_free_device_list(devices);
  CU(cudaFreeHost(data));close(fd);if(listener>=0)close(listener);
  return 0;
} catch(const std::exception& e) {
  std::cerr<<"P0 stage="<<stage<<": "<<e.what()<<"\n";
  std::cout<<"{\"experiment\":\"p0\",\"status\":\"failed\",\"stage\":\""<<stage<<"\"}\n";return 1;
}
