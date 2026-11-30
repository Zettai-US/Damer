#include "descriptor_policy_api.h"
#include "damer/bpftime_frontend.h"
#include "ebpf-vm.h"
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>
#include <cstdlib>

namespace {
struct Context {damer_descriptor_ctx input{};damer_policy_output output{};bool emitted=false,decided=false;};
struct Policy {ebpf_vm* vm=nullptr;~Policy(){if(vm)ebpf_destroy(vm);}};
uint64_t emit(uint64_t context,uint64_t edge_addr,uint64_t,uint64_t,uint64_t) {
  auto& c=*reinterpret_cast<Context*>(context);
  auto& edge=*reinterpret_cast<const damer_edge_event*>(edge_addr);
  if(edge.bytes!=c.input.bytes||edge.source_addr!=c.input.source_addr||
     edge.destination_addr!=c.input.destination_addr||edge.transformations)return uint64_t(-1);
  c.emitted=true;return 0;
}
uint64_t decide(uint64_t context,uint64_t decision_addr,uint64_t,uint64_t,uint64_t) {
  auto& c=*reinterpret_cast<Context*>(context);auto& d=*reinterpret_cast<const damer_decision*>(decision_addr);
  if(!c.emitted||!d.ttl||d.path>1||!d.chunk_bytes)return uint64_t(-1);
  c.output={d.priority,d.path,d.chunk_bytes};c.decided=true;return 0;
}
}
extern "C" void* damer_policy_create(const char* bytecode) {
  try {
    std::ifstream input(bytecode,std::ios::binary);
    std::vector<char> code((std::istreambuf_iterator<char>(input)),{});
    if(code.empty()||code.size()%8)return nullptr;
    auto p=std::make_unique<Policy>();p->vm=ebpf_create("ubpf");if(!p->vm)return nullptr;
    if(ebpf_register(p->vm,1,"damer_emit_edge",reinterpret_cast<void*>(emit))||
       ebpf_register(p->vm,2,"damer_submit_decision",reinterpret_cast<void*>(decide)))return nullptr;
    char* error=nullptr;int status=ebpf_load(p->vm,code.data(),code.size(),&error);std::free(error);
    if(status)return nullptr;
    return p.release();
  }catch(...){return nullptr;}
}
extern "C" int damer_policy_eval(void* policy,uint64_t source,uint64_t destination,uint32_t bytes,damer_policy_output* output) {
  if(!policy||!output)return -1;
  Context context;context.input.source_addr=source;context.input.destination_addr=destination;context.input.bytes=bytes;
  uint64_t result=0;
  if(ebpf_exec(static_cast<Policy*>(policy)->vm,&context,sizeof(context),&result)||result||!context.decided)return -1;
  *output=context.output;return 0;
}
extern "C" void damer_policy_destroy(void* policy) {delete static_cast<Policy*>(policy);}
