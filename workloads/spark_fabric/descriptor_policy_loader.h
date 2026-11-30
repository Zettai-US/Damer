#pragma once
#include "descriptor_policy_api.h"
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <time.h>

namespace spark {
struct PolicyStats {
  uint64_t calls=0,ns=0,direct=0,chunked=0,priority_sum=0;
};
class DescriptorPolicy {
  void* library_=nullptr;void* policy_=nullptr;
  decltype(&damer_policy_eval) evaluate_=nullptr;
  decltype(&damer_policy_destroy) destroy_=nullptr;
  std::atomic<uint64_t> calls_{0},ns_{0},direct_{0},chunked_{0},priority_sum_{0};
  static uint64_t now() {
    timespec t{};
    if(clock_gettime(CLOCK_MONOTONIC_RAW,&t))throw std::runtime_error("policy clock failed");
    return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;
  }
 public:
  DescriptorPolicy() {
    const char* bytecode=std::getenv("DAMER_DESCRIPTOR_POLICY");if(!bytecode||!*bytecode)return;
    const char* path=std::getenv("DAMER_POLICY_LIBRARY");
    library_=dlopen(path&&*path?path:"build/spark-fabric/libdamer_policy.so",RTLD_NOW|RTLD_LOCAL);
    if(!library_)throw std::runtime_error("cannot load descriptor runtime");
    auto create=reinterpret_cast<decltype(&damer_policy_create)>(dlsym(library_,"damer_policy_create"));
    evaluate_=reinterpret_cast<decltype(evaluate_)>(dlsym(library_,"damer_policy_eval"));
    destroy_=reinterpret_cast<decltype(destroy_)>(dlsym(library_,"damer_policy_destroy"));
    if(!create||!evaluate_||!destroy_){dlclose(library_);library_=nullptr;throw std::runtime_error("invalid descriptor runtime ABI");}
    policy_=create(bytecode);
    if(!policy_){dlclose(library_);library_=nullptr;throw std::runtime_error("cannot load compiled descriptor policy");}
  }
  DescriptorPolicy(const DescriptorPolicy&)=delete;
  DescriptorPolicy& operator=(const DescriptorPolicy&)=delete;
  ~DescriptorPolicy(){if(policy_)destroy_(policy_);if(library_)dlclose(library_);}
  bool enabled() const {return policy_!=nullptr;}
  damer_policy_output choose(uint64_t source,uint64_t destination,uint32_t bytes) {
    if(!policy_)return {0,0,0};
    damer_policy_output output{};auto start=now();
    int status=evaluate_(policy_,source,destination,bytes,&output);
    auto elapsed=now()-start;
    if(status||output.path>1||!output.chunk_bytes)throw std::runtime_error("descriptor policy failed");
    calls_.fetch_add(1,std::memory_order_relaxed);ns_.fetch_add(elapsed,std::memory_order_relaxed);
    (output.path?chunked_:direct_).fetch_add(1,std::memory_order_relaxed);
    priority_sum_.fetch_add(output.priority,std::memory_order_relaxed);
    return output;
  }
  PolicyStats stats() const {return {calls_.load(),ns_.load(),direct_.load(),chunked_.load(),priority_sum_.load()};}
};
} // namespace spark
