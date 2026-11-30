#include "descriptor_policy_loader.h"
#include <chrono>
#include <iostream>

int main() try {
  spark::DescriptorPolicy policy;
  if(!policy.enabled())throw std::runtime_error("descriptor policy required");
  for(uint32_t bytes: {4u,8192u,16384u,65536u}) {
    for(int i=0;i<1000;++i)policy.choose(4096,8192,bytes);
    for(int trial=0;trial<5;++trial) {
      auto before=policy.stats();auto start=std::chrono::steady_clock::now();
      damer_policy_output selected{};
      for(int i=0;i<100000;++i)selected=policy.choose(4096,8192,bytes);
      auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
      auto after=policy.stats();
      std::cout<<"{\"experiment\":\"descriptor-policy\",\"bytes\":"<<bytes<<",\"trial\":"<<trial
        <<",\"calls\":"<<after.calls-before.calls<<",\"runtime_ns\":"<<after.ns-before.ns
        <<",\"loop_ns\":"<<elapsed<<",\"direct\":"<<after.direct-before.direct
        <<",\"chunked\":"<<after.chunked-before.chunked<<",\"priority\":"<<selected.priority
        <<",\"path\":"<<selected.path<<",\"chunk_bytes\":"<<selected.chunk_bytes<<"}"<<std::endl;
    }
  }
  return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<"\n";return 1;}
