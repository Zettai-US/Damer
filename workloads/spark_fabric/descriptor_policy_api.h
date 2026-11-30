#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct damer_policy_output { uint32_t priority,path,chunk_bytes; };
void* damer_policy_create(const char* bytecode);
int damer_policy_eval(void* policy,uint64_t source,uint64_t destination,uint32_t bytes,struct damer_policy_output* output);
void damer_policy_destroy(void* policy);
#ifdef __cplusplus
}
#endif
