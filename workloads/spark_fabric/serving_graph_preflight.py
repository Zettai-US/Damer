"""Inspect real serving captures in a separate experimental image."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path


def record_capture(graph, shape_key):
    graph.instantiate()
    row=dict(pid=os.getpid(),shape=str(shape_key),device_launch_instantiated=False)
    try:
        from cuda.bindings import runtime
        raw=runtime.cudaGraph_t(graph.raw_cuda_graph())
        result=runtime.cudaGraphGetNodes(raw,numNodes=0)
        if int(result[0]):
            raise RuntimeError(f'cudaGraphGetNodes: {result[0]}')
        result=runtime.cudaGraphGetNodes(raw,numNodes=result[-1])
        if int(result[0]):
            raise RuntimeError(f'cudaGraphGetNodes: {result[0]}')
        types=collections.Counter()
        for node in result[1]:
            status,kind=runtime.cudaGraphNodeGetType(node)
            if int(status):
                raise RuntimeError(f'cudaGraphNodeGetType: {status}')
            types[str(kind)]+=1
        row['root_node_types']=dict(types)
        flag=runtime.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagDeviceLaunch
        status,executable=runtime.cudaGraphInstantiateWithFlags(raw,int(flag))
        row['device_launch_instantiate_status']=str(status)
        if int(status)==0:
            row['device_launch_instantiated']=True
            destroy=runtime.cudaGraphExecDestroy(executable)[0]
            if int(destroy):
                raise RuntimeError(f'cudaGraphExecDestroy: {destroy}')
    except Exception as error:
        row['inspection_error']=repr(error)
    path=Path('/out/graph-captures');path.mkdir(parents=True,exist_ok=True)
    with (path/f'capture-{os.getpid()}.jsonl').open('a') as handle:
        handle.write(json.dumps(row)+'\n')


def install():
    root=Path(importlib.util.find_spec('sglang').origin).parent
    target=root/'srt/model_executor/runner_backend/full_cuda_graph_backend.py'
    source=target.read_text()
    constructor='graph = torch.cuda.CUDAGraph()'
    store='        self._graphs[shape_key] = graph'
    if source.count(constructor)!=1 or source.count(store)!=1:
        raise RuntimeError('Serving capture source differs from the inspected implementation')
    print(json.dumps(dict(path=str(target),original_sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
    source=source.replace(constructor,'graph = torch.cuda.CUDAGraph(keep_graph=True)')
    source=source.replace(store,'        from damer_graph_preflight import record_capture\n        record_capture(graph, shape_key)\n'+store)
    target.write_text(source)
    (root.parent/'damer_graph_preflight.py').write_text(Path(__file__).read_text())


if __name__=='__main__':
    install()
