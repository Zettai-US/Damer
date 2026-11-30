#!/usr/bin/env python3
"""Build the pinned subnet-aware NCCL dependency inside the existing build tree."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

REVISION = '19924dcc7c571d6e260953724d394ae50bad82cf'
FILES = {'LICENSE': '1126322e2cc8d165adc4c792eeb195717de2bcc7b39be1ce77959d78e87ef685', 'include/mesh_plugin.h': 'cc89a24d4c26446c5beb437221bd3b71ddfb7f69fe249552bea1b4a8ad5bd348', 'include/mesh_routing.h': 'b758d7788ee99df99d9e840779b7963efe58f1211c3d0481ca46efa80f13f202', 'include/nccl/net.h': '21006d42dd64296d60da78ea020ec94fcd3120446fa48a413844711d009a0cfa', 'nccl/err.h': 'd5c96f257f86bf95f0119bae232277917cd3b7dd4f4e9337bd667d52d915efea', 'nccl/net.h': '33c66238a6527379404f68be6c69248f6c11a6e50e635090c55a613efed4b993', 'nccl/net_v8.h': '4610155a5455178543d85b2d47288abc9e9f6a4283cd4a5f6285f80e81718796', 'nccl/net_v9.h': '7820956e4ff55cab446a0dfeb243d2cf0c19ac849f6f5ef1f9451784409d7ee7', 'src/mesh_plugin.c': 'b5eb77fbcc9c0bdc8f6a33a8babbbf1a97e83f2a6c126fcab5d247dd6da76a3b', 'src/mesh_routing.c': 'fdf49e30ce1c32a64de2112b8303022549c1af7396be1fe16bbb9cc787776b26'}


def main():
    build = Path('build/spark-fabric').resolve()
    source = build / 'mesh-source'
    for name, expected in FILES.items():
        path = source / name
        data = path.read_bytes() if path.exists() else urllib.request.urlopen(
            f'https://raw.githubusercontent.com/autoscriptlabs/nccl-mesh-plugin/{REVISION}/{name}', timeout=30).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f'Dependency checksum mismatch: {name}')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    library = build / 'libnccl-net-mesh.so'
    subprocess.run(['cc', '-O2', '-fPIC', '-shared', '-I.', '-iquote', 'include',
                    'src/mesh_plugin.c', 'src/mesh_routing.c', '-o', str(library),
                    '-libverbs', '-lpthread', '-ldl'], cwd=source, check=True)
    (build / 'mesh-dependency.json').write_text(json.dumps(dict(
        repository='https://github.com/autoscriptlabs/nccl-mesh-plugin', revision=REVISION,
        source_sha256=FILES, library_sha256=hashlib.sha256(library.read_bytes()).hexdigest()), indent=2) + '\n')


if __name__ == '__main__':
    main()
