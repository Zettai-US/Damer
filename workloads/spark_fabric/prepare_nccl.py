#!/usr/bin/env python3
"""Fetch the pinned NCCL source, including contrib/nccl_ep, without a clone."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

REVISION='6da422082f910a8dd230f7e42e26ece4dc37bccc'
SHA256='b905d514732aad13d8a7aa7a7ad3f2aa2c1fc66c5d5a9697d48c5155830e5645'


def main():
    root=Path('build/spark-fabric/_deps/nccl-src')
    record=dict(repository='NVIDIA/nccl',revision=REVISION,tag='v2.30.3-1',sha256=SHA256)
    marker=root/'.damer-source.json'
    if marker.exists():
        if json.loads(marker.read_text())!=record:
            raise RuntimeError('Existing NCCL source differs from requested revision')
        return
    data=urllib.request.urlopen(f'https://codeload.github.com/NVIDIA/nccl/tar.gz/{REVISION}',timeout=120).read()
    if hashlib.sha256(data).hexdigest()!=SHA256:
        raise RuntimeError('NCCL source archive hash mismatch')
    root.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive.getmembers():
            parts=member.name.split('/',1)
            if len(parts)<2:
                continue
            member.name=parts[1]
            archive.extract(member,root,filter='data')
    marker.write_text(json.dumps(record)+'\n')
    print(json.dumps(record))


if __name__=='__main__':
    main()
