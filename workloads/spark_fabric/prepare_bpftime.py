#!/usr/bin/env python3
"""Fetch the pinned bpftime VM and its two source dependencies without clones."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

SOURCES = [
    ('eunomia-bpf/bpftime', '6bde654abce3649fe8e6943b16419dfdf71ebf38', '.', '3906e0e094deaa4f6bff98f31e2b984b753c1837b76982bed4732d766523c740'),
    ('gabime/spdlog', '48bcf39a661a13be22666ac64db8a7f886f2637e', 'third_party/spdlog', '1ccf44afac2792791c20e060b048cba684dbc291b8acd3df15433739027d7b8b'),
    ('iovisor/ubpf', '39872ad471c206051407d89ab8ed62d9ba0d7310', 'third_party/ubpf', '7303376ca87b6f7934c20830dc534e5637d08cd5a440af4e42758aab47c01215'),
    ('Alan-Jowett/bpf_conformance', '73b6ea325b8b48ebdb17f2382c25ec38183154f8', 'third_party/ubpf/external/bpf_conformance', 'a1889207d4ac6bdb3601ba163038e931e4afa06a1a120077fb28fd17b2ad28f2'),
]


def main():
    root=Path('build/spark-fabric/_deps/bpftime-src')
    for repo,revision,relative,digest in SOURCES:
        destination=root/relative
        record=dict(repository=repo,revision=revision,sha256=digest)
        marker=destination/'.damer-source.json'
        if marker.exists():
            if json.loads(marker.read_text())!=record:
                raise RuntimeError('Existing source dependency differs from pin')
            continue
        data=urllib.request.urlopen(f'https://codeload.github.com/{repo}/tar.gz/{revision}',timeout=120).read()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise RuntimeError('Source archive hash mismatch')
        destination.mkdir(parents=True,exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
            for member in archive.getmembers():
                parts=member.name.split('/',1)
                if len(parts)<2:
                    continue
                member.name=parts[1]
                archive.extract(member,destination,filter='data')
        marker.write_text(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
