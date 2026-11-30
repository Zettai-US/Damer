"""Provenance and measured counters shared by the distributed summaries."""
from functools import lru_cache
import json


@lru_cache(maxsize=None)
def manifest_for(raw_path):
    path = raw_path.parent / 'manifest.json'
    return json.loads(path.read_text()) if path.exists() else {}


def provenance(raw_path, row):
    manifest = manifest_for(raw_path)
    for key in ('host', 'request'):
        if key in manifest and key in row and manifest[key] != row[key]:
            raise ValueError(f'{raw_path}: {key} differs from manifest')
    return dict(source_commit=manifest.get('commit'), image_digest=manifest.get('image_digest'),
                raw_file=str(raw_path))


def paired_provenance(rows):
    commits = {r['source_commit'] for r in rows}
    if len(commits) != 1:
        raise ValueError('Paired processes used different source commits')
    return dict(source_commit=next(iter(commits)),
                source_hosts=sorted(r['host'] for r in rows),
                source_images=sorted({r['image_digest'] for r in rows if r['image_digest']}))


def source_sets(rows):
    return dict(source_requests=sorted({r['request'] for r in rows}),
                source_commits=sorted({r['source_commit'] for r in rows if r['source_commit']}))


def same_sources(left, right):
    return (left['source_requests'] == right['source_requests'] and
            left['source_commits'] == right['source_commits'])


def measured_transport(rows, tokens):
    result = {}
    for field in ('rdma_payload_bytes', 'proxy_descriptors', 'host_rdma_writes'):
        if all(r.get(field) is not None for r in rows):
            result[field + '_per_token'] = sum(r[field] for r in rows) / tokens
    return result
