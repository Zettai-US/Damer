#!/usr/bin/env python3
"""Download revision-pinned serving weights directly to their final directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
import urllib.parse
import urllib.request

REVISIONS = {
    'nvidia/Qwen3.5-397B-A17B-NVFP4': '12b28061efd8145b11226e4fab2528ee4f39ef09',
    'Qwen/Qwen3.5-35B-A3B': '2508b2437e382c605eb0fc52b83f5545960f6b4a',
}


def event(output, **fields):
    with (output / 'download.jsonl').open('a') as log:
        log.write(json.dumps(dict(time=time.time(), **fields)) + '\n')


def fetch(repo, destination, output, plan_only=False):
    revision = REVISIONS[repo]
    url = f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true'
    with urllib.request.urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    if metadata['sha'] != revision or metadata.get('gated'):
        raise RuntimeError('Requested revision is unavailable or gated')
    files = [f for f in metadata['siblings'] if not f['rfilename'].startswith('.')]
    for f in files:
        name = PurePosixPath(f['rfilename'])
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Invalid repository filename')
    plan = dict(repository=repo, revision=revision, files=files,
                total_bytes=sum(f['size'] for f in files), destination=str(destination))
    output.mkdir(parents=True, exist_ok=True)
    (output / (repo.split('/')[-1] + '-manifest.json')).write_text(json.dumps(plan, indent=2) + '\n')
    if plan_only:
        print(json.dumps(plan))
        return
    destination.mkdir(parents=True, exist_ok=True)
    needed = sum(max(0, f['size'] - ((destination / f['rfilename']).stat().st_size
                    if (destination / f['rfilename']).exists() else 0)) for f in files)
    if shutil.disk_usage(destination).free < needed:
        raise RuntimeError(f'Insufficient free disk for {needed} remaining bytes')
    for item in files:
        target = destination / item['rfilename']
        target.parent.mkdir(parents=True, exist_ok=True)
        expected_hash = item.get('lfs', {}).get('sha256')
        for attempt in range(5):
            try:
                offset = target.stat().st_size if target.exists() else 0
                if offset > item['size']:
                    raise RuntimeError('Existing file exceeds pinned object size')
                if offset < item['size']:
                    file_url = f'https://huggingface.co/{repo}/resolve/{revision}/' + urllib.parse.quote(item['rfilename'])
                    request = urllib.request.Request(file_url, headers={'Range': f'bytes={offset}-'} if offset else {})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        if offset and response.status != 206:
                            raise RuntimeError('Server declined resume; existing bytes retained')
                        if offset and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise RuntimeError('Unexpected resume range')
                        event(output, repository=repo, file=item['rfilename'], status='start', offset=offset)
                        with target.open('ab') as handle:
                            last = time.monotonic()
                            while chunk := response.read(4 * 1024 * 1024):
                                handle.write(chunk)
                                if time.monotonic() - last > 30:
                                    handle.flush()
                                    event(output, repository=repo, file=item['rfilename'], status='progress', bytes=handle.tell())
                                    last = time.monotonic()
                if target.stat().st_size != item['size']:
                    raise RuntimeError('Pinned file size mismatch')
                sha = hashlib.sha256()
                with target.open('rb') as handle:
                    while chunk := handle.read(4 * 1024 * 1024):
                        sha.update(chunk)
                digest = sha.hexdigest()
                if expected_hash and digest != expected_hash:
                    raise RuntimeError('Pinned LFS SHA256 mismatch; bytes retained')
                event(output, repository=repo, file=item['rfilename'], status='verified', bytes=item['size'], sha256=digest)
                break
            except Exception as error:
                event(output, repository=repo, file=item['rfilename'], status='error', attempt=attempt, error=str(error))
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    event(output, repository=repo, revision=revision, status='complete', total_bytes=plan['total_bytes'])
    (output / (repo.split('/')[-1] + '-complete.json')).write_text(json.dumps(
        dict(repository=repo, revision=revision, total_bytes=plan['total_bytes'])) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-small', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    repos = list(REVISIONS) if args.include_small else list(REVISIONS)[:1]
    for repo in repos:
        fetch(repo, args.root / repo.split('/')[-1], args.output, args.plan_only)
