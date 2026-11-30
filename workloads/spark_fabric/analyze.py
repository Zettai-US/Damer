#!/usr/bin/env python3
"""Summarize recorded observations without filling missing measurements."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    rows, errors = [], []
    for path in sorted(args.directory.rglob('*.jsonl')):
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            try:
                rows.append(dict(json.loads(line), source=str(path.relative_to(args.directory))))
            except (ValueError, TypeError) as exc:
                errors.append(dict(source=str(path), line=line_no, error=str(exc)))
    probes = [r for r in rows if r.get('experiment') == 'p0']
    successful_hosts = {r['source'] for r in probes if r.get('gpu_post_success') is True}
    report = dict(rows=len(rows), parse_errors=errors, p0_observations=probes,
                  p0_both_hosts_succeeded=len(successful_hosts) >= 2)
    (args.directory / 'analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
