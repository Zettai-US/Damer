"""Record cold and warm object access cost for every detected memory tier."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hardware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=400)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Use a new output file; measured records are immutable.')
    machine = hardware.detect()
    tiers = hardware.tiers(machine)
    nodes = ','.join(str(t['node']) for t in tiers)
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out = subprocess.check_output([str(args.build / 'tier_probe'), f'--numa-nodes={nodes}',
                                   f'--repeats={args.repeats}'], text=True)
    record = {'boundary': 'memcpy between one tier object and a host buffer; cold follows an explicit '
                          'cache-line flush of the object, warm repeats the access immediately',
              'machine': machine, 'tiers': tiers, 'started_utc': started, 'probe': json.loads(out)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    for size, rows in record['probe']['sizes'].items():
        for row, tier in zip(rows, tiers):
            print(f"{int(size):>8} B  {tier['name']:<11} cold read {row['cold_read_ns'][0] / 1e3:8.1f} us"
                  f"  warm read {row['warm_read_ns'][0] / 1e3:8.1f} us"
                  f"  cold write {row['cold_write_ns'][0] / 1e3:8.1f} us")


if __name__ == '__main__':
    main()
