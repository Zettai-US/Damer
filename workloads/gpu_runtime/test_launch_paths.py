#!/usr/bin/env python3
"""Exercise device-selected branches and exact cross-path numerical agreement."""
import json
import subprocess
import sys

binary = sys.argv[1]
modes = ('host', 'graph', 'conditional', 'tail', 'persistent')
for dag in ('static', 'dynamic'):
    for n, steps in ((33, 1), (1025, 7), (256, 65)):
        rows = []
        for mode in modes:
            command = [binary, '--mode', mode, '--dag', dag, '--n', str(n),
                       '--steps', str(steps), '--repeats', '3']
            p = subprocess.run(command, text=True, capture_output=True, timeout=60)
            if p.returncode:
                raise RuntimeError(f'{command}: {p.returncode}\n{p.stdout}\n{p.stderr}')
            row = json.loads(p.stdout)
            assert row['valid'], row
            assert row['branch0'] + row['branch1'] == steps * 3, row
            rows.append(row)
        assert len({r['route_trace'] for r in rows}) == 1, rows
        if dag == 'dynamic' and steps > 1:
            assert all(r['branch0'] and r['branch1'] for r in rows), rows
        print(f'PASS dag={dag} n={n} steps={steps}', flush=True)
for options in (['--mode', 'invalid'], ['--n', '0'], ['--steps', '-1'], ['--dag', 'other']):
    assert subprocess.run([binary] + options, capture_output=True, timeout=10).returncode != 0
print('All launch-path contracts passed.', flush=True)
