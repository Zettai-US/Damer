"""Own an isolated simulator process and backing file; never touch other runs."""
import os
from pathlib import Path
import socket
import subprocess
import time
import uuid

from nic_client import Client


class Simulator:
    def __init__(self, binary, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.backing = Path('/dev/shm') / ('relay-nic-' + uuid.uuid4().hex)
        self.log = (self.directory / 'server.log').open('w')
        topology = self.directory / 'topology.txt'
        topology.write_text('(1);\n')
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.command = [str(binary), '--comm-mode=tcp', f'--port={self.port}',
                        '--capacity=64', '--default_latency=200',
                        f'--backing-file={self.backing}', f'--topology={topology}']
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=self.log,
                                        env={**os.environ, 'CXL_BASE_ADDR': '0',
                                             'SPDLOG_LEVEL': 'warn'})
        try:
            for _ in range(300):
                if self.process.poll() is not None:
                    raise RuntimeError(f'Simulator exited: {self.directory / "server.log"}')
                try:
                    c = Client('127.0.0.1', self.port)
                    info = c.info()
                    c.close()
                    if info[0] or info[1] != 0:
                        raise RuntimeError(f'Unexpected simulator mapping {info[:4]}')
                    self.info = info[:4]
                    break
                except (ConnectionRefusedError, TimeoutError):
                    time.sleep(.1)
            else:
                raise TimeoutError('Simulator startup')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
        self.backing.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
