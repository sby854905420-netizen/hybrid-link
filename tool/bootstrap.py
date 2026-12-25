"""Fetch just the verified Linux x86-64 uv executable using the system Python."""
import hashlib
import io
import os
from pathlib import Path
import urllib.request
import zipfile

URL = ('https://files.pythonhosted.org/packages/82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/'
       'uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl')
SHA256 = 'db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66'


def main():
    if os.uname().machine != 'x86_64' or os.uname().sysname != 'Linux':
        raise SystemExit('Expected x86-64 Linux or WSL2')
    with urllib.request.urlopen(URL, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('uv archive checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        package, = [name for name in wheel.namelist() if name.endswith('/scripts/uv')]
        executable = wheel.read(package)
    dest = Path('tool/cache/bin/uv')
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix('.part')
    tmp.write_bytes(executable)
    tmp.chmod(0o700)
    os.replace(tmp, dest)


if __name__ == '__main__':
    main()
