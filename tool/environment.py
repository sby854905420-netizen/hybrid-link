"""Require the same Python environment and all locked package versions in every experiment."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import sys


def check():
    root = Path(__file__).resolve().parents[1]
    if sys.version_info[:2] != (3, 11) or Path(sys.prefix).resolve() != (root / '.venv').resolve():
        raise RuntimeError('Use ./run.sh with the project Python 3.11 environment')
    wrong = []
    for line in (root / 'requirements.txt').read_text().splitlines():
        name, expected = line.split('==')
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            wrong.append(f'{name}=={expected} (found {actual})')
    if wrong:
        raise RuntimeError('Dependency mismatch: ' + ', '.join(wrong))


if __name__ == '__main__':
    check()
