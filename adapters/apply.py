"""Apply to an unused b13043 checkout. Refuse unknown source or existing header."""
import hashlib
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parents[1]
src = pathlib.Path(sys.argv[1]).resolve()
target = src / 'ggml/src/ggml-backend.cpp'
header = target.with_name('slot.hpp')
digest = hashlib.sha256(target.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
if digest != 'c158479655cc2d45fa98abcef77114c369955e1425a03463fec6d673ded172a0' or header.exists():
    raise SystemExit('Expected unmodified b13043 source and no slot.hpp')
cmd = ['git', 'apply', str(root / 'adapters/b13043.patch')]
subprocess.run(cmd + ['--check'], cwd=src, check=True)
with header.open('xb') as output:
    output.write((root / 'include/slot.hpp').read_bytes())
subprocess.run(cmd, cwd=src, check=True)

