"""Verify input hashes before the first inversion or derived-file write."""
from pathlib import Path
import hashlib
import sys

source = Path(sys.argv[1])
manifest = source / 'SHA256SUMS.txt'
expected = {}
for row in manifest.read_text(encoding='utf-8-sig').splitlines():
    if not row.strip():
        continue
    checksum, path = row.split('  ', 1)
    expected[path] = checksum
files = {f.relative_to(source).as_posix() for f in source.rglob('*')
         if f.is_file() and f.suffix in {'.tif', '.npz', '.geojson', '.csv'}}
if files != set(expected) or len(files) != 2892:
    raise ValueError(f'Input inventory differs from archive: {files ^ set(expected)}')
for path, checksum in expected.items():
    if hashlib.sha256((source / path).read_bytes()).hexdigest() != checksum:
        raise ValueError(f'Input checksum mismatch: {path}')
print('Source hashes passed for 2370 radar rasters, 517 optical windows and five metadata or boundary files.')
