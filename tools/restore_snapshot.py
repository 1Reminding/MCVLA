#!/usr/bin/env python3
"""Verify the archive, restore large records or materialize the pinned upstream trees."""
import argparse
import ctypes
import ctypes.util
import hashlib
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'docs/migration'


def safe(root, relative):
    name = Path(relative)
    if name.is_absolute() or '..' in name.parts or '.git' in name.parts:
        raise ValueError(f'Unexpected path {name}')
    dest = root / name
    if dest.is_symlink() or not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe path {dest}')
    return dest


def install(path, data, executable=False):
    if path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise FileExistsError(f'Existing file differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        tmp.chmod(0o755 if executable else 0o644)
        os.link(tmp, path)
    finally:
        tmp.unlink()


@lru_cache(maxsize=1)
def zstd_library():
    return ctypes.util.find_library('zstd')


def decode(path, size, digest):
    if not 0 < size <= 512 * 1024**2:
        raise ValueError(f'Unexpected size for {path}')
    codec = zstd_library()
    if not codec:
        raise RuntimeError('Install the libzstd runtime, e.g. libzstd1 on Ubuntu.')
    lib = ctypes.CDLL(codec)
    fn = lib.ZSTD_decompress
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_size_t
    compressed = path.read_bytes()
    buf = ctypes.create_string_buffer(size)
    if fn(buf, size, compressed, len(compressed)) != size:
        raise ValueError(f'Decompression failed for {path}')
    data = buf.raw
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Content hash mismatch for {path}')
    return data


def records(write):
    index = json.loads((META / 'compressed.json').read_text())
    count = 0
    for entry in index:
        rel, size, digest, compressed_bytes, *metadata = entry
        dest = safe(ROOT, rel)
        src = safe(ROOT, rel + '.zst')
        if src.stat().st_size != compressed_bytes:
            raise ValueError(f'Size mismatch for {src}')
        data = decode(src, size, digest)
        if metadata:
            with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as arc:
                unique = set()
                for member in arc:
                    if (not member.isfile() or Path(member.name).name != 'meta.json'
                            or member.name in unique):
                        raise ValueError(member.name)
                    target = safe(dest.parent, member.name)
                    unique.add(member.name)
                    if write:
                        install(target, arc.extractfile(member).read())
                if len(unique) != metadata[0]:
                    raise ValueError(f'Wrong member count in {src}')
                count += len(unique)
        else:
            if write:
                install(dest, data)
            count += 1
        del data
    print(f'Checked {len(index)} archives, {count} original files, write={write}')


def dependencies(bundles):
    for dep in json.loads((META / 'dependencies.json').read_text()):
        root = safe(ROOT, dep['path'])
        source = str((bundles / (dep['name'] + '.bundle')).resolve()) if bundles else dep['url']
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                return subprocess.check_output(['git', '-C', tmp, *args])
            git('init', '--quiet', '--object-format=sha1')
            if bundles:
                git('fetch', '--quiet', '--no-tags', source, 'HEAD')
            else:
                git('fetch', '--quiet', '--no-tags', '--depth=1', source, dep['revision'])
            if git('rev-parse', 'FETCH_HEAD').decode().strip() != dep['revision']:
                raise ValueError(f"Revision mismatch for {dep['name']}")
            git('-c', 'core.autocrlf=false', 'checkout', '--quiet', '--detach', 'FETCH_HEAD')
            paths = git('ls-tree', '-rz', 'FETCH_HEAD').split(b'\0')
            count = 0
            for row in paths:
                if not row:
                    continue
                info, encoded = row.split(b'\t', 1)
                mode, kind, oid = info.split()
                if kind == b'commit':
                    continue
                if mode not in (b'100644', b'100755'):
                    raise ValueError(f'Unexpected file mode {mode}')
                name = os.fsdecode(encoded)
                target = safe(root, name)
                if name in dep['modified']:
                    if hashlib.sha256(target.read_bytes()).hexdigest() != dep['modified'][name]:
                        raise ValueError(f'Check local patch: {name}')
                else:
                    data = safe(Path(tmp), name).read_bytes()
                    blob = b'blob %d\0' % len(data) + data
                    if hashlib.sha1(blob).hexdigest().encode() != oid:
                        raise ValueError(f'Unexpected checkout conversion: {name}')
                    install(target, data, mode == b'100755')
                count += 1
            print(dep['name'], dep['revision'], count, 'files checked')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--records', action='store_true', help='Expand large files without overwriting conflicts.')
    ap.add_argument('--dependencies', action='store_true', help='Fetch fixed upstream sources and fill missing files.')
    ap.add_argument('--bundles', type=Path, help='Use a local directory of SHA-1 Git bundles instead of GitHub.')
    args = ap.parse_args()
    if args.bundles and not args.dependencies:
        ap.error('--bundles requires --dependencies')
    if args.dependencies:
        dependencies(args.bundles)
    if args.records or not args.dependencies:
        records(args.records)


if __name__ == '__main__':
    main()
