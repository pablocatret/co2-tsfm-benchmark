"""Verify portable ZIP entries and their SHA-256 manifest before extraction."""
import argparse
import hashlib
from pathlib import PurePosixPath
import zipfile


def verify(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP entries")
        for name in names:
            p = PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
                raise ValueError("Unsafe ZIP path")
        lines = archive.read('CHECKSUMS.sha256').decode('utf-8').splitlines()
        entries = {}
        for line in lines:
            digest, name = line.split('  ', 1)
            if name in entries:
                raise ValueError("Duplicate manifest entry")
            entries[name] = digest
        if set(entries) != set(names) - {'CHECKSUMS.sha256'}:
            raise ValueError("ZIP/manifest membership mismatch")
        for name, expected in entries.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("SHA-256 mismatch: " + name)
    return len(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip')
    args = parser.parse_args()
    print(f'PASS: {verify(args.zip)} file checksums and safe ZIP paths')
