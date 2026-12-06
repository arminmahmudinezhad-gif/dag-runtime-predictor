"""Restore the supplied dataset without generating data or running a model.

Usage: python scripts/prepare_data.py [--destination DIRECTORY]
The destination is a dataset directory, not its parent. Existing files are verified;
they are never overwritten. Python standard library only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(destination, expected):
    failures = [name for name, digest in expected.items()
                if not (destination / name).is_file() or sha256(destination / name) != digest]
    if failures:
        raise ValueError(f'{len(failures)} missing or changed dataset files; first: {failures[0]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / 'data/dag_runtime_dataset_25k')
    args = parser.parse_args()
    destination = args.destination.resolve()
    archive = ROOT / 'data/archives/dag_runtime_dataset_25k.tar.gz'
    manifest = json.loads((ROOT / 'data/archives/dataset_manifest.json').read_text())
    if sha256(archive) != manifest['archive_sha256']:
        raise ValueError('Dataset archive checksum does not match the manifest.')
    if destination.exists():
        verify(destination, manifest['files'])
        print(f'Existing dataset verified: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dag-restore-', dir=destination.parent) as temp:
        temp = Path(temp)
        with tarfile.open(archive, 'r:gz') as source:
            for member in source.getmembers():
                parts = Path(member.name).parts
                if (not member.isfile() or not parts or parts[0] != 'dag_runtime_dataset_25k'
                        or '..' in parts or Path(member.name).is_absolute()):
                    raise ValueError(f'Unexpected archive member: {member.name}')
                target = temp.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as inp, target.open('wb') as out:
                    shutil.copyfileobj(inp, out)
        restored = temp / 'dag_runtime_dataset_25k'
        verify(restored, manifest['files'])
        restored.rename(destination)
    print(f'Restored and verified {len(manifest["files"]):,} files: {destination}')


if __name__ == '__main__':
    main()
