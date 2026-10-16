"""Verify published file hashes, syntax, and unchanged scientific inputs."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = json.loads((ROOT / 'bundle_manifest.json').read_text())
    failures = []
    for relative, record in manifest['files'].items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f'Missing: {relative}')
        elif file_hash(path) != record['sha256']:
            failures.append(f'Hash mismatch: {relative}')
        elif path.stat().st_size >= 100 * 1024 ** 2:
            failures.append(f'Over ordinary GitHub file limit: {relative}')
        if path.suffix == '.py' and path.exists():
            ast.parse(path.read_text(), filename=str(path))

    sources = json.loads((ROOT / 'provenance/source_files.json').read_text())
    unchanged = 0
    for relative, record in sources.items():
        path = Path(relative)
        scientific_input = (
            relative.startswith('Experiments/finalized_data/')
            or (relative.startswith('Experiments/finalized_meshes/')
                and path.suffix in ['.npz', '.csv', '.geojson'])
            or (relative.startswith('higher_resolution_canada_mesh/')
                and len(path.parts) == 2
                and path.suffix in ['.npz', '.npy', '.csv', '.geojson']))
        if 'vendor' in path.parts or scientific_input:
            unchanged += 1
            if file_hash(ROOT / path) != record['source_sha256']:
                failures.append(f'Original scientific file changed: {path}')
    if failures:
        raise SystemExit('\n'.join(failures))
    count = len(manifest['files'])
    print(f'Verified {count} published files and Python source syntax.')
    print(f'{unchanged} numerical source/input files match original bytes.')


if __name__ == '__main__':
    main()
