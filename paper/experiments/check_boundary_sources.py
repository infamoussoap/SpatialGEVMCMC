"""Compare downloaded province and hydrographic source bytes with the study."""
import csv
import hashlib
import json
from pathlib import Path
import warnings


HERE = Path(__file__).resolve().parent


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_hash(path):
    if path.suffix == '.geojson':
        return file_hash(path)

    manifest = json.loads(path.read_text())
    hashes = []
    for page in manifest['pages']:
        value = file_hash(path.parent / page['file'])
        if value != page['sha256']:
            raise ValueError(f'Changed CanVec page at {path.parent}')
        hashes.append(value)

    return hashlib.sha256('\n'.join(hashes).encode('ascii')).hexdigest()


def check_sources(root=HERE):
    records = []
    with (HERE / 'boundary_source_hashes.csv').open() as stream:
        for row in csv.DictReader(stream):
            actual = source_hash(root / row['path'])
            records.append(dict(row, observed_sha256=actual,
                                matches=actual == row['paper_sha256']))

    return records


if __name__ == '__main__':
    records = check_sources()
    output = HERE / 'boundary_source_comparison.json'
    output.write_text(json.dumps(records, indent=2) + '\n')
    changed = [row['path'] for row in records if not row['matches']]

    if changed:
        warnings.warn('The provider response bytes differ from the paper for '
                      + ', '.join(changed) + '. See ' + str(output))
    else:
        print(f'All {len(records)} province and CanVec source sets match.')
