"""Assemble the national ECCC monthly snowfall table from verified pages."""
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data/raw_data/Canada'


def load_monthly():
    frames = []
    manifests = json.loads((RAW / "manifest.json").read_text())
    if [item["year"] for item in manifests] != list(range(1987, 2026)):
        raise ValueError("The download does not cover all requested years")

    for manifest in manifests:
        if not manifest.get("verified_against_first_page"):
            raise ValueError("Download pagination has not been verified")

        year_count = 0
        for page in manifest["pages"]:
            path = RAW / str(manifest["year"]) / page["file"]
            payload = gzip.decompress(path.read_bytes())
            digest = hashlib.sha256(payload).hexdigest()
            if digest != page["sha256_uncompressed"]:
                raise ValueError(f"Source checksum mismatch: {path}")

            features = json.loads(payload)["features"]
            frame = pd.DataFrame([item["properties"] for item in features])
            if not frame.LOCAL_YEAR.eq(manifest["year"]).all():
                raise ValueError(f"Unexpected year in {path}")

            frames.append(frame)
            year_count += len(frame)

        if year_count != manifest["number_matched"]:
            raise ValueError(f"Missing records for {manifest['year']}")

    monthly = pd.concat(frames, ignore_index=True)
    if monthly.ID.duplicated().any():
        raise ValueError("Duplicate ECCC record IDs")

    monthly = monthly.sort_values(["LOCAL_YEAR", "ID"]).reset_index(drop=True)
    return monthly


if __name__ == '__main__':
    monthly = load_monthly()
    output = RAW / 'monthly_snowfall_1987_2025.csv.gz'
    temporary = output.with_suffix('.part')
    monthly.to_csv(temporary, index=False,
                   compression={'method': 'gzip', 'mtime': 0})
    temporary.replace(output)
    print(f'Wrote {len(monthly):,} verified station-months to {output}')
