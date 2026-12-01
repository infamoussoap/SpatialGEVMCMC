"""Download the ECCC monthly observations and record the source pages."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw_data/Canada"
API = "https://api.weather.gc.ca/collections/climate-monthly/items"
FIELDS = [
    "LATITUDE", "LONGITUDE", "STATION_NAME", "CLIMATE_IDENTIFIER",
    "PROVINCE_CODE", "LOCAL_YEAR", "LOCAL_MONTH", "TOTAL_SNOWFALL",
    "DAYS_WITH_VALID_SNOWFALL", "STN_ID", "ID", "LOCAL_DATE", "LAST_UPDATED"
]


def fetch_bytes(url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=120) as response:
                return response.read()
        except Exception:
            if attempt == 4:
                raise

            time.sleep(2 ** attempt)


def download_year(year):
    folder = RAW / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("verified_against_first_page")
                and all((folder / page["file"]).is_file()
                        for page in manifest["pages"])):
            return manifest

    pages = []
    offset = 0
    expected = None
    while expected is None or offset < expected:
        params = {
            "f": "json", "LOCAL_YEAR": year, "limit": 10000,
            "offset": offset, "properties": ",".join(FIELDS),
            "sortby": "ID"
        }
        url = API + "?" + urlencode(params)
        path = folder / f"offset_{offset:06d}.json.gz"
        payload = (gzip.decompress(path.read_bytes()) if path.exists()
                   else fetch_bytes(url))
        data = json.loads(payload)
        if expected is None:
            expected = data["numberMatched"]

        returned = data["numberReturned"]
        if returned != len(data["features"]) or returned == 0:
            raise ValueError(f"Incomplete response for {year}, {offset}")

        if not path.exists():
            temporary = path.with_suffix(".part")
            temporary.write_bytes(gzip.compress(payload, mtime=0))
            temporary.replace(path)
        pages.append({
            "file": path.name, "url": url, "records": returned,
            "sha256_uncompressed": hashlib.sha256(payload).hexdigest(),
            "api_timestamp": data.get("timeStamp")
        })
        offset += returned

    if offset != expected:
        raise ValueError(f"Count mismatch in {year}: {offset} != {expected}")

    manifest = {
        "year": year, "records": offset, "number_matched": expected,
        "verified_against_first_page": True,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "selected_properties": FIELDS, "pages": pages
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")

    RAW.mkdir(parents=True, exist_ok=True)
    manifests = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_year, year): year
                   for year in range(1987, 2026)}
        for future in as_completed(futures):
            manifest = future.result()
            manifests.append(manifest)
            print(f"{manifest['year']}: {manifest['records']:,} records",
                  flush=True)

    manifests.sort(key=lambda item: item["year"])
    (RAW / "manifest.json").write_text(
        json.dumps(manifests, indent=2) + "\n"
    )
    print(f"Total: {sum(item['records'] for item in manifests):,}")


if __name__ == "__main__":
    main()
