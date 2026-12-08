import argparse
import io
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import RAW_ZIP, SOURCE_RAW_URL

MANIFEST = Path(__file__).with_name("source_manifest.txt")


def _fetch(name: str, retries: int = 3) -> bytes:
    url = SOURCE_RAW_URL.format(name=name)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except Exception:  # network hiccup -> retry with backoff
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(url)


def main(force: bool = False) -> None:
    if RAW_ZIP.exists() and not force:
        print(f"[skip] {RAW_ZIP.name} already exists (use --force to re-download)")
        return
    names = [n.strip() for n in MANIFEST.read_text().splitlines() if n.strip()]
    print(f"Downloading {len(names)} meeting files ...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        blobs = list(pool.map(_fetch, names))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, blob in zip(names, blobs):
            zf.writestr(name, blob)
    RAW_ZIP.write_bytes(buf.getvalue())
    size_mb = RAW_ZIP.stat().st_size / 1e6
    print(f"Saved {RAW_ZIP} ({size_mb:.1f} MB, {len(names)} files)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
