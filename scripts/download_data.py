"""Download and unzip the project dataset into data/raw.

    python scripts/download_data.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1002-TrafSignDetc.zip"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    if DEST.exists() and any(DEST.iterdir()):
        print(f"{DEST} already populated - skipping download")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as r:
        buf = io.BytesIO(r.read())
    with zipfile.ZipFile(buf) as z:
        for m in z.namelist():  # guard against path traversal
            if not (DEST / m).resolve().is_relative_to(DEST.resolve()):
                sys.exit(f"Unsafe path in zip: {m}")
        z.extractall(DEST)
    print(f"Extracted to {DEST}")


if __name__ == "__main__":
    main()
