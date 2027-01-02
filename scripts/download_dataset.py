"""Retrieve a source CSV without overwriting the local collection."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "jaisuryaprabu/sign-language-landmarks/versions/1"
LEGACY = "gksv12/asl-gesture-dataset-using-media-pipe"
CHECKSUM = "7d24de98ce514c7e0a4b1088da29b03a443777c2c0c49532740422cc1ddd357d"
RAW = ROOT / "dataset" / "asl_landmarks_final.csv"


def verify(path=RAW):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Public CSV differs from version 1. Check the source.")


def main():
    import kagglehub

    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true", help="Retry the original Kaggle link")
    args = parser.parse_args()
    target = ROOT / "data" / "legacy_download.csv" if args.legacy else RAW
    if target.exists():
        if not args.legacy:
            verify(target)
        print(f"Keeping existing file {target}")
        return

    source = LEGACY if args.legacy else PUBLIC
    folder = Path(kagglehub.dataset_download(source))
    files = list(folder.rglob("*.csv"))
    if len(files) != 1:
        raise ValueError("Expected one CSV. Inspect the downloaded archive manually.")
    if not args.legacy:
        verify(files[0])
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as output:
        output.write(files[0].read_bytes())
    print(f"Saved unchanged CSV to {target}")


if __name__ == "__main__":
    main()
