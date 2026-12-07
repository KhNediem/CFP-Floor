"""Download the Lambda benchmark CSVs and check every dataset file used by the experiments.

Usage (from the repository root or from kdsim/):   python scripts/fetch_data.py [--no-download]

The two Zenodo datasets (PTP over WAN, DETERMINISTIC6G COTS 5G) must be placed by hand; see DATA.md.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets"
LAMBDA_URL = "https://raw.githubusercontent.com/lambdal/deeplearning-benchmark/master/pytorch/{name}"
LAMBDA_FILES = ["pytorch-train-throughput-fp16.csv", "pytorch-train-bs-fp16.csv",
                "pytorch-train-throughput-v2-fp16.csv"]
# Loaded by data.lambda_eta but not used by any result of the letter: a different upstream version only warns.
OPTIONAL = {"lambda_gpu_benchmarks/pytorch-train-throughput-v2-fp16.csv"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_lambda():
    out = DS / "lambda_gpu_benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    for name in LAMBDA_FILES:
        target = out / name
        if target.exists():
            print(f"present     {target.relative_to(ROOT)}")
            continue
        url = LAMBDA_URL.format(name=name)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, target)


def check():
    expected = {}
    for line in (DS / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        expected[rel.strip()] = digest
    missing, changed, optional_changed = [], [], []
    for rel, digest in expected.items():
        p = DS / rel
        if not p.exists():
            missing.append(rel)
        elif sha256(p) != digest:
            (optional_changed if rel in OPTIONAL else changed).append(rel)
    ok = len(expected) - len(missing) - len(changed) - len(optional_changed)
    print(f"\n{ok}/{len(expected)} dataset files present and identical to those used for the letter")
    for rel in missing:
        print(f"  missing  {rel}")
    for rel in changed:
        print(f"  changed  {rel}   (the upstream file may have been updated; results can differ)")
    for rel in optional_changed:
        print(f"  changed  {rel}   (not used by any result of the letter; results are unaffected)")
    if missing:
        print("\nSee DATA.md for the Zenodo datasets.")
    return not missing and not changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true", help="only check the files")
    args = ap.parse_args()
    if not args.no_download:
        download_lambda()
    sys.exit(0 if check() else 1)
