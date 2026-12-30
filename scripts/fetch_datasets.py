#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["h5py>=3.10", "numpy>=1.26"]
# ///
"""Download ann-benchmarks datasets and convert them to fvecs/ivecs.

Usage:
    uv run scripts/fetch_datasets.py sift glove
    uv run scripts/fetch_datasets.py sift --dir datasets

For each dataset this writes:
    <dir>/<name>/base.fvecs         vectors to index
    <dir>/<name>/query.fvecs        query vectors
    <dir>/<name>/groundtruth.ivecs  100 true nearest neighbors per query
    <dir>/<name>/meta.json          metric, sizes, source URL

The original HDF5 files are cached in <dir>/raw/ so conversion can be rerun
without downloading again. fvecs/ivecs is the format used by the original
SIFT release: each row is a little-endian int32 dimension followed by that
many float32 (fvecs) or int32 (ivecs) values.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import h5py
import numpy as np

DATASETS = {
    "sift": {
        "url": "http://ann-benchmarks.com/sift-128-euclidean.hdf5",
        "metric": "l2",
    },
    "glove": {
        "url": "http://ann-benchmarks.com/glove-100-angular.hdf5",
        "metric": "cosine",
    },
}


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  cached {dest}", file=sys.stderr)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}", file=sys.stderr)
    # The host rejects urllib's default User-Agent with 403.
    req = urllib.request.Request(url, headers={"User-Agent": "simplexdb-fetch/1.0"})
    with urllib.request.urlopen(req) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%} of {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    part.rename(dest)


def write_vecs(path: Path, rows: np.ndarray) -> None:
    """Write a 2-D float32 or int32 array as fvecs/ivecs."""
    if rows.dtype == np.float32:
        payload = np.ascontiguousarray(rows, dtype="<f4").view("<i4")
    elif rows.dtype == np.int32:
        payload = np.ascontiguousarray(rows, dtype="<i4")
    else:
        raise TypeError(f"unsupported dtype {rows.dtype}")
    n, dim = payload.shape
    out = np.empty((n, dim + 1), dtype="<i4")
    out[:, 0] = dim
    out[:, 1:] = payload
    tmp = path.with_suffix(path.suffix + ".tmp")
    out.tofile(tmp)
    tmp.rename(path)


def convert(name: str, root: Path) -> None:
    spec = DATASETS[name]
    raw = root / "raw" / Path(spec["url"]).name
    download(spec["url"], raw)

    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw, "r") as f:
        base = np.asarray(f["train"], dtype=np.float32)
        query = np.asarray(f["test"], dtype=np.float32)
        neighbors = np.asarray(f["neighbors"], dtype=np.int32)

    write_vecs(out_dir / "base.fvecs", base)
    write_vecs(out_dir / "query.fvecs", query)
    write_vecs(out_dir / "groundtruth.ivecs", neighbors)
    meta = {
        "name": name,
        "metric": spec["metric"],
        "dim": int(base.shape[1]),
        "base": int(base.shape[0]),
        "queries": int(query.shape[0]),
        "neighbors_per_query": int(neighbors.shape[1]),
        "source": spec["url"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  wrote {out_dir}: {meta['base']} x {meta['dim']}, {meta['queries']} queries", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", choices=sorted(DATASETS))
    parser.add_argument("--dir", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    for name in args.names:
        print(f"{name}:", file=sys.stderr)
        convert(name, args.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
