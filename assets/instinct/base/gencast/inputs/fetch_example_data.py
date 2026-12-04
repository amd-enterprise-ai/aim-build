# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Download a GenCast example dataset from Google DeepMind's public bucket.

Usage: python fetch_example_data.py <outdir> [<file name> ...]

Each file is pinned by its GCS generation, checked against the MD5 the bucket
publishes for it, and written as <outdir>/<file name> with a manifest.json
recording its source and SHA-256. Standard library only.
"""

import base64
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

BASE_URL = "https://storage.googleapis.com/dm_graphcast/gencast/dataset"

# file name -> (generation, base64 MD5, size in bytes)
FILES = {
    # ERA5, 2019-03-29, 0.25 degree, 13 levels: two input times and 4 twelve-hourly targets.
    "source-era5_date-2019-03-29_res-0.25_levels-13_steps-04.nc": (
        "1733326336218396",
        "gWmuevULexjXSVS8Bb+WgA==",
        2101478512,
    ),
    # The same with 30 targets (15 days), for scoring a full-length forecast.
    "source-era5_date-2019-03-29_res-0.25_levels-13_steps-30.nc": (
        "1733326337999608",
        "pomzkafHvPojXSHaJSh55w==",
        11171843088,
    ),
}
DEFAULT_FILES = ("source-era5_date-2019-03-29_res-0.25_levels-13_steps-04.nc",)


def fetch(name, outdir):
    generation, md5, size = FILES[name]
    url = "%s/%s?generation=%s" % (BASE_URL, urllib.parse.quote(name), generation)
    dest = os.path.join(outdir, name)
    partial = dest + ".partial"
    md5_h, sha_h = hashlib.md5(), hashlib.sha256()  # noqa: S324 -- MD5 only to match the bucket's checksum
    with urllib.request.urlopen(url, timeout=600) as resp, open(partial, "wb") as out:  # noqa: S310
        while True:
            block = resp.read(1 << 22)
            if not block:
                break
            out.write(block)
            md5_h.update(block)
            sha_h.update(block)
    got = base64.b64encode(md5_h.digest()).decode("ascii")
    if got != md5 or os.path.getsize(partial) != size:
        os.remove(partial)
        raise SystemExit("%s failed its check: md5 %s (want %s), %d bytes (want %d)" % (name, got, md5, size, size))
    os.replace(partial, dest)
    print("fetched %s (%d bytes)" % (name, size), flush=True)
    return {"file": name, "source": url, "sha256": sha_h.hexdigest(), "bytes": size}


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    outdir, names = argv[0], argv[1:] or list(DEFAULT_FILES)
    unknown = [n for n in names if n not in FILES]
    if unknown:
        raise SystemExit("unknown files %s; known: %s" % (unknown, sorted(FILES)))
    os.makedirs(outdir, exist_ok=True)
    manifest = [fetch(n, outdir) for n in names]
    with open(os.path.join(outdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
