# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The two CorrDiff-Taiwan networks, without the CC BY-NC-ND sample dataset.

NVIDIA ships CorrDiff-Taiwan on NGC as one zip, ``corrdiff_inference_package``
version 1. It holds the Apache-2.0 checkpoints (``checkpoints/diffusion.mdlus``,
``checkpoints/regression.mdlus`` and their ``LICENSE.txt``) and a sample dataset
under CC BY-NC-ND 4.0. The AIM reads only the checkpoints: the zip's central
directory and the three checkpoint members are fetched with HTTP range requests,
in file order, and reads before the first checkpoint member are refused, so no
byte of the dataset is downloaded. Every file is checked against a pinned
SHA-256.

Resolution order: a mounted directory that holds the two checkpoints, or the
package zip (read locally the same way), then a verified copy in the cache, then
the NGC download into the cache. Stdlib only.
"""

import hashlib
import io
import json
import os
import urllib.error
import urllib.request
import uuid
import zipfile

NGC_FILE_API = (
    "https://api.ngc.nvidia.com/v2/models/org/nvidia/team/modulus/corrdiff_inference_package/1/files"
    "?path=corrdiff_inference_package.zip"
)
PACKAGE_ARCHIVE = "corrdiff_inference_package.zip"
ARCHIVE_DIR = "corrdiff_inference_package/checkpoints/"
SHA256 = {
    "diffusion.mdlus": "c2c62b69dcd843cea1a168832c0b32f797b586f6026b895455f7676e30277a98",
    "regression.mdlus": "bceef3d483485d26ea33f4d7178529d4339e74bbd265a7cecb4d0730cc75eb51",
    "LICENSE.txt": "919eb91f6b54563c4fda5a2c66d9d60f1f5cab1bf3cfe2ad154a9b3da0c66aab",
}
NETWORKS = ("diffusion.mdlus", "regression.mdlus")
CACHE_SUBDIR = os.path.join("corrdiff", "checkpoints")
RANGE_BLOCK = 16 << 20
TIMEOUT_S = 120


def weights_candidates():
    return (
        os.environ.get("CORRDIFF_WEIGHTS_DIR", ""),
        os.path.join(os.environ.get("AIM_DATA_DIR", "/workspace/data"), "weights"),
        "/workspace/data/weights",
        "/workspace/weights",
    )


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified(directory, names):
    return all(
        os.path.isfile(os.path.join(directory, name)) and sha256_of(os.path.join(directory, name)) == SHA256[name]
        for name in names
    )


def find_mounted():
    """First mounted ``(directory, kind)``: kind ``"checkpoints"`` or ``"archive"``, else ``(None, None)``."""
    for cand in weights_candidates():
        if not cand:
            continue
        if all(os.path.isfile(os.path.join(cand, name)) for name in NETWORKS):
            return cand, "checkpoints"
        if os.path.isfile(os.path.join(cand, PACKAGE_ARCHIVE)):
            return cand, "archive"
    return None, None


class RangeReader(io.RawIOBase):
    """Seekable read-only view of a remote file, one HTTP range request per read."""

    def __init__(self, url, timeout=TIMEOUT_S):
        super().__init__()
        self.url = url
        self.timeout = timeout
        self.pos = 0
        self.floor = 0
        self.ranges = []
        with self._get("bytes=-1") as resp:
            if resp.status != 206:
                raise RuntimeError("NGC ignored the range request (HTTP %d)" % resp.status)
            self.size = int(resp.headers["Content-Range"].rsplit("/", 1)[1])

    def _get(self, byte_range):
        request = urllib.request.Request(self.url, headers={"Range": byte_range})
        return urllib.request.urlopen(request, timeout=self.timeout)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.pos)
        if count <= 0:
            return 0
        if self.pos < self.floor:
            raise RuntimeError("refusing to read byte %d of the package, before the checkpoints" % self.pos)
        with self._get("bytes=%d-%d" % (self.pos, self.pos + count - 1)) as resp:
            data = resp.read()
        if len(data) != count:
            raise OSError("short range read at byte %d: wanted %d, got %d" % (self.pos, count, len(data)))
        buffer[:count] = data
        self.ranges.append((self.pos, self.pos + count))
        self.pos += count
        return count


def extract(archive, dest, reader=None):
    """Copy the checkpoint members of the package zip ``archive`` into ``dest`` and verify them.

    With ``reader``, the remote file under ``archive``, reads before the first
    checkpoint member are refused once the central directory is known.
    """
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = sorted(SHA256, key=lambda name: zf.getinfo(ARCHIVE_DIR + name).header_offset)
        if reader is not None:
            reader.floor = zf.getinfo(ARCHIVE_DIR + members[0]).header_offset
        for name in members:
            target = os.path.join(dest, name)
            partial = os.path.join(dest, "%s.%s.part" % (name, uuid.uuid4().hex))
            try:
                digest = hashlib.sha256()
                with zf.open(ARCHIVE_DIR + name) as src, open(partial, "xb") as out:
                    for block in iter(lambda: src.read(8 << 20), b""):
                        digest.update(block)
                        out.write(block)
                if digest.hexdigest() != SHA256[name]:
                    raise RuntimeError(
                        "%s from the CorrDiff package has SHA-256 %s, expected %s"
                        % (name, digest.hexdigest(), SHA256[name])
                    )
                os.replace(partial, target)
            finally:
                if os.path.exists(partial):
                    os.unlink(partial)


def signed_url(api=NGC_FILE_API, timeout=TIMEOUT_S):
    """Resolve NGC's public file endpoint to its signed download URL."""
    with urllib.request.urlopen(api, timeout=timeout) as resp:
        urls = json.loads(resp.read().decode()).get("urls") or []
    if not urls:
        raise RuntimeError("NGC returned no download URL for %s" % api)
    return urls[0]


def download(dest):
    """Fetch only the checkpoint members of the NGC package zip into ``dest``."""
    try:
        reader = RangeReader(signed_url())
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            "could not reach NGC for the CorrDiff checkpoints (%s). Mount a directory holding %s via "
            "CORRDIFF_WEIGHTS_DIR to run without network." % (exc, " and ".join(NETWORKS))
        ) from exc
    extract(io.BufferedReader(reader, buffer_size=RANGE_BLOCK), dest, reader)
    fetched = sum(end - start for start, end in reader.ranges)
    print("CorrDiff checkpoints: fetched %d of the package's %d bytes into %s" % (fetched, reader.size, dest))
    return reader


def resolve(cache_dir):
    """Directory holding verified ``diffusion.mdlus`` and ``regression.mdlus``."""
    mounted, kind = find_mounted()
    if kind == "checkpoints":
        bad = [name for name in NETWORKS if sha256_of(os.path.join(mounted, name)) != SHA256[name]]
        if bad:
            raise RuntimeError(
                "%s in %s do not match the CorrDiff-Taiwan checkpoints this AIM was calibrated for"
                % (", ".join(bad), mounted)
            )
        return mounted
    cache = os.path.join(cache_dir, CACHE_SUBDIR)
    if _verified(cache, SHA256):
        return cache
    if kind == "archive":
        with open(os.path.join(mounted, PACKAGE_ARCHIVE), "rb") as fh:
            extract(fh, cache)
    else:
        download(cache)
    return cache
