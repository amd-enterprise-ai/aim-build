# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Checkpoint resolution and the range-read download. Stdlib only, no network."""

import hashlib
import io
import json
import os
import stat
import urllib.error
import zipfile

import checkpoints
import pytest

CONTENTS = {
    "diffusion.mdlus": b"diffusion network " * 4096,
    "regression.mdlus": b"regression network " * 4096,
    "LICENSE.txt": b"Apache License 2.0\n",
}
DATASET = "corrdiff_inference_package/dataset/2023-01-24-cwb-4years_5times.zarr/XLAT/0.0"


@pytest.fixture(autouse=True)
def fake_hashes(monkeypatch):
    monkeypatch.setattr(checkpoints, "SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in CONTENTS.items()})


@pytest.fixture
def no_default_mounts(tmp_path, monkeypatch):
    monkeypatch.delenv("CORRDIFF_WEIGHTS_DIR", raising=False)
    monkeypatch.setattr(
        checkpoints,
        "weights_candidates",
        lambda: (os.environ.get("CORRDIFF_WEIGHTS_DIR", ""), str(tmp_path / "data" / "weights")),
    )


def _package_zip():
    """Package-shaped zip in NGC's member order, dataset first. Returns (bytes, dataset span)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(DATASET, os.urandom(1 << 20))
        for name in ("LICENSE.txt", "regression.mdlus", "diffusion.mdlus"):
            zf.writestr(checkpoints.ARCHIVE_DIR + name, CONTENTS[name])
    raw = buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        info = zf.getinfo(DATASET)
        first_checkpoint = min(zf.getinfo(checkpoints.ARCHIVE_DIR + n).header_offset for n in CONTENTS)
    return raw, (info.header_offset, first_checkpoint)


class _Response:
    def __init__(self, status, body, headers):
        self.status, self._body, self.headers = status, body, headers

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, raw, honour_ranges=True):
    """Fake urlopen: the NGC file API returns a signed URL, which serves byte ranges of ``raw``."""
    served = []

    def urlopen(request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        if url == checkpoints.NGC_FILE_API:
            return _Response(200, json.dumps({"urls": ["https://xfiles.example/pkg.zip"]}).encode(), {})
        spec = request.get_header("Range").split("=")[1]
        first, last = (len(raw) - int(spec[1:]), len(raw) - 1) if spec.startswith("-") else map(int, spec.split("-"))
        served.append((first, last + 1))
        if not honour_ranges:
            return _Response(200, raw, {})
        return _Response(206, raw[first : last + 1], {"Content-Range": "bytes %d-%d/%d" % (first, last, len(raw))})

    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", urlopen)
    return served


def _write_checkpoints(directory, names=CONTENTS):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(CONTENTS[name])
    return directory


def test_download_never_reads_the_sample_dataset(tmp_path, monkeypatch):
    raw, (dataset_start, dataset_end) = _package_zip()
    served = _serve(monkeypatch, raw)
    monkeypatch.setattr(checkpoints, "RANGE_BLOCK", 4096)
    checkpoints.download(str(tmp_path))
    for name, data in CONTENTS.items():
        assert (tmp_path / name).read_bytes() == data
    assert len(served) > 3
    assert all(end <= dataset_start or start >= dataset_end for start, end in served)


def test_extracted_checkpoints_are_readable_by_others(tmp_path):
    raw, _ = _package_zip()
    umask = os.umask(0o022)
    try:
        checkpoints.extract(io.BytesIO(raw), str(tmp_path))
    finally:
        os.umask(umask)
    assert {stat.S_IMODE((tmp_path / name).stat().st_mode) for name in CONTENTS} == {0o644}


def test_range_reader_refuses_reads_before_the_floor(monkeypatch):
    raw, (_, first_checkpoint) = _package_zip()
    served = _serve(monkeypatch, raw)
    reader = checkpoints.RangeReader("https://xfiles.example/pkg.zip")
    reader.floor = first_checkpoint
    reader.seek(first_checkpoint - 10)
    with pytest.raises(RuntimeError, match="before the checkpoints"):
        reader.read(20)
    assert served == [(len(raw) - 1, len(raw))]


def test_download_needs_range_support(tmp_path, monkeypatch):
    raw, _ = _package_zip()
    _serve(monkeypatch, raw, honour_ranges=False)
    with pytest.raises(RuntimeError, match="ignored the range request"):
        checkpoints.download(str(tmp_path))


def test_download_explains_how_to_run_offline(tmp_path, monkeypatch):
    def unreachable(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", unreachable)
    with pytest.raises(RuntimeError, match="CORRDIFF_WEIGHTS_DIR"):
        checkpoints.download(str(tmp_path))


def test_extract_rejects_a_checksum_mismatch(tmp_path, monkeypatch):
    raw, _ = _package_zip()
    monkeypatch.setitem(checkpoints.SHA256, "regression.mdlus", "0" * 64)
    with pytest.raises(RuntimeError, match="regression.mdlus"):
        checkpoints.extract(io.BytesIO(raw), str(tmp_path))
    assert not (tmp_path / "regression.mdlus").exists()
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".part")]


def test_resolve_prefers_mounted_checkpoints(tmp_path, monkeypatch, no_default_mounts):
    mounted = _write_checkpoints(tmp_path / "mounted", checkpoints.NETWORKS)
    _write_checkpoints(tmp_path / "data" / "weights")
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(mounted))
    monkeypatch.setattr(checkpoints, "download", lambda dest: pytest.fail("a mount must not download"))
    assert checkpoints.resolve(str(tmp_path / "cache")) == str(mounted)


def test_resolve_rejects_mounted_checkpoints_that_differ(tmp_path, monkeypatch, no_default_mounts):
    mounted = _write_checkpoints(tmp_path / "mounted", checkpoints.NETWORKS)
    (mounted / "diffusion.mdlus").write_bytes(b"another checkpoint")
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(mounted))
    with pytest.raises(RuntimeError, match="diffusion.mdlus"):
        checkpoints.resolve(str(tmp_path / "cache"))


def test_resolve_extracts_a_mounted_package_archive(tmp_path, monkeypatch, no_default_mounts):
    raw, _ = _package_zip()
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    (mounted / checkpoints.PACKAGE_ARCHIVE).write_bytes(raw)
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(mounted))
    monkeypatch.setattr(checkpoints, "download", lambda dest: pytest.fail("a mounted archive must not download"))
    resolved = checkpoints.resolve(str(tmp_path / "cache"))
    assert resolved == str(tmp_path / "cache" / checkpoints.CACHE_SUBDIR)
    assert sorted(os.listdir(resolved)) == sorted(CONTENTS)


def test_resolve_reuses_a_verified_cache(tmp_path, monkeypatch, no_default_mounts):
    _write_checkpoints(tmp_path / "cache" / checkpoints.CACHE_SUBDIR)
    monkeypatch.setattr(checkpoints, "download", lambda dest: pytest.fail("a verified cache must not download"))
    assert checkpoints.resolve(str(tmp_path / "cache")) == str(tmp_path / "cache" / checkpoints.CACHE_SUBDIR)


def test_resolve_downloads_over_a_corrupt_cache(tmp_path, monkeypatch, no_default_mounts):
    cache = _write_checkpoints(tmp_path / "cache" / checkpoints.CACHE_SUBDIR)
    (cache / "regression.mdlus").write_bytes(b"truncated")
    calls = []
    monkeypatch.setattr(checkpoints, "download", lambda dest: calls.append(dest))
    assert checkpoints.resolve(str(tmp_path / "cache")) == str(cache)
    assert calls == [str(cache)]


def test_find_mounted_skips_a_directory_without_weights(tmp_path, monkeypatch, no_default_mounts):
    empty = tmp_path / "empty"
    empty.mkdir()
    fallback = _write_checkpoints(tmp_path / "data" / "weights", checkpoints.NETWORKS)
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(empty))
    assert checkpoints.find_mounted() == (str(fallback), "checkpoints")
