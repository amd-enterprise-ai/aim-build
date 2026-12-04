# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The pinned weight downloads, their sha256 checks and the extraction of the molecule library."""

from __future__ import annotations

import io
import json
import logging
import shutil
import sys
import types
from pathlib import Path

import boltz2_assets
import pytest


@pytest.mark.parametrize(
    ("mode", "files", "present"),
    [
        ("structure", ["boltz2_conf.ckpt"], True),
        ("structure", ["boltz2_aff.ckpt"], False),
        ("affinity", ["boltz2_conf.ckpt"], False),
        ("affinity", ["boltz2_conf.ckpt", "boltz2_aff.ckpt"], True),
    ],
)
def test_assets_present_asks_only_for_the_checkpoints_of_the_mode(tmp_path, mode, files, present):
    (tmp_path / "mols").mkdir()
    for name in files:
        (tmp_path / name).write_text("x")
    assert boltz2_assets.assets_present(tmp_path, mode) is present


def _mols_archive_bytes() -> bytes:
    import io
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo("mols/ALA.pkl")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    return buffer.getvalue()


class _Fetched(list):
    """The URLs that the fake ``urlopen`` served, and what each URL answers.

    A body is ``bytes``, an exception to raise, a ``(bytes, exception)`` pair for a transfer that breaks
    after some bytes, or a list of these that answers one request each.
    """

    bodies: dict


class _Response(io.BytesIO):
    def __init__(self, body: bytes, error: Exception | None = None) -> None:
        super().__init__(body)
        self._error = error

    def read(self, size: int = -1) -> bytes:
        data = super().read(size)
        if not data and self._error is not None:
            raise self._error
        return data


def _fake_downloads(monkeypatch, tmp_path):
    """Replace upstream's URLs, ``urlopen`` and the pinned digests; return the fetched URLs."""
    import hashlib
    import urllib.request

    main = types.ModuleType("boltz.main")
    main.MOL_URL = "https://example.test/mols.tar"
    main.BOLTZ2_URL_WITH_FALLBACK = ["https://example.test/conf.ckpt"]
    main.BOLTZ2_AFFINITY_URL_WITH_FALLBACK = ["https://example.test/aff.ckpt"]
    monkeypatch.setitem(sys.modules, "boltz", types.ModuleType("boltz"))
    monkeypatch.setitem(sys.modules, "boltz.main", main)

    fetched = _Fetched()
    fetched.bodies = {
        "https://example.test/mols.tar": _mols_archive_bytes(),
        "https://example.test/conf.ckpt": b"conf",
        "https://example.test/aff.ckpt": b"aff",
    }
    for name, url in (
        ("mols.tar", "https://example.test/mols.tar"),
        ("boltz2_conf.ckpt", "https://example.test/conf.ckpt"),
        ("boltz2_aff.ckpt", "https://example.test/aff.ckpt"),
    ):
        monkeypatch.setitem(boltz2_assets.ASSET_SHA256, name, hashlib.sha256(fetched.bodies[url]).hexdigest())

    def urlopen(url, timeout=None):
        fetched.append(url)
        assert timeout == boltz2_assets.DOWNLOAD_TIMEOUT_S
        body = fetched.bodies[url]
        if isinstance(body, list):
            body = body.pop(0)
        if isinstance(body, Exception):
            raise body
        if isinstance(body, tuple):
            return _Response(*body)
        return _Response(body)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return fetched


@pytest.mark.parametrize(
    ("mode", "checkpoints"),
    [
        ("structure", ["boltz2_conf.ckpt"]),
        ("affinity", ["boltz2_conf.ckpt", "boltz2_aff.ckpt"]),
    ],
)
def test_each_mode_downloads_only_the_checkpoints_it_loads(tmp_path, monkeypatch, mode, checkpoints):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    boltz2_assets.ensure_boltz2_assets(cache, mode)
    assert sorted(p.name for p in cache.glob("*.ckpt")) == sorted(checkpoints)
    assert (cache / "mols").is_dir()
    assert len(fetched) == 1 + len(checkpoints)
    assert boltz2_assets.assets_present(cache, mode)


def test_a_cache_with_a_verified_mols_directory_fetches_no_archive(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched == ["https://example.test/conf.ckpt"]
    assert not (cache / "mols.tar").exists()


def _stage_mols(cache, digest=None):
    """Stage a ``mols`` directory with the marker of a verified extraction."""
    (cache / "mols").mkdir(parents=True)
    (cache / "mols" / "staged.pkl").write_bytes(b"staged")
    marker = digest or boltz2_assets.ASSET_SHA256["mols.tar"]
    (cache / "mols.sha256").write_text(json.dumps({"sha256": marker}))


def _pin(monkeypatch, path):
    """Pin ``path`` as the expected content of its file name."""
    import hashlib

    monkeypatch.setitem(boltz2_assets.ASSET_SHA256, path.name, hashlib.sha256(path.read_bytes()).hexdigest())


def _staged_archive(cache, add_members, monkeypatch):
    import io
    import tarfile

    cache.mkdir()
    with tarfile.open(cache / "mols.tar", "w") as tar:
        info = tarfile.TarInfo("mols/ALA.pkl")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
        add_members(tar)
    _pin(monkeypatch, cache / "mols.tar")


def test_the_mols_archive_extracts_its_regular_members(tmp_path, monkeypatch):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, lambda tar: None, monkeypatch)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "mols" / "ALA.pkl").read_bytes() == b"x"
    assert not list(cache.glob(".mols-*"))


def _traversal(tar):
    import io
    import tarfile

    info = tarfile.TarInfo("../outside.txt")
    info.size = 1
    tar.addfile(info, io.BytesIO(b"x"))


def _outside_symlink(tar):
    import tarfile

    info = tarfile.TarInfo("mols/link")
    info.type = tarfile.SYMTYPE
    info.linkname = "../../outside.txt"
    tar.addfile(info)


@pytest.mark.parametrize("add_members", [_traversal, _outside_symlink])
def test_a_mols_archive_member_outside_the_cache_is_refused(tmp_path, monkeypatch, add_members):
    import tarfile

    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, add_members, monkeypatch)
    with pytest.raises(tarfile.FilterError):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (tmp_path / "outside.txt").exists()
    assert not (cache / "mols").exists()
    assert not list(cache.glob(".mols-*"))

    _staged_archive(tmp_path / "cache2", lambda tar: None, monkeypatch)
    (cache / "mols.tar").write_bytes((tmp_path / "cache2" / "mols.tar").read_bytes())
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "mols" / "ALA.pkl").read_bytes() == b"x"
    assert not list(cache.glob(".mols-*"))


def test_a_stale_staging_directory_is_removed_by_the_next_extraction(tmp_path, monkeypatch):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, lambda tar: None, monkeypatch)
    (cache / ".mols-stale").mkdir()
    (cache / ".mols-stale" / "part").write_text("x")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not list(cache.glob(".mols-*"))


def test_an_archive_without_a_mols_directory_is_refused(tmp_path, monkeypatch):
    import io
    import tarfile

    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    with tarfile.open(cache / "mols.tar", "w") as tar:
        info = tarfile.TarInfo("other/ALA.pkl")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    _pin(monkeypatch, cache / "mols.tar")
    with pytest.raises(RuntimeError, match="no 'mols/' directory"):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (cache / "mols").exists()
    assert not list(cache.glob(".mols-*"))


def test_an_absolute_mols_archive_member_stays_inside_the_cache(tmp_path, monkeypatch):
    import io
    import tarfile

    def absolute(tar):
        info = tarfile.TarInfo(str(tmp_path / "outside.txt"))
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))

    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, absolute, monkeypatch)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (tmp_path / "outside.txt").exists()


def test_a_second_download_run_fetches_nothing(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    boltz2_assets.ensure_boltz2_assets(cache, "affinity")
    fetched.clear()
    boltz2_assets.ensure_boltz2_assets(cache, "affinity")
    assert fetched == []


def test_a_structure_cache_gets_the_affinity_checkpoint_when_the_mode_changes(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    fetched.clear()
    boltz2_assets.ensure_boltz2_assets(cache, "affinity")
    assert fetched == ["https://example.test/aff.ckpt"]


def _symlink(name, target):
    def add(tar):
        import tarfile

        info = tarfile.TarInfo(name)
        info.type = tarfile.SYMTYPE
        info.linkname = target
        tar.addfile(info)

    return add


def _sibling_file(tar):
    import io
    import tarfile

    info = tarfile.TarInfo("other/file.pkl")
    info.size = 1
    tar.addfile(info, io.BytesIO(b"x"))


@pytest.mark.parametrize(
    "add_members",
    [
        _symlink("mols/link", "missing.pkl"),
        lambda tar: (_sibling_file(tar), _symlink("mols/link", "../other/file.pkl")(tar)),
        lambda tar: (_sibling_file(tar), _symlink("mols/link", "../other")(tar)),
        _symlink("mols/link", ".."),
    ],
    ids=["dangling", "to-a-sibling-file", "to-a-sibling-directory", "to-the-parent"],
)
def test_a_symlink_that_does_not_stay_inside_mols_is_refused(tmp_path, monkeypatch, add_members):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, add_members, monkeypatch)
    with pytest.raises(RuntimeError, match="symlink that does not point to a file inside 'mols/': 'mols/link'"):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (cache / "mols").exists()
    assert not list(cache.glob(".mols-*"))


def test_a_symlink_to_a_member_of_the_mols_archive_is_kept(tmp_path, monkeypatch):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, _symlink("mols/link", "ALA.pkl"), monkeypatch)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "mols" / "link").read_bytes() == b"x"


def test_extraction_needs_the_tarfile_data_filter(tmp_path, monkeypatch):
    import tarfile

    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, lambda tar: None, monkeypatch)
    monkeypatch.delattr(tarfile, "data_filter")
    with pytest.raises(RuntimeError, match="needs Python 3.10.12, 3.11.4, 3.12 or later"):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (cache / "mols").exists()


def test_a_download_goes_through_a_part_file_that_is_gone_after_the_rename(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    seen = []

    class Watching(_Response):
        def read(self, size=-1):
            seen.append(sorted(p.name for p in cache.glob("*.part")))
            return super().read(size)

    fetched.bodies["https://example.test/conf.ckpt"] = b"conf"
    import urllib.request

    inner = urllib.request.urlopen
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda url, timeout=None: Watching(inner(url, timeout=timeout).read())
    )
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert ["boltz2_conf.ckpt.part"] in seen
    assert not list(cache.glob("*.part"))
    assert (cache / "boltz2_conf.ckpt").read_bytes() == b"conf"


def test_an_interrupted_download_leaves_no_final_file_and_the_next_start_downloads_again(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    broken = (b"co", OSError("connection reset"))
    fetched.bodies["https://example.test/conf.ckpt"] = [broken, broken]
    with pytest.raises(RuntimeError, match="Failed to download boltz2_conf.ckpt.*connection reset"):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (cache / "boltz2_conf.ckpt").exists()
    assert not list(cache.glob("*.part"))

    fetched.bodies["https://example.test/conf.ckpt"] = b"conf"
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "boltz2_conf.ckpt").read_bytes() == b"conf"


def test_a_single_source_is_tried_twice_and_the_second_download_can_succeed(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    fetched.bodies["https://example.test/conf.ckpt"] = [b"corrupt", b"conf"]
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched == ["https://example.test/conf.ckpt"] * 2
    assert (cache / "boltz2_conf.ckpt").read_bytes() == b"conf"
    assert not list(cache.glob("*.part"))


def test_two_downloads_that_fail_their_hash_stop_the_start_and_name_the_file_and_the_digest(tmp_path, monkeypatch):
    import hashlib

    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    fetched.bodies["https://example.test/conf.ckpt"] = b"corrupt"
    with pytest.raises(
        boltz2_assets.AssetHashMismatch, match="boltz2_conf.ckpt does not match its pinned sha256"
    ) as raised:
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert hashlib.sha256(b"corrupt").hexdigest() in str(raised.value)
    assert "https://example.test/conf.ckpt" in str(raised.value)
    assert len(fetched) == 2
    assert not (cache / "boltz2_conf.ckpt").exists()
    assert not list(cache.glob("*.part"))


def test_a_mols_archive_that_fails_its_hash_is_never_extracted(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    fetched.bodies["https://example.test/mols.tar"] = b"corrupt"
    with pytest.raises(boltz2_assets.AssetHashMismatch, match="mols.tar"):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (cache / "mols").exists()
    assert not (cache / "mols.tar").exists()


def test_a_staged_checkpoint_that_fails_its_hash_is_replaced(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    (cache / "boltz2_conf.ckpt").write_bytes(b"tampered")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "boltz2_conf.ckpt").read_bytes() == b"conf"
    assert fetched == ["https://example.test/conf.ckpt"]


def test_a_checked_file_is_not_read_again_while_it_is_unchanged(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    (cache / "boltz2_conf.ckpt").write_bytes(b"conf")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "boltz2_conf.ckpt.sha256").is_file()

    monkeypatch.setattr(boltz2_assets, "_sha256_file", lambda path: pytest.fail("hashed again"))
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    boltz2_assets.verify_staged_assets(cache, "structure")
    assert fetched == []


@pytest.mark.parametrize("change", ["same-size-content", "mtime-only", "size-only"])
def test_a_checked_file_that_changed_is_hashed_again(tmp_path, monkeypatch, change):
    import os

    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    ckpt = cache / "boltz2_conf.ckpt"
    ckpt.write_bytes(b"conf")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    stat = ckpt.stat()

    hashed = []
    real = boltz2_assets._sha256_file
    monkeypatch.setattr(boltz2_assets, "_sha256_file", lambda path: hashed.append(path.name) or real(path))
    if change == "same-size-content":
        ckpt.write_bytes(b"c0nf")
        os.utime(ckpt, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    elif change == "mtime-only":
        os.utime(ckpt, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    else:
        ckpt.write_bytes(b"conf+")
        os.utime(ckpt, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert hashed[0] == "boltz2_conf.ckpt"
    if change == "mtime-only":
        assert fetched == []
    else:
        assert ckpt.read_bytes() == b"conf"
        assert fetched == ["https://example.test/conf.ckpt"]


@pytest.mark.parametrize("marker", [b"\xff\xfe\x00", b"", b"{not json"])
def test_a_marker_that_cannot_be_read_means_a_new_hash_check(tmp_path, monkeypatch, marker):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    (cache / "boltz2_conf.ckpt").write_bytes(b"conf")
    (cache / "boltz2_conf.ckpt.sha256").write_bytes(marker)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    boltz2_assets.verify_staged_assets(cache, "structure")
    assert fetched == []
    assert (cache / "boltz2_conf.ckpt.sha256").read_text().startswith("{")


def test_a_read_only_cache_with_good_files_starts_without_a_marker(tmp_path, monkeypatch):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    (cache / "boltz2_conf.ckpt").write_bytes(b"conf")
    cache.chmod(0o555)
    try:
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
        boltz2_assets.verify_staged_assets(cache, "structure")
    finally:
        cache.chmod(0o755)
    assert fetched == []
    assert not (cache / "boltz2_conf.ckpt.sha256").exists()


def test_a_read_only_cache_with_a_bad_file_stops_the_start(tmp_path, monkeypatch):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    (cache / "boltz2_conf.ckpt").write_bytes(b"tampered")
    cache.chmod(0o555)
    try:
        with pytest.raises(boltz2_assets.AssetHashMismatch, match="boltz2_conf.ckpt"):
            boltz2_assets.ensure_boltz2_assets(cache, "structure")
    finally:
        cache.chmod(0o755)


def test_staged_checkpoints_of_the_mode_must_match_their_hash(tmp_path, monkeypatch):
    _fake_downloads(monkeypatch, tmp_path)
    (tmp_path / "boltz2_conf.ckpt").write_bytes(b"conf")
    (tmp_path / "boltz2_aff.ckpt").write_bytes(b"tampered")
    boltz2_assets.verify_staged_assets(tmp_path, "structure")
    with pytest.raises(boltz2_assets.AssetHashMismatch, match="boltz2_aff.ckpt does not match"):
        boltz2_assets.verify_staged_assets(tmp_path, "affinity")


def test_the_gateway_is_tried_first_and_a_bad_gateway_file_falls_back_to_the_pinned_hugging_face_revision(
    tmp_path, monkeypatch
):

    fetched = _fake_downloads(monkeypatch, tmp_path)
    gateway = "https://gateway.test/boltz2_conf.ckpt"
    hugging_face = (
        f"https://huggingface.co/boltz-community/boltz-2/resolve/{boltz2_assets.HF_REVISION}/boltz2_conf.ckpt"
    )
    sys.modules["boltz.main"].BOLTZ2_URL_WITH_FALLBACK = [
        gateway,
        "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_conf.ckpt",
    ]
    fetched.bodies[gateway] = b"bad gateway bytes"
    fetched.bodies[hugging_face] = b"conf"
    cache = tmp_path / "cache"
    _stage_mols(cache)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched == [gateway, hugging_face]
    assert (cache / "boltz2_conf.ckpt").read_bytes() == b"conf"
    assert not list(cache.glob("*.part"))


def test_a_failing_gateway_falls_back_to_hugging_face_and_a_total_failure_lists_both_urls(tmp_path, monkeypatch):

    fetched = _fake_downloads(monkeypatch, tmp_path)
    gateway = "https://gateway.test/boltz2_conf.ckpt"
    hugging_face = (
        f"https://huggingface.co/boltz-community/boltz-2/resolve/{boltz2_assets.HF_REVISION}/boltz2_conf.ckpt"
    )
    sys.modules["boltz.main"].BOLTZ2_URL_WITH_FALLBACK = [
        gateway,
        "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_conf.ckpt",
    ]
    fetched.bodies[gateway] = OSError("down")
    fetched.bodies[hugging_face] = b"bad"
    cache = tmp_path / "cache"
    _stage_mols(cache)
    with pytest.raises(boltz2_assets.AssetHashMismatch) as raised:
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert gateway in str(raised.value) and hugging_face in str(raised.value) and "down" in str(raised.value)


def test_the_pinned_digests_cover_every_downloaded_file():
    assert set(boltz2_assets.ASSET_SHA256) == {"mols.tar", "boltz2_conf.ckpt", "boltz2_aff.ckpt"}
    assert all(len(digest) == 64 and int(digest, 16) >= 0 for digest in boltz2_assets.ASSET_SHA256.values())
    assert len(boltz2_assets.HF_REVISION) == 40


def test_a_mols_directory_without_a_marker_is_extracted_again_from_a_checked_archive(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    (cache / "mols").mkdir(parents=True)
    (cache / "mols" / "planted.pkl").write_bytes(b"planted")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched[0] == "https://example.test/mols.tar"
    assert sorted(p.name for p in (cache / "mols").iterdir()) == ["ALA.pkl"]
    assert not list(cache.glob(".mols-*"))
    assert json.loads((cache / "mols.sha256").read_text()) == {"sha256": boltz2_assets.ASSET_SHA256["mols.tar"]}

    fetched.clear()
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched == []


def test_a_mols_directory_with_a_marker_is_not_extracted_again(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched == ["https://example.test/conf.ckpt"]
    assert (cache / "mols" / "staged.pkl").read_bytes() == b"staged"


@pytest.mark.parametrize("marker", ["0" * 64, None], ids=["other-digest", "unreadable"])
def test_a_marker_that_does_not_name_the_pinned_archive_does_not_count(tmp_path, monkeypatch, marker):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache, digest=marker)
    if marker is None:
        (cache / "mols.sha256").write_text("not json")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert not (cache / "mols" / "staged.pkl").exists()
    assert (cache / "mols" / "ALA.pkl").read_bytes() == b"x"


def test_a_staged_mols_archive_that_fails_its_hash_is_replaced_before_the_extraction(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    (cache / "mols").mkdir(parents=True)
    (cache / "mols.tar").write_bytes(b"tampered")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched[0] == "https://example.test/mols.tar"
    assert (cache / "mols" / "ALA.pkl").read_bytes() == b"x"


def test_staged_mols_without_a_marker_are_used_with_a_warning_when_downloads_are_off(tmp_path, monkeypatch, caplog):
    _fake_downloads(monkeypatch, tmp_path)
    (tmp_path / "boltz2_conf.ckpt").write_bytes(b"conf")
    (tmp_path / "mols").mkdir()
    with caplog.at_level(logging.WARNING):
        boltz2_assets.verify_staged_assets(tmp_path, "structure")
    assert "mols is not verified" in caplog.text

    caplog.clear()
    (tmp_path / "mols.sha256").write_text(json.dumps({"sha256": boltz2_assets.ASSET_SHA256["mols.tar"]}))
    with caplog.at_level(logging.WARNING):
        boltz2_assets.verify_staged_assets(tmp_path, "structure")
    assert "not verified" not in caplog.text


def test_a_read_only_cache_keeps_an_unmarked_mols_directory_and_warns(tmp_path, monkeypatch, caplog):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    (cache / "mols").mkdir(parents=True)
    (cache / "boltz2_conf.ckpt").write_bytes(b"conf")
    cache.chmod(0o555)
    try:
        with caplog.at_level(logging.WARNING):
            boltz2_assets.ensure_boltz2_assets(cache, "structure")
    finally:
        cache.chmod(0o755)
    assert fetched == []
    assert "cache is read-only" in caplog.text
    assert (cache / "mols").is_dir()


def test_a_failed_swap_leaves_no_marker_and_the_next_start_extracts_again(tmp_path, monkeypatch):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, lambda tar: None, monkeypatch)
    mols = cache / "mols"
    _stage_mols(cache)
    real_replace = boltz2_assets.os.replace

    def failing_replace(src, dst):
        if dst == mols and Path(src).name == "mols":
            raise OSError("swap failed")
        return real_replace(src, dst)

    with monkeypatch.context() as patched:
        patched.setattr(boltz2_assets.os, "replace", failing_replace)
        with pytest.raises(OSError, match="swap failed"):
            boltz2_assets._extract_mols(cache / "mols.tar", mols)
    assert not (cache / "mols.sha256").exists()

    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (mols / "ALA.pkl").read_bytes() == b"x"
    assert boltz2_assets._mols_verified(mols)


def test_a_failed_extraction_keeps_the_previous_mols_directory_without_a_matching_marker(tmp_path, monkeypatch):
    _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _staged_archive(cache, _symlink("mols/link", "missing.pkl"), monkeypatch)
    (cache / "mols").mkdir()
    (cache / "mols" / "previous.pkl").write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="symlink"):
        boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert (cache / "mols" / "previous.pkl").read_bytes() == b"previous"
    assert not boltz2_assets._mols_verified(cache / "mols")


def test_a_marker_without_its_mols_directory_does_not_count(tmp_path, monkeypatch):
    fetched = _fake_downloads(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    _stage_mols(cache)
    shutil.rmtree(cache / "mols")
    boltz2_assets.ensure_boltz2_assets(cache, "structure")
    assert fetched[0] == "https://example.test/mols.tar"
    assert (cache / "mols" / "ALA.pkl").read_bytes() == b"x"
    assert boltz2_assets._mols_verified(cache / "mols")
