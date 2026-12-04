# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""
Boltz-2 weights and data: the pinned downloads, their sha256 checks and the cache layout.

The service mode decides which checkpoints a start needs. Every downloaded file
is checked against a pinned digest before it is used, because the checkpoints
and the files in ``mols/`` are unpickled.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

# Boltz's structure-prediction checkpoint, relative to the cache dir. Written by
# ensure_boltz2_assets next to mols/ (the CCD components it needs).
CHECKPOINT_NAME = "boltz2_conf.ckpt"
AFFINITY_CHECKPOINT_NAME = "boltz2_aff.ckpt"
MOLS_DIR_NAME = "mols"
MOLS_ARCHIVE_NAME = "mols.tar"

# Seconds that a download may wait for the server on one socket operation.
DOWNLOAD_TIMEOUT_S = 60

# Hugging Face revision of boltz-community/boltz-2 that the digests below belong to.
# Its Hugging Face URLs are pinned to it; a mirror URL is accepted only when the
# digest matches.
HF_REVISION = "6fdef46d763fee7fbb83ca5501ccceff43b85607"

# sha256 of each downloaded file, from the Git LFS object ids of that revision.
# The checkpoints are unpickled, so a file that does not match is never loaded.
ASSET_SHA256 = {
    MOLS_ARCHIVE_NAME: "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
    CHECKPOINT_NAME: "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    AFFINITY_CHECKPOINT_NAME: "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
}

# What the service serves; see ``ServiceConfig.mode``.
MODE_STRUCTURE = "structure"
MODE_AFFINITY = "affinity"
MODES = (MODE_STRUCTURE, MODE_AFFINITY)


def needs_affinity_model(mode: str) -> bool:
    return mode == MODE_AFFINITY


# --------------------------------------------------------------------------- #
# Asset acquisition
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def _download_lock(cache: Path) -> Iterator[None]:
    """Serialize asset downloads across processes sharing ``cache``.

    A multi-worker deployment starts N processes that all want the same
    checkpoint + CCD data; without this they race on the same paths. The lock
    holder downloads, the rest wait and then find everything cached. The ``.part``
    files and the ``.mols-*`` staging directories rely on it: only one process
    writes or removes them at a time.

    A cache that cannot hold a lock file (read-only mount) yields unlocked:
    nothing can be downloaded there anyway, so there is nothing to serialize.
    """
    try:
        cache.mkdir(parents=True, exist_ok=True)
        lock_file = (cache / ".boltz-assets.lock").open("w")
    except OSError:
        logger.debug("Cannot create a lock file under %s; proceeding unlocked", cache)
        yield
        return

    with lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


class AssetHashMismatch(RuntimeError):
    """A downloaded or staged asset does not match its pinned sha256."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _marker_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _marker_content(path: Path, digest: str) -> str:
    st = path.stat()
    return json.dumps({"sha256": digest, "size": st.st_size, "mtime_ns": st.st_mtime_ns})


def _write_marker(path: Path, digest: str) -> None:
    """Record that ``path`` matched ``digest``; a read-only cache just goes without."""
    try:
        _marker_path(path).write_text(_marker_content(path, digest))
    except OSError:
        logger.debug("Cannot write the hash marker for %s", path)


def _matches_pinned_hash(path: Path) -> bool:
    """Whether ``path`` has the pinned sha256.

    A marker next to the file holds the digest, size and mtime of the last
    successful check. The file is hashed again only when the marker is absent or
    the file changed since, so a normal start does not read the whole file.
    """
    expected = ASSET_SHA256[path.name]
    try:
        if _marker_path(path).read_text() == _marker_content(path, expected):
            return True
    except (OSError, ValueError):
        pass
    if _sha256_file(path) != expected:
        return False
    _write_marker(path, expected)
    return True


def _mols_verified(mols: Path) -> bool:
    """Whether the directory ``mols`` exists and was extracted from an archive with the pinned sha256.

    The marker ``mols.sha256`` names that digest. It proves the extraction, not the
    files since then.
    """
    if not mols.is_dir():
        return False
    try:
        recorded = json.loads(_marker_path(mols).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(recorded, dict) and recorded.get("sha256") == ASSET_SHA256[MOLS_ARCHIVE_NAME]


def _write_mols_marker(mols: Path) -> None:
    try:
        _marker_path(mols).write_text(json.dumps({"sha256": ASSET_SHA256[MOLS_ARCHIVE_NAME]}))
    except OSError:
        logger.warning("Cannot write the verification marker for %s; the next start extracts it again", mols)


def _fetch(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest``. The timeout applies to each socket operation, so a stalled transfer fails."""
    import urllib.request

    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response, dest.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, 1 << 20)


def _pin_revision(url: str) -> str:
    return url.replace("/resolve/main/", f"/resolve/{HF_REVISION}/")


def _download_verified(path: Path, urls: list[str]) -> None:
    """Download ``path`` through a ``.part`` file and rename it once its sha256 matches.

    The URLs are tried in order, and a download that fails its hash counts as a failed URL. A single
    URL is tried twice. When no URL gives a matching file, the start stops and the error lists them.
    """
    urls = [_pin_revision(u) for u in urls]
    part = path.with_name(path.name + ".part")
    expected = ASSET_SHA256[path.name]
    failures: list[str] = []
    mismatch = False
    for url in urls if len(urls) > 1 else urls * 2:
        try:
            _fetch(url, part)
            digest = _sha256_file(part)
            if digest == expected:
                os.replace(part, path)
                _write_marker(path, digest)
                return
            mismatch = True
            failures.append(f"{url}: sha256 {digest}")
            logger.warning("Download of %s from %s does not match its pinned sha256 (got %s)", path.name, url, digest)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{url}: {exc}")
        finally:
            part.unlink(missing_ok=True)
    detail = "; ".join(failures)
    if mismatch:
        raise AssetHashMismatch(
            f"{path.name} does not match its pinned sha256 {expected}. Tried: {detail}. "
            "Check the network path and any proxy or mirror that serves the file."
        )
    raise RuntimeError(f"Failed to download {path.name} from all URLs. Tried: {detail}")


def _ensure_verified(path: Path, urls: list[str]) -> None:
    """Leave ``path`` present with the pinned sha256: keep a good file, replace a bad or missing one."""
    if path.exists():
        if _matches_pinned_hash(path):
            return
        logger.warning("%s does not match its pinned sha256; downloading it again", path.name)
        try:
            path.unlink()
            _marker_path(path).unlink(missing_ok=True)
        except OSError as exc:
            raise AssetHashMismatch(f"{path} does not match its pinned sha256 and cannot be removed: {exc}") from exc
    _download_verified(path, urls)


def _extract_mols(archive: Path, mols: Path) -> None:
    """Extract ``archive`` so that ``mols`` appears whole or not at all.

    An existing ``mols`` is replaced. Its marker goes first, so that a start that
    stops half way never trusts the new directory.

    A member that the data filter refuses, and a symlink that does not resolve to
    an existing path inside ``mols``, each stop the extraction.
    """
    import tarfile

    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("Extracting mols.tar needs Python 3.10.12, 3.11.4, 3.12 or later (tarfile data filter)")

    for stale in mols.parent.glob(".mols-*"):
        shutil.rmtree(stale, ignore_errors=True)
    staging = Path(tempfile.mkdtemp(dir=mols.parent, prefix=".mols-"))
    try:
        with tarfile.open(str(archive), "r") as tar:
            tar.extractall(staging, filter="data")
        if not (staging / mols.name).is_dir():
            raise RuntimeError(f"{archive.name} has no '{mols.name}/' directory")
        root = os.path.realpath(staging / mols.name)
        for link in (staging / mols.name).rglob("*"):
            target = os.path.realpath(link)
            if link.is_symlink() and not (os.path.exists(target) and os.path.commonpath([root, target]) == root):
                raise RuntimeError(
                    f"{archive.name} has a symlink that does not point to a file inside '{mols.name}/': "
                    f"'{link.relative_to(staging)}'"
                )
        _marker_path(mols).unlink(missing_ok=True)
        if mols.exists():
            os.replace(mols, staging / "previous")
        os.replace(staging / mols.name, mols)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def ensure_boltz2_assets(cache: Path, mode: str = MODE_STRUCTURE) -> None:
    """Download the CCD data and the checkpoints that ``mode`` needs, if absent (idempotent).

    Uses upstream's URLs and fallbacks, with the Hugging Face URLs pinned to
    ``HF_REVISION``. ``download_boltz2`` fetches both checkpoints, so the
    structure and the affinity checkpoint are fetched here one by one and only
    when the mode loads them. Every file is checked against ``ASSET_SHA256``;
    ``mols/`` is extracted from a checked ``mols.tar``, and a marker records that. A
    ``mols/`` without a matching marker is extracted again, because its files are
    unpickled. A cache that cannot be written keeps its ``mols/`` and logs a warning.
    """
    from boltz.main import BOLTZ2_AFFINITY_URL_WITH_FALLBACK, BOLTZ2_URL_WITH_FALLBACK, MOL_URL

    with _download_lock(cache):
        mols = cache / MOLS_DIR_NAME
        if not _mols_verified(mols):
            if mols.exists() and not cache_is_writable(cache):
                logger.warning("%s is not verified and the cache is read-only, so it is used as staged", mols)
            else:
                tar_mols = cache / MOLS_ARCHIVE_NAME
                _ensure_verified(tar_mols, [MOL_URL])
                _extract_mols(tar_mols, mols)
                _write_mols_marker(mols)
        _ensure_verified(cache / CHECKPOINT_NAME, BOLTZ2_URL_WITH_FALLBACK)
        if needs_affinity_model(mode):
            _ensure_verified(cache / AFFINITY_CHECKPOINT_NAME, BOLTZ2_AFFINITY_URL_WITH_FALLBACK)


def verify_staged_assets(cache: Path, mode: str = MODE_STRUCTURE) -> None:
    """Raise :class:`AssetHashMismatch` when a checkpoint that ``mode`` loads fails its pinned sha256.

    For a cache that is not downloaded into: a bad staged file stops the start.
    ``mols/`` is a directory and has no digest; it is used as staged, and a warning
    says so when it has no marker for the pinned archive.
    """
    mols = cache / MOLS_DIR_NAME
    if not _mols_verified(mols):
        logger.warning(
            "%s is not verified: it was not extracted from the pinned %s. Its files are unpickled. "
            "Set BOLTZ2_DOWNLOAD_ASSETS=true to extract it from a checked archive.",
            mols,
            MOLS_ARCHIVE_NAME,
        )
    names = [CHECKPOINT_NAME] + ([AFFINITY_CHECKPOINT_NAME] if needs_affinity_model(mode) else [])
    for name in names:
        if not _matches_pinned_hash(cache / name):
            raise AssetHashMismatch(
                f"{cache / name} does not match its pinned sha256 (Boltz-2 revision {HF_REVISION}). "
                "Stage the file from that revision, or set BOLTZ2_DOWNLOAD_ASSETS=true to download it."
            )


def cache_is_writable(cache: Path) -> bool:
    """Whether a file can be created in ``cache`` (the directory is made if it is absent)."""
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=cache):
            return True
    except OSError:
        return False


def assets_present(cache: Path, mode: str = MODE_STRUCTURE) -> bool:
    """Whether ``cache`` already holds everything a prediction in ``mode`` needs."""
    if not (cache / MOLS_DIR_NAME).is_dir():
        return False
    if not (cache / CHECKPOINT_NAME).is_file():
        return False
    return not needs_affinity_model(mode) or (cache / AFFINITY_CHECKPOINT_NAME).is_file()
