# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the MatterGen engine helpers and its scatter patch; no GPU, MatterGen or checkpoint."""

import hashlib
import importlib.util
import logging
import os
import re
import sys
import types
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
ENGINE_SRC = ENGINE / "src"

# Other assets' tests in the same run have their own config and runner modules.
_NAMES = ("canonical_api", "config", "model_runner", "scoring")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ENGINE_SRC / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_displaced = {name: sys.modules.pop(name, None) for name in _NAMES}
try:
    try:
        _load("canonical_api")
    except ImportError:
        # The engine's config imports canonical_api, which needs starlette.
        _stub = types.ModuleType("canonical_api")
        _stub.resolve_model_id = lambda default="": os.environ.get("AIM_ID") or default  # type: ignore[attr-defined]
        sys.modules["canonical_api"] = _stub
    config = _load("config")
    model_runner = _load("model_runner")
    scoring = _load("scoring")
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original


def _req(**kw):
    args = {"checkpoint": "", "num_samples": 16, "batch_size": 0, "properties": None, "guidance": None, "seed": 1}
    args.update(kw)
    return model_runner.normalize_request(**args)


def test_defaults_follow_upstream():
    req = _req()
    assert req.checkpoint == "mattergen_base"
    assert req.properties == ()
    assert req.guidance == 0.0
    assert req.batch_size == 16
    conditional = _req(checkpoint="dft_mag_density", properties={"dft_mag_density": 0.15})
    assert conditional.guidance == config.DEFAULT_GUIDANCE == 2.0
    assert conditional.properties_dict == {"dft_mag_density": 0.15}


def test_every_checkpoint_conditions_only_on_known_properties():
    assert len(config.CHECKPOINTS) == 9
    for props in config.CHECKPOINTS.values():
        assert set(props) <= set(config.PROPERTIES)


def test_two_property_checkpoint():
    req = _req(
        checkpoint="chemical_system_energy_above_hull",
        properties={"energy_above_hull": 0.05, "chemical_system": "O-Li"},
        guidance=1.5,
    )
    assert req.properties_dict == {"chemical_system": "O-Li", "energy_above_hull": 0.05}
    assert req.guidance == 1.5


def test_space_group_takes_an_integral_number():
    assert _req(checkpoint="space_group", properties={"space_group": 225.0}).properties_dict == {"space_group": 225}


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"checkpoint": "mattergen_huge"}, "checkpoint"),
        ({"num_samples": 0}, "num_samples"),
        ({"num_samples": config.MAX_SAMPLES + 1}, "num_samples"),
        ({"num_samples": True}, "num_samples"),
        ({"batch_size": config.MAX_BATCH_SIZE + 1}, "batch_size"),
        ({"batch_size": -1}, "batch_size"),
        ({"properties": {"dft_band_gap": 1.0}}, "unconditional"),
        ({"checkpoint": "dft_band_gap", "properties": {"space_group": 225}}, "conditions on dft_band_gap"),
        ({"checkpoint": "dft_band_gap", "properties": {"dft_band_gap": -1}}, "between"),
        ({"checkpoint": "dft_band_gap", "properties": {"dft_band_gap": "wide"}}, "number"),
        ({"checkpoint": "dft_band_gap", "properties": {"dft_band_gap": float("nan")}}, "number"),
        ({"checkpoint": "space_group", "properties": {"space_group": 231}}, "between"),
        ({"checkpoint": "space_group", "properties": {"space_group": 2.5}}, "integer"),
        ({"checkpoint": "chemical_system", "properties": {"chemical_system": "Li-Xx"}}, "cannot generate"),
        ({"checkpoint": "chemical_system", "properties": {"chemical_system": "Li-He"}}, "cannot generate"),
        ({"checkpoint": "chemical_system", "properties": {"chemical_system": "Li-O-Li"}}, "repeats"),
        ({"checkpoint": "chemical_system", "properties": {"chemical_system": ""}}, "element symbols"),
        ({"checkpoint": "chemical_system", "properties": {"chemical_system": 3}}, "element symbols"),
        ({"properties": [1]}, "object"),
        ({"guidance": 1.0}, "only when properties"),
        ({"checkpoint": "dft_band_gap", "properties": {"dft_band_gap": 1.0}, "guidance": -1}, "guidance"),
        ({"checkpoint": "dft_band_gap", "properties": {"dft_band_gap": 1.0}, "guidance": 100}, "guidance"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**31}, "seed"),
    ],
)
def test_bad_fields_are_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        _req(**fields)


def test_batches_cover_every_sample():
    assert model_runner.batch_sizes(100, 64) == [64, 36]
    assert model_runner.batch_sizes(64, 64) == [64]
    assert _req(num_samples=5, batch_size=64).batch_size == 5


def test_allowed_symbols_match_upstream_atomic_numbers():
    assert len(model_runner.ALLOWED_SYMBOLS) == len(config.ALLOWED_ATOMIC_NUMBERS) == 76
    assert model_runner.ALLOWED_SYMBOLS["Li"] == 3
    assert model_runner.ALLOWED_SYMBOLS["Bi"] == 83
    assert "He" not in model_runner.ALLOWED_SYMBOLS and "Tc" not in model_runner.ALLOWED_SYMBOLS


def test_revision_is_pinned():
    assert len(config.HF_REVISION) == 40
    int(config.HF_REVISION, 16)


def test_cache_follows_aim_cache_path_not_hf_home(monkeypatch, tmp_path):
    # HF_HOME is fixed when the image is built; a run-time AIM_CACHE_PATH must still decide where checkpoints go.
    monkeypatch.setenv("AIM_CACHE_PATH", str(tmp_path / "aim-cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "build-time-hf-home"))
    stub = types.ModuleType("canonical_api")
    stub.resolve_model_id = lambda default="": default  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "canonical_api", stub)
    spec = importlib.util.spec_from_file_location("mattergen_config_cache", ENGINE_SRC / "config.py")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh.HF_CACHE_DIR == str(tmp_path / "aim-cache" / "hub")

    calls = []

    def snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tmp_path / "snapshot")

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(model_runner, "config", fresh)
    path = model_runner.download_checkpoint("chemical_system")

    assert path == str(tmp_path / "snapshot" / "checkpoints" / "chemical_system")
    ((repo_id, kwargs),) = calls
    assert repo_id == config.HF_REPO and kwargs["revision"] == config.HF_REVISION
    assert kwargs["cache_dir"] == str(tmp_path / "aim-cache" / "hub")
    assert kwargs["allow_patterns"] == [
        "checkpoints/chemical_system/*",
        "checkpoints/chemical_system/checkpoints/last.ckpt",
    ]


class _Hub:
    """A stand-in for huggingface_hub.snapshot_download over a cache directory; records every call."""

    class LocalEntryNotFoundError(Exception):
        pass

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.calls = []

    def snapshot_download(self, repo_id, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("local_files_only"):
            # Like huggingface_hub 1.x: a local lookup fails unless every requested file is cached, and
            # without allow_patterns that means the whole repository, which a checkpoint download never fetches.
            patterns = kwargs.get("allow_patterns")
            wanted = [p for p in (patterns or []) if p.endswith("last.ckpt")]
            if not patterns or not all((self.snapshot / p).is_file() for p in wanted):
                raise self.LocalEntryNotFoundError(repo_id)
            return str(self.snapshot)
        for pattern in kwargs["allow_patterns"]:
            if pattern.endswith("last.ckpt"):
                _write_checkpoint(self.snapshot / pattern.split("/checkpoints/")[0], b"downloaded")
        return str(self.snapshot)

    @property
    def downloads(self):
        return [c for c in self.calls if not c.get("local_files_only")]


def _write_checkpoint(directory, content):
    (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
    (directory / "config.yaml").write_text("{}")
    (directory / "checkpoints" / "last.ckpt").write_bytes(content)
    return str(directory)


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """An empty AIM_CACHE_PATH, offline, a fake Hub, and the engine config and runner pointed at them."""
    monkeypatch.setenv("AIM_CACHE_PATH", str(tmp_path / "aim-cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "build-time-hf-home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    stub = types.ModuleType("canonical_api")
    stub.resolve_model_id = lambda default="": default  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "canonical_api", stub)
    spec = importlib.util.spec_from_file_location("mattergen_config_cache", ENGINE_SRC / "config.py")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    fresh.CHECKPOINT_SHA256 = dict(fresh.CHECKPOINT_SHA256, chemical_system=hashlib.sha256(b"pinned").hexdigest())
    snapshot = tmp_path / "aim-cache" / "hub" / "models--microsoft--mattergen" / "snapshots" / fresh.HF_REVISION
    hub = _Hub(snapshot)
    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = hub.snapshot_download  # type: ignore[attr-defined]
    errors = types.ModuleType("huggingface_hub.errors")
    errors.LocalEntryNotFoundError = _Hub.LocalEntryNotFoundError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    monkeypatch.setattr(model_runner, "config", fresh)
    monkeypatch.setattr(model_runner, "_VERIFIED", {})
    local = tmp_path / "aim-cache" / "microsoft" / "mattergen" / "checkpoints" / "chemical_system"
    return types.SimpleNamespace(config=fresh, hub=hub, local=local, snapshot=snapshot)


def test_plain_directory_checkpoint_that_matches_is_used_offline(cache):
    expected = _write_checkpoint(cache.local, b"pinned")
    assert model_runner.checkpoint_dir("chemical_system") == expected
    assert cache.hub.calls == []


def test_plain_directory_checkpoint_that_differs_falls_through_to_the_hub_cache(cache, caplog):
    _write_checkpoint(cache.local, b"from another revision")
    expected = _write_checkpoint(cache.snapshot / "checkpoints" / "chemical_system", b"pinned")
    assert model_runner.checkpoint_dir("chemical_system") == expected
    assert "does not match" in caplog.text
    assert cache.hub.calls and cache.hub.downloads == []


def test_plain_directory_is_not_used_with_another_revision(cache):
    _write_checkpoint(cache.local, b"pinned")
    cache.config.HF_REVISION = "f" * 40
    model_runner.checkpoint_dir("chemical_system")
    assert len(cache.hub.downloads) == 1


def test_complete_hub_cache_is_read_without_a_network_call(cache):
    expected = _write_checkpoint(cache.snapshot / "checkpoints" / "chemical_system", b"pinned")
    assert model_runner.checkpoint_dir("chemical_system") == expected
    ((kwargs),) = cache.hub.calls
    assert kwargs["local_files_only"] is True and kwargs["cache_dir"] == cache.config.HF_CACHE_DIR
    assert kwargs["allow_patterns"] == model_runner.checkpoint_files("chemical_system")


def test_hub_cache_with_other_checkpoints_missing_is_still_read_without_a_network_call(cache):
    # A snapshot only ever holds the checkpoints downloaded so far; the lookup must not need the rest.
    _write_checkpoint(cache.snapshot / "checkpoints" / "mattergen_base", b"base")
    expected = _write_checkpoint(cache.snapshot / "checkpoints" / "chemical_system", b"pinned")
    assert model_runner.checkpoint_dir("chemical_system") == expected
    assert cache.hub.downloads == []


def test_incomplete_hub_cache_downloads_the_pinned_revision(cache):
    _write_checkpoint(cache.snapshot / "checkpoints" / "mattergen_base", b"another checkpoint")
    path = model_runner.checkpoint_dir("chemical_system")
    assert path == str(cache.snapshot / "checkpoints" / "chemical_system")
    ((download),) = cache.hub.downloads
    assert download["revision"] == cache.config.PINNED_REVISION and download["cache_dir"] == cache.config.HF_CACHE_DIR


def test_empty_cache_downloads_the_pinned_revision(cache):
    model_runner.checkpoint_dir("chemical_system")
    assert len(cache.hub.downloads) == 1


def test_a_checkpoint_is_hashed_once(cache, monkeypatch):
    _write_checkpoint(cache.local, b"pinned")
    hashed = []
    real = model_runner._sha256
    monkeypatch.setattr(model_runner, "_sha256", lambda path: hashed.append(path) or real(path))
    model_runner.checkpoint_dir("chemical_system")
    model_runner.checkpoint_dir("chemical_system")
    assert len(hashed) == 1


def test_pinned_hashes_cover_every_checkpoint():
    assert set(config.CHECKPOINT_SHA256) == set(config.CHECKPOINTS)
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in config.CHECKPOINT_SHA256.values())
    assert config.HF_REVISION == config.PINNED_REVISION


def _rocksalt(a=4.2):
    from pymatgen.core import Lattice, Structure

    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def test_describe_and_stats_on_known_structures():
    pytest.importorskip("pymatgen.core")
    from pymatgen.core import Lattice, Structure

    good = _rocksalt()
    crushed = Structure(Lattice.cubic(4.0), ["Li", "O"], [[0, 0, 0], [0.05, 0, 0]])
    described = [scoring.describe(s) for s in (good, good.copy(), crushed)]
    assert described[0]["space_group"] == 225
    assert described[0]["valid"] and not described[2]["valid"]
    assert described[0]["elements"] == ["Mg", "O"]
    assert "_cell_length_a" in described[0]["cif"]
    stats = scoring.stats(described, [good, good.copy(), crushed], {"chemical_system": "Mg-O", "space_group": 225})
    assert stats["generated"] == 3 and stats["valid"] == 2
    assert stats["unique_formulas"] == 2
    assert stats["unique_structures"] == 2
    assert stats["chemical_system_within"] == 2 and stats["chemical_system_exact"] == 2
    assert stats["space_group_match"] == 2


def test_a_skewed_cell_whose_periodic_image_comes_close_is_invalid():
    pytest.importorskip("pymatgen.core")
    from pymatgen.core import Lattice, Structure

    # All three vectors are at least 2 Å long, but a - b = (0, -0.2, 0): the atom's image is 0.2 Å away.
    skewed = Lattice([[2, 0, 0], [2, 0.2, 0], [0, 0, 2]])
    assert min(skewed.abc) >= 2
    assert not scoring.is_valid(Structure(skewed, ["Si"], [[0, 0, 0]]))
    assert not scoring.is_valid(Structure(skewed, ["Si", "Si"], [[0, 0, 0], [0.5, 0, 0.5]]))


def test_two_atoms_at_the_same_position_are_invalid_and_isolated_atoms_are_valid():
    pytest.importorskip("pymatgen.core")
    from pymatgen.core import Lattice, Structure

    assert not scoring.is_valid(Structure(Lattice.cubic(4.0), ["Li", "O"], [[0, 0, 0], [0, 0, 0]]))
    assert scoring.is_valid(Structure(Lattice.cubic(4.0), ["Si"], [[0, 0, 0]]))
    assert scoring.is_valid(_rocksalt())


def test_an_evicted_checkpoint_is_released_before_the_next_one_loads(monkeypatch):
    import weakref

    class Generator:
        pass

    monkeypatch.setattr(model_runner.config, "MAX_LOADED", 2)
    runner = model_runner.MatterGenRunner()
    old, newer = Generator(), Generator()
    runner._generators["mattergen_base"] = old
    runner._generators["chemical_system"] = newer
    gone = weakref.ref(old)
    del old
    assert runner._evict_locked() == ["mattergen_base"]
    assert gone() is None
    assert list(runner._generators) == ["chemical_system"]
    assert runner._evict_locked() == []  # one loaded, room for one more


@pytest.mark.parametrize(
    ("value", "expected"), [("", "INFO"), ("debug", "DEBUG"), ("WARNING", "WARNING"), ("x", "INFO")]
)
def test_engine_log_level_follows_aim_log_level(monkeypatch, value, expected):
    monkeypatch.setenv("AIM_LOG_LEVEL", value)
    stub = types.ModuleType("canonical_api")
    stub.resolve_model_id = lambda default="": default  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "canonical_api", stub)
    spec = importlib.util.spec_from_file_location("mattergen_config_level", ENGINE_SRC / "config.py")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh.LOG_LEVEL == expected


def test_engine_logger_passes_info_lines():
    assert model_runner.logger.isEnabledFor(logging.INFO)


# ----- the pure-PyTorch scatter patch --------------------------------------------------- #


def _patched_module():
    """scatter_ops.py as the patch adds it, loaded as a module."""
    text = (ENGINE / "patches" / "pure-torch-scatter.patch").read_text()
    block = text.split("+++ b/mattergen/common/utils/scatter_ops.py\n", 1)[1]
    block = block.split("\ndiff --git", 1)[0]
    lines = [ln[1:] for ln in block.splitlines() if ln.startswith("+")]
    path = Path(os.environ.get("TMPDIR", "/tmp")) / ("mattergen_scatter_ops_%d.py" % os.getpid())
    path.write_text("\n".join(lines) + "\n")
    spec = importlib.util.spec_from_file_location("mattergen_scatter_ops", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path.unlink()
    return module


def test_patch_points_every_import_at_the_pure_module():
    text = (ENGINE / "patches" / "pure-torch-scatter.patch").read_text()
    added = [ln for ln in text.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln for ln in text.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    assert not any(re.search(r"\b(torch_scatter|torch_sparse)\b", ln) for ln in added if "import" in ln)
    # Every runtime import; upstream's own tests are not installed and keep theirs.
    assert sum("from torch_scatter import" in ln for ln in removed) == 12
    assert sum("from torch_sparse import SparseTensor" in ln for ln in removed) == 1


def test_scatter_ops_match_a_brute_force_reference():
    torch = pytest.importorskip("torch")
    so = _patched_module()
    g = torch.Generator().manual_seed(0)
    src = torch.randn(200, 3, generator=g, dtype=torch.float64)
    idx = torch.randint(0, 20, (200,), generator=g)
    for reduce in ("sum", "mean", "max", "min", "mul"):
        got = so.scatter(src, idx, dim=0, dim_size=23, reduce=reduce)
        for k in range(23):
            members = src[idx == k]
            if not len(members):
                want = torch.ones(3, dtype=src.dtype) if reduce == "mul" else torch.zeros(3, dtype=src.dtype)
            else:
                want = {
                    "sum": members.sum(0),
                    "mean": members.mean(0),
                    "max": members.max(0).values,
                    "min": members.min(0).values,
                    "mul": members.prod(0),
                }[reduce]
            assert torch.allclose(got[k], want), (reduce, k)
    counts = torch.tensor([2, 0, 3])
    indptr = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    assert so.segment_csr(torch.tensor([1, 2, 3, 4, 5, 9]), indptr).tolist() == [3, 0, 12]
    assert so.segment_coo(torch.ones(4, dtype=torch.long), torch.tensor([0, 0, 2, 2]), dim_size=4).tolist() == [
        2,
        0,
        2,
        0,
    ]


def test_triplet_rows_matches_sparse_row_selection():
    torch = pytest.importorskip("torch")
    so = _patched_module()
    g = torch.Generator().manual_seed(1)
    row = torch.randint(0, 9, (60,), generator=g)
    col = torch.randint(0, 9, (60,), generator=g)
    value, out_row = so.triplet_rows(row, col, torch.tensor(9), row)
    # Brute force: for every selected row r = row[i], the entries of row r sorted by column.
    want_rows, want_cols = [], []
    for i, r in enumerate(row.tolist()):
        entries = sorted(col[row == r].tolist())
        want_rows += [i] * len(entries)
        want_cols += entries
    assert out_row.tolist() == want_rows
    assert col[value].tolist() == want_cols
    assert all(row[v] == row[i] for v, i in zip(value.tolist(), out_row.tolist(), strict=True))


def test_health_forwards_the_bentoml_status(monkeypatch):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    spec = importlib.util.spec_from_file_location("mattergen_canonical_api", ENGINE_SRC / "canonical_api.py")
    canonical_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canonical_api)
    monkeypatch.setattr(canonical_api, "_forward_healthz", lambda port: 503)
    client = TestClient(canonical_api.build_canonical_app(8000, "microsoft/mattergen"))
    assert client.get("/health").status_code == 503
    assert client.get("/v1/models").json()["data"][0]["id"] == "microsoft/mattergen"
