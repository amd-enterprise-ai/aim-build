# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the MatterSim engine helpers that need no GPU, torch or checkpoint."""

import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ENGINE_SRC = Path(__file__).resolve().parents[1] / "src"

# Other assets' tests in the same run have their own config and runner modules.
_NAMES = ("canonical_api", "config", "model_runner", "structures")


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
    structures = _load("structures")
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original

SI_CIF = """data_Si
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   3.8396
_cell_length_b   3.8396
_cell_length_c   3.8396
_cell_angle_alpha   60.0
_cell_angle_beta   60.0
_cell_angle_gamma   60.0
_symmetry_Int_Tables_number   1
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Si  Si0  1  0.0  0.0  0.0  1
  Si  Si1  1  0.25  0.25  0.25  1
"""

NACL_POSCAR = """NaCl
1.0
0.0 2.82 2.82
2.82 0.0 2.82
2.82 2.82 0.0
Na Cl
1 1
direct
0.0 0.0 0.0
0.5 0.5 0.5
"""

SI_ATOMS = {
    "symbols": ["Si", "Si"],
    "positions": [[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]],
    "cell": [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]],
}


def _req(**kw):
    args = {"task": "predict", "model": "", "compute_forces": True, "compute_stress": True, "relax": None}
    args.update(kw)
    return model_runner.normalize_request(**args)


def test_defaults():
    req = _req()
    assert req.model == config.DEFAULT_MODEL == "1M"
    assert req.relax is None
    relax = _req(task="relax").relax
    assert relax == model_runner.RelaxOptions(config.DEFAULT_FMAX, config.DEFAULT_RELAX_STEPS, False, "FIRE")


def test_relax_options_are_read():
    relax = _req(
        task="relax", model="5M", relax={"fmax": 0.01, "max_steps": 50, "relax_cell": True, "optimizer": "bfgs"}
    )
    assert relax.relax == model_runner.RelaxOptions(0.01, 50, True, "BFGS")


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"task": "md"}, "task"),
        ({"model": "50M"}, "model"),
        ({"compute_forces": "yes"}, "compute_forces"),
        ({"relax": {"fmax": 0.1}}, "only to task 'relax'"),
        ({"task": "relax", "relax": {"fmax": 0}}, "fmax"),
        ({"task": "relax", "relax": {"fmax": True}}, "fmax"),
        ({"task": "relax", "relax": {"max_steps": 0}}, "max_steps"),
        ({"task": "relax", "relax": {"max_steps": config.MAX_RELAX_STEPS + 1}}, "max_steps"),
        ({"task": "relax", "relax": {"max_steps": 2.5}}, "max_steps"),
        ({"task": "relax", "relax": {"optimizer": "LBFGS"}}, "optimizer"),
        ({"task": "relax", "relax": {"relax_cell": "no"}}, "relax_cell"),
        ({"task": "relax", "relax": {"steps": 3}}, "unknown keys"),
        ({"task": "relax", "relax": [1]}, "object"),
    ],
)
def test_bad_fields_are_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        _req(**fields)


def test_atom_batches_keep_order_and_respect_the_limit():
    assert model_runner.atom_batches([2, 2, 2], 4) == [[0, 1], [2]]
    assert model_runner.atom_batches([5, 1, 1, 4], 6) == [[0, 1], [2, 3]]
    assert model_runner.atom_batches([10], 4) == [[0]]
    assert model_runner.atom_batches([], 4) == []


def test_checkpoints_are_pinned():
    assert len(config.CHECKPOINT_REVISION) == 40
    int(config.CHECKPOINT_REVISION, 16)
    assert set(config.CHECKPOINTS) == {"1M", "5M"}
    for filename, sha in config.CHECKPOINTS.values():
        assert filename.endswith(".pth")
        assert len(sha) == 64
        int(sha, 16)
    assert config.MAX_ATOMS_PER_STRUCTURE <= config.MAX_BATCH_ATOMS


def _serve_file(tmp_path, monkeypatch, content):
    """Point the download URL at a local directory holding the 1M checkpoint file."""
    filename, _ = config.CHECKPOINTS["1M"]
    src = tmp_path / "src" / config.CHECKPOINT_REVISION / "pretrained_models"
    src.mkdir(parents=True)
    (src / filename).write_bytes(content)
    monkeypatch.setattr(config, "CHECKPOINT_BASE_URL", (tmp_path / "src").as_uri())
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path / "cache"))


def test_checkpoint_download_is_verified_and_cached(tmp_path, monkeypatch):
    content = b"checkpoint bytes"
    _serve_file(tmp_path, monkeypatch, content)
    monkeypatch.setitem(config.CHECKPOINTS, "1M", (config.CHECKPOINTS["1M"][0], hashlib.sha256(content).hexdigest()))
    path = model_runner.ensure_checkpoint("1M")
    assert path == model_runner.checkpoint_path("1M")
    assert Path(path).read_bytes() == content
    assert config.CHECKPOINT_REVISION in path
    # A second call uses the verified copy, without the source.
    monkeypatch.setattr(config, "CHECKPOINT_BASE_URL", "file:///nonexistent")
    assert model_runner.ensure_checkpoint("1M") == path


def test_checkpoint_with_the_wrong_digest_is_refused(tmp_path, monkeypatch):
    _serve_file(tmp_path, monkeypatch, b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        model_runner.ensure_checkpoint("1M")
    assert not os.path.exists(model_runner.checkpoint_path("1M"))
    assert not list((tmp_path / "cache").rglob("*.part"))


def test_structures_in_every_format_parse_to_the_same_kind_of_atoms():
    pytest.importorskip("pymatgen.core")
    atoms = structures.parse_structures(
        [
            {"format": "cif", "data": SI_CIF},
            {"format": "poscar", "data": NACL_POSCAR},
            {"format": "atoms", "data": SI_ATOMS},
        ]
    )
    assert [a.get_chemical_formula() for a in atoms] == ["Si2", "ClNa", "Si2"]
    assert all(all(a.pbc) for a in atoms)
    assert atoms[0].cell.volume == pytest.approx(atoms[2].cell.volume, rel=1e-3)


def test_numbers_work_like_symbols():
    pytest.importorskip("ase")
    data = {"numbers": [14, 14], "positions": SI_ATOMS["positions"], "cell": SI_ATOMS["cell"]}
    assert structures.parse_structure(0, {"format": "atoms", "data": data}).get_chemical_formula() == "Si2"


@pytest.mark.parametrize(
    "item,message",
    [
        ("Si", "object"),
        ({"format": "xyz", "data": "x"}, "format"),
        ({"format": "cif", "data": ""}, "non-empty"),
        ({"format": "cif", "data": "not a cif"}, "could not parse"),
        ({"format": "cif", "data": SI_CIF, "extra": 1}, "unknown keys"),
        ({"format": "atoms", "data": dict(SI_ATOMS, numbers=[14, 14])}, "exactly one"),
        ({"format": "atoms", "data": dict(SI_ATOMS, positions=[[0, 0, 0]])}, "positions for 2 atoms"),
        ({"format": "atoms", "data": dict(SI_ATOMS, cell=[[1, 0, 0], [0, 1, 0]])}, "three vectors"),
        ({"format": "atoms", "data": dict(SI_ATOMS, pbc=[True, True, False])}, "periodic"),
        ({"format": "atoms", "data": dict(SI_ATOMS, symbols=["Si", "Xx"])}, "invalid atoms"),
        ({"format": "atoms", "data": dict(SI_ATOMS, symbols=["Si", "Am"])}, "atomic numbers"),
        ({"format": "atoms", "data": dict(SI_ATOMS, cell=[[1, 0, 0], [0, 1, 0], [0, 0, 0]])}, "volume"),
        ({"format": "atoms", "data": dict(SI_ATOMS, color="red")}, "unknown keys"),
    ],
)
def test_bad_structures_are_refused(item, message):
    pytest.importorskip("pymatgen.core")
    with pytest.raises(ValueError, match=message):
        structures.parse_structures([item])


def test_request_size_limits(monkeypatch):
    pytest.importorskip("ase")
    item = {"format": "atoms", "data": SI_ATOMS}
    with pytest.raises(ValueError, match="non-empty list"):
        structures.parse_structures([])
    monkeypatch.setattr(config, "MAX_STRUCTURES", 2)
    with pytest.raises(ValueError, match="at most 2 structures"):
        structures.parse_structures([item] * 3)
    monkeypatch.setattr(config, "MAX_TOTAL_ATOMS", 3)
    with pytest.raises(ValueError, match="4 atoms in total"):
        structures.parse_structures([item] * 2)
    monkeypatch.setattr(config, "MAX_ATOMS_PER_STRUCTURE", 1)
    with pytest.raises(ValueError, match="at most 1 per structure"):
        structures.parse_structures([item])


def test_partial_occupancy_is_refused():
    pytest.importorskip("pymatgen.core")
    disordered = SI_CIF.replace("Si  Si1  1  0.25  0.25  0.25  1", "Si  Si1  1  0.25  0.25  0.25  0.5")
    with pytest.raises(ValueError, match="partial occupancies"):
        structures.parse_structures([{"format": "cif", "data": disordered}])


def test_describe_round_trips_through_cif():
    pytest.importorskip("pymatgen.core")
    atoms = structures.parse_structure(0, {"format": "atoms", "data": SI_ATOMS})
    out = structures.describe(atoms)
    assert out["numbers"] == [14, 14]
    again = structures.parse_structure(0, {"format": "cif", "data": out["cif"]})
    assert again.cell.volume == pytest.approx(atoms.cell.volume, rel=1e-4)


def test_health_forwards_the_bentoml_status(monkeypatch):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    spec = importlib.util.spec_from_file_location("mattersim_canonical_api", ENGINE_SRC / "canonical_api.py")
    canonical_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canonical_api)
    monkeypatch.setattr(canonical_api, "_forward_healthz", lambda port: 503)
    client = TestClient(canonical_api.build_canonical_app(8000, "microsoft/mattersim"))
    assert client.get("/health").status_code == 503
    assert client.get("/v1/models").json()["data"][0]["id"] == "microsoft/mattersim"


# ----- the fixes from review: cell shapes, handedness, stress without forces, device, convergence ----- #


def test_thin_and_overdense_cells_are_refused():
    pytest.importorskip("ase")
    needle = {"symbols": ["Si"], "positions": [[0, 0, 0]], "cell": [[1e-6, 0, 0], [0, 1000, 0], [0, 0, 1000]]}
    with pytest.raises(ValueError, match="thick in one direction"):
        structures.parse_structure(0, {"format": "atoms", "data": needle})
    # A sheared cell can be thin with every vector long.
    sheared = {"symbols": ["Si"], "positions": [[0, 0, 0]], "cell": [[10, 0, 0], [9.99, 0.05, 0], [0, 0, 10]]}
    with pytest.raises(ValueError, match="thick in one direction"):
        structures.parse_structure(0, {"format": "atoms", "data": sheared})
    crowded = {
        "symbols": ["H"] * 8,
        "positions": [[0.6 * i, 0, 0] for i in range(8)],
        "cell": [[5, 0, 0], [0, 1.2, 0], [0, 0, 1.2]],
    }
    with pytest.raises(ValueError, match="denser than"):
        structures.parse_structure(0, {"format": "atoms", "data": crowded})


def test_cell_heights_of_a_cube_and_an_fcc_cell():
    pytest.importorskip("numpy")
    assert structures.cell_heights([[2, 0, 0], [0, 3, 0], [0, 0, 4]]) == pytest.approx([2, 3, 4])
    h = 5.43 / 2
    assert structures.cell_heights([[0, h, h], [h, 0, h], [h, h, 0]]) == pytest.approx([5.43 / 3**0.5] * 3)


def test_left_handed_cell_becomes_the_same_right_handed_lattice():
    pytest.importorskip("ase")
    import numpy as np

    flipped = dict(SI_ATOMS, cell=[[-v for v in SI_ATOMS["cell"][0]]] + SI_ATOMS["cell"][1:])
    atoms = structures.parse_structure(0, {"format": "atoms", "data": flipped})
    assert np.linalg.det(atoms.cell.array) > 0
    assert np.allclose(atoms.positions, SI_ATOMS["positions"])
    # The same lattice: every vector of the new cell is an integer combination of the old one.
    old = np.array(flipped["cell"], dtype=float)
    coefficients = atoms.cell.array @ np.linalg.inv(old)
    assert np.allclose(coefficients, np.round(coefficients))
    right = structures.parse_structure(0, {"format": "atoms", "data": SI_ATOMS})
    assert np.allclose(right.cell.array, SI_ATOMS["cell"])


class _FakePotential:
    """Stands in for MatterSim's Potential: like upstream, stress only comes with forces."""

    def __init__(self):
        self.calls = []

    def predict_properties(self, loader, include_forces=False, include_stresses=False):
        import numpy as np

        self.calls.append((include_forces, include_stresses))
        if include_stresses and not include_forces:
            raise KeyError("stresses")
        n = len(loader)
        forces = [np.zeros((len(a), 3)) for a in loader] if include_forces else []
        stresses = [np.eye(3) for _ in loader] if include_stresses else []
        return [-1.0] * n, forces, stresses


def _fake_runner(monkeypatch):
    fake_build = types.ModuleType("mattersim.datasets.utils.build")
    fake_build.build_dataloader = lambda atoms, batch_size, only_inference: list(atoms)  # type: ignore[attr-defined]
    for name in ("mattersim", "mattersim.datasets", "mattersim.datasets.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mattersim.datasets.utils.build", fake_build)
    runner = model_runner.MatterSimRunner.__new__(model_runner.MatterSimRunner)
    runner._lock = __import__("threading").Lock()
    runner._potentials = {"1M": _FakePotential()}
    runner._device = "cpu"
    runner.load_s = {}
    return runner


@pytest.mark.parametrize("forces,stress", [(False, True), (True, False), (False, False), (True, True)])
def test_predict_asks_for_forces_whenever_stress_is_wanted(monkeypatch, forces, stress):
    pytest.importorskip("ase")
    from ase.build import bulk

    runner = _fake_runner(monkeypatch)
    req = model_runner.normalize_request("predict", "1M", forces, stress, None)
    out = runner.predict(req, [bulk("Si", "diamond", a=5.43)])
    item = out["results"][0]
    assert runner._potentials["1M"].calls == [(forces or stress, stress)]
    assert ("forces_eV_per_A" in item) is forces
    assert ("stress_GPa" in item) is stress


def test_runner_refuses_to_start_without_a_gpu(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(config, "ALLOW_CPU", False)
    with pytest.raises(RuntimeError, match="no GPU visible"):
        model_runner.MatterSimRunner()
    monkeypatch.setattr(config, "ALLOW_CPU", True)
    assert model_runner.MatterSimRunner().device == "cpu"


def _frame(atoms, forces, stress_gpa, energy=-10.0):
    import numpy as np

    frame = atoms.copy()
    frame.arrays["forces"] = np.asarray(forces, dtype=float)
    frame.info["stress"] = np.asarray(stress_gpa, dtype=float)
    frame.info["total_energy"] = energy
    return frame


def test_convergence_is_judged_from_the_final_forces():
    pytest.importorskip("ase")
    import numpy as np
    from ase.build import bulk

    si = bulk("Si", "diamond", a=5.43)
    calm = _frame(si, np.full((2, 3), 1e-4), np.zeros((3, 3)))
    pushed = _frame(si, [[0.2, 0, 0], [-0.2, 0, 0]], np.zeros((3, 3)))
    strained = _frame(si, np.zeros((2, 3)), np.eye(3) * 5.0)
    # One step that lands on an equilibrium structure is converged, whatever max_steps was.
    assert model_runner.relax_converged(calm, calm, fmax=0.05, relax_cell=False)
    assert not model_runner.relax_converged(calm, pushed, fmax=0.05, relax_cell=False)
    # Stress counts only when the cell relaxes too.
    assert model_runner.relax_converged(strained, strained, fmax=0.05, relax_cell=False)
    assert not model_runner.relax_converged(strained, strained, fmax=0.05, relax_cell=True)
    assert model_runner.relax_converged(calm, calm, fmax=0.05, relax_cell=True)
