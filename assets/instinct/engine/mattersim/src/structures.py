# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Turn request structures into ASE ``Atoms``, and atoms back into JSON.

A structure in a request is ``{"format": ..., "data": ...}``:

  * ``cif``    — ``data`` is the text of a CIF file with one ordered structure.
  * ``poscar`` — ``data`` is the text of a VASP POSCAR file.
  * ``atoms``  — ``data`` is ``{"numbers" or "symbols", "positions", "cell"}``,
    Cartesian positions and cell vectors in Å.

MatterSim models periodic solids, so every structure must be periodic in all
three directions, with a cell at least MIN_CELL_HEIGHT_A thick in every
direction and no denser than MAX_ATOM_DENSITY. A left-handed cell is replaced
by the same lattice with all three vectors negated, which is right-handed: the
atoms do not move, and MatterSim's stress, which divides by the signed
determinant, keeps its sign. ASE and pymatgen are imported inside the functions
that use them, so the field checks run in tests without either.
"""

import math

import config

FORMATS = ("cif", "poscar", "atoms")
MIN_VOLUME_A3 = 0.1


def _fail(index, message):
    raise ValueError("structures[%d]: %s" % (index, message))


def _check_text(index, data):
    if not isinstance(data, str) or not data.strip():
        _fail(index, "data must be a non-empty string")
    if len(data) > config.MAX_TEXT_CHARS:
        _fail(index, "data is longer than %d characters" % config.MAX_TEXT_CHARS)


def _from_text(index, fmt, data):
    from pymatgen.core import Structure  # noqa: PLC0415
    from pymatgen.io.ase import AseAtomsAdaptor  # noqa: PLC0415

    try:
        structure = Structure.from_str(data, fmt=fmt)
    except Exception as exc:  # noqa: BLE001 -- pymatgen raises many types on bad text
        _fail(index, "could not parse the %s: %s" % (fmt, str(exc)[:200] or type(exc).__name__))
    if not structure.is_ordered:
        _fail(index, "partial occupancies are not supported; give an ordered structure")
    return AseAtomsAdaptor.get_atoms(structure)


def _number_list(index, value, name):
    if not isinstance(value, list) or not value:
        _fail(index, "%s must be a non-empty list" % name)
    return value


def _from_dict(index, data):
    from ase import Atoms  # noqa: PLC0415

    if not isinstance(data, dict):
        _fail(index, "data must be an object for the atoms format")
    unknown = set(data) - {"numbers", "symbols", "positions", "cell", "pbc"}
    if unknown:
        _fail(index, "unknown keys %s" % sorted(unknown))
    if ("numbers" in data) == ("symbols" in data):
        _fail(index, "give exactly one of numbers and symbols")
    species = _number_list(index, data.get("numbers", data.get("symbols")), "numbers or symbols")
    positions = _number_list(index, data.get("positions"), "positions")
    cell = _number_list(index, data.get("cell"), "cell")
    if len(positions) != len(species):
        _fail(index, "%d positions for %d atoms" % (len(positions), len(species)))
    if len(cell) != 3 or any(not isinstance(v, list) or len(v) != 3 for v in cell):
        _fail(index, "cell must be three vectors of three numbers")
    if any(not isinstance(p, list) or len(p) != 3 for p in positions):
        _fail(index, "every position must be three numbers")
    if data.get("pbc", True) not in (True, [True, True, True]):
        _fail(index, "MatterSim needs a structure periodic in all three directions")
    key = "numbers" if "numbers" in data else "symbols"
    try:
        return Atoms(**{key: species}, positions=positions, cell=cell, pbc=True)
    except (KeyError, TypeError, ValueError) as exc:
        _fail(index, "invalid atoms: %s" % exc)


def check_atoms(index, atoms):
    """Size, element, periodicity and geometry checks shared by every format."""
    import numpy as np  # noqa: PLC0415

    n = len(atoms)
    if n < 1:
        _fail(index, "has no atoms")
    if n > config.MAX_ATOMS_PER_STRUCTURE:
        _fail(index, "%d atoms; at most %d per structure" % (n, config.MAX_ATOMS_PER_STRUCTURE))
    numbers = atoms.get_atomic_numbers()
    if numbers.min() < 1 or numbers.max() > config.MAX_ATOMIC_NUMBER:
        _fail(index, "elements must have atomic numbers 1 to %d" % config.MAX_ATOMIC_NUMBER)
    if not all(atoms.pbc):
        _fail(index, "MatterSim needs a structure periodic in all three directions")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        _fail(index, "positions and cell must be finite numbers")
    volume = abs(atoms.cell.volume)
    if not math.isfinite(volume) or volume < MIN_VOLUME_A3:
        _fail(index, "the cell volume is %.3g Å^3; the cell must span three dimensions" % volume)
    thinnest = min(cell_heights(atoms.cell.array))
    if thinnest < config.MIN_CELL_HEIGHT_A:
        _fail(
            index,
            "the cell is %.3g Å thick in one direction; it must be at least %g Å"
            % (thinnest, config.MIN_CELL_HEIGHT_A),
        )
    density = n / volume
    if density > config.MAX_ATOM_DENSITY:
        _fail(index, "%.3g atoms/Å^3 is denser than the limit of %g" % (density, config.MAX_ATOM_DENSITY))


def cell_heights(cell):
    """Distances between opposite faces of the cell, one per lattice direction, in Å."""
    import numpy as np  # noqa: PLC0415

    a, b, c = np.asarray(cell, dtype=float)
    volume = abs(float(np.linalg.det(np.array([a, b, c]))))
    return [volume / float(np.linalg.norm(np.cross(u, v))) for u, v in ((b, c), (c, a), (a, b))]


def right_handed(atoms):
    """``atoms`` with a right-handed cell: all three vectors negated when the determinant is negative."""
    import numpy as np  # noqa: PLC0415

    if np.linalg.det(atoms.cell.array) < 0:
        atoms.set_cell(-atoms.cell.array, scale_atoms=False)
    return atoms


def parse_structure(index, item):
    """One request structure as ASE ``Atoms``. Raises ValueError naming the structure."""
    if not isinstance(item, dict):
        _fail(index, "must be an object with format and data")
    unknown = set(item) - {"format", "data"}
    if unknown:
        _fail(index, "unknown keys %s" % sorted(unknown))
    fmt = item.get("format")
    if fmt not in FORMATS:
        _fail(index, "format must be one of %s" % ", ".join(FORMATS))
    data = item.get("data")
    if fmt == "atoms":
        atoms = _from_dict(index, data)
    else:
        _check_text(index, data)
        atoms = _from_text(index, fmt, data)
    check_atoms(index, atoms)
    return right_handed(atoms)


def parse_structures(items):
    """All request structures, with the count and total-size limits applied."""
    if not isinstance(items, list) or not items:
        raise ValueError("structures must be a non-empty list")
    if len(items) > config.MAX_STRUCTURES:
        raise ValueError("at most %d structures per request" % config.MAX_STRUCTURES)
    atoms = [parse_structure(i, item) for i, item in enumerate(items)]
    total = sum(len(a) for a in atoms)
    if total > config.MAX_TOTAL_ATOMS:
        raise ValueError("%d atoms in total; at most %d per request" % (total, config.MAX_TOTAL_ATOMS))
    return atoms


def to_cif(atoms):
    from pymatgen.io.ase import AseAtomsAdaptor  # noqa: PLC0415
    from pymatgen.io.cif import CifWriter  # noqa: PLC0415

    return str(CifWriter(AseAtomsAdaptor.get_structure(atoms)))


def describe(atoms):
    """The JSON form of a structure returned by a relaxation: CIF text plus the raw arrays."""
    return {
        "cif": to_cif(atoms),
        "numbers": atoms.get_atomic_numbers().tolist(),
        "positions": atoms.get_positions().tolist(),
        "cell": atoms.cell.array.tolist(),
    }
