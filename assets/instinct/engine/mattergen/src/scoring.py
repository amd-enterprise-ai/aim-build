# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Describe and score generated crystal structures with pymatgen.

Checks that need no reference data and no energy model:

  * structural validity — every interatomic distance (periodic images included) is at
    least MIN_DISTANCE_A and the cell volume is above MIN_VOLUME_A3, the criterion of
    CDVAE and DiffCSP;
  * uniqueness — distinct reduced formulas, and distinct structures by pymatgen's
    StructureMatcher with its default tolerances;
  * conditioning — the elements are those of the requested chemical system, and the
    space group (spglib through pymatgen, symprec SYMPREC) is the requested one.

How stable or novel the structures are needs a reference hull and dataset, which
upstream's mattergen-evaluate provides; this module does not attempt it.
"""

MIN_DISTANCE_A = 0.5
MIN_VOLUME_A3 = 0.1
SYMPREC = 0.1
MAX_MATCHER_STRUCTURES = 1024


def space_group(structure):
    """International space group number, or None if spglib cannot assign one."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer  # noqa: PLC0415

    try:
        return SpacegroupAnalyzer(structure, symprec=SYMPREC).get_space_group_number()
    except Exception:  # noqa: BLE001 -- spglib fails on degenerate cells
        return None


def is_valid(structure):
    """CDVAE structural validity: no two atoms closer than MIN_DISTANCE_A, and a real volume.

    The distances include every periodic image, found by a neighbour search rather
    than from the cell lengths, so a skewed cell whose images come close is caught.
    Only each atom's pair with itself in the home cell is left out; two atoms at the
    same position count as a clash.
    """
    import numpy as np  # noqa: PLC0415

    if structure.volume < MIN_VOLUME_A3:
        return False
    centers, neighbors, images, _ = structure.get_neighbor_list(MIN_DISTANCE_A, exclude_self=False)
    self_pair = (centers == neighbors) & np.all(np.asarray(images) == 0, axis=1)
    return not np.any(~self_pair)


def describe(structure):
    """The JSON form of one generated structure."""
    from pymatgen.io.cif import CifWriter  # noqa: PLC0415

    return {
        "cif": str(CifWriter(structure)),
        "formula": structure.composition.reduced_formula,
        "num_atoms": len(structure),
        "elements": sorted(e.symbol for e in structure.composition.elements),
        "lattice": {
            "abc": [round(x, 6) for x in structure.lattice.abc],
            "angles": [round(x, 6) for x in structure.lattice.angles],
            "volume": round(structure.volume, 6),
        },
        "space_group": space_group(structure),
        "valid": is_valid(structure),
    }


def unique_structures(structures):
    """Number of distinct structures by StructureMatcher, on at most MAX_MATCHER_STRUCTURES of them."""
    from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: PLC0415

    subset = structures[:MAX_MATCHER_STRUCTURES]
    return len(StructureMatcher().group_structures(subset)) if subset else 0


def stats(described, structures, properties=None, uniqueness=True):
    """Counts over a batch, from ``describe`` results and the structures themselves."""
    properties = properties or {}
    n = len(described)
    valid = sum(1 for d in described if d["valid"])
    out = {
        "generated": n,
        "valid": valid,
        "validity": valid / n if n else 0.0,
        "unique_formulas": len({d["formula"] for d in described}),
        "unique_structures": unique_structures(structures) if uniqueness else None,
    }
    if "chemical_system" in properties:
        wanted = set(properties["chemical_system"].split("-"))
        inside = sum(1 for d in described if set(d["elements"]) <= wanted)
        exact = sum(1 for d in described if set(d["elements"]) == wanted)
        out["chemical_system_within"] = inside
        out["chemical_system_exact"] = exact
    if "space_group" in properties:
        out["space_group_match"] = sum(1 for d in described if d["space_group"] == properties["space_group"])
    return out
