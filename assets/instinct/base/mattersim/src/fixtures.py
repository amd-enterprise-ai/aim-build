# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Fixed crystal structures for the MatterSim harness, and reference values for them.

Structures are built here in the ``atoms`` request format (Cartesian Å), with the
standard library only, so the harness and its tests need neither ASE nor numpy.

``REFERENCE`` holds what the same pinned checkpoints give for these structures
in fp32 on the CPU (energies in eV per atom, stress in GPa, forces in eV/Å,
volumes in Å^3 per atom). A served model should match them to within the
tolerances in the harness; a larger difference points at a broken kernel, a
wrong checkpoint or lost precision, not at the model itself.
"""


def fcc_primitive(symbol, a):
    h = a / 2.0
    return {"symbols": [symbol], "positions": [[0.0, 0.0, 0.0]], "cell": [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]}


def bcc_primitive(symbol, a):
    h = a / 2.0
    return {"symbols": [symbol], "positions": [[0.0, 0.0, 0.0]], "cell": [[-h, h, h], [h, -h, h], [h, h, -h]]}


def two_site_fcc(first, second, a, fraction):
    """Rocksalt (fraction 0.5) or zincblende/diamond (fraction 0.25) primitive cell."""
    h = a / 2.0
    s = a * fraction
    return {
        "symbols": [first, second],
        "positions": [[0.0, 0.0, 0.0], [s, s, s]],
        "cell": [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
    }


DIAMOND_BASIS = [
    (0.0, 0.0, 0.0),
    (0.0, 0.5, 0.5),
    (0.5, 0.0, 0.5),
    (0.5, 0.5, 0.0),
    (0.25, 0.25, 0.25),
    (0.25, 0.75, 0.75),
    (0.75, 0.25, 0.75),
    (0.75, 0.75, 0.25),
]


def diamond_supercell(symbol, a, repeat, rattle=0.0, seed=0):
    """Conventional diamond cell repeated ``repeat`` times along each axis (8·repeat³ atoms).

    ``rattle`` displaces every coordinate by up to that many Å with a fixed
    pseudo-random sequence, so the structure has non-zero forces and is the
    same on every run.
    """
    state = seed or 1
    positions = []
    for i in range(repeat):
        for j in range(repeat):
            for k in range(repeat):
                for bx, by, bz in DIAMOND_BASIS:
                    p = []
                    for frac, cell_index in ((bx, i), (by, j), (bz, k)):
                        state = (1103515245 * state + 12345) % (2**31)
                        offset = rattle * (2.0 * state / 2**31 - 1.0)
                        p.append((frac + cell_index) * a + offset)
                    positions.append(p)
    n = a * repeat
    return {
        "symbols": [symbol] * len(positions),
        "positions": positions,
        "cell": [[n, 0.0, 0.0], [0.0, n, 0.0], [0.0, 0.0, n]],
    }


def as_request(atoms):
    return {"format": "atoms", "data": atoms}


def volume(cell):
    a, b, c = cell
    return abs(
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def displaced(atoms, index, axis, delta):
    """A copy of ``atoms`` with one Cartesian coordinate moved by ``delta`` Å."""
    positions = [list(p) for p in atoms["positions"]]
    positions[index][axis] += delta
    return dict(atoms, positions=positions)


# Equilibrium-ish crystals for energies and stresses. Symmetric, so every force
# is zero by symmetry.
CRYSTALS = {
    "Si-diamond": two_site_fcc("Si", "Si", 5.43, 0.25),
    "GaAs-zincblende": two_site_fcc("Ga", "As", 5.65, 0.25),
    "NaCl-rocksalt": two_site_fcc("Na", "Cl", 5.64, 0.5),
    "MgO-rocksalt": two_site_fcc("Mg", "O", 4.21, 0.5),
    "Cu-fcc": fcc_primitive("Cu", 3.61),
    "Al-fcc": fcc_primitive("Al", 4.05),
    "Fe-bcc": bcc_primitive("Fe", 2.87),
}

# A rattled 64-atom silicon cell for forces.
RATTLED_SI = diamond_supercell("Si", 5.43, 2, rattle=0.08, seed=7)

# Strained cells whose cell relaxation should land on the reference volume.
STRAINED = {
    "Si-diamond": two_site_fcc("Si", "Si", 5.60, 0.25),
    "NaCl-rocksalt": two_site_fcc("Na", "Cl", 5.40, 0.5),
    "Cu-fcc": fcc_primitive("Cu", 3.75),
}

RELAX_FMAX = 0.01
RELAX_STEPS = 1000

# Finite-difference step for the force check, in Å, and the coordinates probed:
# (atom index, axis).
FD_STEP = 0.01
FD_PROBES = [(0, 0), (5, 1), (17, 2), (42, 0)]


def supercell_atoms(repeat):
    """Atoms in a ``diamond_supercell`` of the given repeat."""
    return 8 * repeat**3


# What the pinned checkpoints give for the structures above in fp32 on the CPU.
# Stresses are the diagonal (xx, yy, zz) in GPa, ASE sign convention; forces are
# those of the first eight atoms of RATTLED_SI; relaxed volumes come from a cell
# relaxation of STRAINED with FIRE and a FrechetCellFilter to RELAX_FMAX.
REFERENCE = {
    "1M": {
        "crystals": {
            "Si-diamond": {"energy_per_atom_eV": -5.41251, "stress_GPa": [-1.7441, -1.7441, -1.7441]},
            "GaAs-zincblende": {"energy_per_atom_eV": -4.17092, "stress_GPa": [-3.466, -3.466, -3.466]},
            "NaCl-rocksalt": {"energy_per_atom_eV": -3.38915, "stress_GPa": [-0.766, -0.766, -0.766]},
            "MgO-rocksalt": {"energy_per_atom_eV": -5.92925, "stress_GPa": [-5.004, -5.004, -5.004]},
            "Cu-fcc": {"energy_per_atom_eV": -4.09802, "stress_GPa": [-0.702, -0.702, -0.702]},
            "Al-fcc": {"energy_per_atom_eV": -3.72066, "stress_GPa": [0.7524, 0.7524, 0.7524]},
            "Fe-bcc": {"energy_per_atom_eV": -8.45748, "stress_GPa": [5.8345, 5.8345, 5.8345]},
        },
        "rattled_si": {
            "energy_per_atom_eV": -5.37035,
            "forces_first8_eV_per_A": [
                [-0.449, 0.6673, 0.651],
                [-0.5694, -1.0958, 0.5513],
                [-1.4396, -0.99, -0.1075],
                [1.0672, 1.2669, -1.1298],
                [-1.4357, -1.0449, 1.1796],
                [1.4028, 0.109, -0.8888],
                [-0.0059, 1.3172, 1.3284],
                [-0.4597, 0.5567, -0.3087],
            ],
            "max_force_eV_per_A": 2.1318,
        },
        "relaxed": {
            "Si-diamond": {"volume_per_atom_A3": 20.3892, "energy_per_atom_eV": -5.41454},
            "NaCl-rocksalt": {"volume_per_atom_A3": 23.1882, "energy_per_atom_eV": -3.39078},
            "Cu-fcc": {"volume_per_atom_A3": 11.8201, "energy_per_atom_eV": -4.09814},
        },
    },
    "5M": {
        "crystals": {
            "Si-diamond": {"energy_per_atom_eV": -5.407, "stress_GPa": [-1.9113, -1.9113, -1.9113]},
            "GaAs-zincblende": {"energy_per_atom_eV": -4.17543, "stress_GPa": [-3.0862, -3.0862, -3.0862]},
            "NaCl-rocksalt": {"energy_per_atom_eV": -3.38276, "stress_GPa": [-0.7468, -0.7468, -0.7468]},
            "MgO-rocksalt": {"energy_per_atom_eV": -5.93005, "stress_GPa": [-5.3269, -5.3269, -5.3269]},
            "Cu-fcc": {"energy_per_atom_eV": -4.0974, "stress_GPa": [-0.999, -0.999, -0.999]},
            "Al-fcc": {"energy_per_atom_eV": -3.73251, "stress_GPa": [0.9348, 0.9348, 0.9348]},
            "Fe-bcc": {"energy_per_atom_eV": -8.47093, "stress_GPa": [5.2516, 5.2516, 5.2516]},
        },
        "rattled_si": {
            "energy_per_atom_eV": -5.36711,
            "forces_first8_eV_per_A": [
                [-0.4298, 0.6282, 0.6036],
                [-0.5452, -0.9956, 0.5348],
                [-1.373, -0.9493, -0.1285],
                [1.03, 1.213, -1.0863],
                [-1.3651, -0.9844, 1.1382],
                [1.3414, 0.0933, -0.8474],
                [0.0025, 1.2534, 1.2771],
                [-0.4311, 0.543, -0.2894],
            ],
            "max_force_eV_per_A": 2.0317,
        },
        "relaxed": {
            "Si-diamond": {"volume_per_atom_A3": 20.4301, "energy_per_atom_eV": -5.4095},
            "NaCl-rocksalt": {"volume_per_atom_A3": 23.176, "energy_per_atom_eV": -3.38442},
            "Cu-fcc": {"volume_per_atom_A3": 11.8529, "energy_per_atom_eV": -4.09765},
        },
    },
}
