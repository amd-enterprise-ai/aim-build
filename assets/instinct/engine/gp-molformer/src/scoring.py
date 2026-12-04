# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Score generated SMILES with RDKit.

Usage: python -m scoring <smiles.txt> [--scaffold c1cccc] [--no-diversity]

Prints JSON: validity, uniqueness, internal diversity (1 - mean pairwise
Tanimoto of Morgan radius-2, 1024-bit fingerprints of the unique valid
molecules), mean QED and molecular weight, and with a scaffold, the share of
outputs that start with it. Uniqueness compares canonical SMILES without
stereochemistry, as IBM's GP-MoLFormer scripts do.
"""

import argparse
import json
import sys

DIVERSITY_MAX_MOLECULES = 2000


def _rdkit():
    from rdkit import Chem, RDLogger  # noqa: PLC0415

    RDLogger.DisableLog("rdApp.*")
    return Chem


def canonical(smiles):
    """Canonical SMILES without stereochemistry, or None if RDKit cannot parse it."""
    Chem = _rdkit()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def basic_stats(smiles, scaffold=""):
    """Validity and uniqueness of ``smiles``; the per-item canonical forms go in ``canonical``."""
    canon = [canonical(s) for s in smiles]
    valid = [c for c in canon if c is not None]
    out = {
        "generated": len(smiles),
        "valid": len(valid),
        "validity": len(valid) / len(smiles) if smiles else 0.0,
        "unique_valid": len(set(valid)),
        "uniqueness": len(set(valid)) / len(valid) if valid else 0.0,
    }
    if scaffold:
        kept = sum(1 for s in smiles if s.startswith(scaffold))
        out["scaffold_kept"] = kept
        out["scaffold_kept_fraction"] = kept / len(smiles) if smiles else 0.0
    return out, canon


def internal_diversity(unique_smiles):
    """1 - mean pairwise Tanimoto similarity, on at most DIVERSITY_MAX_MOLECULES molecules."""
    Chem = _rdkit()
    from rdkit import DataStructs  # noqa: PLC0415
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in sorted(unique_smiles)[:DIVERSITY_MAX_MOLECULES]]
    total = 0.0
    pairs = 0
    for i in range(len(fps) - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        total += sum(sims)
        pairs += len(sims)
    return 1.0 - total / pairs if pairs else None


def full_stats(smiles, scaffold="", diversity=True):
    """basic_stats plus diversity, QED and molecular weight of the unique valid molecules."""
    Chem = _rdkit()
    from rdkit.Chem import QED, Descriptors  # noqa: PLC0415

    out, canon = basic_stats(smiles, scaffold)
    unique = sorted({c for c in canon if c is not None})
    mols = [Chem.MolFromSmiles(s) for s in unique]
    out["internal_diversity"] = internal_diversity(unique) if diversity else None
    out["qed_mean"] = sum(QED.qed(m) for m in mols) / len(mols) if mols else None
    out["mw_mean"] = sum(Descriptors.MolWt(m) for m in mols) / len(mols) if mols else None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("smiles_file")
    p.add_argument("--scaffold", default="")
    p.add_argument("--no-diversity", action="store_true")
    a = p.parse_args(argv)
    with open(a.smiles_file) as fh:
        # One sample per line; an empty line is an empty (invalid) sample, not a gap.
        smiles = [line.strip() for line in fh.read().splitlines()]
    json.dump(full_stats(smiles, a.scaffold, not a.no_diversity), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
