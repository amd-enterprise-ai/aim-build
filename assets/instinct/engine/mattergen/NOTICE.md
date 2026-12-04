<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the MatterGen AIMs

## AIM code

The serving code, harness, patches and build scripts are © Advanced Micro
Devices, Inc., under the MIT licence in `/workspace/LICENSE`.

## MatterGen code (modified) and checkpoints

MatterGen, by Microsoft Research AI for Science.

- Licence: MIT, for the code and the checkpoints, as declared in the
  repository's `LICENSE` and on the Hugging Face model card.
- Code: <https://github.com/microsoft/mattergen> at commit
  `92423660a8bd70e83679086e88f88596d484dc16`, installed as the `mattergen`
  package **with two AMD modifications**, applied at build time from the patches
  in the engine sources:
  - `numpy2.patch`: replaces `np.math.factorial` and `np.row_stack`, which
    NumPy 2 removed, with `math.factorial` and `np.vstack`.
  - `pure-torch-scatter.patch`: adds `mattergen/common/utils/scatter_ops.py`,
    plain-PyTorch versions of the `torch_scatter` and `torch_sparse`
    operations MatterGen uses, and points MatterGen's imports at it, so that
    neither compiled extension is needed. Their semantics follow
    `torch_scatter` 2.1.2 and `torch_sparse` 0.6.18 (PyG, MIT).
- Checkpoints (not in this image): the nine checkpoints of
  <https://huggingface.co/microsoft/mattergen> at commit
  `5244495dd9a979ff71abc7548a0b14b9deb0069a`. The container downloads the
  ones a request uses, unchanged.
- Sampling follows upstream's `mattergen-generate`
  (`scripts/generate.py`): the same element mask, sampling config and
  classifier-free guidance.
- Reference: Zeni, C. et al. (2025). A generative model for inorganic materials
  design. Nature. <https://doi.org/10.1038/s41586-025-08628-5>

## Third-party software

- PyTorch, torchvision and torchaudio come from the `rocm/pytorch` base image:
  BSD-3-Clause.
- ASE (Atomic Simulation Environment): LGPL-2.1-or-later, installed unmodified
  as a Python package.
- pymatgen, PyTorch Geometric, Hydra, monty: MIT. emmet-core:
  BSD-3-Clause-LBNL. PyTorch Lightning: Apache-2.0. OmegaConf: BSD-3-Clause.
- Each Python package in the image keeps its licence in its `*.dist-info`
  directory under `site-packages`.
