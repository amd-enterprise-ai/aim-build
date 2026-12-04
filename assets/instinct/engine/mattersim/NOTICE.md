<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the MatterSim AIMs

## AIM code

The serving code, harness and build scripts are © Advanced Micro Devices, Inc.,
under the MIT licence in `/workspace/LICENSE`.

## MatterSim code and checkpoints

MatterSim, by Microsoft Research AI for Science.

- Licence: MIT, for the code and for the checkpoints, as declared in the
  repository's `LICENSE.txt` and model card.
- Code: <https://github.com/microsoft/mattersim> at commit
  `e59b088ee621cafe0df1b399a27299f3e9092ede`, installed unchanged as the
  `mattersim` package. The serving code calls its `Potential`,
  `build_dataloader` and `BatchRelaxer`.
- Checkpoints (not in this image): `pretrained_models/mattersim-v1.0.0-1M.pth`
  and `pretrained_models/mattersim-v1.0.0-5M.pth` from the same commit. The
  container downloads them, unchanged, at startup and checks their SHA-256
  digests.
- Reference: Yang, H. et al. (2024). MatterSim: A Deep Learning Atomistic Model
  Across Elements, Temperatures and Pressures. <https://arxiv.org/abs/2405.04967>

## Third-party software

- PyTorch, torchvision and torchaudio come from the `rocm/pytorch` base image:
  BSD-3-Clause.
- ASE (Atomic Simulation Environment): LGPL-2.1-or-later, installed unmodified
  as a Python package.
- pymatgen, PyTorch Geometric, e3nn, torch-ema, torch-runstats and torchmetrics:
  MIT or Apache-2.0, as stated in each package's metadata.
- Each Python package in the image keeps its licence in its `*.dist-info`
  directory under `site-packages`.
