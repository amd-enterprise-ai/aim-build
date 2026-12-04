<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the GP-MoLFormer AIMs

## AIM code

The serving code, harness and build scripts are © Advanced Micro Devices, Inc.,
under the MIT licence in `/workspace/LICENSE`.

## Model weights (not in this image)

GP-MoLFormer-Uniq, by IBM Research, and the tokenizer of MoLFormer-XL-both-10pct,
by IBM Research.

- Licence: Apache-2.0, as declared on both model cards.
- Source: <https://huggingface.co/ibm-research/GP-MoLFormer-Uniq> at commit
  `6eca879581e2302b4e1ab07bb02908636bddb4a2`, and
  <https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct> at commit
  `361063d0ad524ef77cf39b08469f6be770dc550f`, of which only the tokenizer files
  are used.
- The image does not contain the weights or the tokenizer. The container
  downloads them, unchanged, at startup. The model class,
  `modeling_molformer.py` and `configuration_molformer.py`, is remote code from
  the same pinned commit (Apache-2.0).
- Code: the sampling settings in `/workspace/model/src/model_runner.py` follow
  `scripts/unconditional_generation.py` and `scripts/conditional_generation.py`
  of <https://github.com/IBM/gp-molformer> at commit
  `4f14ed19bdeee2195b9e779d2af4ff335497a3d8` (Apache-2.0), changed to run as a
  service.
- Reference: Ross, J. et al. (2025). GP-MoLFormer: A Foundation Model For
  Molecular Generation. <https://arxiv.org/abs/2405.04912>

## Third-party software

- PyTorch comes from the `rocm/pytorch` base image: BSD-3-Clause.
- RDKit: BSD-3-Clause.
- Each Python package in the image keeps its licence in its `*.dist-info`
  directory under `site-packages`.
