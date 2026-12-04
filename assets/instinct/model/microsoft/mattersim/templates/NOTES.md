<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Model.** MatterSim v1.0.0, a machine-learned interatomic potential for materials: an M3GNet graph neural network
that predicts the energy, forces and stress of a periodic structure across the periodic table. The image serves both
released checkpoints, 1M (faster) and 5M (more accurate), chosen per request. Results are deterministic for a given
structure and checkpoint, up to floating-point summation order.

**Weights.** The checkpoints are [MIT](https://opensource.org/license/mit), from
[microsoft/mattersim](https://github.com/microsoft/mattersim). They are not in the image; the container downloads them
from GitHub, pinned by commit and checked by SHA-256, at startup. If you use MatterSim in published work, cite Yang, H.
et al. (2024),
[MatterSim: A Deep Learning Atomistic Model Across Elements, Temperatures and Pressures](https://arxiv.org/abs/2405.04967).

Full attribution for the weights and code is in `/workspace/NOTICE.md` inside the image.
