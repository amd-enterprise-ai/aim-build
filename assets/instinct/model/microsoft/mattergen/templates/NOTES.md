<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Model.** MatterGen, a diffusion model that generates inorganic crystal structures: elements, fractional
coordinates and the unit cell together. The image serves all nine released checkpoints, chosen per request: two
unconditional base models and seven fine-tuned to condition on chemical system, space group, magnetic density, band
gap, bulk modulus, HHI score or energy above the hull. Sampling is random: each request draws new structures unless it
repeats a seed. The model does not check stability; the response reports structural validity and symmetry, not
energies.

**Weights.** The checkpoints are [MIT](https://opensource.org/license/mit), from
[microsoft/mattergen](https://huggingface.co/microsoft/mattergen). They are not in the image; the container downloads
each from Hugging Face, pinned by commit, the first time a request uses it. MatterGen's code is installed with two
AMD patches, a NumPy 2 fix and plain-PyTorch versions of its `torch_scatter` and `torch_sparse` operations. If you use
MatterGen in published work, cite Zeni, C. et al. (2025),
[A generative model for inorganic materials design](https://doi.org/10.1038/s41586-025-08628-5), Nature.

Full attribution for the weights and code is in `/workspace/NOTICE.md` inside the image.
