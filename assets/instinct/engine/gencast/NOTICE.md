<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the GenCast AIMs

## AIM code

The serving code, harness and build scripts are © Advanced Micro Devices, Inc.,
under the MIT licence in `/workspace/LICENSE`.

## Model weights (not in this image)

`GenCast 0p25deg Operational <2022.npz` and the four normalisation-statistics
files under `gencast/stats/`, GenCast, by Google DeepMind.

- Licence: CC-BY-4.0, © Google DeepMind. The bucket that publishes the weights
  holds the licence (<https://storage.googleapis.com/dm_graphcast/LICENSE>,
  updated 2026-08-06), and WeatherNext's GenCast documentation states that the
  licence of the model weights was updated on 2026-08-06 to permit commercial
  use
  (<https://github.com/google-deepmind/weathernext/blob/89c4b2a77a1c57b328b909c575550fd2e5aadc9c/docs/weathernext1_gen/README.md>).
  The licence text stored inside the checkpoint files predates that update.
- Source: `gs://dm_graphcast/gencast/params/` and `gs://dm_graphcast/gencast/stats/`
  (file list: <https://storage.googleapis.com/storage/v1/b/dm_graphcast/o?prefix=gencast/>).
  Each file is pinned to its stored version and checked against its MD5.
- The image does not contain the weights. The container downloads them,
  unchanged, at startup.
- Code: WeatherNext, <https://github.com/google-deepmind/weathernext>, installed
  from commit `89c4b2a77a1c57b328b909c575550fd2e5aadc9c` (tag v0.3.0), and
  `gdm-xarray-jax`, <https://github.com/google-deepmind/xarray_jax>, installed
  from commit `0291d0c8e91ca04b00f5f01ea29a53c0e575eeee` (tag v0.1.1), both
  under the Apache-2.0 licence. The predictor in
  `/workspace/model/src/model_runner.py` is assembled as in WeatherNext's
  `gencast_demo_cloud_vm.ipynb` (Apache-2.0), changed to run as a service.
- Reference: Price, I. et al. (2025). Probabilistic weather forecasting with
  machine learning. Nature 637, 84–90. <https://doi.org/10.1038/s41586-024-08252-9>

## Third-party software

- JAX and the JAX ROCm plugin come from the `rocm/jax` base image: Apache-2.0.
- Each Python package in the image keeps its licence in its `*.dist-info`
  directory under `site-packages`.
