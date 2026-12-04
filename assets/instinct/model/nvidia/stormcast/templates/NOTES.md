<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Weights.** The StormCast weights, `nvidia/stormcast-v1-era5-hrrr`, are by
NVIDIA under the [Apache 2.0 licence](https://huggingface.co/nvidia/stormcast-v1-era5-hrrr).
They are not in the image; the container downloads them from Hugging Face at
startup. If you use the model in published work, cite Pathak, J. et al. (2024),
[Kilometer-scale convection allowing model emulation using generative diffusion modeling](https://arxiv.org/abs/2408.10958).

**Benchmark and evaluate data.** The files in `/workspace/model/benchmarks` are
modified NOAA High-Resolution Rapid Refresh (HRRR) and Global Forecast System
(GFS) data, from the [NOAA Open Data Dissemination](https://registry.opendata.aws/noaa-hrrr-pds)
program on Amazon Web Services. NOAA makes the data openly available and asks
for attribution. Their use here does not imply endorsement by or affiliation
with NOAA.

Full attribution, including the third-party software, is in
`/workspace/NOTICE.md` inside the image.
