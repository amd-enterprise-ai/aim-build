<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Model checkpoints.** The CorrDiff-Taiwan checkpoints, from
`nvidia/modulus/corrdiff_inference_package` version 1, are by NVIDIA on
[NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/corrdiff_inference_package)
under the Apache 2.0 licence. They are not in the image; the container reads
only the two checkpoints out of the NGC package at startup. The package's
sample dataset, which is under CC BY-NC-ND 4.0, is never downloaded. If you use
the model in published work, cite Mardani, M. et al. (2025),
[Residual corrective diffusion modeling for km-scale atmospheric downscaling](https://doi.org/10.1038/s43247-025-02042-5).

**Output grid and normalization statistics.** These are derived from public
data instead of the sample dataset: ERA5 through WeatherBench 2, under the
[Licence to Use Copernicus Products](https://apps.ecmwf.int/datasets/licences/copernicus/),
and Central Weather Administration open data, under the
[Open Government Data License, version 1.0](https://data.gov.tw/license).
Contains modified Copernicus Climate Change Service information 2018–2021.
Neither the European Commission nor ECMWF is responsible for any use that may be
made of the Copernicus information or data it contains. Central Weather
Administration 2026, M-A0064 and O-A0059-001. The Open Data is made available
to the public under the Open Government Data License, version 1.0.

**Benchmark and evaluate data.** The files in `/workspace/model/benchmarks` are
modified NOAA Global Forecast System (GFS) data, from the
[NOAA Open Data Dissemination](https://registry.opendata.aws/noaa-gfs-bdp-pds)
program on Amazon Web Services. NOAA makes the data openly available and asks
for attribution. Their use here does not imply endorsement by or affiliation
with NOAA.

Full attribution, including the third-party software, is in
`/workspace/NOTICE.md` inside the image.
