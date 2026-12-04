<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the ORBIT-2 AIM

## AIM code

The serving code, harness and build scripts are © Advanced Micro Devices, Inc.,
under the MIT licence in `/workspace/LICENSE`.

## Benchmark and evaluate data in `/workspace/model/benchmarks`

ERA5 reanalysis for 2020-07-01T00 UTC at 0.25 degree, plus the hourly 2 m
temperature for the 24 hours ending then.

- Creator: European Centre for Medium-Range Weather Forecasts (ECMWF), for the
  Copernicus Climate Change Service (C3S).
- Source: the WeatherBench 2 copy of ERA5 published by Google Research,
  `gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr`
  and `gs://weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr`,
  itself downloaded from the Copernicus Climate Data Store.
- Licence: the Licence to Use Copernicus Products
  (<https://apps.ecmwf.int/datasets/licences/copernicus/>), which allows
  redistribution with attribution.
- Changes: the 19 non-static ORBIT-2 inputs are selected, the daily 2 m
  temperature maximum and minimum are computed from the hourly slices, and the
  values are cast to float32 and written to NetCDF.
- Attribution: Contains modified Copernicus Climate Change Service information
  2020. Neither the European Commission nor ECMWF is responsible for any use
  that may be made of the Copernicus information or data it contains.
- Citation: ERA5 data obtained from the WeatherBench 2 archive
  (`gs://weatherbench2/datasets/era5/`), originally from the Copernicus Climate
  Change Service (C3S) Climate Data Store: Hersbach, H. et al. (2023): ERA5
  hourly data on pressure levels from 1940 to present, DOI: 10.24381/cds.bd0915c6;
  and ERA5 hourly data on single levels from 1940 to present,
  DOI: 10.24381/cds.adbb2d47.
- References: Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly
  Journal of the Royal Meteorological Society, 146, 1999–2049.
  <https://doi.org/10.1002/qj.3803>. Rasp, S. et al. (2024). WeatherBench 2: A
  benchmark for the next generation of data-driven global weather models.
  Journal of Advances in Modeling Earth Systems, 16, e2023MS004019.
  <https://doi.org/10.1029/2023MS004019>

## Model weights (not in this image)

`jychoi-hpc/ORBIT-2` at revision `718625a11bc908633efc0ed2b6e5aac05af26a66`,
ORBIT-2, by the ORBIT team at Oak Ridge National Laboratory: the checkpoint, its
normalization statistics and the 0.25 degree static fields.

- Licence: MIT (<https://huggingface.co/jychoi-hpc/ORBIT-2>).
- The image does not contain the weights. The container downloads them from
  Hugging Face at startup, unless a copy is mounted.
- Reference: Wang, X. et al. (2025). ORBIT-2: Scaling exascale vision foundation
  models for weather and climate downscaling. arXiv:2505.04802.
  <https://arxiv.org/abs/2505.04802>

## Model code in `/workspace/vendor`

`climate_learn`, copied from <https://github.com/XiaoWang-Github/ORBIT-2> at
commit `02e5719cd63e8e72d1157ef478900f0ec0ea038b`, with one change:
`climate_learn/models/hub/components/attention.py` imports xFormers only in its
CK branches, so the model loads without an xFormers wheel.

- Licence: MIT, Copyright (c) 2021-present Machine Intelligence Group at UCLA,
  with additional modifications Copyright (c) 2025 Xiao Wang. It includes code
  derived from ClimateBench, Copyright (c) 2021 Duncan Watson-Parris and
  contributors, also MIT. The licence and notice are in
  `/workspace/vendor/LICENSE.upstream` and `/workspace/vendor/NOTICE.upstream`.

## Third-party software

Each Python package in the image keeps its licence in its `*.dist-info`
directory under `site-packages`.
