<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the CorrDiff AIM

## AIM code

The serving code, harness and build scripts are © Advanced Micro Devices, Inc.,
under the MIT licence in `/workspace/LICENSE`.

## Benchmark and evaluate data in `/workspace/model/benchmarks`

NOAA Global Forecast System (GFS) analysis fields for 2026-09-22T00 UTC over
Taiwan.

- Creator: NOAA National Centers for Environmental Prediction (NCEP).
- Source: the NOAA Open Data Dissemination (NODD) copy on Amazon Web Services,
  `s3://noaa-gfs-bdp-pds` (<https://registry.opendata.aws/noaa-gfs-bdp-pds>),
  read when the image was built.
- Licence: NOAA data disseminated through NODD are open to the public and can be
  used as desired. NOAA requests attribution, and use must not state or imply
  endorsement by or affiliation with NOAA.
- Changes: the fields are interpolated linearly onto the CorrDiff 36 by 40
  input grid and onto the 448 by 448 CorrDiff output grid, cast to float32 and
  written to NetCDF. The files are modified NOAA data.
- Citation: NOAA Global Forecast System (GFS), accessed from
  <https://registry.opendata.aws/noaa-gfs-bdp-pds> on the build date of this
  image.

## Model checkpoints (not in this image)

`checkpoints/diffusion.mdlus` and `checkpoints/regression.mdlus` from
`nvidia/modulus/corrdiff_inference_package` version 1, CorrDiff-Taiwan, by
NVIDIA, from NGC
(<https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/corrdiff_inference_package>).

- Licence: Apache-2.0, per the package's `checkpoints/LICENSE.txt`.
- The image does not contain them. Unless they are mounted, the container reads
  these two files and their licence out of the package zip on NGC at startup,
  with HTTP range requests, and checks their SHA-256 digests. The package also
  holds a sample dataset, `dataset/2023-01-24-cwb-4years_5times.zarr`, under
  CC BY-NC-ND 4.0. The AIM never downloads or reads it.
- Code: `earth2studio` and `nvidia-physicsnemo`, by NVIDIA, Apache-2.0
  (<https://github.com/NVIDIA/earth2studio>). Their licences are in their
  `*.dist-info` directories.
- Reference: Mardani, M. et al. (2025). Residual corrective diffusion modeling
  for km-scale atmospheric downscaling. Communications Earth & Environment, 6,
  124. <https://doi.org/10.1038/s43247-025-02042-5>

## Output grid and normalization statistics in `/workspace/model/src/taiwan_metadata.py`

CorrDiff needs the coordinates of its output grid and the mean and standard
deviation of each input and output variable. NVIDIA's loader reads them from
the sample dataset. The AIM derives them from the public sources below
instead. No public source has the reflectivity statistics of the training
data, so `mrr` is approximate: its echoes come out about 1.6 times as strong in
dBZ as with the statistics the model was trained with.

- Grid: the projection in the grid definition of the CWA WRF forecast below,
  and the domain corners in Mardani, M. et al. (2023), arXiv:2309.15214v3
  (<https://arxiv.org/abs/2309.15214v3>).
- Input statistics: ERA5, 2018 to 2021, from the WeatherBench 2 copy published
  by Google Research,
  `gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr`.
  - Creator: European Centre for Medium-Range Weather Forecasts (ECMWF), for
    the Copernicus Climate Change Service (C3S).
  - Licence: the Licence to Use Copernicus Products
    (<https://apps.ecmwf.int/datasets/licences/copernicus/>).
  - Changes: the 12 input variables are interpolated linearly onto the output
    grid, and their mean and standard deviation are taken over 532 times.
  - Attribution: Contains modified Copernicus Climate Change Service
    information 2018–2021. Neither the European Commission nor ECMWF is
    responsible for any use that may be made of the Copernicus information or
    data it contains.
  - Citation: ERA5 data obtained from the WeatherBench 2 archive
    (`gs://weatherbench2/datasets/era5/`), originally from the Copernicus
    Climate Change Service (C3S) Climate Data Store: Hersbach, H. et al.
    (2023): ERA5 hourly data on pressure levels from 1940 to present,
    DOI: 10.24381/cds.bd0915c6; and ERA5 hourly data on single levels from 1940
    to present, DOI: 10.24381/cds.adbb2d47.
- Output statistics: CorrDiff run on NOAA GFS, then matched to Central Weather
  Administration (CWA) open data from `s3://cwaopendata`: the WRF 3 km
  forecast M-A0064, 2026-11-12 06 UTC cycle, for `t2m`, `u10m` and `v10m`, and
  the radar composite reflectivity O-A0059-001, 2026-10-29 to 2026-11-12, for
  `mrr`.
  - Licence: Open Government Data License, version 1.0
    (<https://data.gov.tw/license>).
  - Attribution: Central Weather Administration 2026, M-A0064 and
    O-A0059-001. The Open Data is made available to the public under the Open
    Government Data License, version 1.0. Open Government Data License:
    <https://data.gov.tw/license>

## Third-party software

Each Python package in the image keeps its licence in its `*.dist-info`
directory under `site-packages`.
