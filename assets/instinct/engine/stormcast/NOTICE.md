<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Notices for the StormCast AIM

## AIM code

The serving code, harness and build scripts are © Advanced Micro Devices, Inc.,
under the MIT licence in `/workspace/LICENSE`.

## Benchmark and evaluate data in `/workspace/model/benchmarks`

NOAA High-Resolution Rapid Refresh (HRRR) analysis fields for 2026-09-20T12 UTC
and 13 UTC, and NOAA Global Forecast System (GFS) forecast fields initialised at
2026-09-20T12 UTC.

- Creator: NOAA National Centers for Environmental Prediction (NCEP).
- Source: the NOAA Open Data Dissemination (NODD) copies on Amazon Web Services,
  `s3://noaa-hrrr-bdp-pds` (<https://registry.opendata.aws/noaa-hrrr-pds>) and
  `s3://noaa-gfs-bdp-pds` (<https://registry.opendata.aws/noaa-gfs-bdp-pds>),
  read when the image was built.
- Licence: NOAA data disseminated through NODD are open to the public and can be
  used as desired. NOAA requests attribution, and use must not state or imply
  endorsement by or affiliation with NOAA.
- Changes: the HRRR fields are cropped to the StormCast 512 by 640 sub-grid, the
  GFS fields are interpolated linearly onto that grid, and all values are cast
  to float32 and written to NetCDF. The files are modified NOAA data.
- Citation: NOAA High-Resolution Rapid Refresh (HRRR) Model and NOAA Global
  Forecast System (GFS), accessed from
  <https://registry.opendata.aws/noaa-hrrr-pds> and
  <https://registry.opendata.aws/noaa-gfs-bdp-pds> on the build date of this
  image.

## Model weights (not in this image)

`nvidia/stormcast-v1-era5-hrrr`, StormCast, by NVIDIA, at the Hugging Face
revision that earth2studio 0.16.0 pins.

- Licence: Apache-2.0 (<https://huggingface.co/nvidia/stormcast-v1-era5-hrrr>).
- The image does not contain the weights. The container downloads them from
  Hugging Face at startup, unless `STORMCAST_WEIGHTS_DIR` points at a copy.
- Code: `earth2studio` and `nvidia-physicsnemo`, by NVIDIA, Apache-2.0
  (<https://github.com/NVIDIA/earth2studio>). Their licences are in their
  `*.dist-info` directories.
- Reference: Pathak, J. et al. (2024). Kilometer-scale convection allowing
  model emulation using generative diffusion modeling. arXiv:2408.10958.
  <https://arxiv.org/abs/2408.10958>

## Third-party software

Each Python package in the image keeps its licence in its `*.dist-info`
directory under `site-packages`.
