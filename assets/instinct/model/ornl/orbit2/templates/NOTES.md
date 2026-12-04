<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Weights.** The ORBIT-2 weights, `jychoi-hpc/ORBIT-2`, are by the ORBIT team at
Oak Ridge National Laboratory under the [MIT licence](https://huggingface.co/jychoi-hpc/ORBIT-2).
They are not in the image; the container downloads them from Hugging Face at
startup. The model code in `/workspace/vendor` is copied from
[ORBIT-2](https://github.com/XiaoWang-Github/ORBIT-2), also MIT, with one change:
`climate_learn/models/hub/components/attention.py` imports xFormers only in its
CK branches. If you use the model in published work, cite Wang, X. et al. (2025),
[ORBIT-2: Scaling exascale vision foundation models for weather and climate downscaling](https://arxiv.org/abs/2505.04802).

**Benchmark and evaluate data.** The input in `/workspace/model/benchmarks` and
the evaluate reference next to the harness are derived from the WeatherBench 2
copy of ERA5, under the
[Licence to Use Copernicus Products](https://apps.ecmwf.int/datasets/licences/copernicus/).
Contains modified Copernicus Climate Change Service information 2020. Neither
the European Commission nor ECMWF is responsible for any use that may be made
of the Copernicus information or data it contains. ERA5 data obtained from the
WeatherBench 2 archive (`gs://weatherbench2/datasets/era5/`), originally from
the Copernicus Climate Change Service (C3S) Climate Data Store: Hersbach, H. et
al. (2023): ERA5 hourly data on pressure levels from 1940 to present,
DOI: 10.24381/cds.bd0915c6; and ERA5 hourly data on single levels from 1940 to
present, DOI: 10.24381/cds.adbb2d47.

Full attribution, including the third-party software, is in
`/workspace/NOTICE.md` inside the image.
