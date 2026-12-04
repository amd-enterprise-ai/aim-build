<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Checkpoint.** The 0.25° operational checkpoint, `GenCast 0p25deg Operational <2022.npz`, fine-tuned on HRES-fc0 data.
It is probabilistic: each 12-hour step draws a sample of the next weather state with a diffusion model, conditioned on
the two previous states, and each ensemble member is a separate draw. It works on the ERA5 0.25° grid with 13 pressure
levels from 50 to 1000 hPa.

**Weights.** The weights are [CC-BY-4.0](https://storage.googleapis.com/dm_graphcast/LICENSE), © Google DeepMind, from
[google-deepmind/weathernext](https://github.com/google-deepmind/weathernext); their licence was updated on 2026-08-06
to permit commercial use, and the licence text stored inside the checkpoint files predates that update. The code is
Apache-2.0. The weights are not in the image; the container downloads them from Google DeepMind's public bucket
(`gs://dm_graphcast/gencast/`) at startup. If you use GenCast in published work, cite Price, I. et al. (2025),
[Probabilistic weather forecasting with machine learning](https://doi.org/10.1038/s41586-024-08252-9), Nature 637,
84–90.

**Example input.** The file in `/workspace/inputs` contains modified Copernicus Climate Change Service information
2019, from the GenCast example datasets published by Google DeepMind, under the
[Licence to Use Copernicus Products](https://apps.ecmwf.int/datasets/licences/copernicus/). Neither the European
Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
ERA5 data from the GenCast example datasets (`gs://dm_graphcast/gencast/dataset/`), originally from the Copernicus
Climate Change Service (C3S) Climate Data Store: Hersbach, H. et al. (2023): ERA5 hourly data on pressure levels from
1940 to present, DOI: [10.24381/cds.bd0915c6](https://doi.org/10.24381/cds.bd0915c6); and ERA5 hourly data on single
levels from 1940 to present, DOI: [10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47).

Full attribution for the data and the weights is in `/workspace/NOTICE.md` inside the image.
