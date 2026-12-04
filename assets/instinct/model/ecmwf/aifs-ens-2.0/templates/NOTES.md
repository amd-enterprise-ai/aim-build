<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Weights.** The AIFS ENS 2.0 checkpoint and `lsm.grib` are © ECMWF, licensed
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), from
[ecmwf/aifs-ens-2.0](https://huggingface.co/ecmwf/aifs-ens-2.0). They are not in
the image; the container downloads them from Hugging Face at startup. If you use
the model in published work, cite Lang, S., Leutbecher, M. and Maciel, P. (2025),
[A multi-scale loss formulation for learning a probabilistic model with proper score optimisation](https://arxiv.org/abs/2506.10868),
and Lang, S. et al. (2024),
[AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on the Continuous Ranked Probability Score](https://arxiv.org/abs/2412.15832).

**Example inputs.** The files in `/workspace/inputs`, including the perturbed
members under `members/`, are ECMWF IFS forecast data (Open Data, 0.25 degree),
© European Centre for Medium-Range Weather Forecasts (ECMWF), 2026, accessed via
Google Cloud and Amazon Web Services. Licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Modified: selected
GRIB messages joined into one file per time.

Full attribution, including the regrid matrix and third-party software, is in
`/workspace/NOTICE.md` inside the image.
