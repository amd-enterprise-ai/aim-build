<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Weights.** The AIFS Single 2.0 checkpoint and `lsm.grib` are © ECMWF,
licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), from
[ecmwf/aifs-single-2.0](https://huggingface.co/ecmwf/aifs-single-2.0). They are
not in the image; the container downloads them from Hugging Face at startup. If
you use the model in published work, cite Lang, S. et al. (2024),
[AIFS – ECMWF's data-driven forecasting system](https://arxiv.org/abs/2406.01465).

**Example inputs.** The files in `/workspace/inputs` are ECMWF IFS forecast data
(Open Data, 0.25 degree), © European Centre for Medium-Range Weather Forecasts
(ECMWF), 2026, accessed via Google Cloud and Amazon Web Services. Licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Modified: selected
GRIB messages joined into one file per time.

Full attribution, including the regrid matrix and third-party software, is in
`/workspace/NOTICE.md` inside the image.
