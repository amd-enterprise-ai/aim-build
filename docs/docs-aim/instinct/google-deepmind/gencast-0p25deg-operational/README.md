<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AIMs Overview

AIM stands for AMD Inference Microservice. AIMs provide standardized, portable inference microservices for serving AI
models on AMD Instinct™ GPUs, AMD Radeon™ Pro GPUs, and EPYC™ CPUs. AIMs use ROCm under the hood.

AIMs are distributed as Docker images, making them easy to deploy and manage in various environments. AIMs abstract
away the complexities involved in configuring and serving AI models by providing a mechanism to automatically choose
optimal runtime parameters based on the user's input, hardware, and model specifications.

AIM exposes an HTTP API for every model. LLMs use an
[OpenAI-compatible API](https://platform.openai.com/docs/api-reference/introduction), which makes them easy to
integrate with existing applications and services. Models for other use cases, such as biomolecular structure
prediction, medical image segmentation and text-to-video generation, expose task-specific APIs. The deployment guide
of each AIM documents its endpoints and its request and response formats.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} AIMs Catalog
:link: /aims/catalog/models
:link-type: doc
Browse the available AIM containers for AMD Instinct™, Radeon™, and EPYC™ hardware.
:::

:::{grid-item-card} Quick Start
:link: /aims/guides/deployment-guide
:link-type: doc
AIM Quick Start Guide: From discovery to first deployment
:::

:::{grid-item-card} Source Code
:link: https://github.com/amd-enterprise-ai/aim-build
:link-type: url
Explore the AIM build system, profiles, and runtime on GitHub.
:::

::::

## Key Features

* **Broad model support**
  * Including community models, custom fine-tuned models, and popular foundation models.
  * Beyond language models, the catalog covers tasks in life sciences and health care, generative media, and weather
    and earth sciences.
* **Intelligent Configuration based on profiles**.
  * Profiles are predefined configurations optimized for specific models and hardware.
  * Profile selection is an automated process of choosing the best profile based on the user's input, hardware, and model.
    * It is possible to bypass automatic selection and specify a particular profile directly using an environment variable.
    * Custom profiles can be created by users to suit their specific needs.
  * All published profiles are validated, tested on the target hardware, and optimized for throughput or latency.
* **Automatic engine selection**
  * AIM runs language models on vLLM. Models that need a runner of their own use BentoML or vLLM-Omni.
  * The profile gives the engine, and AIM starts it. AIM abstracts the engine away, so the deployment steps are the
    same for all engines.
* **Models downloading and caching**
  * Models can be downloaded from Hugging Face, or from another source that the model publisher provides.
  * Downloaded models can be cached in different ways to speed-up subsequent runs.
  * Downloading gated models from Hugging Face is supported.
* **Integration**
  * Logging is available on the container level and can be used by orchestrating frameworks.
  * AIM Runtime CLI simplifies the integration with orchestrating frameworks, such as Kubernetes.
  * AIM exposes an OpenAI-compatible API for LLMs, and a task-specific HTTP API for every other model family.

## Terminology Reference

| Word     | Explanation                                                                                        |
|----------|----------------------------------------------------------------------------------------------------|
| AIM      | AMD Inference Microservice                                                                          |
| CPU      | Central processing unit. AIMs support running on AMD EPYC™ CPUs without a GPU                       |
| Docker   | A platform for developing, shipping, and running applications in containers                         |
| Engine   | The inference engine that runs the model in the AIM container                                       |
| GPU      | A graphics processing unit. Essential hardware for running AI models                                |
| HF       | Hugging Face, a popular platform for sharing machine learning models and datasets                   |
| IPC      | Inter-Process Communication. In Docker, `--ipc=host` shares the host's IPC namespace (including shared memory) with the container |
| LLM      | Large Language Model                                                                                |
| MONAI    | Medical Open Network for AI — a framework/bundle format for medical-imaging models                  |
| Profile  | A predefined AIM run configuration that can be optimized for specific models, compute, or use cases |
| ROCm     | Radeon Open Compute, AMD's open software platform for GPU computing                                 |
| YAML     | A human-readable data serialization format often used for configuration files                       |


# Model-specific AIM

This AIM allows to deploy google-deepmind/gencast-0p25deg-operational with a tailored set of profiles.

* Model name: google-deepmind/gencast-0p25deg-operational
* Description: Google DeepMind GenCast 0.25° Operational: probabilistic global weather forecaster served over HTTP.
* Capabilities:
  * weather-forecasting
  * global-forecast
  * medium-range
  * ensemble
  * diffusion
  * jax


## Available Profiles

The following profiles are available for this model:

|Profile| Accelerator model |Precision|Engine|Accelerator count|Metric|Type|
|-------|-------------------|---------|------|---------|------|----|
|bentoml-mi300x-fp32-tp1-latency|MI300X|fp32|bentoml|1|latency|optimized|

The columns should be read as follows:
* **Profile**: Name of the deployment profile.
* **Accelerator model**: Target accelerator model for the profile.
* **Precision**: Numerical precision used for model inference. Most common precisions are `fp16` (half-precision floating point) and `fp8` (8-bit floating point).
* **Engine**: Inference engine used to run the model.
* **Accelerator count**: Number of accelerators utilized in the profile.
* **Metric**: Performance metric optimized the profile is optimized for. Common metrics are `latency` (time taken to generate a response) and `throughput` (number of requests handled per second).
* **Type**: Indicates whether the profile is `optimized`, `unoptimized`, or `general`.
  * `"optimized"`: Performance-tuned profiles with benchmarked configurations for specific model/hardware combinations
  * `"unoptimized"`: Basic profiles with default or minimal tuning, suitable as starting points for experimentation; these are never selected automatically and must be requested explicitly
  * `"general"`: Generic profiles applicable across multiple models, providing baseline configurations when model-specific profiles are unavailable
  * `"preview"`: Performance-tuned profiles which do not reach the same level of performance as "optimized" profiles, intended for early access to new configurations

## Notes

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

## Getting Started

See the [deployment guide](DEPLOYMENT.md) for Docker and Kubernetes instructions.

# Terms of Use

This AIM can be used in accordance with the following licenses: Apache-2.0.
This model does not require a Hugging Face authentication.
