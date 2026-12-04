<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AIM Metadata Overview

## Introduction

This document describes the metadata structure used in AIM (AMD Inference Microservice). Metadata files define the
properties, configuration, and deployment recommendations for AI models in the AIM catalog. Each model in the catalog
has its own `metadata.yaml` file that provides essential information about the model, its source, licensing, deployment
configurations, and other attributes.

The metadata is stored in YAML format and follows a structured schema that ensures consistency across all models in the
catalog. There are two types of metadata:

1. **Base Metadata** - For the generic AIM base image (`assets/<accelerator>/base/metadata.yaml`)
2. **Model Metadata** - For specific models (e.g., `assets/<accelerator>/meta-llama/Llama-3.1-8B-Instruct/metadata.yaml`)

## Directory Structure

The assets directory is organized by accelerator family, model publisher, and model name:

```
assets/
├── instinct/
│   ├── base/
│   │   └── metadata.yaml                # Base image metadata
│   ├── CohereLabs/
│   │   └── command-a-reasoning-08-2025/
│   │       └── metadata.yaml
│   ├── meta-llama/
│   │   ├── Llama-3.1-405B-Instruct/
│   │   │   └── metadata.yaml
│   │   ├── Llama-3.1-8B-Instruct/
│   │   │   └── metadata.yaml
│   │   └── ...
│   └── ...
├── epyc/
│   └── ...
└── ...
```

## Metadata Structure

### Model Metadata Structure

Model metadata files contain two main sections: `com.amd.aim` (AMD-specific properties) and `org.opencontainers.image`
(OCI image labels).

#### Complete Example

```yaml
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

com:
  amd:
    aim:
      model:
        canonicalName: "meta-llama/Llama-3.1-8B-Instruct"
        tags:
          - "text-generation"
          - "chat"
          - "instruction"
        source: "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct"
        variants:
          - "amd/Llama-3.1-8B-Instruct-FP8-KV"
          - "meta-llama/Llama-3.1-8B-Instruct"
        publisher: "Meta"
      hfToken:
        required: true
      release:
        notes: ""
      description:
        full: "Meta Llama 3.1 8B model optimized for chat and instruction following. Built on transformer architecture with GQA and RLHF training."
      title: "Llama 3.1 8B Instruct"

org:
  opencontainers:
    image:
      vendor: "AMD"
      authors: ""
      licenses: "Apache-2.0"
      description: "Meta Llama 3.1 8B model optimized for chat and instruction following."
      documentation: ""
      source: "https://github.com/amd-enterprise-ai/aim-build"
```

### Field Descriptions

#### com.amd.aim Section

##### model (required)

Contains core model information.

- `canonicalName` (string, required): The canonical name of the model in the format `org/model-name`. This typically
matches with the Hugging Face model identifier.

- `tags` (array of strings, optional): Relevant model tags describing its capabilities and modalities. Tags include:
  - `text-generation`
  - `chat`
  - `instruction`
  - `code-generation`
  - `reasoning`

- `source` (string URI, optional): URL where the model can be found, typically a Hugging Face model page.

- `variants` (array of strings, optional): List of model variants available through the image, including quantized
variants.

- `publisher` (string, required): Name of the organization or individual that published the model (e.g., "Meta",
"Mistral AI", "OpenAI").

> **Removed:** `recommendedDeployments` was previously used to specify recommended deployment configurations for
> different hardware and optimization goals. It has been removed from the metadata schema — use the `primary` flag in
> profile YAML files instead, see [Primary Profiles](#primary-profiles) below.

##### hfToken (optional)

Specifies whether a Hugging Face token is required to access the model.

- `required` (boolean, required): Set to `true` if the model requires authentication, `false` otherwise.

##### release (optional)

Release information for the model.

- `notes` (string, required): Release notes for this model version. Can be empty string.

##### description (optional)

Detailed description of the model.

- `full` (string, required): Full description of the model, its capabilities, and use cases.

##### title (required)

- `title` (string, required): Human readable title for an AIM (e.g., "Llama 3.1 8B Instruct").

#### org.opencontainers.image Section

This section follows the OCI image annotation specification and provides standard container image metadata.

##### image (required)

###### Values set in `metadata.yaml` files

These values are set explicitly in each model's `metadata.yaml` file:

- `authors` (string, required): Contact details of the people or organization responsible for the image. Can be empty
string.

- `description` (string, required): Brief description of the image/model. Maximum 160 characters.

- `documentation` (string, required): URL to documentation. Can be empty string.

- `licenses` (string, required): License information (e.g., "Apache-2.0", "MIT", "Apache-2.0, MIT"). Contains
comma-separated license names. Typically, contains 2 licenses: one for the model and one for the AIM image. When it
contains only one license, it applies to both the model and the AIM image. The value does not follow SPDX format at the
moment.

- `source` (string URI, required): Source repository URL (typically `https://github.com/amd-enterprise-ai/aim-build`).

- `vendor` (string, required): Vendor/organization name that created the image (typically "AMD").

###### Calculated values

These values are set by various processes during the build of an image:

- `created` (string): Image creation date (ISO 8601 string without microseconds).

- `ref.name` (string): Base OS name, typically `ubuntu`.

- `revision` (string): Specific source repository version tag/hash.

- `title` (string): Currently, equal to canonicalName for model-specific images and is set to `base` for base image.

- `version` (string): Image version label, changed if there are actual changes to the image.

### Base Metadata Structure

The base metadata (for the generic AIM image) has a simplified structure without model-specific fields:

```yaml
org:
  opencontainers:
    image:
      vendor: "AMD"
      authors: ""
      licenses: "MIT"
      description: "Generic image that can run any model in the AIM catalog. Model identifier should be specified using the environment variable AIM_MODEL_ID."
      documentation: ""
      source: "https://github.com/amd-enterprise-ai/aim-build"

com:
  amd:
    aim:
      release:
        notes: ""
      description:
        full: "Generic image that can run any model in the AIM catalog. Model identifier should be specified using the environment variable AIM_MODEL_ID."
      title: "AIM Base"
```

## Validation

Metadata files are validated using Pydantic models defined in `src/aim_common/metadata_models.py`:

- `ModelMetadataModel`: Validates model-specific metadata files
- `BaseMetadataModel`: Validates the base metadata file

These models enforce:
- Required fields are present
- Field types are correct
- Enum values (like GPU models, precision types) are valid
- String length constraints (e.g., OCI description ≤ 160 characters)
- No additional properties beyond the model definition

## Primary Profiles

The `primary` flag in a profile's `metadata` section is the authoritative way to mark which profiles represent the
recommended deployment for a given accelerator model and metric combination. It replaces the removed
`recommendedDeployments` field in `metadata.yaml`.

### How `primary` is determined

A profile should have `primary: true` when it is the best available profile for its accelerator model and optimization metric.
The selection follows the same criteria used by the automatic profile selector:

1. Automatically selectable profiles are preferred. Only `type: unoptimized` ranks lower; `optimized`, `preview` and
   `general` tie, since all three are eligible for automatic selection.
2. Lower precision is preferred: `int4` > `int8` > `fp4` > `fp8` > `fp16` > `bf16` > `fp32`.
3. Lower GPU count (smaller tensor-parallel size) is preferred.

Only **one** profile per `(accelerator_model, metric)` combination should have `primary: true`. Accelerator count is a
tie-breaker within that group, not part of the grouping key.

The `set-primary-flags` command in `profile_utils` automatically sets `primary` flags based on the selection
criteria described above:

```bash
python -m aim_utils.profile_utils set-primary-flags
```

## Profile Feature Tokens

Each profile YAML carries an optional `metadata.features` list — a set of string tokens that declare what a profile
supports. It is a single, unified interface: the runtime uses it both to configure the vLLM adapter runtime and to
gate which validation checks apply. Accuracy-evaluation task sets are reserved for a later update, after
summaries and base comparisons support per-profile tasks. It replaces the retired `metadata.capabilities` boolean block.

```yaml
metadata:
  accelerator_count: 1
  accelerator_model: MI300X
  accelerator_type: gpu
  engine: vllm
  features:
  - reasoning
  - tool-calling
  - structured-outputs
  metric: latency
  precision: fp4
  type: optimized
```

### Known tokens

| Token                  | Group           | Effect                                                                                 |
| ---------------------- | --------------- | -------------------------------------------------------------------------------------- |
| `adapters`             | adapter         | Full LoRA support (static + dynamic add/remove/reload).                                |
| `adapters-scale-only`  | adapter         | LoRA with limited dynamic support (static + scale-toggle only), e.g. llama.cpp.        |
| `reasoning`            | validation-gate | Runs the reasoning validation check.                                                    |
| `tool-calling`         | validation-gate | Runs the tool-invocation and tool-avoidance validation checks.                         |
| `structured-outputs`   | validation-gate | Runs the structured-output validation checks (constrained decoding).                   |
| `embed`                | pooling-task    | Serves sentence embeddings (`/v1/embeddings`) instead of text generation.              |
| `classify`             | pooling-task    | Serves sequence classification (`/classify`) instead of text generation.               |
| `rerank`               | pooling-task    | Serves cross-encoder scores for query/document pairs (`/v1/rerank`).                   |
| `token-classify`       | pooling-task    | Serves per-token classification (`/pooling`) instead of text generation.               |

### Rules

- **At most one adapter token** (`adapters` or `adapters-scale-only`) may be declared — they are mutually exclusive.
- **At most one pooling-task token** may be declared. A profile with one serves that task: validation runs its
  endpoint check instead of the completions, capability and adapter checks, and benchmarking uses its client. A vLLM
  profile with a pooling-task token needs `runner: pooling`, and cannot declare a validation-gate token; the
  `check-profile-names` hook and the `profile_schema` check enforce both.
  Every other token is a free, additive choice.
- Tokens are normalized on load: leading/trailing whitespace is stripped, they are lowercased, and underscores are
  converted to hyphens (so `tool_calling` becomes `tool-calling`). Duplicates are removed while preserving order.
- `features` is a published cross-repo interface: unknown tokens are **warned about, not rejected**, so new tokens can
  roll out without breaking already-deployed images. aim-build is the only validator of this field.
- A capability the profile does not declare is reported by validation as **explicitly unvalidated** (rendered `UNVAL`
  by `aim-runtime validate`), which is visually distinct from a pass and excluded from the pass/fail verdict.

> **Deprecated:** the old `metadata.capabilities` block (`tool_calling` / `structured_outputs` / `reasoning` booleans)
> is still accepted for one release. On load it is translated into the equivalent feature tokens with a warning; migrate
> profiles to `metadata.features` and drop the block.
