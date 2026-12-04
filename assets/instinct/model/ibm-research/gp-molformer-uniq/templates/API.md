<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

### 4.2 The generation endpoint

This AIM serves one generation endpoint and two read-only endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Sample molecules as SMILES strings, from scratch or completing a scaffold. |
| `GET` | `/health` | HTTP 200 when the service is ready. Forwards to `/healthz`. |
| `GET` | `/v1/models` | The model this container serves, as `data[0].id`. |

### 4.3 Request body

| Field | Type | Default | Purpose |
|---|---|---|---|
| `num_samples` | integer | `100` | Molecules to sample, from 1 to `GPMOLFORMER_MAX_SAMPLES` (100000). |
| `scaffold` | string | `""` | A SMILES prefix the model completes, for example `"c1cccc"`. Empty samples unconditionally. At most 150 characters, no whitespace, and only characters in the model's vocabulary. |
| `seed` | integer | random | Seeds torch before the first batch. The same seed and `batch_size` give the same molecules on the same device. The seed used is returned. |
| `temperature` | number | `1.0` | Softmax temperature, above 0 and at most 10. Below 1 favours likely tokens. |
| `top_k` | integer | `0` | Sample from the `top_k` most likely tokens only; `0` samples from the full vocabulary, as upstream does. |
| `max_length` | integer | `0` | Tokens per sequence including the start token, from 2 to 202; `0` means 202, the model's context. |
| `batch_size` | integer | `0` | Sequences per generation call, up to `GPMOLFORMER_MAX_BATCH_SIZE` (4000); `0` means `GPMOLFORMER_BATCH_SIZE` (1000). |

### 4.4 Example request

1000 molecules completing a benzene fragment:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"num_samples": 1000, "scaffold": "c1cccc", "seed": 42}'
```

### 4.5 Response

```json
{
  "smiles": ["c1cccc(...)c1", "..."],
  "valid": [true, "..."],
  "stats": {"generated": 1000, "valid": 0, "validity": 0.0, "unique_valid": 0, "uniqueness": 0.0, "scaffold_kept": 1000, "scaffold_kept_fraction": 1.0},
  "num_samples": 1000,
  "scaffold": "c1cccc",
  "seed": 42,
  "temperature": 1.0,
  "top_k": 0,
  "max_length": 202,
  "batch_size": 1000,
  "device": "cuda",
  "optimizations": {"model_revision": "6eca879581e2302b4e1ab07bb02908636bddb4a2", "tokenizer_revision": "361063d0ad524ef77cf39b08469f6be770dc550f", "precision": "fp32", "deterministic_eval": false},
  "timings_s": {"generate": 0.0, "score": 0.0, "molecules_per_s": 0.0}
}
```

| Key | Purpose |
|---|---|
| `smiles` | The sampled strings, in order, including any RDKit cannot parse. |
| `valid` | Per string, whether RDKit parses it. |
| `stats` | Counts over the batch: valid strings, distinct canonical SMILES among them (ignoring stereochemistry), and with a scaffold, how many strings start with it. |
| `timings_s` | Generation and scoring time in seconds, and molecules per second of generation. |

### 4.6 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Success. | — |
| `400` | Invalid request: a field out of range or of the wrong type, or a scaffold with whitespace or characters outside the vocabulary, or as long as `max_length`. | No. Correct the request. |
| `504` | Generation ran longer than `GPMOLFORMER_REQUEST_TIMEOUT_S` (1 hour by default). | With fewer samples per request. |

### 4.7 What to know before you deploy

**The weights are not in the image.** The model and tokenizer, about 190 MB together, are downloaded from Hugging
Face at the first start, pinned by commit, and kept in `$AIM_CACHE_PATH`. Mount a persistent volume there, as
described in section 2. No Hugging Face token is needed. The model class comes from the model repository as remote
code (`trust_remote_code`), read from the same pinned commit.

**Requests run one at a time.** Seeding sets torch's global random generator, so the service generates for one
request at a time; a second request waits for the first.

**Validity is not guaranteed.** Some sampled strings are not valid molecules, more often when completing a scaffold.
Use the `valid` flags to filter them.

**Profiles.** This AIM has one profile, `bentoml-mi300x-fp32-tp1-latency`, of type `optimized`. It is selected
automatically on MI300X.
