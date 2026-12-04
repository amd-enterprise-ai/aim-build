<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AIMs Catalog

The AIM catalog includes ready-to-deploy inference microservices for popular open-weight models, from lightweight instruction-tuned models to large mixture-of-experts systems. The catalog is constantly expanded to add new models and hardware-optimized profiles. To deploy models currently not available in the catalog but available through Hugging Face and supported by vLLM, utilize the AIM base container together with a custom profile ([see here](../custom_profiles.md)).

The catalog also holds models for other tasks, such as biomolecular structure prediction, medical image segmentation and text-to-video generation. Each of these gives an API of its own and does not answer the OpenAI chat and completion APIs. The deployment guide of the AIM names its endpoints and payloads.

AIMs are available for AMD Instinct™, Radeon™, and EPYC™. Browse the catalog below to find a container for your model and hardware.

<div style="display: flex; flex-wrap: wrap; gap: 1em; align-items: end; margin-bottom: 1em;">
  <label style="display: flex; flex-direction: column; gap: 0.25em;">
    Search
    <input type="text" id="aim-catalog-search" placeholder="Filter by model, organization, or description..." style="width: 24em; max-width: 100%; padding: 0.5em; box-sizing: border-box;">
  </label>

  <label style="display: flex; flex-direction: column; gap: 0.25em;">
    Organization
    <select id="aim-organization-filter" style="min-width: 16em; padding: 0.5em;">
      <option value="">All organizations</option>
    </select>
  </label>
</div>

<div id="aim-catalog-tabs-marker"></div>

<style>
/* Keep normal table layout so columns stay intact and the theme can scroll
   the table sideways. Only the model name is capped: those strings have no
   spaces, so they would otherwise force the whole table wider than the page. */
#aim-catalog-tabs-marker ~ .sd-tab-set table th:nth-child(1),
#aim-catalog-tabs-marker ~ .sd-tab-set table td:nth-child(1) {
  max-width: 15em;
  overflow-wrap: anywhere;
}
</style>

<script>
document.addEventListener("DOMContentLoaded", function () {
  var search = document.getElementById("aim-catalog-search");
  var organizationFilter = document.getElementById("aim-organization-filter");
  var tabSet = document.getElementById("aim-catalog-tabs-marker").nextElementSibling;

  while (tabSet && !tabSet.classList.contains("sd-tab-set")) {
    tabSet = tabSet.nextElementSibling;
  }

  if (!tabSet) {
    return;
  }

  var radios = Array.from(tabSet.children).filter(function (element) {
    return element.matches('input[type="radio"]');
  });
  var contents = Array.from(tabSet.children).filter(function (element) {
    return element.classList.contains("sd-tab-content");
  });

  function activeTable() {
    var index = radios.findIndex(function (radio) {
      return radio.checked;
    });
    return contents[index] ? contents[index].querySelector("table") : null;
  }

  function filterRows() {
    var table = activeTable();
    if (!table) {
      return;
    }

    var query = search.value.trim().toLowerCase();
    table.querySelectorAll("tbody tr").forEach(function (row) {
      var organization = row.cells[1].textContent.trim();
      var matchesSearch = !query || row.textContent.toLowerCase().includes(query);
      var matchesOrganization = !organizationFilter.value || organization === organizationFilter.value;
      row.style.display = matchesSearch && matchesOrganization ? "" : "none";
    });
  }

  function populateOrganizations() {
    var table = activeTable();
    var organizations = new Set();

    if (table) {
      table.querySelectorAll("tbody tr").forEach(function (row) {
        organizations.add(row.cells[1].textContent.trim());
      });
    }

    organizationFilter.replaceChildren(new Option("All organizations", ""));
    Array.from(organizations)
      .sort(function (left, right) {
        return left.localeCompare(right);
      })
      .forEach(function (organization) {
        organizationFilter.add(new Option(organization, organization));
      });

    filterRows();
  }

  search.addEventListener("input", filterRows);
  organizationFilter.addEventListener("change", filterRows);
  radios.forEach(function (radio) {
    radio.addEventListener("change", populateOrganizations);
  });

  populateOrganizations();
});
</script>

::::{tab-set}


:::{tab-item} Instinct

| Model | Organization | Description | Resources |
|-------|--------------|-------------|-----------|
| [CohereLabs/command-a-reasoning-08-2025](https://hub.docker.com/r/amdenterpriseai/aim-coherelabs-command-a-reasoning-08-2025/tags) (stable) | Cohere Labs | 111B parameter language model with configurable reasoning and tool use capabilities. | [Spec](../docs-aim/instinct/CohereLabs/command-a-reasoning-08-2025/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/CohereLabs/command-a-reasoning-08-2025/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-R1](https://hub.docker.com/r/amdenterpriseai/aim-deepseek-ai-deepseek-r1/tags) (stable) | DeepSeek | 671B parameter MoE reasoning model with 37B active parameters. | [Spec](../docs-aim/instinct/deepseek-ai/DeepSeek-R1/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/deepseek-ai/DeepSeek-R1/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-R1-0528](https://hub.docker.com/r/amdenterpriseai/aim-deepseek-ai-deepseek-r1-0528/tags) (stable) | DeepSeek | 671B parameter MoE reasoning model with 37B active parameters, updated version of DeepSeek-R1. | [Spec](../docs-aim/instinct/deepseek-ai/DeepSeek-R1-0528/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/deepseek-ai/DeepSeek-R1-0528/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-V3.1](https://hub.docker.com/r/amdenterpriseai/aim-deepseek-ai-deepseek-v3-1/tags) (stable) | DeepSeek | 671B parameter MoE model with 37B active parameters supporting thinking and non-thinking modes. | [Spec](../docs-aim/instinct/deepseek-ai/DeepSeek-V3.1/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/deepseek-ai/DeepSeek-V3.1/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-V3.1-Terminus](https://hub.docker.com/r/amdenterpriseai/aim-deepseek-ai-deepseek-v3-1-terminus/tags) (stable) | DeepSeek | 671B parameter MoE model with 37B active parameters, refined for language consistency and agent tasks. | [Spec](../docs-aim/instinct/deepseek-ai/DeepSeek-V3.1-Terminus/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/deepseek-ai/DeepSeek-V3.1-Terminus/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-V4-Flash-0731](https://hub.docker.com/r/amdenterpriseai/aim-deepseek-ai-deepseek-v4-flash-0731/tags) (stable) | DeepSeek | 284B MoE (13B active) with 1M context, reasoning and tool use, and a fused DSpark draft for speculative decoding. | [Spec](../docs-aim/instinct/deepseek-ai/DeepSeek-V4-Flash-0731/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/deepseek-ai/DeepSeek-V4-Flash-0731/DEPLOYMENT.md) |
| [google/gemma-3-1b-it](https://hub.docker.com/r/amdenterpriseai/aim-google-gemma-3-1b-it/tags) (stable) | Google | Gemma 3 1B IT is a lightweight instruction-tuned model supporting text generation with a 32K context window. | [Spec](../docs-aim/instinct/google/gemma-3-1b-it/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google/gemma-3-1b-it/DEPLOYMENT.md) |
| [google/gemma-3-27b-it](https://hub.docker.com/r/amdenterpriseai/aim-google-gemma-3-27b-it/tags) (stable) | Google | Gemma 3 27B IT is a multimodal instruction-tuned model supporting text and image input with a 128K context window. | [Spec](../docs-aim/instinct/google/gemma-3-27b-it/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google/gemma-3-27b-it/DEPLOYMENT.md) |
| [google/gemma-4-12B-it](https://hub.docker.com/r/amdenterpriseai/aim-google-gemma-4-12b-it/tags) (stable) | Google | Gemma 4 12B IT is an encoder-free multimodal instruction-tuned model with text, image, audio and video input, 256K context, from a w4a16 QAT checkpoint. | [Spec](../docs-aim/instinct/google/gemma-4-12B-it/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google/gemma-4-12B-it/DEPLOYMENT.md) |
| [google/gemma-4-26B-A4B-it](https://hub.docker.com/r/amdenterpriseai/aim-google-gemma-4-26b-a4b-it/tags) (stable) | Google | Gemma 4 26B A4B IT is a sparse mixture-of-experts, multimodal instruction-tuned model with text and image input and 256K native context. | [Spec](../docs-aim/instinct/google/gemma-4-26B-A4B-it/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google/gemma-4-26B-A4B-it/DEPLOYMENT.md) |
| [google/gemma-4-31B-it](https://hub.docker.com/r/amdenterpriseai/aim-google-gemma-4-31b-it/tags) (preview) | Google | Gemma 4 31B IT is a multimodal instruction-tuned model with text and image input, 256K native context, and Gemma 4 reasoning + tool-call parsers. | [Spec](../docs-aim/instinct/google/gemma-4-31B-it/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google/gemma-4-31B-it/DEPLOYMENT.md) |
| [google/medgemma-27b-it](https://hub.docker.com/r/amdenterpriseai/aim-google-medgemma-27b-it/tags) (stable) | Google | Gemma 3-based 27B multimodal model fine-tuned for medical text and image tasks (X-ray, dermatology, ophthalmology, pathology, radiology reports). | [Spec](../docs-aim/instinct/google/medgemma-27b-it/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google/medgemma-27b-it/DEPLOYMENT.md) |
| [meta-llama/Llama-3.1-405B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-meta-llama-llama-3-1-405b-instruct/tags) (stable) | Meta | Multilingual 405B parameter instruction-tuned language model for dialogue use cases. | [Spec](../docs-aim/instinct/meta-llama/Llama-3.1-405B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/meta-llama/Llama-3.1-405B-Instruct/DEPLOYMENT.md) |
| [meta-llama/Llama-3.1-8B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-meta-llama-llama-3-1-8b-instruct/tags) (stable) | Meta | Multilingual 8B parameter instruction-tuned language model for dialogue use cases. | [Spec](../docs-aim/instinct/meta-llama/Llama-3.1-8B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/meta-llama/Llama-3.1-8B-Instruct/DEPLOYMENT.md) |
| [meta-llama/Llama-3.2-1B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-meta-llama-llama-3-2-1b-instruct/tags) (stable) | Meta | Multilingual 1B parameter instruction-tuned language model for dialogue and on-device use cases. | [Spec](../docs-aim/instinct/meta-llama/Llama-3.2-1B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/meta-llama/Llama-3.2-1B-Instruct/DEPLOYMENT.md) |
| [meta-llama/Llama-3.2-3B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-meta-llama-llama-3-2-3b-instruct/tags) (stable) | Meta | Multilingual 3B parameter instruction-tuned language model for dialogue and on-device use cases. | [Spec](../docs-aim/instinct/meta-llama/Llama-3.2-3B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/meta-llama/Llama-3.2-3B-Instruct/DEPLOYMENT.md) |
| [meta-llama/Llama-3.3-70B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-meta-llama-llama-3-3-70b-instruct/tags) (stable) | Meta | Multilingual 70B parameter instruction-tuned language model for dialogue use cases. | [Spec](../docs-aim/instinct/meta-llama/Llama-3.3-70B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/meta-llama/Llama-3.3-70B-Instruct/DEPLOYMENT.md) |
| [MiniMaxAI/MiniMax-M2.5](https://hub.docker.com/r/amdenterpriseai/aim-minimaxai-minimax-m2-5/tags) (stable) | MiniMax | 228B parameter mixture-of-experts language model with reasoning, tool calling, and coding capabilities. | [Spec](../docs-aim/instinct/MiniMaxAI/MiniMax-M2.5/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/MiniMaxAI/MiniMax-M2.5/DEPLOYMENT.md) |
| [MiniMaxAI/MiniMax-M3](https://hub.docker.com/r/amdenterpriseai/aim-minimaxai-minimax-m3/tags) (stable) | MiniMax | Native multimodal MoE model with 428B parameters, 23B active parameters, a 1M-token context window, reasoning, tool use, and coding capabilities. | [Spec](../docs-aim/instinct/MiniMaxAI/MiniMax-M3/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/MiniMaxAI/MiniMax-M3/DEPLOYMENT.md) |
| [mistralai/Ministral-3-14B-Instruct-2512](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-ministral-3-14b-instruct-2512/tags) (stable) | Mistral AI | 14B parameter instruction-tuned language model with vision and function calling capabilities. | [Spec](../docs-aim/instinct/mistralai/Ministral-3-14B-Instruct-2512/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Ministral-3-14B-Instruct-2512/DEPLOYMENT.md) |
| [mistralai/Ministral-3-14B-Reasoning-2512](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-ministral-3-14b-reasoning-2512/tags) (stable) | Mistral AI | 14B parameter instruction-tuned language model with vision and function calling capabilities. | [Spec](../docs-aim/instinct/mistralai/Ministral-3-14B-Reasoning-2512/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Ministral-3-14B-Reasoning-2512/DEPLOYMENT.md) |
| [mistralai/Mistral-Large-3-675B-Instruct-2512](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-mistral-large-3-675b-instruct-2512/tags) (stable) | Mistral AI | 675B parameter granular MoE multimodal model with 41B active parameters and vision capabilities. | [Spec](../docs-aim/instinct/mistralai/Mistral-Large-3-675B-Instruct-2512/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Mistral-Large-3-675B-Instruct-2512/DEPLOYMENT.md) |
| [mistralai/Mistral-Small-24B-Instruct-2501](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-mistral-small-24b-instruct-2501/tags) (stable) | Mistral AI | 24B parameter instruction-tuned language model (Mistral Small 3) with native function calling. Text-only. | [Spec](../docs-aim/instinct/mistralai/Mistral-Small-24B-Instruct-2501/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Mistral-Small-24B-Instruct-2501/DEPLOYMENT.md) |
| [mistralai/Mistral-Small-3.2-24B-Instruct-2506](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-mistral-small-3-2-24b-instruct-2506/tags) (stable) | Mistral AI | 24B parameter instruction-tuned language model with vision and function calling capabilities. | [Spec](../docs-aim/instinct/mistralai/Mistral-Small-3.2-24B-Instruct-2506/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Mistral-Small-3.2-24B-Instruct-2506/DEPLOYMENT.md) |
| [mistralai/Mixtral-8x22B-Instruct-v0.1](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-mixtral-8x22b-instruct-v0-1/tags) (stable) | Mistral AI | Sparse MoE language model with 141B total parameters across 8 experts and function calling support. | [Spec](../docs-aim/instinct/mistralai/Mixtral-8x22B-Instruct-v0.1/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Mixtral-8x22B-Instruct-v0.1/DEPLOYMENT.md) |
| [mistralai/Mixtral-8x7B-Instruct-v0.1](https://hub.docker.com/r/amdenterpriseai/aim-mistralai-mixtral-8x7b-instruct-v0-1/tags) (stable) | Mistral AI | Sparse MoE language model with 47B total parameters across 8 experts. | [Spec](../docs-aim/instinct/mistralai/Mixtral-8x7B-Instruct-v0.1/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mistralai/Mixtral-8x7B-Instruct-v0.1/DEPLOYMENT.md) |
| [moonshotai/Kimi-K3](https://hub.docker.com/r/amdenterpriseai/aim-moonshotai-kimi-k3/tags) (stable) | Moonshot AI | 2.8T-parameter native multimodal MoE with Kimi Delta Attention, a 1M-token context window, and MXFP4 weights. | [Spec](../docs-aim/instinct/moonshotai/Kimi-K3/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/moonshotai/Kimi-K3/DEPLOYMENT.md) |
| [openai/gpt-oss-120b](https://hub.docker.com/r/amdenterpriseai/aim-openai-gpt-oss-120b/tags) (stable) | OpenAI | Open-weight 117B parameter MoE model with 5.1B active parameters and configurable reasoning. | [Spec](../docs-aim/instinct/openai/gpt-oss-120b/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/openai/gpt-oss-120b/DEPLOYMENT.md) |
| [openai/gpt-oss-20b](https://hub.docker.com/r/amdenterpriseai/aim-openai-gpt-oss-20b/tags) (stable) | OpenAI | Open-weight 21B parameter MoE model with 3.6B active parameters for lower-latency use cases. | [Spec](../docs-aim/instinct/openai/gpt-oss-20b/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/openai/gpt-oss-20b/DEPLOYMENT.md) |
| [Qwen/Qwen3-235B-A22B](https://hub.docker.com/r/amdenterpriseai/aim-qwen-qwen3-235b-a22b/tags) (stable) | Qwen | 235B parameter MoE language model with 22B active parameters and dual thinking modes. | [Spec](../docs-aim/instinct/Qwen/Qwen3-235B-A22B/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Qwen/Qwen3-235B-A22B/DEPLOYMENT.md) |
| [Qwen/Qwen3-32B](https://hub.docker.com/r/amdenterpriseai/aim-qwen-qwen3-32b/tags) (stable) | Qwen | 32.8B parameter dense language model with dual thinking modes and multilingual support. | [Spec](../docs-aim/instinct/Qwen/Qwen3-32B/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Qwen/Qwen3-32B/DEPLOYMENT.md) |
| [Qwen/Qwen3-Coder-Next](https://hub.docker.com/r/amdenterpriseai/aim-qwen-qwen3-coder-next/tags) (stable) | Qwen | 80B parameter MoE coding agent model with 3B active parameters and hybrid attention architecture. | [Spec](../docs-aim/instinct/Qwen/Qwen3-Coder-Next/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Qwen/Qwen3-Coder-Next/DEPLOYMENT.md) |
| [Qwen/Qwen3-VL-235B-A22B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-qwen-qwen3-vl-235b-a22b-instruct/tags) (stable) | Qwen | 236B parameter MoE vision-language model with 22B active parameters and multimodal capabilities. | [Spec](../docs-aim/instinct/Qwen/Qwen3-VL-235B-A22B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Qwen/Qwen3-VL-235B-A22B-Instruct/DEPLOYMENT.md) |
| [Qwen/Qwen3-VL-235B-A22B-Thinking](https://hub.docker.com/r/amdenterpriseai/aim-qwen-qwen3-vl-235b-a22b-thinking/tags) (stable) | Qwen | 236B parameter MoE vision-language model with reasoning-enhanced thinking capabilities. | [Spec](../docs-aim/instinct/Qwen/Qwen3-VL-235B-A22B-Thinking/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Qwen/Qwen3-VL-235B-A22B-Thinking/DEPLOYMENT.md) |
| [Qwen/Qwen3.8-27B](https://hub.docker.com/r/amdenterpriseai/aim-qwen-qwen3-8-27b/tags) (stable) | Qwen | 27B parameter dense vision-language model with hybrid Gated DeltaNet attention and flexible thinking control. | [Spec](../docs-aim/instinct/Qwen/Qwen3.8-27B/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Qwen/Qwen3.8-27B/DEPLOYMENT.md) |
| [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-wan-ai-wan2-2-t2v-a14b-diffusers/tags) (stable) | Wan-AI | Wan2.2 T2V-A14B text-to-video diffusion model (Diffusers format), served via vLLM-Omni. | [Spec](../docs-aim/instinct/Wan-AI/Wan2.2-T2V-A14B-Diffusers/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/Wan-AI/Wan2.2-T2V-A14B-Diffusers/DEPLOYMENT.md) |
| [zai-org/GLM-4.7](https://hub.docker.com/r/amdenterpriseai/aim-zai-org-glm-4-7/tags) (stable) | Z.ai | GLM-4.7 is a large language model with multi-turn conversation, tool use, and reasoning capabilities. | [Spec](../docs-aim/instinct/zai-org/GLM-4.7/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/zai-org/GLM-4.7/DEPLOYMENT.md) |
| [zai-org/GLM-5.2](https://hub.docker.com/r/amdenterpriseai/aim-zai-org-glm-5-2/tags) (stable) | Z.ai | GLM-5.2 is a large Mixture-of-Experts language model with multi-turn conversation, tool use, and reasoning capabilities. | [Spec](../docs-aim/instinct/zai-org/GLM-5.2/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/zai-org/GLM-5.2/DEPLOYMENT.md) |
| [zai-org/GLM-5.3-Flash](https://hub.docker.com/r/amdenterpriseai/aim-zai-org-glm-5-3-flash/tags) (stable) | Z.ai | GLM-5.3-Flash MoE language model with hybrid sparse/linear attention. | [Spec](../docs-aim/instinct/zai-org/GLM-5.3-Flash/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/zai-org/GLM-5.3-Flash/DEPLOYMENT.md) |
| [biohub/esmc-300m](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-biohub-esmc-300m/tags) (preview) | biohub | Biohub ESMC 300M protein language model serving per-sequence embeddings. | [Spec](../docs-aim/instinct/biohub/esmc-300m/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/biohub/esmc-300m/DEPLOYMENT.md) |
| [bioptimus/h-optimus-0](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-bioptimus-h-optimus-0/tags) (preview) | bioptimus | Bioptimus H-optimus-0 pathology foundation model (ViT, 1536-dim embeddings). | [Spec](../docs-aim/instinct/bioptimus/h-optimus-0/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/bioptimus/h-optimus-0/DEPLOYMENT.md) |
| [cytokineking/freebindcraft](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-cytokineking-freebindcraft/tags) (preview) | cytokineking | FreeBindCraft protein binder design (no-PyRosetta mode) on AMD Instinct GPUs. | [Spec](../docs-aim/instinct/cytokineking/freebindcraft/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/cytokineking/freebindcraft/DEPLOYMENT.md) |
| [dauparas/proteinmpnn](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-dauparas-proteinmpnn/tags) (preview) | dauparas | Protein sequence design model. | [Spec](../docs-aim/instinct/dauparas/proteinmpnn/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/dauparas/proteinmpnn/DEPLOYMENT.md) |
| [ecmwf/aifs-ens-2.0](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0/tags) (stable) | ecmwf | ECMWF AIFS ENS 2.0: global medium-range ensemble weather forecaster served over HTTP. | [Spec](../docs-aim/instinct/ecmwf/aifs-ens-2.0/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/ecmwf/aifs-ens-2.0/DEPLOYMENT.md) |
| [ecmwf/aifs-single-2.0](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-single-2-0/tags) (stable) | ecmwf | ECMWF AIFS Single 2.0: global medium-range weather forecaster served over HTTP. | [Spec](../docs-aim/instinct/ecmwf/aifs-single-2.0/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/ecmwf/aifs-single-2.0/DEPLOYMENT.md) |
| [facebookresearch/dinov2-vitl14-embedding](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-facebookresearch-dinov2-vitl14-embedding/tags) (preview) | facebookresearch | Served DINOv2 ViT-L/14 image embedding AIM. | [Spec](../docs-aim/instinct/facebookresearch/dinov2-vitl14-embedding/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/facebookresearch/dinov2-vitl14-embedding/DEPLOYMENT.md) |
| [google-deepmind/gencast-0p25deg-operational](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational/tags) (stable) | google-deepmind | Google DeepMind GenCast 0.25° Operational: probabilistic global weather forecaster served over HTTP. | [Spec](../docs-aim/instinct/google-deepmind/gencast-0p25deg-operational/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/google-deepmind/gencast-0p25deg-operational/DEPLOYMENT.md) |
| [gromacs/gromacs](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-gromacs-gromacs/tags) (preview) | gromacs | GROMACS molecular dynamics simulation via long-running job container. | [Spec](../docs-aim/instinct/gromacs/gromacs/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/gromacs/gromacs/DEPLOYMENT.md) |
| [ibm-research/gp-molformer-uniq](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-gp-molformer-model-ibm-research-gp-molformer-uniq/tags) (stable) | ibm-research | IBM GP-MoLFormer-Uniq: generative molecular language model sampling SMILES, served over HTTP. | [Spec](../docs-aim/instinct/ibm-research/gp-molformer-uniq/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/ibm-research/gp-molformer-uniq/DEPLOYMENT.md) |
| [meta-models/Muse-Glimmer-30B](https://hub.docker.com/r/amdenterpriseai/aim-meta-models-muse-glimmer-30b/tags) (stable) | meta-models | 30 billion parameter dense vision-language model for local agentic work, with sliding-window attention on 39 of 52 layers and a 128K context window. | [Spec](../docs-aim/instinct/meta-models/Muse-Glimmer-30B/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/meta-models/Muse-Glimmer-30B/DEPLOYMENT.md) |
| [microsoft/aurora-v1-0p25deg-pretrained-large](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large/tags) (stable) | microsoft | Aurora 0.25deg full-size pretrained: autoregressive global weather forecaster served over HTTP. | [Spec](../docs-aim/instinct/microsoft/aurora-v1-0p25deg-pretrained-large/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/microsoft/aurora-v1-0p25deg-pretrained-large/DEPLOYMENT.md) |
| [microsoft/mattergen](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen/tags) (stable) | microsoft | Microsoft MatterGen: samples inorganic crystal structures, unconditionally or with target properties, served over HTTP. | [Spec](../docs-aim/instinct/microsoft/mattergen/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/microsoft/mattergen/DEPLOYMENT.md) |
| [microsoft/mattersim](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim/tags) (stable) | microsoft | Microsoft MatterSim: energies, forces, stresses and relaxations of crystal structures, served over HTTP. | [Spec](../docs-aim/instinct/microsoft/mattersim/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/microsoft/mattersim/DEPLOYMENT.md) |
| [mit/boltz2](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-mit-boltz2/tags) (preview) | mit | Biomolecular structure prediction model. | [Spec](../docs-aim/instinct/mit/boltz2/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/mit/boltz2/DEPLOYMENT.md) |
| [molecularai/reinvent4](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-molecularai-reinvent4/tags) (preview) | molecularai | Molecular drug design tool running on AMD Instinct GPUs. | [Spec](../docs-aim/instinct/molecularai/reinvent4/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/molecularai/reinvent4/DEPLOYMENT.md) |
| [monai/spleen_deepedit_annotation](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-monai-spleen-deepedit-annotation/tags) (stable) | monai | Spleen DeepEdit interactive 3D CT segmentation. | [Spec](../docs-aim/instinct/monai/spleen_deepedit_annotation/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/monai/spleen_deepedit_annotation/DEPLOYMENT.md) |
| [monai/swinunetr](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-monai-swinunetr/tags) (stable) | monai | Multi-organ abdominal CT segmentation model. | [Spec](../docs-aim/instinct/monai/swinunetr/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/monai/swinunetr/DEPLOYMENT.md) |
| [monai/vista3d](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-monai-vista3d/tags) (stable) | monai | 3D promptable CT segmentation foundation model: automatic 117-class, class-prompt, or point-prompt modes. | [Spec](../docs-aim/instinct/monai/vista3d/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/monai/vista3d/DEPLOYMENT.md) |
| [monai/wholeBody_ct_segmentation](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-monai-wholebody-ct-segmentation/tags) (preview) | monai | 104-class whole-body CT segmentation. | [Spec](../docs-aim/instinct/monai/wholeBody_ct_segmentation/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/monai/wholeBody_ct_segmentation/DEPLOYMENT.md) |
| [monai/wholeBrainSeg_Large_UNEST_segmentation](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-monai-wholebrainseg-large-unest-segmentation/tags) (stable) | monai | 133-class whole-brain T1w MRI parcellation. | [Spec](../docs-aim/instinct/monai/wholeBrainSeg_Large_UNEST_segmentation/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/monai/wholeBrainSeg_Large_UNEST_segmentation/DEPLOYMENT.md) |
| [nvidia/corrdiff](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-corrdiff-model-nvidia-corrdiff/tags) (stable) | nvidia | CorrDiff generative-downscaling diffusion weather model (earth2studio). | [Spec](../docs-aim/instinct/nvidia/corrdiff/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/nvidia/corrdiff/DEPLOYMENT.md) |
| [nvidia/stormcast](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast/tags) (stable) | nvidia | StormCast regional convection-allowing diffusion weather model (earth2studio). | [Spec](../docs-aim/instinct/nvidia/stormcast/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/nvidia/stormcast/DEPLOYMENT.md) |
| [openfold/openfold3](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-openfold-openfold3/tags) (stable) | openfold | Biomolecular structure prediction model. | [Spec](../docs-aim/instinct/openfold/openfold3/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/openfold/openfold3/DEPLOYMENT.md) |
| [ornl/orbit2](https://hub.docker.com/r/amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2/tags) (stable) | ornl | ORBIT-2 deterministic global climate-downscaling vision transformer. | [Spec](../docs-aim/instinct/ornl/orbit2/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/ornl/orbit2/DEPLOYMENT.md) |
| [rssrwn/semlaflow](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-rssrwn-semlaflow/tags) (preview) | rssrwn | Small-molecule generation model using equivariant flow matching (SMILES and 3D mol-block output), served as a custom AIM image. | [Spec](../docs-aim/instinct/rssrwn/semlaflow/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/rssrwn/semlaflow/DEPLOYMENT.md) |
| [westlake-repl/saprot-650m-af2](https://hub.docker.com/r/amdenterpriseai/aim-instinct-model-westlake-repl-saprot-650m-af2/tags) (preview) | westlake-repl | Westlake University SaProt 650M AF2 structure-aware protein language model serving per-sequence embeddings. | [Spec](../docs-aim/instinct/westlake-repl/saprot-650m-af2/README.md#model-specific-aim) [Deploy](../docs-aim/instinct/westlake-repl/saprot-650m-af2/DEPLOYMENT.md) |

:::


:::{tab-item} EPYC

| Model | Organization | Description | Resources |
|-------|--------------|-------------|-----------|
| [deepseek-ai/DeepSeek-R1-Distill-Llama-8B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-deepseek-ai-deepseek-r1-distill-llama-8b/tags) (preview) | DeepSeek | 8B parameter distilled reasoning model based on Llama-3.1, optimized for CPU inference on AMD EPYC. | [Spec](../docs-aim/epyc/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-14B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-deepseek-ai-deepseek-r1-distill-qwen-14b/tags) (preview) | DeepSeek | 14B parameter distilled reasoning model based on Qwen-2.5, optimized for CPU inference on AMD EPYC. | [Spec](../docs-aim/epyc/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B/DEPLOYMENT.md) |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-deepseek-ai-deepseek-r1-distill-qwen-7b/tags) (stable) | DeepSeek | 7B parameter distilled reasoning model based on Qwen-2.5, optimized for CPU inference on AMD EPYC. | [Spec](../docs-aim/epyc/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/DEPLOYMENT.md) |
| [google/gemma-3-12b-it](https://hub.docker.com/r/amdenterpriseai/aim-epyc-google-gemma-3-12b-it/tags) (stable) | Google | Gemma 3 12B Instruct multimodal model from Google DeepMind. | [Spec](../docs-aim/epyc/google/gemma-3-12b-it/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/google/gemma-3-12b-it/DEPLOYMENT.md) |
| [google/gemma-3-1b-it](https://hub.docker.com/r/amdenterpriseai/aim-epyc-google-gemma-3-1b-it/tags) (stable) | Google | Gemma 3 1B Instruct multimodal model from Google DeepMind. | [Spec](../docs-aim/epyc/google/gemma-3-1b-it/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/google/gemma-3-1b-it/DEPLOYMENT.md) |
| [google/gemma-3-4b-it](https://hub.docker.com/r/amdenterpriseai/aim-epyc-google-gemma-3-4b-it/tags) (stable) | Google | Gemma 3 4B Instruct multimodal model from Google DeepMind. | [Spec](../docs-aim/epyc/google/gemma-3-4b-it/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/google/gemma-3-4b-it/DEPLOYMENT.md) |
| [google/gemma-4-E4B-it](https://hub.docker.com/r/amdenterpriseai/aim-epyc-google-gemma-4-e4b-it/tags) (preview) | Google | Gemma 4 E4B is Google's efficient instruction-tuned model with a ~4B effective-parameter MatFormer architecture for low-latency on-device and CPU inference. | [Spec](../docs-aim/epyc/google/gemma-4-E4B-it/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/google/gemma-4-E4B-it/DEPLOYMENT.md) |
| [meta-llama/Llama-3.1-8B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-meta-llama-llama-3-1-8b-instruct/tags) (preview) | Meta | Multilingual 8B parameter instruction-tuned language model for dialogue use cases. | [Spec](../docs-aim/epyc/meta-llama/Llama-3.1-8B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/meta-llama/Llama-3.1-8B-Instruct/DEPLOYMENT.md) |
| [meta-llama/Llama-3.2-1B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-meta-llama-llama-3-2-1b-instruct/tags) (stable) | Meta | Multilingual 1B parameter instruction-tuned language model for dialogue and on-device use cases. | [Spec](../docs-aim/epyc/meta-llama/Llama-3.2-1B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/meta-llama/Llama-3.2-1B-Instruct/DEPLOYMENT.md) |
| [meta-llama/Llama-3.2-3B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-meta-llama-llama-3-2-3b-instruct/tags) (stable) | Meta | Multilingual 3B parameter instruction-tuned language model for dialogue and on-device use cases. | [Spec](../docs-aim/epyc/meta-llama/Llama-3.2-3B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/meta-llama/Llama-3.2-3B-Instruct/DEPLOYMENT.md) |
| [Qwen/Qwen2.5-Coder-14B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen2-5-coder-14b-instruct/tags) (preview) | Qwen | Qwen 2.5 Coder 14B Instruct model optimized for EPYC. | [Spec](../docs-aim/epyc/Qwen/Qwen2.5-Coder-14B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen2.5-Coder-14B-Instruct/DEPLOYMENT.md) |
| [Qwen/Qwen2.5-Coder-7B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen2-5-coder-7b-instruct/tags) (stable) | Qwen | 7B parameter coding and instruction-following model optimized for CPU inference on AMD EPYC. | [Spec](../docs-aim/epyc/Qwen/Qwen2.5-Coder-7B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen2.5-Coder-7B-Instruct/DEPLOYMENT.md) |
| [Qwen/Qwen2.5-VL-7B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen2-5-vl-7b-instruct/tags) (preview) | Qwen | 7B parameter vision-language model optimized for CPU inference on AMD EPYC. | [Spec](../docs-aim/epyc/Qwen/Qwen2.5-VL-7B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen2.5-VL-7B-Instruct/DEPLOYMENT.md) |
| [Qwen/Qwen3-0.6B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-0-6b/tags) (stable) | Qwen | Reasoning-enhanced 0.6B parameter LLM with thinking/non-thinking mode switching, excelling in math, coding, and multi-turn conversations. | [Spec](../docs-aim/epyc/Qwen/Qwen3-0.6B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3-0.6B/DEPLOYMENT.md) |
| [Qwen/Qwen3-1.7B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-1-7b/tags) (stable) | Qwen | Reasoning-enhanced 1.7B parameter LLM with thinking/non-thinking mode switching, excelling in math, coding, and multi-turn conversations. | [Spec](../docs-aim/epyc/Qwen/Qwen3-1.7B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3-1.7B/DEPLOYMENT.md) |
| [Qwen/Qwen3-30B-A3B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-30b-a3b/tags) (preview) | Qwen | Mixture-of-experts 30B (3B active) LLM with thinking/non-thinking mode switching, advanced reasoning, agent capabilities, and 100+ language support. | [Spec](../docs-aim/epyc/Qwen/Qwen3-30B-A3B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3-30B-A3B/DEPLOYMENT.md) |
| [Qwen/Qwen3-4B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-4b/tags) (stable) | Qwen | Reasoning-enhanced 4B parameter LLM with thinking/non-thinking mode switching, excelling in math, coding, and multi-turn conversations. | [Spec](../docs-aim/epyc/Qwen/Qwen3-4B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3-4B/DEPLOYMENT.md) |
| [Qwen/Qwen3-8B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-8b/tags) (stable) | Qwen | Reasoning-enhanced 8B parameter LLM with thinking/non-thinking mode switching, excelling in math, coding, and multi-turn conversations. | [Spec](../docs-aim/epyc/Qwen/Qwen3-8B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3-8B/DEPLOYMENT.md) |
| [Qwen/Qwen3.5-4B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-5-4b/tags) (stable) | Qwen | Qwen3.5-4B is a 4B parameter LLM with thinking/non-thinking dual-mode reasoning, strong math and coding ability, and multilingual support. | [Spec](../docs-aim/epyc/Qwen/Qwen3.5-4B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3.5-4B/DEPLOYMENT.md) |
| [Qwen/Qwen3.5-9B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-5-9b/tags) (stable) | Qwen | Qwen3.5-9B is a 9B parameter LLM with thinking/non-thinking dual-mode reasoning, strong math and coding ability, and multilingual support. | [Spec](../docs-aim/epyc/Qwen/Qwen3.5-9B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3.5-9B/DEPLOYMENT.md) |
| [Qwen/Qwen3.6-35B-A3B](https://hub.docker.com/r/amdenterpriseai/aim-epyc-qwen-qwen3-6-35b-a3b/tags) (stable) | Qwen | Qwen3.6-35B-A3B is a Mixture-of-Experts LLM with 35B total parameters and ~3B active per token, balancing high quality with efficient inference. | [Spec](../docs-aim/epyc/Qwen/Qwen3.6-35B-A3B/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/Qwen/Qwen3.6-35B-A3B/DEPLOYMENT.md) |
| [ibm-granite/granite-3.3-2b-instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-ibm-granite-granite-3-3-2b-instruct/tags) (stable) | ibm-granite | 2B parameter instruction-tuned language model with 128K context length and improved reasoning capabilities. | [Spec](../docs-aim/epyc/ibm-granite/granite-3.3-2b-instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/ibm-granite/granite-3.3-2b-instruct/DEPLOYMENT.md) |
| [ibm-granite/granite-4.1-3b](https://hub.docker.com/r/amdenterpriseai/aim-epyc-ibm-granite-granite-4-1-3b/tags) (stable) | ibm-granite | 3B parameter long-context instruct model with 131K context length and enhanced capabilities for summarization, RAG, and code tasks. | [Spec](../docs-aim/epyc/ibm-granite/granite-4.1-3b/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/ibm-granite/granite-4.1-3b/DEPLOYMENT.md) |
| [ibm-granite/granite-4.1-8b](https://hub.docker.com/r/amdenterpriseai/aim-epyc-ibm-granite-granite-4-1-8b/tags) (stable) | ibm-granite | 8B parameter long-context instruct model with 131K context length and enhanced capabilities for summarization, RAG, and code tasks. | [Spec](../docs-aim/epyc/ibm-granite/granite-4.1-8b/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/ibm-granite/granite-4.1-8b/DEPLOYMENT.md) |
| [microsoft/Phi-3.5-mini-instruct](https://hub.docker.com/r/amdenterpriseai/aim-epyc-microsoft-phi-3-5-mini-instruct/tags) (stable) | microsoft | 3.8B parameter language model optimized for reasoning, math, and code tasks in memory-constrained environments. | [Spec](../docs-aim/epyc/microsoft/Phi-3.5-mini-instruct/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/microsoft/Phi-3.5-mini-instruct/DEPLOYMENT.md) |
| [unsloth/gpt-oss-20b-BF16](https://hub.docker.com/r/amdenterpriseai/aim-epyc-unsloth-gpt-oss-20b-bf16/tags) (stable) | unsloth | gpt-oss-20B is OpenAI's open-weight 20B Mixture-of-Experts model (BF16 conversion by Unsloth) with strong reasoning and tool-use capabilities. | [Spec](../docs-aim/epyc/unsloth/gpt-oss-20b-BF16/README.md#model-specific-aim) [Deploy](../docs-aim/epyc/unsloth/gpt-oss-20b-BF16/DEPLOYMENT.md) |

:::


:::{tab-item} Radeon

| Model | Organization | Description | Resources |
|-------|--------------|-------------|-----------|
| [google/gemma-3n-E4B-it](https://hub.docker.com/r/amdenterpriseai/aim-radeon-google-gemma-3n-e4b-it/tags) (preview) | Google | Gemma 3n E4B IT is a gated multimodal instruction-tuned model supporting text, image, video, and audio inputs. | [Spec](../docs-aim/radeon/google/gemma-3n-E4B-it/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/google/gemma-3n-E4B-it/DEPLOYMENT.md) |
| [meta-llama/Llama-3.1-8B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-radeon-meta-llama-llama-3-1-8b-instruct/tags) (stable) | Meta | Multilingual 8B parameter instruction-tuned language model for dialogue use cases. | [Spec](../docs-aim/radeon/meta-llama/Llama-3.1-8B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/meta-llama/Llama-3.1-8B-Instruct/DEPLOYMENT.md) |
| [openai/whisper-large-v3](https://hub.docker.com/r/amdenterpriseai/aim-radeon-model-openai-whisper-large-v3/tags) (stable) | OpenAI | Whisper Large v3 is a multilingual speech recognition and translation model from OpenAI. | [Spec](../docs-aim/radeon/openai/whisper-large-v3/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/openai/whisper-large-v3/DEPLOYMENT.md) |
| [Qwen/Qwen3-VL-8B-Instruct](https://hub.docker.com/r/amdenterpriseai/aim-radeon-qwen-qwen3-vl-8b-instruct/tags) (stable) | Qwen | 8B parameter vision-language model with advanced multimodal reasoning. | [Spec](../docs-aim/radeon/Qwen/Qwen3-VL-8B-Instruct/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/Qwen/Qwen3-VL-8B-Instruct/DEPLOYMENT.md) |
| [Qwen/Qwen3.5-9B](https://hub.docker.com/r/amdenterpriseai/aim-radeon-qwen-qwen3-5-9b/tags) (stable) | Qwen | 9B parameter hybrid language model with Gated DeltaNet and dual thinking modes. | [Spec](../docs-aim/radeon/Qwen/Qwen3.5-9B/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/Qwen/Qwen3.5-9B/DEPLOYMENT.md) |
| [Qwen/Qwen3.6-35B-A3B](https://hub.docker.com/r/amdenterpriseai/aim-radeon-qwen-qwen3-6-35b-a3b/tags) (stable) | Qwen | Qwen3.6-35B-A3B is a Mixture-of-Experts LLM with 35B total parameters and ~3B active per token, balancing high quality with efficient inference. | [Spec](../docs-aim/radeon/Qwen/Qwen3.6-35B-A3B/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/Qwen/Qwen3.6-35B-A3B/DEPLOYMENT.md) |
| [zai-org/GLM-4.7-Flash](https://hub.docker.com/r/amdenterpriseai/aim-radeon-zai-org-glm-4-7-flash/tags) (preview) | Z.ai | 30B-A3B MoE language model with balanced performance and efficiency for lightweight deployment. | [Spec](../docs-aim/radeon/zai-org/GLM-4.7-Flash/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/zai-org/GLM-4.7-Flash/DEPLOYMENT.md) |
| [openfold/openfold3](https://hub.docker.com/r/amdenterpriseai/aim-radeon-model-openfold-openfold3/tags) (preview) | openfold | Biomolecular structure prediction model. | [Spec](../docs-aim/radeon/openfold/openfold3/README.md#model-specific-aim) [Deploy](../docs-aim/radeon/openfold/openfold3/DEPLOYMENT.md) |

:::


::::
