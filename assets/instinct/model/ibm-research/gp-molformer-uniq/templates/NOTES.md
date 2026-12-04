<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

**Model.** GP-MoLFormer-Uniq, a decoder-only chemical language model that writes molecules as SMILES strings. It was
pretrained on the unique molecules of ZINC15 and PubChem. Sampling is random: each request draws new molecules unless
it repeats a seed. The model does not check chemistry; the response flags which strings RDKit can parse.

**Weights.** The model and the MoLFormer-XL tokenizer are [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0),
from [ibm-research/GP-MoLFormer-Uniq](https://huggingface.co/ibm-research/GP-MoLFormer-Uniq) and
[ibm-research/MoLFormer-XL-both-10pct](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct). They are not in
the image; the container downloads them from Hugging Face, pinned by commit, at startup. If you use GP-MoLFormer in
published work, cite Ross, J. et al. (2025),
[GP-MoLFormer: A Foundation Model For Molecular Generation](https://arxiv.org/abs/2405.04912).

Full attribution for the weights and code is in `/workspace/NOTICE.md` inside the image.
