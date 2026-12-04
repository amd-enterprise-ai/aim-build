# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""GPMolFormerRunner: loads GP-MoLFormer-Uniq and samples SMILES from it.

Generation follows IBM's ``scripts/unconditional_generation.py`` and
``scripts/conditional_generation.py`` (github.com/IBM/gp-molformer): multinomial
sampling with no top-k cut, up to the 202-token context. A scaffold is a SMILES
prefix: it is tokenized with the start token and without the end token, and the
model completes it.

Request checks and batching are plain Python, so tests run without torch.
"""

import dataclasses
import logging
import threading
import time

import config

logger = logging.getLogger(__name__)


# The range torch.manual_seed accepts; outside it torch raises RuntimeError.
SEED_MIN, SEED_MAX = -(2**63), 2**64 - 1


@dataclasses.dataclass(frozen=True)
class GenerationRequest:
    num_samples: int
    scaffold: str
    seed: int
    temperature: float
    top_k: int | None
    max_length: int
    batch_size: int


def normalize_request(num_samples, scaffold, seed, temperature, top_k, max_length, batch_size):
    """Check a request's fields and fill in defaults. Raises ValueError with a message for the caller."""
    n = int(num_samples)
    if n < 1 or n > config.MAX_SAMPLES:
        raise ValueError("num_samples must be between 1 and %d" % config.MAX_SAMPLES)
    scaffold = (scaffold or "").strip()
    if len(scaffold) > config.MAX_SCAFFOLD_CHARS:
        raise ValueError("scaffold must be at most %d characters" % config.MAX_SCAFFOLD_CHARS)
    if any(c.isspace() for c in scaffold):
        raise ValueError("scaffold must be a SMILES prefix without whitespace")
    t = float(temperature)
    if not 0.0 < t <= 10.0:
        raise ValueError("temperature must be greater than 0 and at most 10")
    k = int(top_k or 0)
    if k < 0:
        raise ValueError("top_k must be 0 (no cut) or positive")
    length = int(max_length or config.MAX_LENGTH)
    if length < 2 or length > config.MAX_LENGTH:
        raise ValueError("max_length must be between 2 and %d tokens" % config.MAX_LENGTH)
    b = int(batch_size or config.BATCH_SIZE)
    if b < 1 or b > config.MAX_BATCH_SIZE:
        raise ValueError("batch_size must be between 1 and %d" % config.MAX_BATCH_SIZE)
    seed = int(seed)
    if not SEED_MIN <= seed <= SEED_MAX:
        raise ValueError("seed must be between %d and %d" % (SEED_MIN, SEED_MAX))
    return GenerationRequest(n, scaffold, seed, t, k or None, length, min(b, n))


def batch_sizes(total, batch):
    """Split ``total`` samples into generate() calls of at most ``batch``."""
    full, rest = divmod(total, batch)
    return [batch] * full + ([rest] if rest else [])


class GPMolFormerRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._device = None
        self.load_s = None

    def ensure_loaded(self):
        """Download (into config.HF_HUB_CACHE) and load the tokenizer and model, once."""
        with self._lock:
            if self._model is not None:
                return
            import torch  # noqa: PLC0415 -- heavy import, kept lazy
            from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

            # Upstream's precision is fp32. TF32 matmuls are off by default in
            # torch; set it explicitly so a CUDA build matches.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            start = time.perf_counter()
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "no GPU visible to torch: map /dev/kfd and /dev/dri into the container "
                    "(and keep ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES pointing at a GPU)"
                )
            self._device = "cuda"
            self._tokenizer = AutoTokenizer.from_pretrained(
                config.TOKENIZER_REPO, revision=config.TOKENIZER_REVISION, cache_dir=config.HF_HUB_CACHE
            )
            model = AutoModelForCausalLM.from_pretrained(
                config.MODEL_REPO,
                revision=config.MODEL_REVISION,
                cache_dir=config.HF_HUB_CACHE,
                trust_remote_code=True,
                deterministic_eval=config.DETERMINISTIC_EVAL,
                torch_dtype=torch.float32,
            )
            self._model = model.to(self._device).eval()
            self.load_s = time.perf_counter() - start
            logger.info("GP-MoLFormer loaded on %s in %.1f s", self._device, self.load_s)

    @property
    def device(self):
        return self._device

    def warm_up(self):
        self.generate(normalize_request(8, "", 0, 1.0, 0, 0, 0))

    def _prompt_ids(self, scaffold):
        """Token ids of ``scaffold`` with the start token and without the end token."""
        ids = self._tokenizer(scaffold, return_tensors="pt")["input_ids"][:, :-1]
        # The tokenizer drops characters its vocabulary lacks instead of mapping
        # them to <unk>, so compare the round trip rather than look for <unk>.
        if self._tokenizer.decode(ids[0], skip_special_tokens=True) != scaffold:
            raise ValueError("scaffold %r holds characters the GP-MoLFormer vocabulary does not know" % scaffold)
        return ids

    def generate(self, req):
        """Sample ``req.num_samples`` SMILES. Returns the strings and timings.

        The seed is applied once before the first batch, so the same seed and
        batch size give the same output on the same device. Requests run one
        at a time, since seeding sets torch's global generator.
        """
        import torch  # noqa: PLC0415

        self.ensure_loaded()
        with self._lock:
            prompt = None
            if req.scaffold:
                prompt = self._prompt_ids(req.scaffold).to(self._device)
                if prompt.shape[1] >= req.max_length:
                    raise ValueError("scaffold is %d tokens; max_length must exceed it" % prompt.shape[1])
            torch.manual_seed(req.seed)
            smiles = []
            start = time.perf_counter()
            with torch.inference_mode():
                for n in batch_sizes(req.num_samples, req.batch_size):
                    out = self._model.generate(
                        prompt,
                        do_sample=True,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        max_length=req.max_length,
                        num_return_sequences=n,
                    )
                    smiles.extend(self._tokenizer.batch_decode(out.cpu(), skip_special_tokens=True))
            if self._device == "cuda":
                torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
        return {"smiles": smiles, "generate_s": gen_s}
