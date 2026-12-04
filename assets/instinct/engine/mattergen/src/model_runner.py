# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""MatterGenRunner: downloads and loads MatterGen checkpoints and samples crystal structures.

Sampling follows upstream's ``mattergen-generate`` (``scripts/generate.py`` and
``CrystalGenerator.generate``): the same element mask, sampling config and
classifier-free guidance, but without writing files or recording
trajectories. A request names one of the nine checkpoints of
``microsoft/mattergen``; each is downloaded on first use, pinned by commit, and
at most ``MAX_LOADED`` stay loaded.

Request checks and batching are plain Python, so tests run without torch.
"""

import collections
import dataclasses
import gc
import hashlib
import logging
import math
import os
import threading
import time

import config

logger = logging.getLogger(__name__)
# BentoML passes on this logger's records but leaves its level at the root's
# WARNING, which would hide the INFO lines saying where each checkpoint came from.
logger.setLevel(config.LOG_LEVEL)

# The override upstream's mattergen-generate adds: never sample an element
# outside the chemical system asked for, or one MatterGen does not support.
ELEMENT_MASK_OVERRIDE = (
    "++lightning_module.diffusion_module.model.element_mask_func="
    "{_target_:'mattergen.denoiser.mask_disallowed_elements',_partial_:True}"
)


@dataclasses.dataclass(frozen=True)
class GenerationRequest:
    checkpoint: str
    num_samples: int
    batch_size: int
    properties: tuple
    guidance: float
    seed: int

    @property
    def properties_dict(self):
        return dict(self.properties)


def _symbols():
    """Element symbol -> atomic number for the elements MatterGen can generate (standard library only)."""
    names = (
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
        "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm "
        "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi"
    ).split()
    return {s: z for z, s in enumerate(names, start=1) if z in config.ALLOWED_ATOMIC_NUMBERS}


ALLOWED_SYMBOLS = _symbols()


def chemical_system(value):
    """Check and normalise a chemical system such as 'Li-O'. Raises ValueError."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("chemical_system must be element symbols joined by '-', for example 'Li-O'")
    elements = [e.strip() for e in value.split("-")]
    unknown = [e for e in elements if e not in ALLOWED_SYMBOLS]
    if unknown:
        raise ValueError("chemical_system has elements MatterGen cannot generate: %s" % ", ".join(unknown))
    if len(set(elements)) != len(elements):
        raise ValueError("chemical_system repeats an element")
    if len(elements) > 8:
        raise ValueError("chemical_system may name at most 8 elements")
    return "-".join(elements)


def normalize_property(name, value):
    kind, _, low, high = config.PROPERTIES[name]
    if kind == "str":
        return chemical_system(value)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("%s must be a number" % name)
    if kind == "int":
        if value != int(value):
            raise ValueError("%s must be an integer" % name)
        value = int(value)
    else:
        value = float(value)
    if not low <= value <= high:
        raise ValueError("%s must be between %s and %s" % (name, low, high))
    return value


def normalize_request(checkpoint, num_samples, batch_size, properties, guidance, seed):
    """Check a request's fields and fill in defaults. Raises ValueError with a message for the caller."""
    checkpoint = checkpoint or config.DEFAULT_CHECKPOINT
    if checkpoint not in config.CHECKPOINTS:
        raise ValueError("checkpoint must be one of %s" % ", ".join(config.CHECKPOINTS))
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise ValueError("num_samples must be an integer")
    if not 1 <= num_samples <= config.MAX_SAMPLES:
        raise ValueError("num_samples must be between 1 and %d" % config.MAX_SAMPLES)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError("batch_size must be an integer")
    b = batch_size or config.BATCH_SIZE
    if not 1 <= b <= config.MAX_BATCH_SIZE:
        raise ValueError("batch_size must be between 1 and %d" % config.MAX_BATCH_SIZE)
    properties = {} if properties is None else properties
    if not isinstance(properties, dict):
        raise ValueError("properties must be an object")
    allowed = config.CHECKPOINTS[checkpoint]
    unknown = sorted(set(properties) - set(allowed))
    if unknown:
        raise ValueError(
            "checkpoint %s conditions on %s, not on %s"
            % (checkpoint, ", ".join(allowed) if allowed else "nothing (it is unconditional)", ", ".join(unknown))
        )
    props = tuple(sorted((k, normalize_property(k, v)) for k, v in properties.items()))
    if guidance is None:
        g = config.DEFAULT_GUIDANCE if props else 0.0
    elif (
        isinstance(guidance, bool)
        or not isinstance(guidance, int | float)
        or not 0.0 <= guidance <= config.MAX_GUIDANCE
    ):
        raise ValueError("guidance must be a number from 0 to %g" % config.MAX_GUIDANCE)
    else:
        g = float(guidance)
    if g and not props:
        raise ValueError("guidance applies only when properties are given")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise ValueError("seed must be an integer from 0 to 2147483647")
    return GenerationRequest(checkpoint, num_samples, min(b, num_samples), props, g, seed)


def batch_sizes(total, batch):
    """Split ``total`` samples into sampling passes of at most ``batch``."""
    full, rest = divmod(total, batch)
    return [batch] * full + ([rest] if rest else [])


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# (path, size, mtime) -> whether the file matched its pinned SHA-256, so a
# checkpoint that is unloaded and loaded again is not hashed again.
_VERIFIED = {}


def _complete(directory):
    return os.path.isfile(os.path.join(directory, "config.yaml")) and os.path.isfile(
        os.path.join(directory, "checkpoints", "last.ckpt")
    )


def local_dir_checkpoint(checkpoint):
    """The checkpoint in the plain-directory layout under AIM_CACHE_PATH, if it is the pinned one; else None."""
    directory = os.path.join(config.LOCAL_REPO_DIR, "checkpoints", checkpoint)
    if not _complete(directory):
        return None
    if config.HF_REVISION != config.PINNED_REVISION:
        logger.warning("%s is not used: its hash is known only for revision %s", directory, config.PINNED_REVISION)
        return None
    ckpt = os.path.join(directory, "checkpoints", "last.ckpt")
    stat = os.stat(ckpt)
    key = (ckpt, stat.st_size, stat.st_mtime_ns)
    if key not in _VERIFIED:
        _VERIFIED[key] = _sha256(ckpt) == config.CHECKPOINT_SHA256[checkpoint]
        if not _VERIFIED[key]:
            logger.warning(
                "%s does not match revision %s; using the Hugging Face cache instead", ckpt, config.HF_REVISION
            )
    return directory if _VERIFIED[key] else None


def checkpoint_files(checkpoint):
    """The repository files one checkpoint needs: its config and its weights."""
    return ["checkpoints/%s/*" % checkpoint, "checkpoints/%s/checkpoints/last.ckpt" % checkpoint]


def hub_checkpoint(checkpoint):
    """The checkpoint in the Hugging Face cache at HF_REVISION, found without a network call; else None.

    Only this checkpoint's files are asked for: the cached snapshot holds just the
    checkpoints downloaded so far, and huggingface_hub refuses a local lookup of
    a snapshot with files missing.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: PLC0415

    try:
        root = snapshot_download(
            config.HF_REPO,
            revision=config.HF_REVISION,
            allow_patterns=checkpoint_files(checkpoint),
            cache_dir=config.HF_CACHE_DIR,
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        return None
    directory = os.path.join(root, "checkpoints", checkpoint)
    return directory if _complete(directory) else None


def download_checkpoint(checkpoint):
    """Download one checkpoint at the pinned revision into config.HF_CACHE_DIR; returns its directory."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    root = snapshot_download(
        config.HF_REPO,
        revision=config.HF_REVISION,
        allow_patterns=checkpoint_files(checkpoint),
        cache_dir=config.HF_CACHE_DIR,
    )
    return os.path.join(root, "checkpoints", checkpoint)


def checkpoint_dir(checkpoint):
    """Directory of a checkpoint: the plain-directory cache, then the Hugging Face cache, then a download."""
    for source, find in (("plain-directory cache", local_dir_checkpoint), ("Hugging Face cache", hub_checkpoint)):
        directory = find(checkpoint)
        if directory:
            logger.info("MatterGen %s from the %s: %s", checkpoint, source, directory)
            return directory
    logger.info("downloading MatterGen %s at %s into %s", checkpoint, config.HF_REVISION, config.HF_CACHE_DIR)
    return download_checkpoint(checkpoint)


class MatterGenRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._generators = collections.OrderedDict()
        self._device = None
        self.load_s = {}

    @property
    def device(self):
        return self._device

    def _select_device(self):
        import torch  # noqa: PLC0415 -- heavy import, kept lazy

        if torch.cuda.is_available():
            return "cuda"
        if config.ALLOW_CPU:
            logger.warning("no GPU visible; MatterGen runs on the CPU because MATTERGEN_ALLOW_CPU is set")
            return "cpu"
        raise RuntimeError(
            "no GPU visible to torch. Map /dev/kfd and /dev/dri into the container, "
            "or set MATTERGEN_ALLOW_CPU=1 to run on the CPU."
        )

    def ensure_loaded(self, checkpoint):
        with self._lock:
            return self._load_locked(checkpoint)

    def _evict_locked(self):
        """Unload least recently used checkpoints until one more fits; returns their names.

        No reference to an evicted generator is kept, and the garbage collector runs,
        so its weights are freed before the next checkpoint loads: at most MAX_LOADED
        models are ever in memory.
        """
        dropped = []
        while len(self._generators) >= config.MAX_LOADED:
            dropped.append(self._generators.popitem(last=False)[0])
        if dropped:
            logger.info("unloading MatterGen %s", ", ".join(dropped))
            gc.collect()
        return dropped

    def _load_locked(self, checkpoint):
        if checkpoint in self._generators:
            self._generators.move_to_end(checkpoint)
            return self._generators[checkpoint]
        import torch  # noqa: PLC0415
        from mattergen.common.utils.data_classes import MatterGenCheckpointInfo  # noqa: PLC0415
        from mattergen.generator import CrystalGenerator  # noqa: PLC0415

        if self._device is None:
            self._device = self._select_device()
        # The checkpoints are fp32. TF32 matmuls are off by default in torch;
        # set it explicitly so a CUDA build matches.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self._evict_locked() and self._device == "cuda":
            torch.cuda.empty_cache()
        start = time.perf_counter()
        info = MatterGenCheckpointInfo(
            model_path=checkpoint_dir(checkpoint),
            load_epoch="last",
            config_overrides=[ELEMENT_MASK_OVERRIDE],
        )
        generator = CrystalGenerator(checkpoint_info=info, record_trajectories=False)
        generator.prepare()
        self._generators[checkpoint] = generator
        self.load_s[checkpoint] = time.perf_counter() - start
        logger.info("MatterGen %s loaded on %s in %.1f s", checkpoint, self._device, self.load_s[checkpoint])
        return generator

    def loaded(self):
        with self._lock:
            return list(self._generators)

    def warm_up(self, checkpoint):
        self.generate(normalize_request(checkpoint, 1, 0, None, None, 0))

    def generate(self, req):
        """Sample ``req.num_samples`` structures. Returns pymatgen Structures and timings.

        The seed is applied once before the first pass, so the same request gives
        the same structures on the same device, up to non-deterministic GPU
        reductions. Requests run one at a time: seeding sets global generators,
        and upstream composes its sampling config through Hydra's global state.
        """
        from hydra.utils import instantiate  # noqa: PLC0415
        from mattergen.generator import draw_samples_from_sampler, seed_all  # noqa: PLC0415

        with self._lock:
            generator = self._load_locked(req.checkpoint)
            props = req.properties_dict
            generator.properties_to_condition_on = props
            generator.diffusion_guidance_factor = req.guidance
            seed_all(req.seed)
            structures = []
            start = time.perf_counter()
            for n in batch_sizes(req.num_samples, req.batch_size):
                sampling_config = generator.load_sampling_config(batch_size=n, num_batches=1)
                condition_loader = generator.get_condition_loader(sampling_config)
                sampler = instantiate(sampling_config.sampler_partial)(pl_module=generator.model)
                structures += draw_samples_from_sampler(
                    sampler=sampler,
                    condition_loader=condition_loader,
                    properties_to_condition_on=props,
                    output_path=None,
                    record_trajectories=False,
                )
            self._synchronize()
            elapsed = time.perf_counter() - start
        return {"structures": structures, "generate_s": elapsed}

    def _synchronize(self):
        if self._device == "cuda":
            import torch  # noqa: PLC0415

            torch.cuda.synchronize()
