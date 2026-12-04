# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""GenCastRunner: loads a GenCast checkpoint and runs ensemble forecasts.

Builds the predictor the way the weathernext GenCast notebooks do (GenCast
wrapped in input/residual normalisation and the sea-surface-temperature NaN
cleaner), jits one 12-hour step once, and rolls it out member by member with
``weathernext.utils.rollout``. The parameters are an argument of the jitted
function rather than closed over, so XLA does not fold them into the executable
as constants.
"""

import base64
import binascii
import dataclasses
import hashlib
import logging
import os
import tempfile
import threading
import time
import urllib.parse
import urllib.request

import config
import data_utils

logger = logging.getLogger(__name__)

_DOWNLOAD_TIMEOUT_S = 300


def _md5_b64(path):
    h = hashlib.md5()  # noqa: S324 -- matches the MD5 GCS publishes for the object, not a security check
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return base64.b64encode(h.digest()).decode("ascii")


def _download(object_path, generation, md5, size, dest):
    """Fetch one pinned object from the public bucket into ``dest`` and check its MD5."""
    url = "%s/%s?generation=%s" % (config.GCS_BASE_URL, urllib.parse.quote(object_path), generation)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    partial = "%s.partial.%d" % (dest, os.getpid())
    logger.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp, open(partial, "wb") as out:  # noqa: S310
        while True:
            block = resp.read(1 << 22)
            if not block:
                break
            out.write(block)
    got = _md5_b64(partial)
    if got != md5 or os.path.getsize(partial) != size:
        os.remove(partial)
        raise RuntimeError("download of %s failed its check (md5 %s, want %s)" % (object_path, got, md5))
    os.replace(partial, dest)


def resolve_file(name, table, download=True):
    """Path of a checkpoint or statistics file: WEIGHTS_DIR, else the cache, else downloaded into the cache.

    Returns None when ``download`` is False and the file is not on disk.
    """
    for path in config.weights_candidates(name):
        if os.path.isfile(path):
            return path
    if config.WEIGHTS_DIR:
        raise FileNotFoundError("GENCAST_WEIGHTS_DIR=%s does not hold %r" % (config.WEIGHTS_DIR, name))
    if name not in table:
        raise ValueError("unknown file %r; known: %s" % (name, sorted(table)))
    object_path, generation, md5, size = table[name]
    dest = os.path.join(config.download_dir(), config.local_name(name))
    if os.path.isfile(dest) and os.path.getsize(dest) == size:
        if _md5_b64(dest) == md5:
            return dest
        logger.warning("cached %s fails its MD5 check; downloading it again", dest)
    if not download:
        return None
    _download(object_path, generation, md5, size, dest)
    return dest


class GenCastRunner:
    """Loads the model once; construction is cheap and the load is lazy."""

    def __init__(self):
        import jax  # noqa: PLC0415 -- heavy import, kept out of module import

        backend = jax.default_backend()
        if backend not in ("gpu", "rocm"):
            raise RuntimeError(
                "JAX sees no GPU (backend %r). This AIM requires a ROCm GPU; check that /dev/kfd and "
                "/dev/dri are mapped into the container and that the jax ROCm plugin is installed." % backend
            )
        self._device = jax.devices()[0]
        self._lock = threading.Lock()
        self._loaded = False
        self._params = None
        self._task_config = None
        self._step_fn = None
        self.load_seconds = None
        self.warmup_seconds = None
        self.param_dtypes = None

    @property
    def device_name(self):
        return getattr(self._device, "device_kind", str(self._device))

    def ensure_loaded(self):
        """Load the checkpoint and statistics and build the jitted step. Idempotent."""
        with self._lock:
            self._load()

    def _load(self):
        if self._loaded:
            return
        t0 = time.perf_counter()
        import haiku as hk  # noqa: PLC0415
        import jax  # noqa: PLC0415
        import xarray as xr  # noqa: PLC0415
        from weathernext.utils import checkpoint, nan_cleaning, normalization  # noqa: PLC0415
        from weathernext.weathernext1_gen import gencast  # noqa: PLC0415

        if config.MATMUL_PRECISION != "default":
            jax.config.update("jax_default_matmul_precision", config.MATMUL_PRECISION)
        if config.COMPILATION_CACHE:
            os.makedirs(config.COMPILATION_CACHE_DIR, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", config.COMPILATION_CACHE_DIR)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

        with open(resolve_file(config.CHECKPOINT, config.CHECKPOINTS), "rb") as fh:
            ckpt = checkpoint.load(fh, gencast.CheckPoint)
        stats = {}
        for name in config.STATS_FILES:
            with open(resolve_file(name, config.STATS_FILES), "rb") as fh:
                stats[name] = xr.load_dataset(fh).compute()

        denoiser_cfg = ckpt.denoiser_architecture_config
        denoiser_cfg.sparse_transformer_config.attention_type = config.ATTENTION
        denoiser_cfg.sparse_transformer_config.mask_type = "full"
        task_cfg = ckpt.task_config

        def construct_wrapped_gencast():
            predictor = gencast.GenCast(
                sampler_config=ckpt.sampler_config,
                task_config=task_cfg,
                denoiser_architecture_config=denoiser_cfg,
                noise_config=ckpt.noise_config,
                noise_encoder_config=ckpt.noise_encoder_config,
            )
            predictor = normalization.InputsAndResiduals(
                predictor,
                diffs_stddev_by_level=stats["diffs_stddev_by_level.nc"],
                mean_by_level=stats["mean_by_level.nc"],
                stddev_by_level=stats["stddev_by_level.nc"],
            )
            return nan_cleaning.NaNCleaner(
                predictor=predictor,
                reintroduce_nans=True,
                fill_value=stats["min_by_level.nc"],
                var_to_clean=data_utils.MASKED_VARIABLE,
            )

        @hk.transform_with_state
        def run_forward(inputs, targets_template, forcings):
            return construct_wrapped_gencast()(inputs, targets_template=targets_template, forcings=forcings)

        jitted = jax.jit(lambda params, rng, i, t, f: run_forward.apply(params, {}, rng, i, t, f)[0])
        params = jax.device_put(ckpt.params, self._device)

        def step_fn(rng, inputs, targets_template, forcings):
            return jitted(params, rng, inputs, targets_template, forcings)

        self._params = params
        self._task_config = task_cfg
        self._step_fn = step_fn
        self.param_dtypes = sorted({str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(params)})
        self._loaded = True
        self.load_seconds = round(time.perf_counter() - t0, 3)
        logger.info(
            "loaded %s in %.1f s on %s, parameter dtypes %s",
            config.CHECKPOINT,
            self.load_seconds,
            self.device_name,
            self.param_dtypes,
        )

    def warm_up(self):
        """Compile the forecast step with a two-step, one-member forecast from the first usable input.

        The first and the later roll-out steps compile to separate programs, so
        two steps compile both. Returns the seconds taken, or None when
        AIM_INPUT_PATH holds no usable NetCDF input, in which case the first
        request compiles instead.
        """
        source = _first_input(config.INPUT_DIR)
        if source is None:
            logger.info("no NetCDF input under AIM_INPUT_PATH=%r; the first request will compile", config.INPUT_DIR)
            return None
        t0 = time.perf_counter()
        fd, out_path = tempfile.mkstemp(suffix=".nc", prefix="gencast_warmup_")
        os.close(fd)
        try:
            with self._lock:
                self._load()
                self._forecast(source, None, 2, 1, 0, out_path, ["2m_temperature"], [500])
        finally:
            os.remove(out_path)
        self.warmup_seconds = round(time.perf_counter() - t0, 3)
        logger.info("compiled the forecast step from %s in %.1f s", source, self.warmup_seconds)
        return self.warmup_seconds

    @staticmethod
    def output_names(variables, levels):
        """Validate the requested fields and levels; empty means all of them."""
        names = list(variables) if variables else list(data_utils.OUTPUT_VARIABLES)
        unknown = [n for n in names if n not in data_utils.OUTPUT_VARIABLES]
        if unknown:
            raise ValueError("unknown output variables %s; known: %s" % (unknown, list(data_utils.OUTPUT_VARIABLES)))
        lv = [int(x) for x in levels] if levels else list(data_utils.DEFAULT_PRESSURE_LEVELS)
        bad = [x for x in lv if x not in data_utils.DEFAULT_PRESSURE_LEVELS]
        if bad:
            raise ValueError("unknown pressure levels %s; known: %s" % (bad, list(data_utils.DEFAULT_PRESSURE_LEVELS)))
        return names, lv

    def forecast_to_file(self, source, init_time, steps, members, seed, out_path, variables=None, levels=None):
        """Roll ``members`` ensemble members ``steps`` 12-hour steps forward from ``source`` and write the file.

        Member ``i`` uses ``jax.random.fold_in(PRNGKey(seed), i)``, as upstream does,
        so the first members of a larger ensemble match a smaller one with the
        same seed.
        """
        names, lv = self.output_names(variables, levels)
        with self._lock:
            self._load()
            return self._forecast(source, init_time, steps, members, seed, out_path, names, lv)

    def _forecast(self, source, init_time, steps, members, seed, out_path, names, levels):
        import jax  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        from weathernext.utils import data_utils as wn_data_utils  # noqa: PLC0415
        from weathernext.utils import rollout  # noqa: PLC0415

        timings = {}
        t0 = time.perf_counter()
        ds = data_utils.open_input(source)
        try:
            picked, when = data_utils.select_initial_condition(ds, init_time)
        finally:
            ds.close()
        template = data_utils.extend_for_rollout(picked, steps)
        inputs, targets, forcings = wn_data_utils.extract_inputs_targets_forcings(
            template,
            target_lead_times=slice("%dh" % data_utils.TIMESTEP_HOURS, "%dh" % (data_utils.TIMESTEP_HOURS * steps)),
            **dataclasses.asdict(self._task_config),
        )
        lat = np.asarray(picked.coords["lat"].values)
        lon = np.asarray(picked.coords["lon"].values)
        land = data_utils.land_mask(picked)
        del picked, template
        timings["prepare_input"] = round(time.perf_counter() - t0, 3)

        out = {}
        for n in names:
            shape = (
                (members, steps, len(levels), len(lat), len(lon))
                if n in data_utils.ATMOSPHERIC_VARIABLES
                else (
                    members,
                    steps,
                    len(lat),
                    len(lon),
                )
            )
            out[n] = np.full(shape, np.nan, dtype=np.float32)

        rngs = np.stack([jax.random.fold_in(jax.random.PRNGKey(int(seed)), i) for i in range(members)], axis=0)
        step_times = []
        t1 = time.perf_counter()
        last = t1
        lead_index = {}
        for chunk in rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=self._step_fn,
            rngs=rngs,
            inputs=inputs,
            targets_template=targets * np.nan,
            forcings=forcings,
            num_steps_per_chunk=1,
            num_samples=members,
            pmap_devices=None,
        ):
            m = int(np.asarray(chunk.coords["sample"].values).reshape(-1)[0])
            for lead in np.asarray(chunk.coords["time"].values).reshape(-1):
                hours = int(lead // np.timedelta64(1, "h"))
                k = lead_index.setdefault(hours, hours // data_utils.TIMESTEP_HOURS - 1)
                one = chunk.sel(time=lead)
                for n in names:
                    da = one[n]
                    if "batch" in da.dims:
                        da = da.isel(batch=0)
                    if n in data_utils.ATMOSPHERIC_VARIABLES:
                        da = da.sel(level=levels).transpose("level", "lat", "lon")
                    else:
                        da = da.transpose("lat", "lon")
                    out[n][m, k] = np.asarray(da.values, dtype=np.float32)
            now = time.perf_counter()
            step_times.append(now - last)
            last = now
        timings["forecast"] = round(time.perf_counter() - t1, 3)
        timings["first_step"] = round(step_times[0], 3) if step_times else None
        if len(step_times) > 1:
            timings["step_median"] = round(float(np.median(step_times[1:])), 3)

        t2 = time.perf_counter()
        result = data_utils.save_netcdf(
            out_path,
            when,
            [data_utils.TIMESTEP_HOURS * (k + 1) for k in range(steps)],
            out,
            lat,
            lon,
            levels,
            seed,
            config.MODEL_ID,
            land=land,
        )
        timings["write"] = round(time.perf_counter() - t2, 3)
        result.update(
            init_time=data_utils.iso(when),
            lead_time_hours=[data_utils.TIMESTEP_HOURS * (k + 1) for k in range(steps)],
            timings_s=timings,
            device_memory_peak_gb=_peak_memory_gb(self._device),
        )
        return result


def _first_input(root):
    """The first NetCDF file directly under ``root`` that holds an initial condition, or None.

    A file qualifies when it holds two times 12 h apart and every variable the model reads, so a file that
    would fail the start-up compile is skipped rather than stopping the service.
    """
    if not root or not os.path.isdir(root):
        return None
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not name.endswith(".nc") or not os.path.isfile(path):
            continue
        try:
            ds = data_utils.open_input(path)
        except ValueError:
            continue
        try:
            if data_utils.initial_times(data_utils.file_times(ds)) and not data_utils.missing_variables(ds):
                return path
        finally:
            ds.close()
    return None


def _peak_memory_gb(device):
    try:
        stats = device.memory_stats() or {}
    except Exception:  # noqa: BLE001 -- not every backend reports memory
        return None
    peak = stats.get("peak_bytes_in_use")
    return round(peak / 1e9, 3) if peak else None


def write_inline_input(b64):
    """Decode ``input_netcdf_b64`` to a temporary file and return its path; the caller removes it."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("input_netcdf_b64 is not valid base64: %s" % exc) from exc
    if not (raw[:3] == b"CDF" or raw[:4] == b"\x89HDF"):
        raise ValueError("input_netcdf_b64 is not a NetCDF file")
    fd, path = tempfile.mkstemp(suffix=".nc", prefix="gencast_input_")
    with os.fdopen(fd, "wb") as fh:
        fh.write(raw)
    return path
