# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""ORBIT-2 model glue: weight resolution, model construction, normalization,
and the two input paths (synthetic build-smoke and a caller-supplied real NetCDF).

Everything model-specific about this AIM lives here. The upstream package
(``climate_learn``, vendored at /workspace/vendor) is imported. Its one local
change moves the xFormers imports in ``models/hub/components/attention.py`` into
the CK branches; the vendored ``README.md`` describes it.

Variable surface (the authoritative source is upstream's own inference config —
``configs/inference.yaml`` in the repo and ``global_9.5m_precipitation.yaml`` on
the HuggingFace model repo, dataset key ``ERA5-IMERG-FUSED``):

* **Static fields (4)** — ``land_sea_mask``, ``orography``, ``lattitude``
  (upstream's spelling, two t's), ``landcover``.
* **Surface fields (7)** — ``2m_temperature``, ``2m_temperature_max``,
  ``2m_temperature_min``, ``10m_u_component_of_wind``,
  ``10m_v_component_of_wind``, ``total_precipitation_24hr``,
  ``volumetric_soil_water_layer_1``.
* **Upper-air fields on pressure levels 200/500/850 hPa (12)** —
  ``temperature_*``, ``u_component_of_wind_*``, ``v_component_of_wind_*``,
  ``specific_humidity_*``.
* **Output (1)** — ``total_precipitation_24hr``.

23 inputs, 1 output. Note the output variable is also an INPUT: upstream's
``find_var_index()`` looks every output variable up in the input list, so the
output set must be a subset of the input set, and it additionally requires the
four static fields to be present.

Operating point: the served route runs the checkpoint's NATIVE configuration —
a 0.25 deg input (720x1440) cut into 16 halo'd 184x368 tiles, one forward per
tile at batch size 1, stitched into a 0.0625 deg output (2880x5760). That is what
``global_9.5m_precipitation.yaml`` declares (``spatial_resolution: 28`` km,
``low_res .../0.25_deg`` -> ``high_res .../0.0625_deg``, ``tiling: {do_tiling:
True, div: 4, overlap: 4}``), and at a 184x368 tile the checkpoint's
16,928-token ``pos_embed`` is used UNCHANGED. This 0.25 deg grid is the only one
either global fine-tune was trained on. Every other ``div*180`` x ``div*360``
grid is served outside that training data: ``ORBIT2_INPUT_RES_DEG=1.0``, the CPU
profile's grid, runs 180x360 in one untiled pass (``div=1``, 111 km), where
``pos_embed`` IS interpolated 92 -> 90 tokens, and any ``div >= 2`` other than 4
reuses the 184x368 tile with a resolution embedding the fine-tune never saw.
Tile geometry lives in ``tiling.py`` and is derived from the input grid, never
configured.

Grid convention: ORBIT-2's grid is pole-exclusive and ASCENDING in latitude
(``nlat = 180/res``, ``lat[k] = -90 + res*k``, ``nlon = 360/res``,
``lon[k] = res*k``) — verified against upstream's shipped 0.25 deg static arrays,
which are (720, 1440) with latitude running -90.0 .. +89.75. That is the opposite
of the ERA5 north-to-south convention the synthetic input generator uses,
so ``_to_model_grid`` owns the one adapter and BOTH input paths go through it.
"""

import base64
import binascii
import os
import tempfile
import threading
import uuid

import config
import data_utils
import device
import tiling
from errors import BadRequest

# ---------------------------------------------------------------------------
# Model surface constants (upstream's ERA5-IMERG-FUSED global fine-tune).
# ---------------------------------------------------------------------------

# Order matters twice over: it sizes the per-variable patch embeddings
# (token_embeds is one PatchEmbed per DEFAULT variable) and the variable
# embedding table, so it must match the checkpoint's training order exactly.
DEFAULT_VARS = (
    "land_sea_mask",
    "orography",
    "lattitude",
    "landcover",
    "2m_temperature",
    "2m_temperature_max",
    "2m_temperature_min",
    "temperature_200",
    "temperature_500",
    "temperature_850",
    "10m_u_component_of_wind",
    "u_component_of_wind_200",
    "u_component_of_wind_500",
    "u_component_of_wind_850",
    "10m_v_component_of_wind",
    "v_component_of_wind_200",
    "v_component_of_wind_500",
    "v_component_of_wind_850",
    "specific_humidity_200",
    "specific_humidity_500",
    "specific_humidity_850",
    "total_precipitation_24hr",
    "volumetric_soil_water_layer_1",
)
IN_VARIABLES = DEFAULT_VARS
OUT_VARIABLES = ("total_precipitation_24hr",)
STATIC_VARS = ("land_sea_mask", "orography", "lattitude", "landcover")
# Upstream's PRECIP_VARIABLES (era5_constants.py): these use a log transform
# instead of mean/std normalization.
PRECIP_VARS = ("total_precipitation_24hr",)
PRECIP_THRESHOLD_MM_PER_DAY = 0.25

SUPERRES_MAG = 4
PATCH_SIZE = 2
# Architecture per published checkpoint (from each checkpoint's own config yaml on
# the HuggingFace model repo). Cross-checked against the checkpoint's state_dict
# at load time.
ARCHITECTURES = {
    "9.5m": {"embed_dim": 256, "depth": 6, "decoder_depth": 4, "num_heads": 4},
    "126m": {"embed_dim": 1024, "depth": 8, "decoder_depth": 4, "num_heads": 16},
}
CHECKPOINT_FILES = {
    "9.5m": "global-finetune/global_9.5m_precipitation.ckpt",
    "126m": "global-finetune/global_126m_precipitation.ckpt",
}
# The size the model must be CONSTRUCTED at so every checkpoint parameter —
# pos_embed above all — matches shape-for-shape. This is NOT the global 0.25 deg
# grid: the published fine-tune was trained with TILES enabled (its config yaml
# has tiling.do_tiling=True, div=4, overlap=4), so pos_embed was learned on ONE
# TILE, and the checkpoint carries 16,928 tokens rather than the 259,200 a whole
# 720x1440 input would need. 16,928 tokens at patch_size 2 is a 184x368 tile,
# recovered the same way upstream's own interpolate_pos_embed_on_the_fly recovers
# it: it hard-codes a 1:2 height:width ratio, so orig_h = sqrt(16928/2) = 92 and
# orig_w = 184, i.e. 184x368 pixels. data_config() then switches the served grid
# and forward_encoder interpolates pos_embed on the fly — upstream's mechanism
# for a changed grid, and the reason a tile-trained checkpoint can serve a global
# field at all.
CKPT_TRAIN_IMG_SIZE = (184, 368)
CKPT_POS_EMBED_TOKENS = 16928
# The checkpoint is NOT a Lightning checkpoint. Its top-level keys are
# {epoch, model_state_dict, optimizer_state_dict, scheduler_state_dict} and the
# parameter names under model_state_dict carry NO wrapper prefix at all.
CKPT_STATE_KEYS = ("model_state_dict", "state_dict")
STATIC_NPY = {
    "land_sea_mask": "static_variables/land_sea_mask_0.25deg.npy",
    "orography": "static_variables/orography_0.25deg.npy",
    "lattitude": "static_variables/lattitude_0.25deg.npy",
    "landcover": "static_variables/landcover_0.25deg.npy",
}
STATS_FILES = {
    "mean": "mean_std/era5/0.25_deg/normalize_mean.npz",
    "std": "mean_std/era5/0.25_deg/normalize_std.npz",
}
HF_REPO_ID = "jychoi-hpc/ORBIT-2"
# Snapshot the MI308X golden run actually fetched (refs/main in that Hugging Face cache).
HF_REVISION = "718625a11bc908633efc0ed2b6e5aac05af26a66"
# Upstream's spatial-resolution embedding is the INPUT resolution in km: its
# config maps 0.25 deg -> 28 and 1.0 deg -> 111, i.e. ~111 km per degree.
KM_PER_DEGREE = 111.0


def model_grid(resolution_deg):
    """ORBIT-2's pole-exclusive ascending grid for a given resolution."""
    import numpy as np  # noqa: PLC0415

    nlat = int(round(180.0 / resolution_deg))
    nlon = int(round(360.0 / resolution_deg))
    lat = -90.0 + resolution_deg * np.arange(nlat, dtype="float64")
    lon = resolution_deg * np.arange(nlon, dtype="float64")
    return lat, lon


class Orbit2Runner:
    """Loads ORBIT-2 once, then downscales one snapshot per request."""

    def __init__(self):
        import torch  # noqa: PLC0415

        self.device = device.select_torch_device(torch.cuda.is_available())
        self._model = None
        self._model_grid = None  # (tile_hw, resolution_km) last passed to data_config()
        self._ckpt_token_h = None  # pos_embed's token height, read at load time
        self._weights_dir = None
        self._stats = None
        self._infer_lock = threading.Lock()
        # Weight download and the symlink into the cache run before inference.
        # A cold start (ORBIT2_WARMUP_ON_STARTUP=0) can take two requests at once,
        # and both would otherwise create the same link.
        self._init_lock = threading.Lock()

    # ----- weights: mounted dir first, else runtime HF download ---------- #
    def _resolve_weights_dir(self):
        if self._weights_dir:
            return self._weights_dir
        with self._init_lock:
            return self._resolve_weights_dir_locked()

    def _resolve_weights_dir_locked(self):
        if self._weights_dir:
            return self._weights_dir
        candidates = [
            config.WEIGHTS_DIR,
            os.path.join(os.environ.get("AIM_DATA_DIR", "/workspace/data"), "weights"),
            "/workspace/data/weights",
            "/workspace/weights",
        ]
        for cand in candidates:
            if cand and self._weights_mount_complete(cand):
                self._weights_dir = cand
                return cand
        # Not mounted: pull the pieces from HuggingFace into a cache dir while
        # keeping the image weightless.
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        cache = config.WEIGHT_LINK_DIR
        os.makedirs(cache, exist_ok=True)
        wanted = [CHECKPOINT_FILES[config.CHECKPOINT]] + list(STATS_FILES.values()) + list(STATIC_NPY.values())
        for rel in wanted:
            dest = os.path.join(cache, os.path.basename(rel))
            if os.path.isfile(dest):
                continue
            downloaded = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=rel,
                revision=HF_REVISION,
                cache_dir=config.HF_HUB_CACHE,
            )
            # Services sharing AIM_CACHE_PATH can publish the same link at once, and
            # the replace also overwrites a broken link left by an earlier run.
            tmp = "%s.%s.tmp" % (dest, uuid.uuid4().hex)
            os.symlink(downloaded, tmp)
            os.replace(tmp, dest)
        self._weights_dir = cache
        return cache

    def _weight_path(self, rel):
        return os.path.join(self._resolve_weights_dir(), os.path.basename(rel))

    # ----- normalization stats ------------------------------------------- #
    def _load_stats(self):
        if self._stats is not None:
            return self._stats
        with self._init_lock:
            if self._stats is not None:
                return self._stats
            self._resolve_weights_dir_locked()
            return self._load_stats_locked()

    def _load_stats_locked(self):
        import numpy as np  # noqa: PLC0415

        mean = np.load(self._weight_path(STATS_FILES["mean"]))
        std = np.load(self._weight_path(STATS_FILES["std"]))
        self._stats = (
            {k: float(np.asarray(mean[k]).reshape(-1)[0]) for k in mean.files},
            {k: float(np.asarray(std[k]).reshape(-1)[0]) for k in std.files},
        )
        return self._stats

    def _normalize(self, name, arr):
        """Upstream's input transform for one variable.

        Precipitation goes through LogTransform (metres -> mm/day, values at or
        below 0.25 mm/day suppressed to 0, then log1p); everything else is
        (x - mean) / std with upstream's per-variable SCALAR statistics.
        """
        import numpy as np  # noqa: PLC0415

        if name in PRECIP_VARS:
            mm = arr * 1000.0
            mm = np.where(mm <= PRECIP_THRESHOLD_MM_PER_DAY, 0.0, mm)
            return np.log1p(mm)
        mean, std = self._load_stats()
        if name not in mean or name not in std:
            raise KeyError(
                "no normalization statistics for %r in %s — the checkpoint's stats "
                "archive does not cover this variable" % (name, STATS_FILES["mean"])
            )
        return (arr - mean[name]) / std[name]

    @staticmethod
    def _denormalize_precip(arr):
        """Invert the input LogTransform to get physical mm/day.

        NOTE this deliberately differs from upstream's ``Denormalize``, which
        hard-codes mean=0 / std=1 for precipitation and is therefore the identity
        — it leaves the prediction in log1p(mm/day) space rather than inverting the
        transform it applied. The paper scores precipitation RMSE in that log
        space on purpose, but a served forecast should carry physical units, so
        the exact analytic inverse (expm1) is applied here and the emitted
        variable is documented as mm/day. Negative log-space predictions would
        otherwise become negative precipitation; clamp at zero like upstream's
        inference write path. See the build report.
        """
        import numpy as np  # noqa: PLC0415

        return np.maximum(np.expm1(arr), 0.0)

    # ----- model construction -------------------------------------------- #
    @staticmethod
    def _ensure_process_group():
        """ORBIT-2 needs a live process group even for single-GPU serving.

        ``Res_Slim_ViT.data_config()`` calls ``torch.distributed.get_rank()``
        unconditionally (only to decide whether to print), which raises if no
        process group exists. A single-process gloo group satisfies it. Its
        in-memory store opens no port, so services that share a network
        namespace, such as Pyxis containers on one node, start side by side.
        """
        import torch.distributed as dist  # noqa: PLC0415

        if dist.is_available() and not dist.is_initialized():
            dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)

    @staticmethod
    def _serving_config_key(tile_hw, resolution_km):
        """Cache key for ``data_config``. Tile shape is not unique across grids.

        Every ``div >= 2`` uses the same 184x368 halo'd tile, so 0.25° (28 km)
        and 0.5° (56 km) would otherwise reuse the wrong spatial-resolution
        embedding after the first request.
        """
        return (tuple(tile_hw), int(resolution_km))

    def _ensure_model(self, tile_hw, resolution_km):
        """Build the model once, then configure it for ONE TILE.

        ``tile_hw`` is the halo'd tile the forward pass actually sees — at the
        native operating point that is (184, 368), not the 720x1440 global grid.
        ``resolution_km`` is the INPUT grid's resolution, the value upstream's
        spatial-resolution embedding takes: 28 km for the 0.25 deg native point,
        the only value the global fine-tunes were trained on, and 111 km for the
        1.0 deg single-pass point.
        """
        import torch  # noqa: PLC0415
        from climate_learn.models.hub.res_slimvit import Res_Slim_ViT  # noqa: PLC0415
        from climate_learn.utils.fused_attn import FusedAttn  # noqa: PLC0415

        self._ensure_process_group()
        arch = ARCHITECTURES[config.CHECKPOINT]

        if self._model is None:
            state = self._checkpoint_state()
            self._ckpt_token_h = self._ckpt_img_size(state)[0] // PATCH_SIZE
            model = Res_Slim_ViT(
                list(DEFAULT_VARS),
                self._ckpt_img_size(state),
                len(IN_VARIABLES),
                len(OUT_VARIABLES),
                1,  # history: one snapshot in, one map out
                superres_mag=SUPERRES_MAG,
                cnn_ratio=4,
                patch_size=PATCH_SIZE,
                embed_dim=arch["embed_dim"],
                depth=arch["depth"],
                decoder_depth=arch["decoder_depth"],
                num_heads=arch["num_heads"],
                mlp_ratio=4.0,
                # DEFAULT is the serving path (torch SDPA). The CK arm imports
                # xFormers only when that option is selected.
                FusedAttn_option=FusedAttn.DEFAULT,
            )
            self._load_checkpoint(model, state)
            model.eval().to(self.device)
            if config.COMPILE:
                model = torch.compile(model)
            self._model = model

        key = self._serving_config_key(tile_hw, resolution_km)
        if self._model_grid != key:
            target = self._model._orig_mod if hasattr(self._model, "_orig_mod") else self._model
            target.data_config(
                int(resolution_km),
                tuple(tile_hw),
                len(IN_VARIABLES),
                len(OUT_VARIABLES),
            )
            self._model_grid = key
        return self._model

    def pos_embed_is_interpolated(self, tile_hw):
        """Whether the served tile forces upstream to resample ``pos_embed``.

        ``interpolate_pos_embed_on_the_fly`` compares only the token HEIGHT: it
        returns the checkpoint's ``pos_embed`` untouched when
        ``tile_h // patch_size`` equals ``sqrt(tokens / 2)``, and bicubically
        resamples otherwise. At the native 184x368 tile both are 92, so the
        learned embedding is used exactly as trained.
        """
        if self._ckpt_token_h is None:
            raise RuntimeError("checkpoint has not been read yet")
        return (tile_hw[0] // PATCH_SIZE) != self._ckpt_token_h

    def _checkpoint_state(self):
        """Read the checkpoint and return its parameter dict, names normalized."""
        import torch  # noqa: PLC0415

        path = self._weight_path(CHECKPOINT_FILES[config.CHECKPOINT])
        blob = torch.load(path, map_location="cpu", weights_only=True)
        state = None
        if isinstance(blob, dict):
            for candidate in CKPT_STATE_KEYS:
                if isinstance(blob.get(candidate), dict):
                    state = blob[candidate]
                    break
        if state is None:
            state = blob
        # The published checkpoints carry bare parameter names, but a checkpoint
        # saved from a wrapped module (DDP/FSDP/Lightning) would arrive prefixed.
        cleaned = {}
        for key, value in state.items():
            for prefix in ("net.", "module.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            cleaned[key] = value
        if "pos_embed" not in cleaned:
            raise RuntimeError(
                "checkpoint %s has no 'pos_embed' parameter — it is not a "
                "Res_Slim_ViT checkpoint (top-level keys: %s)"
                % (path, sorted(blob)[:8] if isinstance(blob, dict) else type(blob).__name__)
            )
        return cleaned

    @staticmethod
    def _ckpt_img_size(state):
        """Recover the pixel size the checkpoint's pos_embed was learned at.

        The published fine-tunes were trained with TILES on, so pos_embed covers a
        tile, not the global field. Its token count is the only record of that
        tile's size, and it is decoded exactly as upstream's
        ``interpolate_pos_embed_on_the_fly`` decodes it — assuming a 1:2
        height:width ratio. Deriving this instead of hard-coding it means a
        checkpoint trained at another tile size still loads.
        """
        tokens = int(state["pos_embed"].shape[-2])
        h = int(round((tokens / 2.0) ** 0.5))
        if 2 * h * h != tokens:
            raise RuntimeError(
                "checkpoint pos_embed has %d tokens, which is not 2*h^2 for integer h — "
                "upstream's interpolate_pos_embed_on_the_fly assumes a 1:2 grid and "
                "cannot decode it" % tokens
            )
        return (h * PATCH_SIZE, 2 * h * PATCH_SIZE)

    def _load_checkpoint(self, model, state):
        report = model.load_state_dict(state, strict=False)
        if report.missing_keys:
            raise RuntimeError(
                "checkpoint for %r does not cover %d model parameters (e.g. %s) — the "
                "declared architecture constants do not match this checkpoint"
                % (config.CHECKPOINT, len(report.missing_keys), report.missing_keys[:5])
            )
        # Cross-check the declared architecture against what the weights say.
        embed_dim = int(model.pos_embed.shape[-1])
        if embed_dim != ARCHITECTURES[config.CHECKPOINT]["embed_dim"]:
            raise RuntimeError("checkpoint embed_dim %d disagrees with the declared architecture" % embed_dim)

    # ----- grid adapter -------------------------------------------------- #
    @staticmethod
    def _grid_ops(lat):
        """Work out how to put a latitude axis on ORBIT-2's grid.

        Two corrections, both needed by the synthetic input generator (which emits
        the ERA5 north-to-south, pole-inclusive convention) and by any caller
        payload that follows the same convention:

        1. flip the latitude axis if it descends, so latitude ascends;
        2. drop the +90 pole row when the count is odd, which both makes the grid
           pole-exclusive like upstream's own static fields and makes the height
           divisible by patch_size.

        Returns ``(flip, drop_last, lat_on_model_grid)``.
        """
        import numpy as np  # noqa: PLC0415

        lat = np.asarray(lat, dtype="float64")
        flip = bool(lat.size > 1 and lat[0] > lat[-1])
        if flip:
            lat = lat[::-1]
        drop_last = bool(lat.size % 2)
        if drop_last:
            lat = lat[:-1]
        return flip, drop_last, np.ascontiguousarray(lat)

    @staticmethod
    def _apply_grid_ops(arr, flip, drop_last):
        import numpy as np  # noqa: PLC0415

        if flip:
            arr = arr[::-1, :]
        if drop_last:
            arr = arr[:-1, :]
        if arr.shape[0] % PATCH_SIZE or arr.shape[1] % PATCH_SIZE:
            raise BadRequest(
                "input grid %dx%d is not divisible by the model's patch size %d"
                % (arr.shape[0], arr.shape[1], PATCH_SIZE)
            )
        return np.ascontiguousarray(arr)

    @staticmethod
    def _weights_mount_complete(root):
        """A mount counts only when the selected checkpoint, both stats, and all four statics are files."""
        names = [os.path.basename(CHECKPOINT_FILES[config.CHECKPOINT])]
        names.extend(os.path.basename(rel) for rel in STATS_FILES.values())
        names.extend(os.path.basename(rel) for rel in STATIC_NPY.values())
        return all(os.path.isfile(os.path.join(root, name)) for name in names)

    @staticmethod
    def _longitude_roll(lon, expected_lon):
        """Return how many columns to roll so ``lon`` lands on the 0..360 model axis.

        ``0`` means the axis is already ``lon[k] = res*k``. ``nlon/2`` means it is
        the same grid shifted into ``-180 .. 180-res`` and must be rolled. Anything
        else is rejected.
        """
        import numpy as np  # noqa: PLC0415

        lon = np.asarray(lon, dtype="float64")
        if lon.shape != expected_lon.shape or not np.allclose(lon, expected_lon, atol=1e-3, rtol=0):
            shifted = expected_lon - 180.0
            if lon.shape == shifted.shape and np.allclose(lon, shifted, atol=1e-3, rtol=0):
                return int(expected_lon.size // 2)
            raise BadRequest("longitude axis is neither 0..360 nor -180..180 on ORBIT-2's regular grid")
        return 0

    # ----- inputs: synthetic ---------------------------------------------- #
    def _synthetic_input(self):
        import numpy as np  # noqa: PLC0415

        data, coords = data_utils.make_synthetic_sample(
            surface_vars=list(IN_VARIABLES),
            resolution_deg=config.INPUT_RES_DEG,
        )
        flip, drop, _ = self._grid_ops(coords["lat"])
        # make_synthetic_sample returns (history, nlat, nlon) per variable.
        return np.stack(
            [self._apply_grid_ops(np.asarray(data[v], dtype="float64")[0], flip, drop) for v in IN_VARIABLES],
            axis=0,
        )

    # ----- inputs: a caller-supplied real NetCDF -------------------------- #
    @staticmethod
    def _as_float(values, what):
        import numpy as np  # noqa: PLC0415

        try:
            return np.asarray(values, dtype="float64")
        except (TypeError, ValueError) as exc:
            raise BadRequest("input NetCDF %s is not numeric: %s" % (what, exc)) from exc

    def _real_input(self, input_netcdf_b64):
        """Assemble the model's input tensor from a caller's NetCDF payload.

        Contract (documented in data/README.md): raw physical values — never
        pre-normalized, since this runner applies upstream's own transforms — for
        the 23 input variables on a regular 1-D lat/lon grid. Each variable is
        (lat, lon), or (time, lat, lon) with a length-1 leading axis. The four
        static fields may be omitted when the payload's grid is a whole-number
        subsample of upstream's shipped 0.25 deg static grid, in which case they
        are filled from the shipped arrays.
        """
        try:
            # validate rejects characters outside the base64 alphabet. The default
            # decoder drops them, so a payload such as "Zm9v!!!" would be accepted.
            raw = base64.b64decode(input_netcdf_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise BadRequest("input_netcdf_b64 is not valid base64: %s" % exc) from exc

        import numpy as np  # noqa: PLC0415
        import xarray as xr  # noqa: PLC0415

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as fh:
            fh.write(raw)
            tmp = fh.name
        try:
            with xr.open_dataset(tmp) as ds:
                ds = ds.load()
        except (OSError, ValueError) as exc:
            raise BadRequest("input NetCDF could not be read: %s" % exc) from exc
        finally:
            os.unlink(tmp)

        lat_name = next((c for c in ("lat", "latitude", "y") if c in ds.coords or c in ds.dims), None)
        lon_name = next((c for c in ("lon", "longitude", "x") if c in ds.coords or c in ds.dims), None)
        if lat_name is None or lon_name is None:
            raise BadRequest(
                "input NetCDF has no recognisable lat/lon coordinates (looked for lat|latitude|y, lon|longitude|x)"
            )
        if lat_name not in ds.coords or lon_name not in ds.coords:
            missing_axis = lat_name if lat_name not in ds.coords else lon_name
            raise BadRequest("input NetCDF declares a %s dimension without coordinate values" % missing_axis)
        try:
            lat_values = np.asarray(ds[lat_name].values)
            lon_values = np.asarray(ds[lon_name].values)
            nlat_raw, nlon = int(ds.sizes[lat_name]), int(ds.sizes[lon_name])
        except KeyError as exc:
            raise BadRequest("input NetCDF %s coordinate is not a dimension axis" % exc.args[0]) from exc
        for axis_name, values, length in ((lat_name, lat_values, nlat_raw), (lon_name, lon_values, nlon)):
            if values.ndim != 1 or values.size == 0 or int(values.size) != length:
                raise BadRequest(
                    "input NetCDF %s coordinate must be a non-empty 1-D axis (got shape %s, dimension %d)"
                    % (axis_name, tuple(int(n) for n in values.shape), length)
                )
        lat_values = self._as_float(lat_values, "%s coordinate" % lat_name)
        lon_values = self._as_float(lon_values, "%s coordinate" % lon_name)
        flip, drop, lat_model = self._grid_ops(lat_values)
        if lat_model.size == 0:
            raise BadRequest("input NetCDF latitude axis is empty")

        present, missing = {}, []
        for name in IN_VARIABLES:
            if name not in ds.data_vars:
                missing.append(name)
                continue
            arr = self._as_float(ds[name].values, "variable %r" % name)
            while arr.ndim > 2:
                if arr.shape[0] != 1:
                    raise BadRequest(
                        "variable %r has shape %r — ORBIT-2 is diagnostic and takes ONE snapshot, "
                        "so any leading axis must have length 1" % (name, arr.shape)
                    )
                arr = arr[0]
            if arr.shape != (nlat_raw, nlon):
                raise BadRequest("variable %r has shape %r, expected (%d, %d)" % (name, arr.shape, nlat_raw, nlon))
            present[name] = self._apply_grid_ops(arr, flip, drop)

        unfillable = [m for m in missing if m not in STATIC_VARS]
        if unfillable:
            raise BadRequest(
                "input NetCDF is missing %d required variable(s): %s. ORBIT-2 needs all %d "
                "input variables (see data/README.md for the full list)."
                % (len(unfillable), ", ".join(unfillable), len(IN_VARIABLES))
            )
        self._align_and_fill(lat_model, lon_values, present, missing)

        return np.stack([present[v] for v in IN_VARIABLES], axis=0)

    def _align_and_fill(self, lat_model, lon, present, missing):
        """Roll caller fields onto the model longitude, then fill omitted statics.

        Omitted statics come from the shipped arrays, which are already in model
        order, so they are written only after any ``-180..180`` roll.
        """
        import numpy as np  # noqa: PLC0415

        resolution_deg = 180.0 / float(lat_model.size)
        expected_lat, expected_lon = model_grid(resolution_deg)
        if not np.allclose(lat_model, expected_lat, atol=1e-3, rtol=0):
            raise BadRequest("latitude axis is not ORBIT-2's regular ascending grid at %.6g deg" % resolution_deg)
        roll = self._longitude_roll(lon, expected_lon)
        if roll:
            for name in present:
                present[name] = np.roll(present[name], -roll, axis=1)
        for name in missing:
            present[name] = self._static_on_grid(name, lat_model.size, expected_lon.size)

    def _static_on_grid(self, name, nlat, nlon):
        """Subsample a shipped 0.25 deg static field onto the caller's grid."""
        import numpy as np  # noqa: PLC0415

        field = np.load(self._weight_path(STATIC_NPY[name])).astype("float64")
        base_lat, base_lon = field.shape
        if base_lat % nlat or base_lon % nlon:
            raise BadRequest(
                "static field %r ships on a %dx%d grid, which is not a whole-number multiple of the "
                "requested %dx%d grid — supply %r in the input NetCDF instead"
                % (name, base_lat, base_lon, nlat, nlon, name)
            )
        return np.ascontiguousarray(field[:: base_lat // nlat, :: base_lon // nlon])

    # ----- public entry points ------------------------------------------- #
    def ensure_loaded(self):
        """Load the checkpoint and stats and configure the model for the profile grid.

        The model is configured per tile shape and input resolution, so this
        prepares ``ORBIT2_INPUT_RES_DEG``. A request on another servable grid
        reconfigures the loaded model on first use.
        """
        nlat = int(round(180.0 / config.INPUT_RES_DEG))
        nlon = int(round(360.0 / config.INPUT_RES_DEG))
        resolution_km = int(round(KM_PER_DEGREE * 180.0 / nlat))
        tile_hw = tiling.tile_shape(tiling.derive_div(nlat, nlon))
        self._load_stats()
        with self._infer_lock:
            return self._ensure_model(tile_hw, resolution_km)

    def downscale_to_file(self, synthetic, input_netcdf_b64, out_path):
        """Downscale one snapshot and write it to ``out_path``.

        Returns the ``{"dims", "variables", "all_finite"}`` structure the uniform
        weather /predict envelope needs, plus the resolved device and grid.
        """
        import numpy as np  # noqa: PLC0415

        if synthetic and input_netcdf_b64:
            raise BadRequest("conflicting inference modes: set synthetic=true or input_netcdf_b64, not both")
        if not synthetic and not input_netcdf_b64:
            raise BadRequest(
                "no input: POST either input_netcdf_b64 (a real payload) or synthetic=true "
                "(the built-in synthetic sample)"
            )
        import torch  # noqa: PLC0415

        if input_netcdf_b64:
            stack = self._real_input(input_netcdf_b64)
            used_synthetic = False
        else:
            stack = self._synthetic_input()
            used_synthetic = True

        nlat, nlon = int(stack.shape[1]), int(stack.shape[2])
        resolution_deg = 180.0 / nlat
        # Upstream's spatial-resolution embedding is the INPUT grid's resolution
        # in km, and it is a property of the GRID, not of the tile: its own config
        # maps 0.25 deg -> 28 km and 1.0 deg -> 111 km.
        resolution_km = int(round(KM_PER_DEGREE * resolution_deg))
        normalized = np.stack([self._normalize(v, stack[i]) for i, v in enumerate(IN_VARIABLES)], axis=0)

        try:
            div = tiling.derive_div(nlat, nlon)
        except ValueError as exc:
            if used_synthetic:
                raise
            raise BadRequest(str(exc)) from exc
        windows = tiling.tile_windows(nlat, nlon, SUPERRES_MAG, div=div)
        tile_hw = tiling.tile_shape(div)
        with self._infer_lock:
            model = self._ensure_model(tile_hw, resolution_km)

            interpolated = self.pos_embed_is_interpolated(tile_hw)
            if div > 1 and interpolated:
                # The whole point of serving at the native tile size is that the
                # learned embedding applies as trained. If it does not, the geometry
                # is wrong and the output would be quietly mis-conditioned.
                raise RuntimeError(
                    "tiled serving at div=%d produced a %r tile whose token height %d does "
                    "not match the checkpoint's pos_embed token height %d — pos_embed would "
                    "be interpolated at the native operating point, which must not happen"
                    % (div, tile_hw, tile_hw[0] // PATCH_SIZE, self._ckpt_token_h)
                )

            out_shape = (nlat * SUPERRES_MAG, nlon * SUPERRES_MAG)
            pieces = []
            # One tile per forward at batch size 1: peak activation memory stays at a
            # single tile. Batching all div^2 tiles would multiply it for no benefit —
            # the tiles are independent and the request is latency-bound either way.
            for window in windows:
                tile_in = normalized[:, window.yi1 : window.yi2, window.xi1 : window.xi2]
                if tile_in.shape[1:] != tile_hw:
                    raise RuntimeError(
                        "tile (v=%d,h=%d) cut to %r, expected %r"
                        % (window.vindex, window.hindex, tile_in.shape[1:], tile_hw)
                    )
                x = torch.from_numpy(np.ascontiguousarray(tile_in, dtype="float32")).unsqueeze(0).to(self.device)
                with torch.inference_mode():
                    if config.AUTOCAST and self.device == "cuda":
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            tile_out = model(x, list(IN_VARIABLES), list(OUT_VARIABLES))
                    else:
                        tile_out = model(x, list(IN_VARIABLES), list(OUT_VARIABLES))
                pieces.append((window, tile_out.float().cpu().numpy()[0]))
                del x, tile_out

            pred = tiling.stitch(out_shape, pieces)
            if not np.isfinite(pred).all():
                raise RuntimeError(
                    "stitched output has %d unwritten or non-finite pixels — the tile "
                    "cores did not cover the %r output grid" % (int((~np.isfinite(pred)).sum()), out_shape)
                )

            out_res = resolution_deg / SUPERRES_MAG
            lat_out, lon_out = model_grid(out_res)
            if pred.shape[1:] != (lat_out.size, lon_out.size):
                raise RuntimeError(
                    "model returned %r but the %.4g deg output grid is (%d, %d)"
                    % (pred.shape, out_res, lat_out.size, lon_out.size)
                )

            data_vars = {}
            for i, name in enumerate(OUT_VARIABLES):
                values = self._denormalize_precip(pred[i]) if name in PRECIP_VARS else pred[i]
                attrs = {"long_name": name}
                if name in PRECIP_VARS:
                    attrs["units"] = "mm/day"
                    attrs["note"] = (
                        "expm1 of the model's log1p(mm/day) output, clamped at 0 mm/day — "
                        "the analytic inverse of the LogTransform upstream applies to this variable"
                    )
                data_vars[name] = (("lat", "lon"), values.astype("float32"), attrs)

            envelope = data_utils.save_netcdf(out_path, data_vars, {"lat": lat_out, "lon": lon_out})
            envelope["device"] = self.device
            envelope["synthetic_input"] = used_synthetic
            envelope["input_grid"] = {
                "lat": nlat,
                "lon": nlon,
                "resolution_deg": resolution_deg,
                "resolution_km": resolution_km,
            }
            envelope["tiling"] = {
                "div": div,
                "tiles": len(windows),
                "tile_shape": list(tile_hw),
                "overlap": tiling.DEFAULT_OVERLAP if div > 1 else 0,
            }
            envelope["pos_embed_interpolated"] = bool(interpolated)
            return envelope
