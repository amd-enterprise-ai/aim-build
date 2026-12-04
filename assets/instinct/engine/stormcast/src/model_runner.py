# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""StormCast model runner — the only module with real model code.

Regional convection-allowing sub-family (earth2studio prognostic `px`). Loads
StormCast via earth2studio (weightless: mounted dir first, else HF download),
builds the high-res HRRR state, the coarse-global conditioning, and the static
invariants, rolls the requested number of 1-hour diffusion steps, and writes
EVERY step with the shared ``data_utils.save_netcdf`` so the response matches
the uniform weather envelope. Output dims follow earth2studio's StormCast
convention with an ensemble axis inserted after the horizon:
``(time, lead_time, sample, hrrr_y, hrrr_x)``. ``time`` is the analysis
(initialization) time (a length-1 dim), ``lead_time`` is the forecast horizon
in hours ``[0h..Nh]`` (0h = the initial condition, repeated across members),
and ``sample`` is the diffusion member. Valid time = time + lead_time.

Two serve paths share that low-level ``model._forward`` (no earth2studio
conditioning data source, so weightless and API-key-free): the synthetic
build-smoke fabricates both inputs, while the real path decodes a caller-supplied
99-channel HRRR state + 26-channel coarse-global conditioning (already regridded
to the HRRR grid) in the STATE_VARS / CONDITIONING_VARS channel order.

StormCast variable / grid contract (re-derived from
earth2studio/models/px/stormcast.py, VARIABLES / CONDITIONING_VARIABLES /
INVARIANTS + StormCast.__init__ hrrr_lat_lim/hrrr_lon_lim):
  * High-res state (input+output, 99 channels): surface {u10m,v10m,t2m,msl} +
    hybrid-level {u,v,t,q,Z,p}<N>hl on native levels
    [1,2,3,4,5,6,7,8,9,10,11,13,15,20,25,30] (p capped at 20hl -> 14) + a radar-
    reflectivity channel {refc}.
  * Coarse-global conditioning (SECOND input, 26 channels): surface
    {u10m,v10m,t2m,tcwv,sp,msl} + {u,v,z,t,q} on pressure levels
    {1000,850,500,250} (lowercase z). Normally fetched from a live data source
    (GFS_FX); the synthetic build-smoke bypasses that (see below).
  * Static invariants: {lsm, orography} — baked into the model buffer at load.
  * Grid: the HRRR Lambert-conformal projection sub-grid — 2-D CURVILINEAR
    lat/lon over (hrrr_y, hrrr_x). Default StormCastV1 region is 512 x 640
    (hrrr_lat_lim=(273,785) -> 512; hrrr_lon_lim=(579,1219) -> 640).
Autoregressive, 1-hour steps; the diffusion sampler-step count is a knob.
"""

import base64
import binascii
import os
import tempfile
import threading
from itertools import product

import config
import data_utils
import grids
from device import select_torch_device
from errors import BadRequest

# --- StormCast variable / grid contract (from upstream source) --------------
SURFACE_VARS = ("u10m", "v10m", "t2m", "msl")
HYBRID_LEVELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 20, 25, 30)


def _build_state_vars():
    """Re-derive StormCast's 99-channel high-res variable list from upstream.

    Mirrors earth2studio VARIABLES exactly: product order is var-outer,
    level-inner over {u,v,t,q,Z,p} x HYBRID_LEVELS, with p excluded above 20hl.
    """
    upper = [
        "%s%dhl" % (var, level)
        for var, level in product(("u", "v", "t", "q", "Z", "p"), HYBRID_LEVELS)
        if not (var == "p" and level > 20)  # p is only defined up to 20hl
    ]
    return tuple(SURFACE_VARS) + tuple(upper) + ("refc",)


STATE_VARS = _build_state_vars()
CONDITIONING_VARS = ("u10m", "v10m", "t2m", "tcwv", "sp", "msl") + tuple(
    "%s%d" % (var, level) for var, level in product(("u", "v", "z", "t", "q"), (1000, 850, 500, 250))
)
INVARIANTS = ("lsm", "orography")
OUTPUT_VARS = STATE_VARS  # prognostic: the model outputs the same state it takes

# Default StormCastV1 HRRR sub-grid (hrrr_lat_lim=(273,785), hrrr_lon_lim=(579,1219)).
NY = 512  # hrrr_y
NX = 640  # hrrr_x

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _resolve_weights_dir():
    """Mounted weights dir first (weightless image), else None -> HF download.

    A hit must be a snapshot of the pinned ``nvidia/stormcast-v1-era5-hrrr``
    package (``model.yaml`` and the ``.mdlus`` checkpoints at the directory
    root), the same candidates the harness reports as a weights source.
    """
    candidates = [
        os.environ.get("STORMCAST_WEIGHTS_DIR", ""),
        os.path.join(os.environ.get("AIM_DATA_DIR", "/workspace/data"), "weights"),
        "/workspace/data/weights",
        "/workspace/weights",
    ]
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return None


def _load_stormcast_package():
    """Open the mounted package snapshot, or the pinned Hugging Face package.

    A local ``Package`` with ``cache=False`` reads the mount in place. The
    default package is ``hf://nvidia/stormcast-v1-era5-hrrr@<pin>`` and is used
    only when no weights directory is mounted.
    """
    mounted = _resolve_weights_dir()
    if mounted:
        from earth2studio.models.auto.package import Package  # noqa: PLC0415

        return Package(mounted, cache=False)
    from earth2studio.models.px import StormCast  # noqa: PLC0415

    return StormCast.load_default_package()


class WeatherRunner:
    """StormCast runner, loaded once and reused across requests."""

    def __init__(self):
        self._model = None
        self._device = None
        # torch.manual_seed and model.sampler_steps are process-global. One
        # request owns them from seed setup through output assembly.
        self._infer_lock = threading.Lock()

    def ensure_loaded(self):
        """Load the checkpoint if it is not already loaded."""
        with self._infer_lock:
            return self._ensure_model()

    # ----- model loading (once) ---------------------------------------- #
    def _ensure_model(self):
        if self._model is not None:
            return self._model

        import torch  # noqa: PLC0415
        from earth2studio.models.px import StormCast  # noqa: PLC0415

        device = select_torch_device(bool(torch.cuda.is_available()))
        self._device = device

        package = _load_stormcast_package()
        # conditioning_data_source=None: the synthetic smoke calls _forward
        # directly and never fetches coarse conditioning from GFS/ERA5, so the
        # build stays weightless AND API-key-free (__call__ would raise here).
        model = StormCast.load_model(
            package,
            conditioning_data_source=None,
            sampler_steps=int(config.SAMPLER_STEPS),
        )
        model = model.to(device)
        self._model = model
        return model

    # ----- synthetic build-smoke (conditioning-source bypass) ----------- #
    def _forecast_synthetic(self, forecast_steps, num_samples, seed, out_path, init_time=""):
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        self._ensure_model()
        steps = int(forecast_steps)
        state, cond, _invariants, coords = grids.make_regional_sample(
            state_vars=STATE_VARS,
            conditioning_vars=CONDITIONING_VARS,
            invariant_vars=INVARIANTS,
            ny=NY,
            nx=NX,
            history=1,
        )

        def _stack(d, names):
            return np.ascontiguousarray(np.stack([d[v][0] for v in names], axis=0))

        x = torch.from_numpy(_stack(state, STATE_VARS)).float()[None].to(self._device)
        # One fabricated plane, placed on every lead. The rollout still indexes lead k.
        plane = _stack(cond, CONDITIONING_VARS)
        conditioning = torch.from_numpy(np.repeat(plane[None], steps, axis=0)).float().to(self._device)
        if init_time:
            resolved_init = np.datetime64(config.require_init_time(init_time), "ns")
        else:
            resolved_init = np.datetime64("1970-01-01T00:00:00", "ns")
        return self._roll_and_save(x, conditioning, steps, coords, resolved_init, seed, num_samples, out_path)

    # ----- shared roll-out + save (both serve paths) ------------------- #
    def _roll_and_save(
        self,
        x,
        conditioning,
        forecast_steps,
        coords,
        init_time,
        seed,
        num_samples,
        out_path,
    ):
        """Advance ``num_samples`` members ``forecast_steps`` hours and save every lead.

        ``x`` is one initial state ``(1, 99, NY, NX)``, copied across members
        with no perturbation. ``conditioning`` is ``(forecast_steps, 26, NY, NX)``:
        step ``k`` feeds lead ``k`` into ``_forward`` once per member, the same
        loop as earth2studio ``StormCast.__call__``, and produces forecast lead
        ``k+1`` h. Each call draws its own diffusion noise.

        Each saved variable is ``(time, lead_time, sample, hrrr_y, hrrr_x)``.
        Lead 0h is the initial condition copied onto every member. The seed is
        applied once for the whole ensemble stream before the first forward.
        """
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        model = self._model
        model.sampler_steps = int(config.SAMPLER_STEPS)
        use_autocast = bool(config.AUTOCAST) and self._device == "cuda"
        steps = int(forecast_steps)
        n = int(num_samples)
        if conditioning.shape[0] != steps:
            raise BadRequest(
                "conditioning series has %d leads but forecast_steps is %d" % (conditioning.shape[0], steps)
            )
        if x.shape[0] != 1:
            raise BadRequest("initial state must be a single analysis frame, got batch %d" % x.shape[0])
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        if os.environ.get("STORMCAST_TRACE_NOISE") == "1":
            cpu_seed = getattr(torch, "initial_seed", lambda: "na")()
            cuda_seed = "na"
            if torch.cuda.is_available() and hasattr(torch.cuda, "initial_seed"):
                cuda_seed = torch.cuda.initial_seed()
            print("stormcast rng cpu_seed=%s cuda_seed=%s" % (cpu_seed, cuda_seed), flush=True)

        x = x.repeat(n, 1, 1, 1)
        frames = [x.detach().cpu().float().numpy()]
        restore_noise = _install_noise_hooks(torch)
        try:
            with torch.inference_mode():
                for k in range(steps):
                    cond_k = conditioning[k : k + 1]
                    for i in range(n):
                        if use_autocast:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                stepped = model._forward(x[i : i + 1], cond_k)
                        else:
                            stepped = model._forward(x[i : i + 1], cond_k)
                        x[i : i + 1] = stepped
                    frames.append(x.detach().cpu().float().numpy())
        finally:
            _restore_noise_hooks(torch, restore_noise)

        arr = np.stack(frames, axis=0)  # (lead_time, sample, variable, y, x)
        lead_h = np.arange(0, steps + 1, dtype="int64")
        out_coords = dict(coords)
        out_coords["time"] = np.array([np.datetime64(init_time, "ns")])
        out_coords["lead_time"] = lead_h.astype("timedelta64[h]").astype("timedelta64[ns]")
        out_coords["sample"] = np.arange(n, dtype="int64")
        data_vars = {
            v: (("time", "lead_time", "sample", "hrrr_y", "hrrr_x"), arr[:, :, i][None])
            for i, v in enumerate(OUTPUT_VARS)
        }
        saved = data_utils.save_netcdf(out_path, data_vars, out_coords)
        saved["sample_diagnostics"] = _sample_diagnostics(arr)
        return saved

    def _resolve_init_time(self, ds, init_time):
        """Analysis (t0) time: explicit arg > input NetCDF time coord > epoch.

        Precedence: a caller-supplied ``init_time`` (ISO 8601) wins; else a
        ``time`` / ``valid_time`` / ``init_time`` coordinate on the input state
        NetCDF (what the producer embeds from its analysis time); else a nominal
        epoch so the output always carries a valid ``time`` dimension (the
        ``lead_time`` offsets stay correct regardless).
        """
        import numpy as np  # noqa: PLC0415

        if init_time:
            return np.datetime64(config.require_init_time(init_time), "ns")
        for name in ("time", "valid_time", "init_time"):
            if name in ds.variables or name in getattr(ds, "coords", {}):
                try:
                    vals = np.atleast_1d(np.asarray(ds[name].values))
                    return np.datetime64(vals[-1], "ns")
                except (ValueError, TypeError, KeyError, IndexError):
                    continue
        return np.datetime64("1970-01-01T00:00:00", "ns")

    # ----- real serve path (caller-supplied NetCDF) --------------------- #
    def _open_netcdf(self, path):
        import xarray as xr  # noqa: PLC0415

        try:
            return xr.open_dataset(path)
        except (OSError, ValueError) as exc:
            raise BadRequest("input NetCDF could not be read: %s" % exc) from exc

    def _load_state(self, path, names):
        """Read the HRRR state into ``(1, C, NY, NX)``.

        Each variable must reduce to one ``(hrrr_y, hrrr_x)`` plane. A leading
        time or history axis uses its latest slice. The dataset stays open so
        the caller can read ``lat`` / ``lon``.
        """
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        ds = self._open_netcdf(path)
        try:
            _require_variables(ds, names)
            planes = [_state_plane(ds[name], name) for name in names]
        except Exception:
            ds.close()
            raise
        arr = np.stack(planes, axis=0)
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).float()[None].to(self._device)
        return ds, tensor

    def _load_conditioning(self, path, names, forecast_steps, expected_analysis_time):
        """Read GFS conditioning into ``(forecast_steps, C, NY, NX)``.

        Leads are selected by ``lead_time`` value, not file order. A legacy
        2-D plane is lead 0h and is accepted only when ``forecast_steps`` is 1.
        Returns ``(dataset, tensor, analysis_time_or_None)``.
        """
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        ds = self._open_netcdf(path)
        try:
            arr, analysis_time = conditioning_series(ds, names, forecast_steps, expected_analysis_time)
        except Exception:
            ds.close()
            raise
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).float().to(self._device)
        return ds, tensor, analysis_time

    def _coords_from(self, ds):
        """Curvilinear output coords from the state file, else the model grid.

        Reuses the caller's 2-D ``lat`` / ``lon`` when they are present at the
        HRRR grid shape so the forecast carries real geolocation; otherwise uses
        the loaded StormCast model's pinned HRRR Lambert grid.
        """
        import numpy as np  # noqa: PLC0415

        coords = {"hrrr_y": np.arange(NY), "hrrr_x": np.arange(NX)}
        for name in ("lat", "lon"):
            if name in ds.variables:
                vals = np.squeeze(np.asarray(ds[name].values))
                if vals.shape == (NY, NX):
                    coords[name] = (("hrrr_y", "hrrr_x"), vals)
        for name in ("lat", "lon"):
            if name in coords:
                continue
            vals = np.asarray(getattr(self._model, name))
            if vals.shape != (NY, NX):
                raise ValueError(
                    "loaded StormCast model %s grid has shape %s, expected (%d, %d)" % (name, vals.shape, NY, NX)
                )
            coords[name] = (("hrrr_y", "hrrr_x"), vals.copy())
        return coords

    def _forecast_real(
        self,
        input_netcdf_b64,
        conditioning_netcdf_b64,
        forecast_steps,
        init_time,
        seed,
        num_samples,
        out_path,
    ):
        """Roll a real StormCast forecast from caller-supplied NetCDF inputs.

        The HRRR state is one analysis frame. Conditioning is a 26-variable
        series whose ``lead_time`` covers ``0h .. (forecast_steps-1)h``. A
        single 2-D plane is accepted only for a one-step request. An explicit
        conditioning analysis ``time`` must match the request or state time.
        """
        if not conditioning_netcdf_b64:
            raise BadRequest(
                "StormCast real input requires BOTH input_netcdf_b64 (99-channel HRRR "
                "state) AND conditioning_netcdf_b64 (26-channel coarse-global conditioning "
                "regridded to the HRRR grid); conditioning_netcdf_b64 was empty"
            )

        self._ensure_model()

        state_path = None
        cond_path = None
        state_ds = None
        cond_ds = None
        try:
            state_path = _decode_b64_to_tempfile(input_netcdf_b64)
            cond_path = _decode_b64_to_tempfile(conditioning_netcdf_b64)
            state_ds, x = self._load_state(state_path, STATE_VARS)
            resolved_init = self._resolve_init_time(state_ds, init_time)
            expected_time = resolved_init if (init_time or _dataset_has_analysis_time(state_ds)) else None
            cond_ds, conditioning, cond_time = self._load_conditioning(
                cond_path, CONDITIONING_VARS, forecast_steps, expected_time
            )
            if expected_time is None and cond_time is not None:
                resolved_init = cond_time
            coords = self._coords_from(state_ds)
        finally:
            for ds in (state_ds, cond_ds):
                if ds is not None:
                    ds.close()
            for p in (state_path, cond_path):
                if not p:
                    continue
                try:
                    os.remove(p)
                except OSError as exc:
                    print(f"Warning: failed to remove temporary file {p}: {exc}")

        return self._roll_and_save(
            x,
            conditioning,
            forecast_steps,
            coords,
            resolved_init,
            seed,
            num_samples,
            out_path,
        )

    # ----- forecast entrypoint ----------------------------------------- #
    def forecast_to_file(
        self,
        synthetic,
        input_netcdf_b64,
        forecast_steps,
        conditioning_netcdf_b64,
        num_samples,
        out_path,
        init_time="",
        seed=0,
    ):
        # The lock covers seed setup, sampler_steps, the rollout, and assembly.
        # num_samples defaults to 1 at the HTTP layer. init_time (ISO 8601)
        # anchors the output time axis; empty falls back to the state NetCDF,
        # else the conditioning analysis time, else epoch.
        with self._infer_lock:
            steps = config.require_forecast_steps(forecast_steps)
            n = config.require_num_samples(num_samples)
            seed = config.require_seed(seed)
            config.require_output_budget(n, steps)
            config.require_init_time(init_time)
            if synthetic:
                result = self._forecast_synthetic(steps, n, seed, out_path, init_time)
            else:
                if not input_netcdf_b64:
                    raise BadRequest(
                        "synthetic=False requires input_netcdf_b64 (and conditioning_netcdf_b64) to be provided"
                    )
                result = self._forecast_real(
                    input_netcdf_b64,
                    conditioning_netcdf_b64,
                    steps,
                    init_time,
                    seed,
                    n,
                    out_path,
                )
            result["device"] = str(self._device)
            return result


def _noise_fingerprint(tensor):
    """Short checksum of one diffusion draw. Full-tensor so a mismatch is exact."""
    import hashlib  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy())
    digest = hashlib.sha256(arr.view(np.uint8)).hexdigest()[:16]
    return digest, tuple(int(v) for v in arr.shape), float(arr.mean()), float(arr.std())


def _install_noise_hooks(torch):
    """Checksum every diffusion draw when ``STORMCAST_TRACE_NOISE=1``.

    The checksums show whether a same-seed repeat replayed the noise stream.
    Returns the originals to restore, or None when tracing is off.
    """
    if os.environ.get("STORMCAST_TRACE_NOISE") != "1":
        return None
    state = {"i": 0}
    originals = (torch.randn_like, torch.randn)

    def _report(kind, out, generator):
        state["i"] += 1
        digest, shape, mean, std = _noise_fingerprint(out)
        print(
            "stormcast noise %s call=%d shape=%s sha=%s mean=%.6g std=%.6g generator=%s"
            % (kind, state["i"], shape, digest, mean, std, generator is not None),
            flush=True,
        )

    def _randn_like(inp, *args, **kwargs):
        out = originals[0](inp, *args, **kwargs)
        _report("randn_like", out, kwargs.get("generator"))
        return out

    def _randn(*args, **kwargs):
        out = originals[1](*args, **kwargs)
        _report("randn", out, kwargs.get("generator"))
        return out

    torch.randn_like = _randn_like
    torch.randn = _randn
    return originals


def _restore_noise_hooks(torch, originals):
    if originals is None:
        return
    torch.randn_like, torch.randn = originals


def _decode_b64_to_tempfile(b64):
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadRequest("NetCDF payload is not valid base64: %s" % exc) from exc
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as fh:
        fh.write(raw)
        return fh.name


def _sample_diagnostics(arr):
    """Observed sample-axis length and a cheap final-lead distinctness check."""
    import numpy as np  # noqa: PLC0415

    n = int(arr.shape[1])
    last = np.asarray(arr[-1, :, 0], dtype="float64")
    max_diff = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            max_diff = max(max_diff, float(np.max(np.abs(last[i] - last[j]))))
    return {
        "axis_len": n,
        "members_distinct": bool(n >= 2 and max_diff > 0.0),
        "max_abs_pairwise_diff": max_diff,
    }


def _dataset_has_analysis_time(ds):
    coords = getattr(ds, "coords", {})
    return any(name in ds.variables or name in coords for name in ("time", "valid_time", "init_time"))


def _require_variables(ds, names):
    missing = [name for name in names if name not in ds.variables]
    if not missing:
        return
    shown = ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else "")
    raise BadRequest(
        "input NetCDF is missing %d of %d required StormCast channels: %s" % (len(missing), len(names), shown)
    )


def _state_plane(da, name):
    """Reduce one state variable to a single ``(NY, NX)`` plane."""
    import numpy as np  # noqa: PLC0415

    values = np.squeeze(np.asarray(da.values))
    if values.ndim == 3:
        values = values[-1]
    if values.ndim != 2:
        raise BadRequest(
            "channel %r must reduce to a 2-D (hrrr_y, hrrr_x) plane, got shape %s" % (name, np.asarray(da.values).shape)
        )
    if values.shape != (NY, NX):
        raise BadRequest(
            "channel %r has grid shape %s but StormCast expects (%d, %d) (hrrr_y, hrrr_x)"
            % (name, values.shape, NY, NX)
        )
    return values


def _lead_hours(values):
    """Map a lead_time coordinate to whole hours, preserving order."""
    import numpy as np  # noqa: PLC0415

    raw = np.atleast_1d(np.asarray(values))
    if raw.size == 0:
        raise BadRequest("conditioning lead_time is empty")
    if raw.dtype.kind == "m":
        hours = []
        hour = np.timedelta64(1, "h")
        for value in raw:
            td = np.timedelta64(value, "ns")
            if np.isnat(td) or td % hour != np.timedelta64(0, "ns"):
                raise BadRequest("conditioning lead_time values must be whole hours (got %r)" % (value,))
            hours.append(int(td / hour))
        return hours
    if raw.dtype.kind in "iu":
        return [int(value) for value in raw]
    if raw.dtype.kind == "f":
        hours = []
        for value in raw:
            number = float(value)
            if not np.isfinite(number) or number != int(number):
                raise BadRequest("conditioning lead_time values must be whole hours (got %r)" % (value,))
            hours.append(int(number))
        return hours
    raise BadRequest("conditioning lead_time values must be whole hours (got %r)" % (raw,))


def _lead_positions(ds, needed):
    hours = _lead_hours(ds["lead_time"].values)
    if len(hours) != len(set(hours)):
        raise BadRequest("conditioning lead_time values must be unique (got %s)" % (hours,))
    missing = [hour for hour in needed if hour not in hours]
    if missing:
        raise BadRequest("conditioning lead_time is missing required leads %s (got %s)" % (missing, hours))
    return [hours.index(hour) for hour in needed]


def _singleton_analysis_time(ds):
    """Return the one conditioning analysis time, or None when the file has none."""
    import numpy as np  # noqa: PLC0415

    if "time" not in ds.dims and "time" not in getattr(ds, "coords", {}) and "time" not in ds.variables:
        return None
    raw = np.atleast_1d(np.asarray(ds["time"].values)).reshape(-1)
    if raw.size != 1:
        raise BadRequest("conditioning time must be a single analysis time, got %d values" % raw.size)
    try:
        stamp = np.datetime64(raw[0], "ns")
    except (ValueError, TypeError) as exc:
        raise BadRequest("conditioning time is not a datetime (got %r)" % (raw[0],)) from exc
    if np.isnat(stamp):
        raise BadRequest("conditioning time is not a datetime (got %r)" % (raw[0],))
    return stamp


def _legacy_conditioning_plane(da, forecast_steps, name):
    """Accept one 2-D plane as lead 0h. Dimension names are not required."""
    import numpy as np  # noqa: PLC0415

    values = np.squeeze(np.asarray(da.values))
    if forecast_steps != 1 and values.ndim == 2:
        raise BadRequest(
            "channel %r is a single conditioning plane; a %d-step forecast requires lead_time 0h..%dh"
            % (name, forecast_steps, forecast_steps - 1)
        )
    if values.ndim != 2 or values.shape != (NY, NX):
        raise BadRequest(
            "channel %r must reduce to a 2-D (hrrr_y, hrrr_x) plane, got shape %s" % (name, np.asarray(da.values).shape)
        )
    return values[None]


def _series_for_variable(da, positions, forecast_steps, name):
    """One variable as ``(forecast_steps, NY, NX)``, selected by lead value."""
    import numpy as np  # noqa: PLC0415

    dims = tuple(getattr(da, "dims", ()))
    if "lead_time" not in dims:
        return _legacy_conditioning_plane(da, forecast_steps, name)
    if len(dims) < 2 or dims[-2:] != ("hrrr_y", "hrrr_x"):
        raise BadRequest("channel %r must use dims (..., hrrr_y, hrrr_x), got %s" % (name, dims))
    extra = dims[:-2]
    if extra == ():
        if forecast_steps != 1:
            raise BadRequest(
                "channel %r is a single conditioning plane; a %d-step forecast requires lead_time 0h..%dh"
                % (name, forecast_steps, forecast_steps - 1)
            )
        return np.asarray(da.values)[None]
    if extra == ("time",):
        if int(da.sizes["time"]) != 1:
            raise BadRequest(
                "channel %r time axis must be a single analysis time, got %d values" % (name, da.sizes["time"])
            )
        if forecast_steps != 1:
            raise BadRequest(
                "channel %r is a single conditioning plane; a %d-step forecast requires lead_time 0h..%dh"
                % (name, forecast_steps, forecast_steps - 1)
            )
        return np.asarray(da.isel(time=0).values)[None]
    if extra == ("lead_time",):
        source = da
    elif extra == ("time", "lead_time"):
        if int(da.sizes["time"]) != 1:
            raise BadRequest(
                "channel %r time axis must be a single analysis time, got %d values" % (name, da.sizes["time"])
            )
        source = da.isel(time=0)
    else:
        raise BadRequest("channel %r has unsupported dims %s" % (name, dims))
    if positions is None:
        raise BadRequest("channel %r has a lead_time axis but the dataset has no lead_time coordinate" % name)
    return np.stack([np.asarray(source.isel(lead_time=index).values) for index in positions], axis=0)


def conditioning_series(ds, names, forecast_steps, expected_analysis_time):
    """Return ``((steps, C, NY, NX), analysis_time or None)`` for a GFS file.

    ``expected_analysis_time`` is the state or request analysis time. When the
    conditioning file has its own ``time`` coordinate, the two must match.
    A multi-valued ``time`` is rejected rather than reduced to its last entry.
    """
    import numpy as np  # noqa: PLC0415

    steps = int(forecast_steps)
    _require_variables(ds, names)
    analysis_time = _singleton_analysis_time(ds)
    if analysis_time is not None and expected_analysis_time is not None:
        expected = np.datetime64(expected_analysis_time, "ns")
        if analysis_time != expected:
            raise BadRequest(
                "conditioning analysis time %s does not match the request analysis time %s" % (analysis_time, expected)
            )
    positions = None
    if "lead_time" in ds.dims or "lead_time" in getattr(ds, "coords", {}):
        positions = _lead_positions(ds, list(range(steps)))
    planes = []
    for name in names:
        series = _series_for_variable(ds[name], positions, steps, name)
        if series.shape != (steps, NY, NX):
            raise BadRequest(
                "channel %r has shape %s but StormCast expects (%d, %d, %d) (lead_time, hrrr_y, hrrr_x)"
                % (name, series.shape, steps, NY, NX)
            )
        planes.append(series)
    return np.stack(planes, axis=1), analysis_time
