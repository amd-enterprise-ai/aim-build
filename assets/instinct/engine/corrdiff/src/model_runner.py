# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CorrDiff (CorrDiffTaiwan) model runner — the only file with real model code.

CorrDiff is a generative-downscaling diagnostic (`dx`) diffusion model: it maps a
coarse 12-variable regular lat/lon field to a high-resolution 4-variable
(mrr, t2m, u10m, v10m) curvilinear map, drawing an ensemble of `number_of_samples`
stochastic posterior samples that widen the output `sample` axis. There is no
autoregressive roll-out, so `forecast_steps` is ignored.

Output dims follow earth2studio's CorrDiff convention: ``(time, sample, y, x)``.
``time`` is the analysis (valid) time of the coarse input — a length-1 dimension.
CorrDiff is instantaneous, so there is no ``lead_time`` axis. The low-level
``_forward`` path drops that leading coordinate, so we re-attach ``time`` here.

The two networks come from NVIDIA's NGC package (``checkpoints.resolve``: a
mounted directory first, else only the checkpoint members of the package,
downloaded into ``AIM_CACHE_PATH``). The output grid and the normalization
statistics come from ``taiwan_metadata``, which derives them from public data,
so the package's CC BY-NC-ND sample dataset is never downloaded or read. The
synthetic path builds a coarse input with ``grids.make_downscale_pair`` and
calls ``_forward`` directly. Real requests decode ``input_netcdf_b64`` into the
same coarse tensor.

CorrDiffTaiwan._forward derives one diffusion seed per member from the model's
``seed`` attribute and returns ``mean_hr + res_hr``. Distinct per-member seeds
produce distinct ensemble members; the request ``seed`` fixes the noise of the
whole ensemble. GPU kernels are not bit-deterministic, so a repeated request
agrees to floating-point noise rather than bit for bit.
"""

import base64
import binascii
import os
import tempfile
import threading

import checkpoints
import config
import data_utils
import grids
import taiwan_metadata
from device import select_torch_device
from errors import BadRequest

# CorrDiffTaiwan coarse INPUT variable set (12), re-derived from
# earth2studio/models/dx/corrdiff.py `VARIABLES` (order matters — it is the
# model's channel order). Output set is independent (mrr is output-only).
INPUT_VARS = (
    "tcwv",
    "z500",
    "t500",
    "u500",
    "v500",
    "z850",
    "t850",
    "u850",
    "v850",
    "t2m",
    "u10m",
    "v10m",
)
OUTPUT_VARS = ("mrr", "t2m", "u10m", "v10m")

# CorrDiffTaiwan input grid: lat = linspace(19.25, 28, 36), lon =
# linspace(116, 126, 40, endpoint=False) — 36 x 40 coarse regular grid.
# _forward interpolates from these axes whatever coordinates the caller's array
# had, so a real input is checked against them before inference.
IN_NY = 36
IN_NX = 40
IN_LAT = (19.25, 28.0)
IN_LON = (116.0, 126.0)
# Coordinates stored as float32 differ from the float64 grid by about 1e-5 degrees.
GRID_ATOL_DEG = 1e-3


def _input_grid():
    import numpy as np  # noqa: PLC0415

    return np.linspace(*IN_LAT, IN_NY), np.linspace(*IN_LON, IN_NX, endpoint=False)


def _span(values):
    """``"first..last"`` of an ascending coordinate."""
    return "%.2f..%.2f" % (values[0], values[-1]) if values.size else "empty"


def _build_model():
    """CorrDiffTaiwan from the NGC checkpoints and the public grid and statistics.

    The networks are set up as ``CorrDiffTaiwan.load_model`` sets them up; only
    the source of the grid and statistics differs.
    """
    import torch  # noqa: PLC0415
    from earth2studio.models.dx import CorrDiffTaiwan  # noqa: PLC0415
    from physicsnemo.diffusion.preconditioners.legacy import EDMPrecondSR  # noqa: PLC0415
    from physicsnemo.models.diffusion_unets import UNet  # noqa: PLC0415

    ckpt_dir = checkpoints.resolve(config.CACHE_DIR)
    nets = []
    for cls, name in ((EDMPrecondSR, "diffusion.mdlus"), (UNet, "regression.mdlus")):
        net = cls.from_checkpoint(os.path.join(ckpt_dir, name), override_args={"use_apex_gn": False})
        net.use_fp16, net.profile_mode = True, False
        nets.append(net.eval().to(memory_format=torch.channels_last))
    torch._dynamo.config.cache_size_limit = 264
    torch._dynamo.reset()

    def column(values):
        return torch.as_tensor(values, dtype=torch.float32).view(-1, 1, 1)

    lat, lon = taiwan_metadata.output_grid()
    return CorrDiffTaiwan(
        nets[0],
        nets[1],
        column(taiwan_metadata.INPUT_CENTER),
        column(taiwan_metadata.INPUT_SCALE),
        column(taiwan_metadata.OUTPUT_CENTER),
        column(taiwan_metadata.OUTPUT_SCALE),
        torch.as_tensor(lat, dtype=torch.float32),
        torch.as_tensor(lon, dtype=torch.float32),
    )


class WeatherRunner:
    """CorrDiffTaiwan runner, loaded once and reused across requests.

    Model and weights load on ``ensure_loaded`` (the service calls it at
    startup) or on the first forecast, so importing this module stays cheap for
    the CPU unit tier. The ensemble knobs live on the shared model, so a lock
    serializes each request's configure-and-forward.
    """

    def __init__(self):
        self._model = None
        self._device = None
        self._lock = threading.Lock()

    def ensure_loaded(self):
        """Load the checkpoint if it is not already loaded."""
        with self._lock:
            return self._ensure_model()

    # ----- model load (once) -------------------------------------------- #
    def _resolve_device(self):
        import torch  # noqa: PLC0415

        return select_torch_device(bool(torch.cuda.is_available()))

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        self._device = self._resolve_device()
        model = _build_model().to(self._device)
        self._model = model
        return model

    # ----- input assembly ------------------------------------------------ #
    def _synthetic_coarse(self, num_samples):
        import numpy as np  # noqa: PLC0415

        coarse, _coarse_coords, _fine, _fine_coords = grids.make_downscale_pair(
            input_vars=INPUT_VARS,
            output_vars=OUTPUT_VARS,
            in_ny=IN_NY,
            in_nx=IN_NX,
            num_samples=num_samples,
        )
        return np.stack([coarse[v] for v in INPUT_VARS], axis=0)  # (12, 36, 40)

    def _coarse_from_netcdf_b64(self, input_netcdf_b64, init_time=""):
        import xarray as xr  # noqa: PLC0415

        try:
            raw = base64.b64decode(input_netcdf_b64)
        except (binascii.Error, ValueError) as exc:
            raise BadRequest("input_netcdf_b64 is not valid base64: %s" % exc) from exc
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as fh:
            fh.write(raw)
            path = fh.name
        ds = None
        try:
            try:
                ds = xr.open_dataset(path)
            except (OSError, ValueError) as exc:
                raise BadRequest("input_netcdf_b64 could not be read as NetCDF: %s" % exc) from exc
            missing = [v for v in INPUT_VARS if v not in ds.variables]
            if missing:
                raise BadRequest("input_netcdf_b64 missing CorrDiff input variables: %s" % missing)
            arr = self._coarse_on_input_grid(ds)
            # Resolve the analysis time WHILE the dataset is open (explicit arg >
            # the input's own time coord > epoch) so the output carries a valid
            # `time` dimension anchored at the coarse field's valid time.
            valid_time = self._resolve_init_time(ds, init_time)
        finally:
            if ds is not None:
                ds.close()
            try:
                os.unlink(path)
            except OSError as exc:
                # A leftover temp file should not fail the request, but should be observable.
                print("Warning: failed to remove temporary file %s: %s" % (path, exc))
        return arr, valid_time

    @staticmethod
    def _coarse_on_input_grid(ds):
        """Stack the input variables as a ``(12, 36, 40)`` array on the model's input grid.

        Each variable needs ``lat`` and ``lon`` dimensions with coordinates on
        CorrDiffTaiwan's input grid, in any dimension order and either latitude
        direction. Any other dimension (such as ``time``) must have length 1.
        """
        import numpy as np  # noqa: PLC0415

        want_lat, want_lon = _input_grid()
        planes = []
        for name in INPUT_VARS:
            da = ds[name]
            if not all(axis in da.dims and axis in da.coords for axis in ("lat", "lon")):
                raise BadRequest(
                    "input variable %r needs lat and lon dimensions with coordinates (got dims %s)"
                    % (name, list(da.dims))
                )
            extra = [d for d in da.dims if d not in ("lat", "lon")]
            if any(da.sizes[d] != 1 for d in extra):
                raise BadRequest(
                    "input variable %r has dimensions other than lat and lon that are not length 1: %s"
                    % (name, {d: int(da.sizes[d]) for d in extra})
                )
            if da.dtype.kind not in "iuf":
                raise BadRequest("input variable %r must be numeric (got dtype %s)" % (name, da.dtype))
            da = da.squeeze(extra, drop=True).transpose("lat", "lon")
            try:
                da = da.sortby(["lat", "lon"])
                lat = np.asarray(da["lat"].values, dtype="float64")
                lon = np.asarray(da["lon"].values, dtype="float64")
                values = np.asarray(da.values, dtype="float32")
            except (OSError, TypeError, ValueError) as exc:
                raise BadRequest("input variable %r could not be read: %s" % (name, exc)) from exc
            on_grid = (
                lat.shape == want_lat.shape
                and lon.shape == want_lon.shape
                and np.allclose(lat, want_lat, rtol=0.0, atol=GRID_ATOL_DEG)
                and np.allclose(lon, want_lon, rtol=0.0, atol=GRID_ATOL_DEG)
            )
            if not on_grid:
                raise BadRequest(
                    "input variable %r is not on CorrDiff's %dx%d input grid (lat %s, lon %s every 0.25 degrees); "
                    "got %d lat (%s) and %d lon (%s)"
                    % (
                        name,
                        IN_NY,
                        IN_NX,
                        _span(want_lat),
                        _span(want_lon),
                        lat.size,
                        _span(lat),
                        lon.size,
                        _span(lon),
                    )
                )
            planes.append(values)
        return np.stack(planes, axis=0)

    def _resolve_init_time(self, ds, init_time):
        """Analysis (valid) time: explicit arg > input NetCDF time coord > epoch.

        Precedence: a caller-supplied ``init_time`` (ISO 8601) wins, and a
        malformed one is rejected; else a ``time`` / ``valid_time`` /
        ``init_time`` coordinate on the input coarse NetCDF (what the producer
        embeds from its GFS analysis time); else a nominal epoch so the output
        always carries a valid, length-1 ``time`` dimension. ``ds`` may be
        ``None`` (the synthetic build-smoke has no input dataset to inspect).
        """
        import numpy as np  # noqa: PLC0415

        if init_time:
            try:
                parsed = np.datetime64(str(init_time), "ns")
            except (ValueError, TypeError) as exc:
                raise BadRequest("init_time must be a valid ISO 8601 datetime (got %r)" % init_time) from exc
            if np.isnat(parsed):
                raise BadRequest("init_time must be a valid ISO 8601 datetime (got %r)" % init_time)
            return parsed
        if ds is not None:
            for name in ("time", "valid_time", "init_time"):
                if name in ds.variables or name in getattr(ds, "coords", {}):
                    try:
                        vals = np.atleast_1d(np.asarray(ds[name].values))
                        stamp = np.datetime64(vals[-1], "ns")
                    except (ValueError, TypeError, KeyError, IndexError):
                        continue
                    if not np.isnat(stamp):
                        return stamp
        return np.datetime64("1970-01-01T00:00:00", "ns")

    def _run_forward(self, coarse, num_samples, seed):
        """Configure the shared model for this request and run one ensemble draw.

        Returns ``(arr, lat2d, lon2d)``: the ``(num_samples, C_out, H, W)``
        output on the CPU plus the model's 2-D output grid. Held under the lock
        because the knobs are attributes of the one shared model.
        """
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        with self._lock:
            model = self._ensure_model()
            # _forward reads these per call. num_samples widens the `sample`
            # axis; seed fixes every member's diffusion draw.
            model.number_of_samples = num_samples
            model.number_of_steps = int(config.NUMBER_OF_STEPS)
            model.solver = config.SOLVER
            model.seed = seed

            x = torch.from_numpy(np.ascontiguousarray(coarse)).float().to(self._device)
            # Low-level forward: bypasses __call__/data-source, emits every
            # ensemble member. Output is (num_samples, C_out, H_out, W_out).
            out = model._forward(x)
            arr = out.detach().to("cpu").float().numpy()
            try:
                lat2d = np.asarray(model.out_lat.detach().to("cpu").numpy())
                lon2d = np.asarray(model.out_lon.detach().to("cpu").numpy())
            except AttributeError as exc:
                print(f"Warning: omitting lat/lon coords (no output grid buffer): {exc}")
                lat2d = lon2d = None
        return arr, lat2d, lon2d

    # ----- forecast ------------------------------------------------------ #
    def forecast_to_file(
        self,
        synthetic=True,
        input_netcdf_b64="",
        forecast_steps=1,  # ignored: CorrDiff is diagnostic (no roll-out)
        conditioning_netcdf_b64="",  # not applicable to a diagnostic downscaler
        num_samples=1,
        out_path=None,
        init_time="",
        seed=0,
    ):
        import numpy as np  # noqa: PLC0415

        n = config.require_num_samples(num_samples)
        seed = config.require_seed(seed)

        if synthetic:
            coarse = self._synthetic_coarse(n)
            # No input dataset on the synthetic path; honour an explicit
            # init_time, else fall back to epoch.
            valid_time = self._resolve_init_time(None, init_time)
        else:
            if not input_netcdf_b64:
                raise BadRequest("synthetic=False requires input_netcdf_b64 to be provided")
            coarse, valid_time = self._coarse_from_netcdf_b64(input_netcdf_b64, init_time)

        arr, lat2d, lon2d = self._run_forward(coarse, n, seed)
        if arr.ndim != 4:
            raise RuntimeError("CorrDiff _forward returned unexpected shape %s" % (arr.shape,))
        n_out, c_out, h_out, w_out = arr.shape

        # Output coords from the model's ACTUAL curvilinear output grid; robust to
        # the model's internal grid crop (do not hardcode a size). If the grid
        # buffer shape doesn't match the tensor (unexpected), omit the 2-D
        # lat/lon coords rather than fail — the sample/y/x dims still stand.
        # `time` is the analysis (valid) time of the coarse input — a length-1
        # leading dim, mirroring earth2studio's written CorrDiff output (run.py
        # prepends `time`). CorrDiff is instantaneous, so there is NO lead_time.
        fine_coords = {
            "time": np.array([np.datetime64(valid_time, "ns")]),
            "sample": np.arange(n_out),
            "y": np.arange(h_out),
            "x": np.arange(w_out),
        }
        if lat2d is not None and lat2d.shape == (h_out, w_out) and lon2d.shape == (h_out, w_out):
            fine_coords["lat"] = (("y", "x"), lat2d)
            fine_coords["lon"] = (("y", "x"), lon2d)
        elif lat2d is not None:
            print("Warning: omitting lat/lon coords (grid %s does not match output %s)" % (lat2d.shape, (h_out, w_out)))

        # arr[:, i] is (sample, y, x); [None] adds the length-1 `time` axis first.
        data_vars = {v: (("time", "sample", "y", "x"), arr[:, i][None]) for i, v in enumerate(OUTPUT_VARS)}
        result = data_utils.save_netcdf(out_path, data_vars, fine_coords)

        result["sample_diagnostics"] = self._member_diagnostics(arr)
        result["device"] = self._device
        return result

    @staticmethod
    def _member_diagnostics(arr):
        """Evidence that the N ensemble members are genuinely distinct posterior
        draws. arr is (n, C_out, H, W)."""
        import numpy as np  # noqa: PLC0415

        n = int(arr.shape[0])
        # Spatial mean of the first output channel (mrr) per member — a cheap,
        # human-readable per-member fingerprint.
        per_member_mean = [float(np.mean(arr[s, 0])) for s in range(n)]
        if n > 1:
            # Max absolute difference between member 0 and every other member,
            # across all output variables/pixels.
            max_abs_pairwise_diff = float(np.max(np.abs(arr[1:] - arr[0:1])))
        else:
            max_abs_pairwise_diff = 0.0
        return {
            "axis_len": n,
            "per_member_mean_mrr": per_member_mean,
            "max_abs_pairwise_diff": max_abs_pairwise_diff,
            "members_distinct": bool(n > 1 and max_abs_pairwise_diff > 1e-6),
        }
