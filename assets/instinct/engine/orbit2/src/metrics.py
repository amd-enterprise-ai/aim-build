# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Accuracy metrics for real-data evaluation. Synthetic in-container validation
# remains structure-only; these functions compare candidate output against a
# reference or ground truth.
#
# Two supported output families:
#   * ENSEMBLE / diagnostic downscaler (CorrDiff dx): output carries a `sample`
#     axis. Score CRPS (the proper ensemble score; reduces to MAE for 1 member)
#     + ensemble-mean RMSE.
#   * DETERMINISTIC / prognostic forecaster (StormCast px): output carries a
#     `lead_time` axis (no ensemble). Score RMSE + ACC (anomaly correlation) PER
#     LEAD TIME so the autoregressive error growth (compounding) is visible — the
#     1-step benchmark never exercises it, so this is where fewer sampler_steps /
#     bf16 autocast actually show up.
#
# ORBIT-2 is the DETERMINISTIC arm: one instantaneous (lat, lon) map, no `sample`
# axis and no `lead_time` axis, so score_deterministic_variable treats it as a
# single lead and the ensemble half below is unused for this model. It is kept so
# a future ensemble sibling in this vertical does not have to re-derive CRPS.
#
# Pure numpy — no torch / earth2studio / xarray at import time (xarray is imported
# lazily only by the NetCDF reader), so it stays cheap for the CPU unit tier and
# is safe to unit-test the math without a GPU.

import math

import numpy as np

# ORBIT-2's OUTPUT variable set, used as the default scoring order. The published
# global fine-tune emits exactly ONE field — it is a precipitation downscaler, and
# `out_variables` must be a subset of `in_variables` (upstream's find_var_index
# looks each output name up in the input list). Kept in lockstep with
# model_runner.OUT_VARIABLES; tests/test_metrics.py pins them equal so a future
# multi-variable checkpoint cannot leave this stale.
#
# UNITS: the served field is physical mm/day (model_runner applies expm1, the
# analytic inverse of upstream's input LogTransform). Upstream's own Denormalize
# is the IDENTITY on precipitation and scores in log1p space, so a comparison
# against published ORBIT-2 numbers must re-apply log1p first.
OUTPUT_VARS = ("total_precipitation_24hr",)


# --------------------------------------------------------------------------- #
# shared
# --------------------------------------------------------------------------- #
def rmse(pred, truth):
    """Root-mean-square error between two same-shape fields (scalar, float64)."""
    pred = np.asarray(pred, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if pred.shape != truth.shape:
        raise ValueError("rmse shape mismatch: %s vs %s" % (pred.shape, truth.shape))
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def _nanmean(values):
    """Mean ignoring NaNs; returns NaN for an all-NaN/empty list (no warning)."""
    finite = [v for v in values if not math.isnan(v)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


# --------------------------------------------------------------------------- #
# ENSEMBLE family (diagnostic downscaler — CorrDiff): CRPS + ensemble-mean RMSE
# --------------------------------------------------------------------------- #
def crps_ensemble(members, truth):
    """Per-point empirical CRPS of an ensemble against a scalar-per-point truth.

    ``members`` is ``(S, ...)`` (S ensemble members over the trailing grid);
    ``truth`` is ``(...)``. Standard estimator

        CRPS = mean_i |x_i - y| - 1/(2 S^2) * sum_{i,j} |x_i - x_j|

    which reduces to ``|x - y|`` (MAE) for ``S == 1`` (spread term 0). Returns the
    per-point CRPS array (shape of ``truth``); the caller reduces (e.g. spatial
    mean). float64 throughout for a stable pairwise sum.
    """
    members = np.asarray(members, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if members.ndim < 1:
        raise ValueError("members must have a leading sample axis")
    if members.shape[1:] != truth.shape:
        raise ValueError("crps grid mismatch: members %s vs truth %s" % (members.shape[1:], truth.shape))
    s = members.shape[0]
    skill = np.mean(np.abs(members - truth[None, ...]), axis=0)
    if s > 1:
        pairwise = np.abs(members[:, None, ...] - members[None, :, ...])
        spread = pairwise.sum(axis=(0, 1)) / (2.0 * s * s)
    else:
        spread = np.zeros_like(skill)
    return skill - spread


def _as_members(arr):
    """Coerce a field to ``(S, H, W)`` — a bare ``(H, W)`` becomes a 1-member set."""
    arr = np.asarray(arr, dtype="float64")
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim == 3:
        return arr
    raise ValueError("expected a (y, x) or (sample, y, x) field, got shape %s" % (arr.shape,))


def score_ensemble_variable(candidate, reference):
    """Score one variable's candidate ensemble against a reference field.

    ``candidate`` / ``reference`` are ``(S, H, W)`` or ``(H, W)``. The reference
    truth is its ensemble MEAN when it carries a sample axis (so a high-fidelity
    baseline forecast can serve as the reference). Returns ``rmse`` (ensemble mean
    vs truth), ``crps`` (spatial-mean of the ensemble CRPS), ``nrmse`` (rmse /
    truth spatial std), ``ref_std``, ``n_members``.
    """
    cand = _as_members(candidate)
    ref = _as_members(reference)
    truth = ref.mean(axis=0)
    err = rmse(cand.mean(axis=0), truth)
    ref_std = float(np.std(truth))
    return {
        "rmse": err,
        "crps": float(np.mean(crps_ensemble(cand, truth))),
        "nrmse": (err / ref_std) if ref_std > 0 else float("nan"),
        "ref_std": ref_std,
        "n_members": int(cand.shape[0]),
    }


# --------------------------------------------------------------------------- #
# DETERMINISTIC family (prognostic forecaster — StormCast): RMSE + ACC per lead
# --------------------------------------------------------------------------- #
def acc(pred, truth, climatology=None):
    """Anomaly Correlation Coefficient between two same-shape fields (scalar).

    ACC = sum(a_p a_t) / sqrt(sum(a_p^2) sum(a_t^2)) over anomalies
    ``a = field - climatology``. ``climatology`` may be scalar or a broadcastable
    field; when ``None`` the reference's spatial MEAN is used as a scalar
    climatology (a centered pattern correlation — a real gridded climatology is
    the deferred upgrade). Returns a value in ``[-1, 1]``, or NaN when an anomaly
    field has zero variance (a constant field has no pattern to correlate).
    """
    pred = np.asarray(pred, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if pred.shape != truth.shape:
        raise ValueError("acc shape mismatch: %s vs %s" % (pred.shape, truth.shape))
    clim = float(np.mean(truth)) if climatology is None else np.asarray(climatology, dtype="float64")
    ap = pred - clim
    at = truth - clim
    den = np.sqrt(np.sum(ap * ap) * np.sum(at * at))
    return float(np.sum(ap * at) / den) if den > 0 else float("nan")


def _as_leads(arr):
    """Coerce a field to ``(L, H, W)`` — a bare ``(H, W)`` becomes a 1-lead stack."""
    arr = np.asarray(arr, dtype="float64")
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim == 3:
        return arr
    raise ValueError("expected a (y, x) or (lead_time, y, x) field, got shape %s" % (arr.shape,))


def score_deterministic_variable(candidate, reference, climatology=None):
    """Score one variable's rollout, PER LEAD TIME, against a reference.

    ``candidate`` / ``reference`` are ``(L, H, W)`` (lead_time-leading) or a bare
    ``(H, W)`` single field. Leads are aligned by index and truncated to the
    shorter rollout. Returns per-lead ``rmse`` / ``nrmse`` / ``acc`` lists plus
    roll-up summaries: the mean over leads and the FINAL-lead value (end-of-
    rollout skill — the number to rank a speed/quality trade-off on).
    ``rmse_mean`` includes lead 0h (the IC), ~0 when candidate and reference share
    the initial condition (vs-baseline mode).
    """
    cand = _as_leads(candidate)
    ref = _as_leads(reference)
    n = min(cand.shape[0], ref.shape[0])
    if n == 0:
        raise ValueError("no lead times to score")
    rmses, nrmses, accs = [], [], []
    for i in range(n):
        std = float(np.std(ref[i]))
        e = rmse(cand[i], ref[i])
        rmses.append(e)
        nrmses.append((e / std) if std > 0 else float("nan"))
        accs.append(acc(cand[i], ref[i], climatology))
    return {
        "n_leads": n,
        "rmse": rmses,
        "nrmse": nrmses,
        "acc": accs,
        "rmse_mean": float(np.mean(rmses)),
        "rmse_final": float(rmses[-1]),
        "nrmse_mean": _nanmean(nrmses),
        "nrmse_final": float(nrmses[-1]),
        "acc_mean": _nanmean(accs),
        "acc_final": float(accs[-1]),
    }


# --------------------------------------------------------------------------- #
# dispatch + I/O
# --------------------------------------------------------------------------- #
def compare_forecasts(candidate, reference, kind, variables=None, climatology=None):
    """Score every shared variable of a candidate against a reference.

    ``candidate`` / ``reference`` are ``{var_name: ndarray}``. ``kind`` is
    ``"ensemble"`` (CRPS + ensemble-mean RMSE) or ``"deterministic"`` (per-lead
    RMSE + ACC). ``climatology`` (deterministic only) is an optional
    ``{var: field-or-scalar}`` map. Returns ``{var_name: <score dict>}`` over
    ``variables`` (default: intersection, in ``OUTPUT_VARS`` order where possible).
    """
    if variables is None:
        shared = set(candidate) & set(reference)
        variables = [v for v in OUTPUT_VARS if v in shared] + sorted(shared - set(OUTPUT_VARS))
    out = {}
    for v in variables:
        if v not in candidate or v not in reference:
            raise KeyError("variable %r missing from candidate or reference" % v)
        if kind == "ensemble":
            out[v] = score_ensemble_variable(candidate[v], reference[v])
        elif kind == "deterministic":
            clim = None if climatology is None else climatology.get(v)
            out[v] = score_deterministic_variable(candidate[v], reference[v], climatology=clim)
        else:
            raise ValueError("kind must be 'ensemble' or 'deterministic', got %r" % (kind,))
    return out


def load_forecast(path, variables=None):
    """Read a weather forecast NetCDF into ``({var: ndarray}, kind)`` (xarray, lazy).

    Auto-detects the family from the dims: a ``sample`` axis -> ``"ensemble"``
    (arrays returned as ``(sample, y, x)``); a ``lead_time`` axis ->
    ``"deterministic"`` (arrays as ``(lead_time, <grid>)``); neither -> a bare
    ``(<grid>)`` field (kind ``"deterministic"``, treated as a single lead).
    Collapses a length-1 ``time`` (or other stray singleton). The two trailing
    spatial dims are taken positionally, so this works for regular ``(y, x)`` and
    curvilinear ``(hrrr_y, hrrr_x)`` grids alike.
    """
    import xarray as xr  # noqa: PLC0415

    ds = xr.open_dataset(path)
    try:
        names = variables or [str(v) for v in ds.data_vars]
        kind = "deterministic"
        data = {}
        for v in names:
            da = ds[v]
            lead_like = [d for d in da.dims if d == "lead_time"]
            sample_like = [d for d in da.dims if d == "sample"]
            keep = set(sample_like) | set(lead_like)
            spatial = [d for d in da.dims if d not in keep and da.sizes[d] > 1][-2:]
            for d in list(da.dims):
                if d not in keep and d not in spatial and da.sizes[d] == 1:
                    da = da.isel({d: 0})
            if sample_like:
                kind = "ensemble"
                da = da.transpose("sample", *spatial)
            elif lead_like:
                da = da.transpose("lead_time", *spatial)
            else:
                da = da.transpose(*spatial)
            data[v] = np.asarray(da.values, dtype="float64")
        return data, kind
    finally:
        ds.close()
