# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Accuracy metrics for the CorrDiff AIM — CRPS + RMSE (numpy only).

CorrDiff is a generative ENSEMBLE downscaler, so its quality has two faces that a
single deterministic error can't capture:

  * **RMSE of the ensemble mean** — the deterministic skill of the central
    estimate (how far the average map is from the truth).
  * **CRPS (Continuous Ranked Probability Score)** — the proper score for a
    probabilistic/ensemble forecast: it rewards a sharp ensemble that stays
    calibrated and penalises both bias and over/under-dispersion. CRPS reduces to
    the absolute error (MAE) for a single-member "ensemble", so it degrades
    gracefully to a deterministic score at ``num_samples == 1``.

This module is the single source of truth for those metrics: it is shipped in the
AIM image so a later accuracy job can import it. Pure numpy at import time
(xarray is imported lazily only by the NetCDF reader).

Why this matters for tuning: the diffusion knobs (``number_of_steps``, ``solver``)
trade fidelity for speed. The in-container harness ``evaluate`` scores a live
forecast against baked GFS surface truth (ensemble-mean RMSE + CRPS) and gates
on ``golden_rmse.json``. These functions are that scoring surface.
"""

import numpy as np

# CorrDiffTaiwan high-res OUTPUT variables (mrr is output-only). Kept here as the
# default scoring set so callers need not re-derive it.
OUTPUT_VARS = ("mrr", "t2m", "u10m", "v10m")


def rmse(pred, truth):
    """Root-mean-square error between two same-shape fields (scalar, float64)."""
    pred = np.asarray(pred, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if pred.shape != truth.shape:
        raise ValueError("rmse shape mismatch: %s vs %s" % (pred.shape, truth.shape))
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def crps_ensemble(members, truth):
    """Per-point empirical CRPS of an ensemble against a scalar-per-point truth.

    ``members`` is ``(S, ...)`` (S ensemble members over the trailing grid);
    ``truth`` is ``(...)`` (the same grid). Uses the standard estimator

        CRPS = mean_i |x_i - y|  -  1/(2 S^2) * sum_{i,j} |x_i - x_j|

    which reduces to ``|x - y|`` (MAE) for ``S == 1`` (the spread term is 0).
    Returns the per-point CRPS array (shape of ``truth``); the caller reduces
    (e.g. spatial mean). float64 throughout for a stable pairwise sum.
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
        # Pairwise |x_i - x_j| summed over both member axes: (S,1,...) - (1,S,...)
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


def score_variable(candidate, reference):
    """Score one variable's candidate ensemble against a reference field.

    ``candidate`` is ``(S, H, W)`` or ``(H, W)``; ``reference`` is ``(R, H, W)``
    or ``(H, W)``. The reference truth is its ensemble MEAN when it carries a
    sample axis (so a high-fidelity baseline forecast can serve as the reference).
    Returns a dict: ``rmse`` (of the candidate ensemble mean vs truth), ``crps``
    (spatial-mean of the candidate ensemble CRPS), ``nrmse`` (rmse normalised by
    the truth's spatial std — comparable across variables), ``ref_std``, and
    ``n_members``.
    """
    cand = _as_members(candidate)
    ref = _as_members(reference)
    truth = ref.mean(axis=0)
    cand_mean = cand.mean(axis=0)
    err = rmse(cand_mean, truth)
    ref_std = float(np.std(truth))
    return {
        "rmse": err,
        "crps": float(np.mean(crps_ensemble(cand, truth))),
        "nrmse": (err / ref_std) if ref_std > 0 else None,
        "ref_std": ref_std,
        "n_members": int(cand.shape[0]),
    }


def compare_forecasts(candidate, reference, variables=None):
    """Score every shared variable of a candidate forecast against a reference.

    ``candidate`` / ``reference`` are ``{var_name: ndarray}`` (arrays ``(S,H,W)``
    or ``(H,W)``). Returns ``{var_name: score_variable(...)}`` over ``variables``
    (default: the intersection, in ``OUTPUT_VARS`` order where possible).
    """
    if variables is None:
        shared = set(candidate) & set(reference)
        variables = [v for v in OUTPUT_VARS if v in shared] + sorted(shared - set(OUTPUT_VARS))
    out = {}
    for v in variables:
        if v not in candidate or v not in reference:
            raise KeyError("variable %r missing from candidate or reference" % v)
        out[v] = score_variable(candidate[v], reference[v])
    return out


def load_forecast(path, variables=None):
    """Read a CorrDiff forecast NetCDF into ``{var: ndarray}`` (xarray, lazy).

    Collapses a length-1 leading ``time`` (or other stray singleton) and returns
    each variable as ``(sample, y, x)`` when a ``sample`` axis is present, else
    ``(y, x)`` — exactly what ``compare_forecasts`` expects.
    """
    import xarray as xr  # noqa: PLC0415

    ds = xr.open_dataset(path)
    try:
        names = variables or [str(v) for v in ds.data_vars]
        data = {}
        for v in names:
            da = ds[v]
            for d in list(da.dims):
                if d not in ("sample", "y", "x") and da.sizes[d] == 1:
                    da = da.isel({d: 0})
            if "sample" in da.dims:
                da = da.transpose("sample", "y", "x")
            else:
                da = da.transpose("y", "x")
            data[v] = np.asarray(da.values, dtype="float64")
        return data
    finally:
        ds.close()
