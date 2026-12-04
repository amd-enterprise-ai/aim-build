# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Accuracy metrics for the StormCast AIM — RMSE + ACC over the rollout (numpy only).

StormCast is a prognostic diffusion model. A request can draw several
stochastic members on a ``sample`` axis. Golden evaluation and this module
score one member: a length-1 ``sample`` axis is removed, and a longer axis is
rejected, so the one-member benchmark stays a per-lead comparison. The question
is "how far has this member drifted from truth at +1h, +2h, ..., +Nh?" and the
metrics that matter are:

  * **RMSE** — root-mean-square error of a field vs the reference, per lead time.
    Scored at EACH lead so the autoregressive error growth (compounding) is
    visible, not hidden behind a single roll-up.
  * **ACC (Anomaly Correlation Coefficient)** — the pattern-skill score standard
    in NWP verification: correlation of the forecast and reference ANOMALIES
    (departures from climatology). A perfect pattern match is 1.0; no skill is
    ~0. A true ACC needs a real climatology field; when none is supplied this
    module falls back to each field's spatial-mean as a scalar climatology, i.e.
    a CENTERED pattern correlation — a defensible surrogate that still captures
    pattern skill (a proper gridded climatology is the notably deferred upgrade).

This module is the single source of truth for those metrics: it is shipped in the
AIM image (``app/src/``), so it is importable both by the companion accuracy tool
(``tools/eval_accuracy.py``) and, if a future base-harness seam wants automated
per-combo accuracy, by the harness in-container. Pure numpy — no torch /
earth2studio / xarray at import time (xarray is imported lazily only by the
NetCDF reader), so it stays cheap for the CPU unit tier.

Why this matters for tuning: the diffusion knobs (``sampler_steps`` and the bf16
``autocast`` toggle) trade fidelity for speed. The in-container harness
``evaluate`` scores a 1-step real rollout against baked HRRR t+1h truth; fewer
``sampler_steps`` or bf16 ``autocast`` show up as RMSE drift vs the golden JSON.
A multi-step rollout still compounds error beyond that 1-step gate — use this
module when scoring a longer candidate trajectory.
"""

import math

import numpy as np

# StormCast headline scoring set: the interpretable surface fields + the
# radar-reflectivity channel. The full state is 99 channels across wildly
# different scales; nRMSE/ACC handle scale, but this subset is the meaningful
# headline. Callers can override to score any/all channels.
HEADLINE_VARS = ("u10m", "v10m", "t2m", "msl", "refc")


def rmse(pred, truth):
    """Root-mean-square error between two same-shape fields (scalar, float64)."""
    pred = np.asarray(pred, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if pred.shape != truth.shape:
        raise ValueError("rmse shape mismatch: %s vs %s" % (pred.shape, truth.shape))
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def acc(pred, truth, climatology=None):
    """Anomaly Correlation Coefficient between two same-shape fields (scalar).

    ACC = sum(a_p * a_t) / sqrt(sum(a_p^2) * sum(a_t^2)) over the anomalies
    ``a = field - climatology``. ``climatology`` may be a scalar or a field
    broadcastable to the inputs and is shared by both fields. When ``None``,
    each field is centered by its own spatial mean (a centered pattern
    correlation — see the module docstring). Returns a value in ``[-1, 1]``, or
    NaN when an anomaly field has zero variance (a constant field has no pattern
    to correlate).
    """
    pred = np.asarray(pred, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if pred.shape != truth.shape:
        raise ValueError("acc shape mismatch: %s vs %s" % (pred.shape, truth.shape))
    if climatology is None:
        ap = pred - np.mean(pred)
        at = truth - np.mean(truth)
    else:
        clim = np.asarray(climatology, dtype="float64")
        ap = pred - clim
        at = truth - clim
    den = np.sqrt(np.sum(ap * ap) * np.sum(at * at))
    if den <= 0:
        return float("nan")
    return float(np.sum(ap * at) / den)


def _nanmean(values):
    """Mean ignoring NaNs; returns NaN for an all-NaN/empty list (no warning)."""
    finite = [v for v in values if not math.isnan(v)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def _as_leads(arr):
    """Coerce a field to ``(L, H, W)`` — a bare ``(H, W)`` becomes a 1-lead stack."""
    arr = np.asarray(arr, dtype="float64")
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim == 3:
        return arr
    raise ValueError("expected a (y, x) or (lead_time, y, x) field, got shape %s" % (arr.shape,))


def score_field(candidate, reference, climatology=None):
    """Score a single 2-D field pair -> ``{rmse, nrmse, acc, ref_std}``.

    ``nrmse`` normalises RMSE by the reference field's spatial std so scores are
    comparable across variables (NaN when the reference is constant).
    """
    cand = np.asarray(candidate, dtype="float64")
    ref = np.asarray(reference, dtype="float64")
    err = rmse(cand, ref)
    ref_std = float(np.std(ref))
    return {
        "rmse": err,
        "nrmse": (err / ref_std) if ref_std > 0 else float("nan"),
        "acc": acc(cand, ref, climatology),
        "ref_std": ref_std,
    }


def score_variable(candidate, reference, climatology=None):
    """Score one variable's rollout, PER LEAD TIME, against a reference.

    ``candidate`` / ``reference`` are ``(L, H, W)`` (lead_time-leading) or a bare
    ``(H, W)`` single field. Leads are aligned by index and truncated to the
    shorter rollout. Returns the per-lead ``rmse`` / ``nrmse`` / ``acc`` lists
    (so the autoregressive error growth is explicit) plus roll-up summaries: the
    mean over leads and the FINAL-lead value (the end-of-rollout skill, the key
    number to rank a speed/quality trade-off on). ``rmse_mean`` includes lead 0h
    (the initial condition), which is trivially ~0 when candidate and reference
    share the IC (vs-baseline mode).
    """
    cand = _as_leads(candidate)
    ref = _as_leads(reference)
    n = min(cand.shape[0], ref.shape[0])
    if n == 0:
        raise ValueError("no lead times to score")
    rmses, nrmses, accs = [], [], []
    for i in range(n):
        s = score_field(cand[i], ref[i], climatology)
        rmses.append(s["rmse"])
        nrmses.append(s["nrmse"])
        accs.append(s["acc"])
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


def compare_forecasts(candidate, reference, variables=None, climatology=None):
    """Score every shared variable of a candidate rollout against a reference.

    ``candidate`` / ``reference`` are ``{var_name: ndarray}`` (arrays ``(L,H,W)``
    or ``(H,W)``). ``climatology`` is an optional ``{var_name: field-or-scalar}``
    map (per-variable) — a variable absent from it falls back to the spatial-mean
    surrogate. Returns ``{var_name: score_variable(...)}`` over ``variables``
    (default: the intersection, in ``HEADLINE_VARS`` order where possible).
    """
    if variables is None:
        shared = set(candidate) & set(reference)
        variables = [v for v in HEADLINE_VARS if v in shared] + sorted(shared - set(HEADLINE_VARS))
    out = {}
    for v in variables:
        if v not in candidate or v not in reference:
            raise KeyError("variable %r missing from candidate or reference" % v)
        clim = None if climatology is None else climatology.get(v)
        out[v] = score_variable(candidate[v], reference[v], climatology=clim)
    return out


def load_forecast(path, variables=None):
    """Read one StormCast member into ``{var: ndarray}`` (xarray, lazy).

    Forecasts are ``(time, lead_time, sample, hrrr_y, hrrr_x)``. A length-1
    ``sample`` axis, and the length-1 analysis ``time``, are removed so the
    one-member golden evaluation still sees ``(lead_time, hrrr_y, hrrr_x)``.
    A longer ``sample`` axis is rejected.
    """
    import xarray as xr  # noqa: PLC0415

    grid = ("lead_time", "hrrr_y", "hrrr_x")
    ds = xr.open_dataset(path)
    try:
        names = variables or [str(v) for v in ds.data_vars]
        data = {}
        for v in names:
            da = ds[v]
            if "sample" in da.dims and int(da.sizes["sample"]) != 1:
                raise ValueError(
                    "variable %r has sample length %d; golden scoring uses one member" % (v, da.sizes["sample"])
                )
            for d in list(da.dims):
                if d not in grid and da.sizes[d] == 1:
                    da = da.isel({d: 0})
            if "lead_time" in da.dims:
                da = da.transpose("lead_time", "hrrr_y", "hrrr_x")
            else:
                da = da.transpose("hrrr_y", "hrrr_x")
            data[v] = np.asarray(da.values, dtype="float64")
        return data
    finally:
        ds.close()
