# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Score a GenCast forecast file against the analyses in an input file.

Usage: python -m scoring <forecast.nc> <truth.nc> [--variables 2m_temperature,geopotential_500,...]

Prints JSON: per variable and lead time, area-weighted RMSE of every member and
of the ensemble mean, fair CRPS, spread and the spread/skill ratio for every
lead whose valid time the truth file holds, and the RMSE of persistence (the
analysis at the initial time). ``truth.nc`` is a file in the input layout, such
as the example dataset the forecast started from.
"""

import argparse
import datetime
import json
import sys

import data_utils


def score_file(forecast_path, truth_path, variables=None):
    """Ensemble and persistence scores of the forecast in ``forecast_path``."""
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    fc = xr.open_dataset(forecast_path)
    truth = data_utils.open_input(truth_path)
    try:
        names = list(variables) if variables else list(data_utils.SCORE_VARIABLES)
        levels = fc["level"].values if "level" in fc.coords else []
        names = data_utils.scorable_names(names, set(fc.data_vars), levels)
        lat = fc["lat"].values
        weights = data_utils.area_weights(lat, fc.sizes["lon"])
        init = data_utils.parse_time(str(fc["time"].values[0])[:19])
        leads = data_utils.lead_hours(fc["lead_time"].values)
        members = int(fc.sizes["member"])
        truth_lat = truth["lat"].values
        flip = bool(truth_lat[0] != lat[0])
        out = {
            "init_time": data_utils.iso(init),
            "members": members,
            "units": {n: data_utils.SCORE_VARIABLES.get(n, "") for n in names},
            "skipped_leads": [],
        }
        keys = ("rmse_members", "ens_mean_rmse", "crps", "spread", "spread_skill", "persistence_rmse")
        for k in keys:
            out[k] = {n: {} for n in names}

        def truth_at(name, when):
            field = data_utils.truth_field(truth, name, when)
            if field is not None and flip:
                field = field[::-1]
            return field

        start = {n: truth_at(n, init) for n in names}
        for n in names:
            values = data_utils.forecast_field(fc, n)
            for i, h in enumerate(leads):
                y = truth_at(n, init + datetime.timedelta(hours=h))
                if y is None:
                    if h not in out["skipped_leads"]:
                        out["skipped_leads"].append(h)
                    continue
                ens = data_utils.ensemble_scores(values[:, i], y, weights)
                out["rmse_members"][n][str(h)] = [
                    data_utils.weighted_rmse(values[m, i], y, weights) for m in range(members)
                ]
                for k in ("ens_mean_rmse", "crps", "spread", "spread_skill"):
                    out[k][n][str(h)] = ens[k]
                if start[n] is not None:
                    out["persistence_rmse"][n][str(h)] = data_utils.weighted_rmse(start[n], y, weights)
        out["finite_fraction"] = {n: float(np.isfinite(data_utils.forecast_field(fc, n)).mean()) for n in names}
        return out
    finally:
        fc.close()
        truth.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("forecast")
    p.add_argument("truth")
    p.add_argument("--variables", default="")
    a = p.parse_args(argv)
    variables = [v for v in a.variables.split(",") if v] or None
    json.dump(score_file(a.forecast, a.truth, variables), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
