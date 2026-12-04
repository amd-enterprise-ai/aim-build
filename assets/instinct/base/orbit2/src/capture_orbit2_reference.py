# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Capture the committed ORBIT-2 evaluate reference from one fp32 run on the baked input.

Run inside the model image. Runs on different devices agree to about 4e-6
mm/day RMSE, so any device gives the same reference within the gate tolerance.
"""

import argparse
import base64
import tempfile
from pathlib import Path

import orbit2_reference

DEFAULT_INPUT = "/workspace/model/benchmarks/era5_input.nc"
SOURCE = (
    "ORBIT-2 forecast on ERA5 from the WeatherBench 2 archive (gs://weatherbench2/datasets/era5/), "
    "originally from the Copernicus Climate Change Service (C3S) Climate Data Store"
)


def attribution(init_time):
    """Copernicus notice for a reference derived from ERA5 at ``init_time``."""
    return (
        "Contains modified Copernicus Climate Change Service information %s. Neither the European "
        "Commission nor ECMWF is responsible for any use that may be made of the Copernicus "
        "information or data it contains." % init_time[:4]
    )


def run_forecast(input_path, out_path):
    from model_runner import Orbit2Runner  # noqa: PLC0415

    payload = base64.b64encode(Path(input_path).read_bytes()).decode("ascii")
    return Orbit2Runner().downscale_to_file(synthetic=False, input_netcdf_b64=payload, out_path=str(out_path))


def _init_time(input_path):
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    with xr.open_dataset(input_path) as ds:
        stamp = np.datetime64(np.asarray(ds["time"].values).reshape(-1)[0], "s")
    return str(stamp)


def capture(input_path, output):
    import config  # noqa: PLC0415
    import metrics  # noqa: PLC0415
    import model_runner  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    if config.AUTOCAST:
        raise SystemExit("capture the reference in fp32: unset ORBIT2_AUTOCAST")
    with tempfile.TemporaryDirectory() as tmp:
        forecast = Path(tmp) / "forecast.nc"
        envelope = run_forecast(input_path, forecast)
        fields, _kind = metrics.load_forecast(str(forecast), variables=[orbit2_reference.VARIABLE])
        field = np.asarray(fields[orbit2_reference.VARIABLE])
    device = envelope["device"]
    init_time = _init_time(input_path)
    document = orbit2_reference.build(
        field,
        init_time=init_time,
        checkpoint=config.CHECKPOINT,
        hf_revision=model_runner.HF_REVISION,
        captured_on={
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__,
        },
        source=SOURCE,
        attribution=attribution(init_time),
    )
    Path(output).write_text(orbit2_reference.dumps(document))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Baked WB2 ERA5 input NetCDF")
    parser.add_argument("--output", type=Path, required=True, help="Reference JSON to write")
    args = parser.parse_args(argv)
    capture(args.input, args.output)


if __name__ == "__main__":
    main()
