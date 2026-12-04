# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Compact ORBIT-2 precipitation reference that ``aim-runtime evaluate`` scores against.

The reference is one forecast on the baked WB2 ERA5 input, reduced to 32x32
block means (2 degrees at the 0.0625 degree output) plus four full-resolution
64x64 crops on output tile seams. Block means catch shifts, scaling, and lost
tiles; the crops catch halo and stitch errors that block means average away.
``capture_orbit2_reference.py`` writes it, and it is committed next to this
module, so evaluate needs no forecast computed at build time.
"""

import json
from pathlib import Path

VARIABLE = "total_precipitation_24hr"
UNITS = "mm/day"
BLOCK = 32
CROP_HALF = 32
# Output tile cores at the native 0.25 degree operating point are 720x1440 of
# the 2880x5760 field, so the first three centers are tile corners and the
# last sits on a horizontal seam.
CROP_CENTERS = ((720, 1440), (1440, 2880), (2160, 4320), (1440, 720))
DECIMALS = 3
ARRAY_KEYS = ("coarse", "seam_crops")


def _plane(field):
    import numpy as np  # noqa: PLC0415

    plane = np.asarray(field, dtype="float64")
    while plane.ndim > 2:
        plane = plane[-1]
    if plane.ndim != 2:
        raise ValueError("expected a 2-D lat/lon field, got shape %s" % (plane.shape,))
    return plane


def reduce_field(field, block=BLOCK, crop_half=CROP_HALF, crop_centers=CROP_CENTERS):
    """Return ``{"coarse": block means, "seam_crops": stacked crops}`` for one field."""
    import numpy as np  # noqa: PLC0415

    plane = _plane(field)
    nlat, nlon = plane.shape
    if nlat % block or nlon % block:
        raise ValueError("a %dx%d grid is not a whole number of %d-pixel blocks" % (nlat, nlon, block))
    coarse = plane.reshape(nlat // block, block, nlon // block, block).mean(axis=(1, 3))
    crops = []
    for y, x in crop_centers:
        if not (crop_half <= y <= nlat - crop_half and crop_half <= x <= nlon - crop_half):
            raise ValueError("crop at (%d, %d) leaves the %dx%d grid" % (y, x, nlat, nlon))
        crops.append(plane[y - crop_half : y + crop_half, x - crop_half : x + crop_half])
    return {"coarse": coarse, "seam_crops": np.stack(crops)}


def build(field, **provenance):
    """Reference document for ``field`` with the default geometry."""
    plane = _plane(field)
    document = {
        "variable": VARIABLE,
        "units": UNITS,
        "grid": list(plane.shape),
        "block": BLOCK,
        "crop_half_size": CROP_HALF,
        "crop_centers": [list(center) for center in CROP_CENTERS],
        "decimals": DECIMALS,
    }
    document.update(provenance)
    document.update(reduce_field(plane, BLOCK, CROP_HALF, CROP_CENTERS))
    return document


def score(field, reference):
    """RMSE in mm/day of ``field``'s reduction against ``reference``, per array key."""
    import numpy as np  # noqa: PLC0415

    plane = _plane(field)
    grid = tuple(reference["grid"])
    if plane.shape != grid:
        raise ValueError("forecast grid %s does not match the reference grid %s" % (plane.shape, grid))
    live = reduce_field(
        plane,
        block=int(reference["block"]),
        crop_half=int(reference["crop_half_size"]),
        crop_centers=[tuple(center) for center in reference["crop_centers"]],
    )
    scores = {}
    for key in ARRAY_KEYS:
        expected = np.asarray(reference[key], dtype="float64")
        if expected.shape != live[key].shape:
            raise ValueError("reference %r has shape %s, expected %s" % (key, expected.shape, live[key].shape))
        scores[key] = float(np.sqrt(np.mean((live[key] - expected) ** 2)))
    return scores


def _array_text(array, decimals, indent):
    import numpy as np  # noqa: PLC0415

    values = np.asarray(array)
    if values.ndim == 1:
        return json.dumps([round(float(v), decimals) for v in values], separators=(",", ":"))
    pad = " " * (indent + 2)
    rows = ",\n".join(pad + _array_text(row, decimals, indent + 2) for row in values)
    return "[\n%s\n%s]" % (rows, " " * indent)


def dumps(document):
    """JSON text with one array row per line and array values rounded to ``decimals``."""
    decimals = int(document["decimals"])
    parts = []
    for key, value in document.items():
        text = _array_text(value, decimals, 2) if key in ARRAY_KEYS else json.dumps(value)
        parts.append("  %s: %s" % (json.dumps(key), text))
    return "{\n%s\n}\n" % ",\n".join(parts)


def load(path):
    return json.loads(Path(path).read_text())
