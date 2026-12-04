# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The public CorrDiff-Taiwan grid and statistics."""

import numpy as np
import taiwan_metadata


def test_output_grid_spans_the_published_corners():
    lat, lon = taiwan_metadata.output_grid()
    assert lat.shape == lon.shape == (450, 450)
    # The paper gives the corner cell centres to three or four decimals.
    assert abs(lat[0, 0] - taiwan_metadata.SOUTH_WEST[0]) < 1e-3
    assert abs(lon[0, 0] - taiwan_metadata.SOUTH_WEST[1]) < 1e-3
    assert abs(lat[-1, -1] - taiwan_metadata.NORTH_EAST[0]) < 1e-3
    assert abs(lon[-1, -1] - taiwan_metadata.NORTH_EAST[1]) < 1e-3
    assert np.all(np.diff(lat, axis=0) > 0) and np.all(np.diff(lon, axis=1) > 0)


def test_output_grid_is_2_km_in_the_projection():
    x, y = taiwan_metadata.project(*taiwan_metadata.output_grid())
    np.testing.assert_allclose(np.diff(x, axis=1), 2000.0, atol=1e-3)
    np.testing.assert_allclose(np.diff(y, axis=0), 2000.0, atol=1e-3)


def test_projection_round_trips():
    lat = np.array([19.5, 23.7, 27.9])
    lon = np.array([116.4, 121.0, 125.6])
    back_lat, back_lon = taiwan_metadata.unproject(*taiwan_metadata.project(lat, lon))
    np.testing.assert_allclose(back_lat, lat, atol=1e-10)
    np.testing.assert_allclose(back_lon, lon, atol=1e-10)


def test_served_grid_drops_one_cell_per_edge():
    lat, lon = taiwan_metadata.output_grid()
    served_lat, served_lon = taiwan_metadata.served_grid()
    assert served_lat.shape == served_lon.shape == (448, 448)
    assert served_lat[0, 0] == lat[1, 1] and served_lon[-1, -1] == lon[-2, -2]


def test_statistics_cover_every_channel_with_positive_scales():
    assert len(taiwan_metadata.INPUT_CENTER) == len(taiwan_metadata.INPUT_SCALE) == 12
    assert len(taiwan_metadata.OUTPUT_CENTER) == len(taiwan_metadata.OUTPUT_SCALE) == 4
    assert min(taiwan_metadata.INPUT_SCALE) > 0 and min(taiwan_metadata.OUTPUT_SCALE) > 0
