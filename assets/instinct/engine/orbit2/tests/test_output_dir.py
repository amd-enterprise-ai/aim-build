# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Containment checks for caller-supplied output directories."""

import os

import data_utils
import pytest
from errors import BadRequest


def test_default_dir_is_allowed(tmp_path):
    base = str(tmp_path / "output")
    assert data_utils.contained_output_dir("", default_output_dir=base) == os.path.normpath(base)


def test_relative_path_stays_under_default(tmp_path):
    base = str(tmp_path / "output")
    assert data_utils.contained_output_dir("nested", default_output_dir=base) == os.path.join(base, "nested")


def test_escape_is_rejected_before_realpath(tmp_path, monkeypatch):
    base = str(tmp_path / "output")

    def realpath(path):
        raise AssertionError("filesystem resolution must not run")

    monkeypatch.setattr(data_utils.os.path, "realpath", realpath)
    with pytest.raises(BadRequest, match="outside allowed roots"):
        data_utils.contained_output_dir("/etc/passwd", default_output_dir=base)


def test_aim_data_dir_is_an_allowed_root(tmp_path, monkeypatch):
    base = str(tmp_path / "output")
    data = str(tmp_path / "data")
    monkeypatch.setenv("AIM_DATA_DIR", data)
    wanted = os.path.join(data, "forecasts")
    assert data_utils.contained_output_dir(wanted, default_output_dir=base) == wanted


def test_symlink_escape_is_rejected(tmp_path):
    base = tmp_path / "output"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    (base / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(BadRequest, match="outside allowed roots"):
        data_utils.contained_output_dir(str(base / "escape" / "run"), default_output_dir=str(base))


def test_symlink_root_keeps_a_child_of_its_target(tmp_path):
    target = tmp_path / "real"
    target.mkdir()
    base = tmp_path / "output"
    base.symlink_to(target)
    resolved = data_utils.contained_output_dir(str(base / "run"), default_output_dir=str(base))
    assert resolved == str(target / "run")


def _write(path, mtime):
    path.write_bytes(b"nc")
    os.utime(path, (mtime, mtime))


def test_prune_keeps_newest_and_ignores_other_files(tmp_path):
    for i in range(5):
        _write(tmp_path / ("downscaled_%d.nc" % i), 1000 + i)
    _write(tmp_path / "era5_input.nc", 1)
    data_utils.prune_output_files(str(tmp_path), 2, str(tmp_path / "downscaled_4.nc"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["downscaled_3.nc", "downscaled_4.nc", "era5_input.nc"]


def test_prune_always_retains_the_file_just_written(tmp_path):
    _write(tmp_path / "downscaled_1.nc", 2000)
    _write(tmp_path / "downscaled_2.nc", 1000)
    data_utils.prune_output_files(str(tmp_path), 0, str(tmp_path / "downscaled_2.nc"))
    assert [p.name for p in tmp_path.iterdir()] == ["downscaled_2.nc"]
