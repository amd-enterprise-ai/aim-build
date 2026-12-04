# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Containment checks for caller-supplied output_dir (stdlib only)."""

import os

import data_utils
import pytest
from errors import BadRequest


def test_default_dir_is_allowed(tmp_path):
    base = str(tmp_path / "output")
    assert data_utils.contained_output_dir("", default_output_dir=base) == os.path.normpath(base)


def test_subdir_of_default_is_allowed(tmp_path):
    base = str(tmp_path / "output")
    nested = os.path.join(base, "run-1")
    assert data_utils.contained_output_dir(nested, default_output_dir=base) == os.path.normpath(nested)


def test_escape_is_rejected_before_exists(tmp_path):
    base = str(tmp_path / "output")
    with pytest.raises(BadRequest, match="outside allowed roots"):
        data_utils.contained_output_dir("/etc/passwd", default_output_dir=base)


def test_relative_path_stays_under_default(tmp_path):
    base = str(tmp_path / "output")
    resolved = data_utils.contained_output_dir("nested", default_output_dir=base)
    assert resolved == os.path.normpath(os.path.join(base, "nested"))


def test_rejected_path_is_not_resolved(tmp_path, monkeypatch):
    def _forbidden(path):
        raise AssertionError("resolved %s" % path)

    monkeypatch.setattr(os.path, "lexists", _forbidden)
    monkeypatch.setattr(os.path, "realpath", _forbidden)
    with pytest.raises(BadRequest, match="outside allowed roots"):
        data_utils.contained_output_dir("/etc", default_output_dir=str(tmp_path / "output"))


def test_symlink_out_of_the_root_is_rejected(tmp_path):
    base = tmp_path / "output"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = base / "link"
    link.symlink_to(outside)
    with pytest.raises(BadRequest, match="symlink"):
        data_utils.contained_output_dir(str(link / "run"), default_output_dir=str(base))


def test_symlink_root_keeps_a_child_of_its_target(tmp_path):
    target = tmp_path / "real"
    target.mkdir()
    base = tmp_path / "output"
    base.symlink_to(target)
    resolved = data_utils.contained_output_dir(str(base / "run"), default_output_dir=str(base))
    assert resolved == str(target / "run")


def test_aim_data_dir_is_an_allowed_root(tmp_path, monkeypatch):
    base = str(tmp_path / "output")
    data = str(tmp_path / "data")
    monkeypatch.setenv("AIM_DATA_DIR", data)
    wanted = os.path.join(data, "forecasts")
    assert data_utils.contained_output_dir(wanted, default_output_dir=base) == os.path.normpath(wanted)


def test_prune_keeps_newest_forecasts_and_the_file_just_written(tmp_path):
    for i in range(6):
        path = tmp_path / ("forecast_%d.nc" % i)
        path.write_bytes(b"x")
        os.utime(path, (i + 1, i + 1))
    other = tmp_path / "notes.txt"
    other.write_text("keep")
    current = tmp_path / "forecast_5.nc"
    data_utils.prune_forecast_files(str(tmp_path), 4, str(current))
    remaining = sorted(p.name for p in tmp_path.glob("forecast_*.nc"))
    assert remaining == ["forecast_2.nc", "forecast_3.nc", "forecast_4.nc", "forecast_5.nc"]
    assert current.exists()
    assert other.is_file()


def test_prune_retains_protected_file_outside_the_newest_window(tmp_path):
    old = tmp_path / "forecast_0.nc"
    new = tmp_path / "forecast_1.nc"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    os.utime(old, (1, 1))
    os.utime(new, (2, 2))
    data_utils.prune_forecast_files(str(tmp_path), 1, str(old))
    assert old.exists()
    assert new.exists()
