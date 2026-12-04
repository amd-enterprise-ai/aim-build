# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CLI parsing for prep_eval_fixtures — no GFS fetch in pytest."""

import prep_eval_fixtures as prep


def test_parse_args_requires_out():
    args = prep.parse_args(["--out", "/tmp/corrdiff-bench", "--init-time", "2026-09-22T00:00:00"])
    assert args.out == "/tmp/corrdiff-bench"
    assert args.init_time == "2026-09-22T00:00:00"


def test_parse_args_default_init_time():
    args = prep.parse_args(["--out", "/workspace/model/benchmarks"])
    assert args.init_time == prep.DEFAULT_INIT_TIME


def test_grid_contract_matches_corrdiff_taiwan():
    assert prep.IN_NY == 36
    assert prep.IN_NX == 40
    assert prep.OUT_NY == 448
    assert prep.OUT_NX == 448
    assert len(prep.INPUT_VARS) == 12
    assert prep.INPUT_VARS[0] == "tcwv"
    assert tuple(prep.INPUT_VARS[-3:]) == ("t2m", "u10m", "v10m")
    assert prep.TRUTH_VARS == ("t2m", "u10m", "v10m")
    assert "mrr" not in prep.INPUT_VARS
    assert "mrr" not in prep.TRUTH_VARS
