# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

import pytest

from aim_common.object_model import AcceleratorFamily, child_accelerator_families, parent_accelerator_family


@pytest.mark.parametrize("family", [AcceleratorFamily.INSTINCT_GFX942, AcceleratorFamily.INSTINCT_GFX950])
def test_a_single_architecture_instinct_family_builds_as_instinct(family):
    assert parent_accelerator_family(family) == AcceleratorFamily.INSTINCT


@pytest.mark.parametrize(
    "family", [AcceleratorFamily.INSTINCT, AcceleratorFamily.EPYC, AcceleratorFamily.RADEON, AcceleratorFamily.CPU]
)
def test_every_other_family_builds_as_itself(family):
    assert parent_accelerator_family(family) == family


def test_instinct_lists_the_families_that_build_with_it():
    assert child_accelerator_families(AcceleratorFamily.INSTINCT) == {
        AcceleratorFamily.INSTINCT,
        AcceleratorFamily.INSTINCT_GFX942,
        AcceleratorFamily.INSTINCT_GFX950,
    }
    assert child_accelerator_families(AcceleratorFamily.RADEON) == {AcceleratorFamily.RADEON}


def test_the_family_directory_names_parse():
    assert AcceleratorFamily("instinct-gfx942") == AcceleratorFamily.INSTINCT_GFX942
    assert AcceleratorFamily.try_parse("instinct-gfx950") == AcceleratorFamily.INSTINCT_GFX950
