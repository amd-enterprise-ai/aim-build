# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Request errors shared by the StormCast runner and the BentoML service."""


class BadRequest(ValueError):
    """The request cannot be served as sent. The service answers HTTP 400.

    Kept free of BentoML so the runner, config, and data helpers can raise it
    without importing the serving framework. Other ``ValueError`` subclasses
    stay server errors.
    """
