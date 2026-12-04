# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Start ``bentoml serve`` with CPU thread pools sized to the container's CPU limit.

torch, OpenMP and MKL size their thread pools from the cores the process can see.
In a container with a CPU limit (a Kubernetes ``resources.limits.cpu``) that is
the whole node, so they start one thread per node core, the limit throttles them,
and the CPU part of a request (MatterGen scores the sampled structures there) slows
down sharply. This launcher sets the thread counts to the cores the container may
use, which the runtime detects from the cgroup quota, the cpuset or the CPU
affinity, then replaces itself with BentoML. A count the operator has set is kept.
The runtime starts it from ``config/engines.yaml`` with BentoML's own arguments.
"""

import os
import sys

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def thread_env(environ, cores):
    """The thread-count variables to set: each one the operator has not set, to ``cores``."""
    if environ.get("OMP_NUM_THREADS"):
        return {}
    return {name: str(cores) for name in THREAD_VARS if not environ.get(name)}


def available_cores():
    from aim_runtime.cpu_detector import CpuDetector  # noqa: PLC0415

    return max(1, int(CpuDetector().available_cores))


def main(argv):
    updates = thread_env(os.environ, available_cores())
    os.environ.update(updates)
    if updates:
        print("CPU threads set to %s, the cores this container may use" % updates["OMP_NUM_THREADS"], flush=True)
    os.execvp(sys.executable, [sys.executable, "-m", "bentoml", "serve", *argv])


if __name__ == "__main__":
    main(sys.argv[1:])
