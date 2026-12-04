# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Integration tests for GPUDetector with real hardware (sysfs + amdsmi)."""

import errno
import os
import sys
from pathlib import Path

import pytest

from aim_runtime.gpu_detector import DRM_BASE, GPUDetector

DEV_DRI = Path("/dev/dri")

pytestmark = pytest.mark.skipif(
    os.environ.get("AIM_ACCELERATOR_TYPE") == "cpu",
    reason="GPU detector integration checks do not apply to CPU images",
)


def _vram_sysfs_device_dirs(drm_base: Path) -> list[Path]:
    card_dirs = sorted(drm_base.glob("card[0-9]*/device"), key=lambda p: p.parent.name)
    return [d for d in card_dirs if (d / "mem_info_vram_total").exists()]


def _gpu_sysfs_device_dirs(drm_base: Path, dev_dri: Path) -> list[Path]:
    gpu_cards = _vram_sysfs_device_dirs(drm_base)
    if dev_dri.exists():
        visible_cards = {
            entry.name
            for entry in dev_dri.iterdir()
            if entry.name.startswith("card") and not entry.name.startswith("card-")
        }
        gpu_cards = [d for d in gpu_cards if d.parent.name in visible_cards]
    return gpu_cards


@pytest.mark.integration
def test_sysfs_interface_compatibility():
    """Test that sysfs GPU attributes exist and are readable on real hardware."""
    if not DRM_BASE.exists():
        pytest.skip("sysfs DRM base not found — not running on Linux with amdgpu driver")

    gpu_cards = _gpu_sysfs_device_dirs(DRM_BASE, DEV_DRI)

    if not gpu_cards:
        if DEV_DRI.exists() and _vram_sysfs_device_dirs(DRM_BASE):
            pytest.fail(
                f"{DEV_DRI} exists but none of the host's AMD GPU sysfs cards are visible "
                "through it — this looks like a bad device mount, not an absent GPU"
            )
        pytest.skip("No container-visible AMD GPU card directories found in sysfs")

    for device_dir in gpu_cards:
        # Required attributes for GPU detection
        required_files = ["device", "mem_info_vram_total", "mem_info_vram_used"]
        for fname in required_files:
            fpath = device_dir / fname
            assert fpath.exists(), f"Missing required sysfs attribute: {fpath}"
            content = fpath.read_text().strip()
            assert len(content) > 0, f"Empty sysfs attribute: {fpath}"

        # Utilization sensors may be unavailable while a GPU is runtime-suspended.
        for fname in ["gpu_busy_percent", "mem_busy_percent"]:
            fpath = device_dir / fname
            if fpath.exists():
                try:
                    content = fpath.read_text().strip()
                except OSError as exc:
                    if exc.errno == errno.EBUSY:
                        continue
                    raise
                val = int(content)
                assert 0 <= val <= 100, f"Unexpected utilization value {val} from {fpath}"


def test_sysfs_interface_checks_visible_cards_and_tolerates_busy_telemetry(tmp_path, monkeypatch):
    drm = tmp_path / "drm"
    dev_dri = tmp_path / "dev_dri"
    dev_dri.mkdir()

    unassigned = drm / "card1" / "device"
    unassigned.mkdir(parents=True)
    (unassigned / "mem_info_vram_total").touch()
    (dev_dri / "card2").touch()

    assigned = drm / "card2" / "device"
    assigned.mkdir(parents=True)
    for name in ("device", "mem_info_vram_total", "mem_info_vram_used"):
        (assigned / name).write_text("1\n")
    (assigned / "gpu_busy_percent").write_text("0\n")
    (assigned / "mem_busy_percent").write_text("0\n")

    original_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == assigned / "gpu_busy_percent":
            raise OSError(errno.EBUSY, "Device or resource busy")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(sys.modules[__name__], "DRM_BASE", drm)
    monkeypatch.setattr(sys.modules[__name__], "DEV_DRI", dev_dri)
    monkeypatch.setattr(Path, "read_text", read_text)

    test_sysfs_interface_compatibility()


def test_sysfs_interface_fails_when_dev_dri_matches_no_sysfs_card(tmp_path, monkeypatch):
    """A Workload that requests amd.com/gpu gets /dev/dri mounted by the k8s
    device plugin; if it exists but matches none of the host's AMD GPU sysfs
    cards, that is a bad device mount, not an absent GPU, and must fail
    instead of silently skipping — otherwise the integration test passes
    without having checked anything."""
    drm = tmp_path / "drm"
    dev_dri = tmp_path / "dev_dri"
    dev_dri.mkdir()

    present = drm / "card0" / "device"
    present.mkdir(parents=True)
    (present / "mem_info_vram_total").touch()

    # /dev/dri exists (a device mount was attempted) but names a card absent
    # from sysfs entirely.
    (dev_dri / "card9").touch()

    monkeypatch.setattr(sys.modules[__name__], "DRM_BASE", drm)
    monkeypatch.setattr(sys.modules[__name__], "DEV_DRI", dev_dri)

    with pytest.raises(pytest.fail.Exception, match="bad device mount"):
        test_sysfs_interface_compatibility()


@pytest.mark.integration
def test_gpu_detector_with_real_hardware():
    """Require visible AMD GPU hardware and validate its detected properties."""
    detector = GPUDetector()

    assert (
        detector.has_gpus
    ), "No AMD GPUs detected (tried sysfs and amdsmi); GPU integration validation requires hardware"
    assert isinstance(detector.gpu_count, int)
    assert detector.gpu_count > 0
    assert detector.device_ids is not None
    assert len(detector.device_ids) == detector.gpu_count
    assert detector.total_free_vram is not None
    assert detector.total_free_vram >= 0
    assert detector.gpu_models is not None
    assert len(detector.gpu_models) == detector.gpu_count
    assert detector.detection_method in ("sysfs", "amdsmi")
    assert detector.gpus is not None

    for gpu in detector.gpus:
        assert gpu.device_id.startswith("0x")
        assert gpu.vram_total > 0
        assert gpu.vram_used >= 0
        assert gpu.vram_free >= 0
        assert 0 <= gpu.gfx_utilization <= 100
        assert 0 <= gpu.mem_utilization <= 100


@pytest.mark.integration
def test_amdsmi_fallback_with_real_hardware():
    """Test that the amdsmi fallback path produces valid results on real hardware."""
    try:
        import amdsmi  # noqa: F401
    except ImportError:
        pytest.skip("amdsmi library not available")

    detector = GPUDetector(drm_base=Path("/nonexistent"))

    if not detector.has_gpus:
        pytest.skip("amdsmi detected no GPUs (no hardware or driver issue)")

    assert detector.detection_method == "amdsmi"
    assert detector.gpu_count > 0

    for gpu in detector.gpus:
        assert gpu.device_id.startswith("0x")
        assert gpu.vram_total > 0
        assert gpu.vram_used >= 0
        assert gpu.vram_free >= 0
        assert 0 <= gpu.gfx_utilization <= 100
        assert 0 <= gpu.mem_utilization <= 100


if __name__ == "__main__":
    test_sysfs_interface_compatibility()
    test_gpu_detector_with_real_hardware()
    test_amdsmi_fallback_with_real_hardware()
