#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Replaces the GPL media stack of the vendor vLLM image with an LGPL-only one.
#
# The vendor image ships Ubuntu's FFmpeg, which is built with GPL components
# (x264, x265, Xvid, vid.stab, libpostproc, rubberband, libcdio), plus SoX and
# libmad, and a torchcodec linked against that FFmpeg. vLLM decodes audio with
# torchcodec first, then soundfile, then PyAV, so all of it is on the serving path.
# This script removes those packages, builds FFmpeg as LGPL-only shared libraries,
# and builds PyAV (av) and torchcodec against it. The av wheels on PyPI bundle
# libx264 and libx265, so av is built from its sdist too.
#
# FFmpeg's default configure (no --enable-gpl, --enable-version3 or
# --enable-nonfree) is LGPL-2.1-or-later; --disable-autodetect stops it linking any
# other library it finds in the image. Its native decoders and demuxers cover AAC,
# M4A/MP4, WebM/Matroska, Ogg, Opus, Vorbis, MP3, FLAC and WAV.
#
# The base Dockerfile runs this before installing requirements.txt, which then
# finds av already installed. FFMPEG_VERSION is the FFmpeg the av release's own
# wheels are built with (scripts/ffmpeg-latest.json in PyAV), and TORCHCODEC_TAG
# the torchcodec the vendor image ships. The FFmpeg source tarball stays in the
# image, under ${PREFIX}/src, as the LGPL corresponding source.
set -euo pipefail

FFMPEG_VERSION=8.1.2
FFMPEG_SHA256=464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c
AV_VERSION=18.1.0
TORCHCODEC_TAG=v0.10.0
TORCHCODEC_COMMIT=0b261b98080925f2b709712a5491a1e8dd817065
PREFIX=/opt/ffmpeg

# Ubuntu's FFmpeg and SoX packages, and the GPL-only libraries nothing else in the
# image depends on.
GPL_MEDIA_PACKAGES_RE='^(ffmpeg|libav(codec|device|filter|format|util)[0-9-].*|libsw(resample|scale)[0-9-].*|libpostproc.*|libx26[45]-.*|libxvidcore.*|libvidstab.*|librubberband.*|libcdio.*|libflite.*|libbs2b.*|libpocketsphinx.*|libchromaprint.*|libid3tag.*|libao[0-9-].*|libao-common|libmad.*|libsox.*|sox)$'

pip3 uninstall -y torchcodec || true

gpl_media_packages="$(dpkg-query -W -f '${Package}\n' | grep -E "${GPL_MEDIA_PACKAGES_RE}" || true)"
removed_sonames="$(mktemp)"
if [ -n "${gpl_media_packages}" ]; then
    # shellcheck disable=SC2086
    dpkg -L ${gpl_media_packages} | grep -E '/lib[^/]+\.so\.[0-9]+$' | xargs -r -n1 basename | sort -u > "${removed_sonames}"
    # shellcheck disable=SC2086
    apt-get purge -y ${gpl_media_packages}
fi

apt-get update
apt-get install -y --no-install-recommends nasm

mkdir -p "${PREFIX}/src"
tarball="${PREFIX}/src/ffmpeg-${FFMPEG_VERSION}.tar.xz"
curl -fsSL --retry 3 -o "${tarball}" "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz"
echo "${FFMPEG_SHA256}  ${tarball}" | sha256sum -c -

build_dir="$(mktemp -d)"
tar -xJf "${tarball}" -C "${build_dir}"
(
    cd "${build_dir}/ffmpeg-${FFMPEG_VERSION}"
    ./configure \
        --prefix="${PREFIX}" \
        --enable-shared \
        --disable-static \
        --disable-autodetect \
        --disable-programs \
        --disable-doc
    make -j"$(nproc)"
    make install
    install -D -m 0644 -t "${PREFIX}/licenses" COPYING.LGPLv2.1 LICENSE.md
)
echo "${PREFIX}/lib" > /etc/ld.so.conf.d/ffmpeg.conf
ldconfig

export PKG_CONFIG_PATH="${PREFIX}/lib/pkgconfig"

pip3 install --no-cache-dir --no-binary av "av==${AV_VERSION}"

# torchcodec has no ROCm wheel; this follows vLLM's tools/install_torchcodec_rocm.sh.
# I_CONFIRM_THIS_IS_NOT_A_LICENSE_VIOLATION is torchcodec's acknowledgement that it
# is being built against a caller-supplied FFmpeg, here the LGPL build above.
git clone --depth 1 --branch "${TORCHCODEC_TAG}" https://github.com/pytorch/torchcodec.git "${build_dir}/torchcodec"
test "$(git -C "${build_dir}/torchcodec" rev-parse HEAD)" = "${TORCHCODEC_COMMIT}"
(
    cd "${build_dir}/torchcodec"
    pybind11_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')" \
    TORCHCODEC_CMAKE_BUILD_DIR="${build_dir}/torchcodec/build" \
    TORCHCODEC_DISABLE_COMPILE_WARNING_AS_ERROR=1 \
    I_CONFIRM_THIS_IS_NOT_A_LICENSE_VIOLATION=1 \
    CMAKE_GENERATOR=Ninja \
    MAX_JOBS="$(nproc)" \
        pip3 wheel . --no-build-isolation --no-deps -w "${build_dir}/dist"
)
pip3 install --no-cache-dir --no-deps "${build_dir}"/dist/torchcodec-*.whl
rm -rf "${build_dir}"

apt-get purge -y --auto-remove nasm
rm -rf /var/lib/apt/lists/*

if dpkg-query -W -f '${Package}\n' | grep -E "${GPL_MEDIA_PACKAGES_RE}"; then
    echo "ERROR: GPL media packages are still installed (listed above)" >&2
    exit 1
fi
if [ -s "${removed_sonames}" ]; then
    broken="$(find / -xdev \( -path /proc -o -path /sys \) -prune -o -type f -name '*.so*' -print0 2>/dev/null \
        | xargs -0 -r ldd 2>/dev/null | grep 'not found' | grep -F -f "${removed_sonames}" || true)"
    if [ -n "${broken}" ]; then
        echo "ERROR: libraries still link the removed media packages:" >&2
        echo "${broken}" >&2
        exit 1
    fi
fi
rm -f "${removed_sonames}"

FFMPEG_PREFIX="${PREFIX}" python3 - <<'EOF'
import ctypes
import io
import os
import pathlib

import av
import numpy as np
from torchcodec.decoders import AudioDecoder

prefix = os.environ["FFMPEG_PREFIX"]

for codec in ("aac", "alac", "flac", "mp3", "opus", "pcm_s16le", "vorbis"):
    av.codec.Codec(codec, "r")
missing = {"matroska", "mov", "mp3", "ogg", "wav"} - set(av.formats_available)
assert not missing, f"FFmpeg is missing demuxers: {sorted(missing)}"

m4a = io.BytesIO()
with av.open(m4a, "w", format="mp4") as container:
    stream = container.add_stream("aac", rate=16000, layout="mono")
    tone = np.sin(np.linspace(0, 440 * 2 * np.pi, 16000, dtype=np.float32))[None, :]
    frame = av.AudioFrame.from_ndarray(tone, format="fltp", layout="mono")
    frame.sample_rate = 16000
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
samples = AudioDecoder(m4a.getvalue()).get_all_samples()
assert samples.sample_rate == 16000 and samples.data.shape[-1] > 0, samples

mapped = {
    line.split()[-1]
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines()
    if "/libav" in line or "/libsw" in line
}
assert mapped and all(path.startswith(f"{prefix}/lib/") for path in mapped), (
    f"av or torchcodec loaded FFmpeg libraries from outside {prefix}: {sorted(mapped)}"
)

libavutil = ctypes.CDLL(next(path for path in mapped if "/libavutil." in path))
libavutil.avutil_license.restype = ctypes.c_char_p
licence = libavutil.avutil_license().decode()
assert licence == "LGPL version 2.1 or later", f"FFmpeg licence is {licence!r}"

print(f"av {av.__version__} and torchcodec on FFmpeg {av.ffmpeg_version_info}, {licence}")
EOF
