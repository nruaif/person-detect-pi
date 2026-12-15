#!/bin/sh
# Build a static aarch64 ncnn (C API, no Vulkan, no OpenCV) for Pi Zero 2W.
# Run on a Debian/Ubuntu host with gcc-aarch64-linux-gnu installed, from
# the repository root:   ./scripts/build_ncnn_pi.sh [ncnn-src-dir]
set -eu

SRC="${1:-third_party/ncnn-src}"
PREFIX="${2:-third_party/ncnn-aarch64}"

if [ ! -d "$SRC" ]; then
  echo "cloning ncnn into $SRC ..."
  git clone --depth 1 https://github.com/Tencent/ncnn.git "$SRC"
fi

cmake -S "$SRC" -B "$SRC/build-pi" \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/pi-zero2w-aarch64.toolchain.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/$PREFIX" \
  -DNCNN_VULKAN=OFF \
  -DNCNN_SIMPLEOCV=OFF \
  -DNCNN_C_API=ON \
  -DNCNN_OPENMP=ON \
  -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF \
  -DNCNN_BUILD_TESTS=OFF

cmake --build "$SRC/build-pi" -j"$(nproc)"
cmake --install "$SRC/build-pi"

echo "ncnn installed to $PREFIX (pass -Dncnn_DIR=$PWD/$PREFIX/lib/cmake/ncnn)"
