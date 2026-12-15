# Cross toolchain for Raspberry Pi Zero 2W (BCM2710A1, 4x Cortex-A53,
# 64-bit OS REQUIRED - see README: 32-bit ncnn is 2.5-3x slower here).
#
# Host prerequisites (Debian/Ubuntu):
#   sudo apt install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu
#
# Usage:
#   cmake -S . -B build-pi \
#     -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/pi-zero2w-aarch64.toolchain.cmake \
#     -Dncnn_DIR=$PWD/third_party/ncnn-aarch64/lib/cmake/ncnn

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

# Cortex-A53: NEON is mandatory in AArch64; FP16 is an optional A53
# extension - do not enable -march=armv8.2-a, it would illegal-instruction
# on a stock Zero 2W.
set(PI_COMMON_FLAGS "-mcpu=cortex-a53 -O3 -DNDEBUG")
set(CMAKE_C_FLAGS_INIT "${PI_COMMON_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${PI_COMMON_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "")

# Search for programs/libs in the target root, not the host root.
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
