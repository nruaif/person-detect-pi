#!/bin/sh
# Fetch a NanoDet ncnn model into ./models (or $1).
#
# Default ./fetch_models.sh
#   NanoDet-m 320x320 INT8 (upstream v0.4.0 ncnn zip, ~1.0 MB, paired
#   cls/dis outputs on strides 8/16/32). Smallest/fastest on Pi Zero 2W.
#
# ./fetch_models.sh plus [path-to-pnnx]
#   NanoDet-Plus-m 320x320 fp32: downloads the official ONNX from the
#   v1.0.0-alpha-1 release and converts it with pnnx (better accuracy,
#   ~2.4 MB ncnn, CHW outputs on strides 8/16/32/64). Needs a pnnx
#   binary: https://github.com/pnnx/pnnx/releases (or $PNNX env var).
set -eu

DEST="${1:-models}"
MODE="int8"
PNNX="${PNNX:-}"
if [ "$DEST" = "plus" ]; then
  DEST="models"
  MODE="plus"
  if [ "$#" -ge 2 ]; then
    PNNX="$2"
  fi
fi
mkdir -p "$DEST"

if [ "$MODE" = "plus" ]; then
  if [ -z "$PNNX" ]; then
    echo "plus mode needs pnnx: set PNNX=/path/to/pnnx or pass it as arg 2" >&2
    exit 1
  fi
  echo "downloading NanoDet-Plus-m_320 ONNX ..."
  curl -fL -o "$DEST/nanodet-plus-m_320.onnx" \
    "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m_320.onnx"
  ( cd "$DEST" && "$PNNX" nanodet-plus-m_320.onnx 'inputshape=[1,3,320,320]' )
  mv "$DEST/nanodet_plus_m_320.ncnn.param" "$DEST/nanodet.param"
  mv "$DEST/nanodet_plus_m_320.ncnn.bin"   "$DEST/nanodet.bin"
  echo "flags: --param $DEST/nanodet.param --bin $DEST/nanodet.bin --input-size 320"
else
  echo "downloading NanoDet-m 320 INT8 ncnn zip ..."
  TMPZIP="$(mktemp)"
  curl -fL -o "$TMPZIP" \
    "https://github.com/RangiLyu/nanodet/releases/download/v0.4.0/ncnn-nanodet-m-int8.zip"
  python3 - "$TMPZIP" "$DEST" <<'PYEOF'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
z.extractall(sys.argv[2])
PYEOF
  rm -f "$TMPZIP"
  if [ -f "$DEST/nanodet_m-int8.param" ]; then
    mv "$DEST/nanodet_m-int8.param" "$DEST/nanodet.param"
    mv "$DEST/nanodet_m-int8.bin"   "$DEST/nanodet.bin"
  fi
  echo "flags: --param $DEST/nanodet.param --bin $DEST/nanodet.bin --input-size 320"
fi
ls -lh "$DEST"/nanodet.*
