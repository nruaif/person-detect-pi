#!/usr/bin/env bash
# Build an INT8 ncnn YOLO26n detector for person_detect (host-side step).
#
# Requires:
#   - Python with ultralytics + Pillow (a venv is fine)
#   - ncnn host tools: ncnnoptimize, ncnn2table, ncnn2int8
#     (build with -DNCNN_BUILD_TOOLS=ON; see README)
#   - a directory of representative camera images (JPEG/PNG) for
#     INT8 calibration. They are letterboxed to the model input.
#
# Usage:
#   scripts/build_yolo26_int8.sh 320 [calibration-dir]
#   scripts/build_yolo26_int8.sh 416 /path/to/calib
#
# Environment overrides:
#   PYTHON           python executable            (default: python3)
#   NCNN_TOOLS_DIR   ncnn build tree              (default: build-host)
#   NCNNOPTIMIZE / NCNN2TABLE / NCNN2INT8         explicit tool paths
#   MODEL_DIR        output root                  (default: models)
#
# YOLO26 weights and the Ultralytics exporter are AGPL-3.0. The generated
# model inherits that license; keep it separate from MIT-licensed code if
# that matters for your distribution.
set -eu

SIZE=${1:-320}
CALIB=${2:-${CALIB_DIR:-}}
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
NCNN_TOOLS_DIR=${NCNN_TOOLS_DIR:-$ROOT/build-host}
MODEL_DIR=${MODEL_DIR:-$ROOT/models}
WORK="$ROOT/build/yolo26n-$SIZE"
OUT="$MODEL_DIR/yolo26n_$SIZE/int8"

case "$SIZE" in
  320|416|512) ;;
  *) echo "input size should be 320, 416 or 512 (got $SIZE)" >&2; exit 1 ;;
esac

NCNNOPTIMIZE=${NCNNOPTIMIZE:-$NCNN_TOOLS_DIR/tools/ncnnoptimize}
NCNN2TABLE=${NCNN2TABLE:-$NCNN_TOOLS_DIR/tools/quantize/ncnn2table}
NCNN2INT8=${NCNN2INT8:-$NCNN_TOOLS_DIR/tools/quantize/ncnn2int8}
for tool in "$NCNNOPTIMIZE" "$NCNN2TABLE" "$NCNN2INT8"; do
  if [ ! -x "$tool" ]; then
    echo "missing ncnn tool: $tool" >&2
    echo "build them with: cmake --build build-host --target ncnnoptimize ncnn2table ncnn2int8" >&2
    exit 1
  fi
done

if [ -z "$CALIB" ] || [ ! -d "$CALIB" ]; then
  echo "usage: $0 <320|416|512> <calibration-image-dir>" >&2
  exit 1
fi

mkdir -p "$WORK" "$OUT"

echo "== 1/4 export YOLO26n @ ${SIZE}x${SIZE} to ncnn (fp32)"
if [ ! -f "$WORK/yolo26n.pt" ]; then
  ( cd "$WORK" && "$PYTHON" -c "from ultralytics import YOLO; YOLO('yolo26n.pt')" )
fi
( cd "$WORK" && "$PYTHON" -c \
  "from ultralytics import YOLO; YOLO('yolo26n.pt').export(format='ncnn', imgsz=$SIZE)" )

PARAM="$WORK/yolo26n_ncnn_model/model.ncnn.param"
BIN="$WORK/yolo26n_ncnn_model/model.ncnn.bin"
if [ ! -f "$PARAM" ] || [ ! -f "$BIN" ]; then
  echo "export did not produce $PARAM / $BIN" >&2
  exit 1
fi

echo "== 2/4 letterbox calibration images to ${SIZE}x${SIZE}"
"$PYTHON" - "$SIZE" "$CALIB" "$WORK" <<'PY'
import os
import sys
from PIL import Image

size = int(sys.argv[1])
src = sys.argv[2]
work = sys.argv[3]
dst = os.path.join(work, "calib-%d" % size)
os.makedirs(dst, exist_ok=True)
names = [n for n in sorted(os.listdir(src))
         if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
if not names:
    raise SystemExit("no calibration images in %s" % src)
paths = []
for n in names:
    im = Image.open(os.path.join(src, n)).convert("RGB")
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR),
                 ((size - nw) // 2, (size - nh) // 2))
    out = os.path.join(dst, os.path.splitext(n)[0] + ".jpg")
    canvas.save(out, quality=95)
    paths.append(out)
with open(os.path.join(dst, "list.txt"), "w") as f:
    for p in paths:
        f.write(p + "\n")
print("calibration images:", len(paths))
PY

echo "== 3/4 optimize and calibrate (KL)"
"$NCNNOPTIMIZE" "$PARAM" "$BIN" "$WORK/opt.param" "$WORK/opt.bin" 0
"$NCNN2TABLE" "$WORK/opt.param" "$WORK/opt.bin" \
  "$WORK/calib-$SIZE/list.txt" "$WORK/model.table" \
  "mean=[0,0,0]" \
  "norm=[0.0039215686,0.0039215686,0.0039215686]" \
  "shape=[0,0]" "pixel=RGB" "method=kl" "thread=$(getconf _NPROCESSORS_ONLN)"

echo "== 4/4 quantize"
"$NCNN2INT8" "$WORK/opt.param" "$WORK/opt.bin" \
  "$OUT/yolo${SIZE}-int8.param" "$OUT/yolo${SIZE}-int8.bin" "$WORK/model.table"

echo "done: $OUT/yolo${SIZE}-int8.param / .bin"
ls -lh "$OUT"
