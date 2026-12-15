# person_detect — person detection for a Pi Zero 2W security camera

A complete, end-to-end **person-detection** pipeline in C11, built to run
headless on a Raspberry Pi Zero 2W (4× Cortex-A53 @ 1 GHz, 512 MB).

It runs either [NanoDet-Plus](https://github.com/RangiLyu/nanodet)
(RangiLyu, Apache-2.0) or [YOLO26n](https://docs.ultralytics.com/models/yolo26/)
(Ultralytics, AGPL-3.0) through the [ncnn](https://github.com/Tencent/ncnn)
C API — no OpenCV, no Python, no dynamic allocation in the core. A cheap
motion gate in front of the network means an idle camera costs almost no
CPU; an IoU tracker with velocity coasting keeps identities stable between
the inferences the Zero 2W can actually afford.

> Scope note: both models are object *detectors* — neither has a
> pose/keypoint head. For a security camera, person bounding boxes +
> tracks + intrusion zones are what you act on, so that is what this
> pipeline emits. (If you later want skeletons, bolt a top-down pose net
> onto the person crops this program already finds — the tracker boxes
> are exactly its input.)

```
camera ──► raw frames ──► luma thumbnail ──► motion gate ─┐
(PPM file / RGB24 / YUV420P pipe on stdin)                 │ only when
                           NanoDet-Plus / YOLO26n (ncnn int8) ◄┘ motion /
                           DFL or YOLO decode + NMS           cadence /
                           min-size filter                    heartbeat
                                           │
                                  IoU tracker (16 tracks, velocity coast)
                                           │
                    JSON-lines events ─────┤  track_new / track_lost
                    (+ PPM snapshots)      ┘  zone_enter / zone_exit
```

## Performance on Pi Zero 2W — honest numbers

**64-bit Raspberry Pi OS is mandatory.** On 32-bit OS, ncnn's 4-thread
results collapse on this SoC (public `benchncnn` data: squeezenet_int8
596 ms/frame on 32-bit vs 95 ms on 64-bit). Everything below assumes
64-bit.

| Stage | Pi Zero 2W expectation | Basis |
|---|---|---|
| NanoDet-m 320 inference, 4 threads | ~150–250 ms (≈4–6/s) | `benchncnn` on Pi Zero 2W 64-bit measures `nanodet_m` at 146 ms (4 threads). INT8 + our decode lands in the same ballpark; treat the range as an estimate, not a measurement of this binary. |
| YOLO26n 320 INT8 (SiLU-fused), 4 threads | **~176 ms (≈5.7/s)** | Measured on a real Pi Zero 2W (64-bit, 4 threads) with the bundled fixed runtime: 173–183 ms over the 12-image validation set (median 175–177 ms). The unfused baseline measured ~182 ms median. |
| YOLO26n 416 INT8 (SiLU-fused), 4 threads | **~297 ms (≈3.4/s)** | Measured the same way: 288–306 ms over the validation set (median ~296–297 ms). The unfused baseline measured ~315 ms median. Use 416 only if the recall gain matters more than cadence. |
| Motion gate (idle scene) | <2% CPU | 80×60 luma diff per frame. |
| Memory | binary + model + a few MB of static buffers | 640×480 RGB frame = 0.9 MB. Fits the Zero 2W's 512 MB with the OS and camera stack easily; no swap needed. |

Measured here on a desktop (for pipeline validation only — **not** Pi
numbers): NanoDet-m INT8 runs in ~26–33 ms; the SiLU-fused YOLO26n 320
INT8 runs in ~48 ms and 416 INT8 in ~59 ms with 4 threads. The motion
gate cuts a static 8-frame clip from 8 inferences to 3 with no track loss.

### Accuracy on the validation shard

12 images (37 ground-truth people) extracted from a person-centric
WebDataset shard, matched at IoU ≥ 0.5. This shard is deliberately hard:
dense crowds, occlusion, distant people, black-and-white historical
photos. It is a relative comparison, not COCO AP.

| Model (INT8) | `--score 0.45 --min-height-frac 0.06` | `--score 0.30 --min-height-frac 0.02` |
|---|---|---|
| NanoDet-m 320 | precision 0.90, recall **0.24** | precision 0.64, recall **0.43** |
| YOLO26n 320 | precision 0.95, recall **0.54** | precision 0.96, recall **0.62** |
| YOLO26n 416 | precision 1.00, recall **0.62** | precision 0.93, recall **0.73** |

YOLO26n more than doubles recall at the default threshold while keeping
precision. Dense crowds are the weak spot: the 10-person image yields 3
hits at 320 default and 5 at 416 sensitive. If that matches your scene, a
person-only fine-tune is the next step, not a bigger generic model.

Practical operating point: capture at **640×480, 5 fps**. The detector
then runs only on motion / track cadence, and the tracker interpolates
boxes on the frames in between.

## Models

The program auto-detects the model family from its output-blob shapes and
prints `model family: NanoDet` or `model family: YOLO26` at startup.
None of the decoders use blob names.

| Model | File source | Layout | Input | Size |
|---|---|---|---|---|
| **NanoDet-m 320 INT8** | `scripts/fetch_models.sh` (upstream v0.4.0 zip) | paired cls/dis blobs | 320 stretched | ~1.0 MB |
| NanoDet-Plus-m 320 fp32 | fetch script `plus` mode (official ONNX → pnnx) | 4× CHW blobs (c=112) | 320 stretched | ~2.4 MB |
| NanoDet-Plus-m (upstream demo export) | upstream demo_ncnn model | single flat blob | 320 stretched | ~2.3 MB |
| **YOLO26n 320 INT8 (SiLU-fused)** | `scripts/build_yolo26_int8.sh 320 <calib>` | (4+80, 2100) | 320 letterboxed | ~2.5 MB |
| **YOLO26n 416 INT8 (SiLU-fused)** | `scripts/build_yolo26_int8.sh 416 <calib>` | (4+80, 3549) | 416 letterboxed | ~2.5 MB |

The bundled YOLO26n graphs fuse all 87 Swish/SiLU activations into the
preceding convolutions and requantize 42 conv/depthwise links directly to
INT8, removing intermediate float round-trips. They require the bundled
`person_detect` runtime (or an ncnn build with the same activation-type-7
support); stock ncnn will reject them.

All NanoDet serializations work unchanged by inspecting output shapes;
the INT8 and converted-Plus models were run end-to-end on real images.
YOLO26n uses letterbox padding (114 grey) and RGB 0–1 normalization; its
single output already contains decoded `cx,cy,w,h` boxes plus class
probabilities. **NMS is still required**: the NMS-free end-to-end head
does not survive the pnnx/ncnn export, so the existing C NMS runs on the
2100 (320) or 3549 (416) anchors.

Fetch the NanoDet model:

```sh
./scripts/fetch_models.sh            # -> models/nanodet.{param,bin}
```

### YOLO26n export + INT8 quantization (optional, AGPL-3.0)

YOLO26n is stronger on people, at roughly 1.5× NanoDet's compute at 320.
Ultralytics' ncnn export is fp32-only, so quantize it with ncnn's own
tools. On a Linux/WSL host:

```sh
# one-time: host ncnn tools (the Pi cross build does not include them)
cmake -S third_party/ncnn-src -B build-host \
  -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF \
  -DNCNN_BUILD_TOOLS=ON -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF
cmake --build build-host --target ncnnoptimize ncnn2table ncnn2int8 -j

# Python venv with ultralytics + Pillow, then:
PYTHON=$HOME/yolo-venv/bin/python \
  ./scripts/build_yolo26_int8.sh 320 /path/to/calibration/images
# -> models/yolo26n_320/int8/yolo320-int8.{param,bin}

# repeat with 416 for the higher-recall variant
```

The bundled fused models were produced with the ncnn patch in
`external/ncnn-silu-requantize.patch` (base: ncnn commit `65eb8d8`). It
adds activation type 7 (SiLU with beta=1) to the scalar, NEON and SSE/AVX
kernels, teaches `ncnnoptimize` to fold `Swish` into the preceding
convolution, and lets `ncnn2int8` requantize those fused conv→conv links
directly to INT8. On ARM it also routes fused 3×3 depthwise convolutions
through the NEON int8 kernels with the vectorized requantize (instead of
the slow generic fallback the fused graph otherwise hits in the app's
unpacked layout) — that fast path is what makes the fused graph faster
on the Pi Zero 2W (~176 ms @320 / ~297 ms @416 vs ~182/~315 ms unfused).
Apply it before building the host tools:

```sh
cd third_party/ncnn-src && git apply ../../external/ncnn-silu-requantize.patch
```

Without the patch, the stock tools still build a valid model, but every
SiLU stays a separate float layer (the slower graph this repo started
from). Without the runtime side of the patch, `person_detect` rejects the
fused models.

Calibration images should look like your camera: same mounting angle,
lighting and people density. The script letterboxes them to the model
input before running `ncnn2table`, matching runtime preprocessing. Use
100–200 images; more helps, and include night footage if the camera sees
it. Re-exporting at a different size produces a different fixed graph —
the model input size is baked in, so pass the same value to
`--input-size`.

## REST server + Android wrapper (`person_rest`)

`person_rest` turns the detector into a small HTTP service for the phone
on the same WiFi. The Android app is just a WebView around the Pi's
embedded page (`android/MainActivity.kt`), with a JS bridge that turns
detection events into native notifications. There is no TLS and no auth
— trusted home LAN only, never port-forward it.

```sh
# on the Pi, from the bundle directory:
./person_rest --param models/yolo26n_320/yolo320-int8.param \
    --bin models/yolo26n_320/yolo320-int8.bin --input-size 320
# then open http://<pi-ip>:8080/ on the phone
```

| Endpoint | What it does |
|---|---|
| `GET /` | embedded web UI: live video, Capture & classify, auto-capture toggle, toasts |
| `GET /stream` | `multipart/x-mixed-replace` video stream (PPM parts, ~5 fps) |
| `POST /api/capture` | grab one frame, classify it, save the photo; optional `?score=0.30&min_height=0.02` |
| `GET /api/photo/<id>` | a saved snapshot (binary PPM) |
| `GET /api/snapshots` | `{"snapshots":[...]}` newest first |
| `GET /api/detections` | recent detection events with boxes |
| `GET /api/events` | Server-Sent Events push (capture / auto-capture) → phone notification |
| `GET /api/health`, `GET/POST /api/settings` | status; `{"auto_capture":true,"score":0.45,"min_height_frac":0.06}` any subset |

**Camera is a placeholder** (`src/cam.c`, `--cam-device`): default is an
animated synthetic scene, so the whole pipeline runs with no hardware.
Two real-source modes for when the camera is chosen: `file:<path.ppm>`
(still image every frame — bench testing) and `cmd:<shell command>`
(every frame from the command's stdout as one PPM, e.g. an ffmpeg V4L2
one-liner — see `src/main_rest.c`). Images travel as PPM because no JPEG
encoder is linked; the web page parses P6 rasters straight to canvas.

**Auto-capture is OFF by default.** With `--auto-capture` (or the page
toggle / `POST /api/settings`), a worker grabs a frame every ~0.2 s but
only runs inference when the motion gate sees movement (plus a 5 s
heartbeat classify, so a motionless scene still gets checked) — an idle
camera costs almost no CPU. On a person detection it saves a timestamped
snapshot to `./snapshots/`, records an event and pushes it to
`/api/events` (5 s cooldown between auto snapshots; the snapshot
directory is capped at 512 files, oldest unlinked, so the SD card cannot
fill). Settings (`score`, `min_height_frac`, `auto_capture`) persist to
`./person_rest-settings.json` across restarts. Build the app from
`android/` — see `android/README.md` for the manifest entries and Pi
address setup.

The `detcore` library is MISRA C:2012 clean under cppcheck's checker
(`scripts/misra_check.sh`, gated in CI); the host-boundary app code
carries only documented deviations (e.g. bounded `malloc` in the
server/camera layer). See `THIRD_PARTY.md` for licenses (MIT code;
YOLO26n weights remain AGPL-3.0).

> **License:** Ultralytics YOLO26 weights, training code and exporter are
> **AGPL-3.0**. Fine for a personal/hobby deployment; a real problem if
> this becomes a closed product. NanoDet remains Apache-2.0. Keep generated
> YOLO models out of an MIT-licensed distribution if that distinction
> matters to you.

## Build

Pure-core tests need only a C compiler:

```sh
cmake -S . -B build-host -DDETECT_BUILD_APP=OFF
cmake --build build-host && ctest --test-dir build-host
```

Application (needs ncnn built with the C API):

```sh
./scripts/build_ncnn_pi.sh                      # static aarch64 ncnn
cmake -S . -B build-pi \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/pi-zero2w-aarch64.toolchain.cmake" \
  -Dncnn_DIR=$PWD/third_party/ncnn-aarch64/lib/cmake/ncnn
cmake --build build-pi
```

`build_ncnn_pi.sh` configures ncnn with `-DNCNN_C_API=ON
-DNCNN_SIMPLEOCV=OFF -DNCNN_VULKAN=OFF` — the application code itself is
100% C; ncnn is linked only through its stable C ABI (`c_api.h`).

## Run

### Single image (smoke test)

Still-image mode takes binary PPM (P6/P5) — convert any photo with
ImageMagick/Pillow/python, e.g. `python3 -c "from PIL import Image;
Image.open('photo.jpg').convert('RGB').save('photo.ppm')"`:

```sh
./person_detect --param models/nanodet.param --bin models/nanodet.bin \
  --image photo.ppm --out annotated.ppm
# {"frame":0,"event":"detection",...,"label":0,"score_permille":686,"box":[14,161,90,389]}
```

YOLO26n uses the same pipeline with a different model trio:

```sh
./person_detect \
  --param models/yolo26n_320/int8/yolo320-int8.param \
  --bin   models/yolo26n_320/int8/yolo320-int8.bin \
  --input-size 320 --image photo.ppm --out annotated.ppm
# model family: YOLO26
```

For the 416 model use `models/yolo26n_416/int8/...` and
`--input-size 416`. The size must match the exported graph.

### Live camera — USB webcam (V4L2 → ffmpeg → RGB24 pipe)

```sh
ffmpeg -f v4l2 -input_format mjpeg -video_size 640x480 -framerate 5 \
  -i /dev/video0 -f rawvideo -pix_fmt rgb24 - | \
./person_detect --param models/nanodet.param --bin models/nanodet.bin \
  --width 640 --height 480 --format rgb24 \
  --zone 0.15 0.35 0.85 1.0 --snap-dir snapshots
```

### Live camera — Pi Camera Module (CSI → rpicam-vid → YUV420 pipe)

`rpicam-vid` emits native YUV420; the detector converts it internally
(integer BT.601), so no ffmpeg conversion pass burns CPU:

```sh
rpicam-vid -t 0 --width 640 --height 480 --framerate 5 \
  --codec yuv420 --nopreview -o - | \
./person_detect --param models/nanodet.param --bin models/nanodet.bin \
  --width 640 --height 480 --format yuv420 \
  --zone 0.15 0.35 0.85 1.0 --snap-dir snapshots
```

(640×480 also keeps Y-plane rows 16-byte aligned, which libcamera's
YUV420 output wants.) Ready-made units: `deploy/person-detect-usb.service`,
`deploy/person-detect-csi.service`. Both camera examples work unchanged
with YOLO26n — swap `--param`, `--bin` and add `--input-size 320` (or 416).

### Events (stdout, JSON lines — pipe this anywhere)

```json
{"frame":1,"event":"track_new","track":1,"confirmed":1,"label":0,"score_permille":698,"box":[26,160,160,389]}
{"frame":1,"event":"zone_enter","track":1,"confirmed":1,"label":0,"score_permille":698,"box":[26,160,160,389]}
```

`track_new` fires when a track confirms (2 hits by default — single-frame
false positives never alert), `zone_enter/exit` when the track's feet
(bottom-centre of the box) cross the `--zone` rectangle, `track_lost`
when a confirmed track expires. With `--snap-dir`, confirmed-new and
zone-enter events also write an annotated PPM snapshot
(`snap_f<frame>_t<track>.ppm`). Stats go to stderr. Drop the JSON into
your existing stack (MQTT bridge, webhook forwarder, Node-RED…) — the C
program intentionally stays transport-free.

### Key options

| Flag | Default | Meaning |
|---|---|---|
| `--score` | 0.45 | person confidence threshold |
| `--min-height-frac` | 0.06 | ignore boxes shorter than this × frame height |
| `--motion-diff` / `--motion-ratio` | 25 / 0.02 | luma change that wakes the detector |
| `--heartbeat-frames` | 30 | forced detection at least this often (finds a motionless intruder; at 5 fps ≈ every 6 s) |
| `--detect-every-tracked` | 2 | min frames between detections while a track is active (tracker coasts between) |
| `--zone x1 y1 x2 y2` | — | normalised intrusion rectangle (feet test) |
| `--threads` | 4 | ncnn threads |
| `--input-size` | 320 | 320 or 416; for YOLO26n it must match the exported graph |
| `--all-classes` | off | report all 80 COCO classes (debug) |
| `--no-motion-gate` | off | detect on every frame (max accuracy, max CPU/heat) |

## MISRA C:2012

The detection core (`src/image.c` pixel ops incl. letterbox,
`src/nanodet_decode.c`, `src/yolo26_decode.c`, `src/motion.c`,
`src/tracker.c`) is written to MISRA C:2012 and, at the
time of writing, is **clean under cppcheck's MISRA addon** (the only
core findings are Rule 8.7 "could be static" notes that disappear in a
whole-program analysis, since these are the library API used by
`main.c`/tests). It compiles warning-free with
`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
-Wstrict-prototypes -Wmissing-prototypes -Wfloat-equal`.

Discipline applied in the core: no `malloc` (Rule 21.3) — every buffer
is caller-owned static storage with a compile-time capacity; no
recursion; no VLAs; every function prototyped and internally-linked
helpers `static`; explicit fixed-width types and casts; checked ranges
before indexing; final `else` on every if/else chain (15.7).

Documented deviations, all in the host-boundary files
(`src/main.c`, `src/ppm_io.c`, `src/nanodet_ncnn.c`) — a Linux-hosted
camera daemon cannot avoid its OS/libc boundary, so it is quarantined
there instead of spreading through the core:

- Rule 21.6 (stdio): `fopen/fread/fgetc/snprintf/fprintf` for PPM files,
  stdin raw frames, CLI and JSON output. All sizes are bounded and
  return values checked; JSON uses only integer conversions.
- ncnn C API calls (an external C++ library behind a C ABI) and the
  `c_api.h` header.
- `strtof/strtoul/strtol`, `clock()`, `mkdir()` in CLI/OS glue.
- Floating-point arithmetic throughout the decoder (inherent to DFL).

If you need certifiable compliance, run cppcheck with the suppressions
in the README's spirit: `--suppress=misra-c2012-21.6` on the boundary
files and audit the rest — the core should report nothing.

## Layout

```
include/   det_limits.h (capacities), image.h, nanodet_decode.h,
           yolo26_decode.h, motion.h, tracker.h, nanodet_ncnn.h, ppm_io.h
src/       image.c        resize / letterbox / luma / YUV→RGB / drawing (pure)
           nanodet_decode.c  DFL decode (3 layouts) + NMS (pure)
           yolo26_decode.c   YOLO head decode (pure)
           motion.c       motion gate (pure)
           tracker.c      IoU tracker + zone events (pure)
           nanodet_ncnn.c ncnn C-API inference wrapper (both families)
           ppm_io.c       PPM file I/O (boundary)
           main.c         CLI, stream loop, events, snapshots (boundary)
tests/     test_core.c    exact-value unit tests (synthetic head outputs)
scripts/   fetch_models.sh, build_ncnn_pi.sh, build_yolo26_int8.sh,
           validate_person.py
deploy/    systemd units (USB / CSI camera)
cmake/     pi-zero2w-aarch64.toolchain.cmake
```

## Limitations (known, deliberate)

- NanoDet stretches to 320×320; YOLO26n letterboxes at 320 or 416. Very
  distant/small people remain the accuracy limit. 416 buys roughly +8
  recall points on the validation shard at ~1.7× compute. Dense crowds
  are still undercounted by every model in this class.
- YOLO26n ncnn graphs are fixed-size (reshape dimensions are baked in by
  pnnx). Re-export to change the input size; pass the matching
  `--input-size`. The NMS-free end-to-end head is not exported, so C NMS
  still runs.
- YOLO26 weights/tooling are AGPL-3.0 (NanoDet is Apache-2.0).
- Tracker is greedy IoU + velocity — fine for one fixed camera, not a
  re-identification system. Tracks swap under long occlusions.
- One intrusion zone; snapshots are PPM (0.9 MB at 640×480) — convert
  downstream (`ffmpeg -i snap.ppm snap.jpg`) or pipe snapshots to your
  notifier.
- No TLS/MQTT/auth in the C binary by design; front it with your usual
  broker/agent. Treat the JSON stream as untrusted-input-grade data on
  the receiving side.
- Sustained inference heats a Zero 2W in an enclosed case; keep the
  motion gate on (it's also your thermal budget) and give the SoC air.

## License

Pipeline code: MIT. NanoDet model weights are Apache-2.0. YOLO26n model
weights and the Ultralytics exporter are **AGPL-3.0**; generated YOLO
models are not distributed with this repository. The Ultralytics sample
photo used during development is not redistributed here.
