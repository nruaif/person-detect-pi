# Third-party components and licenses

| Component | License | Notes |
|---|---|---|
| [ncnn](https://github.com/Tencent/ncnn) (runtime + `ncnnoptimize`/`ncnn2int8` tools) | BSD-3-Clause | The local modifications (SiLU activation type 7, ARM depthwise fast path, requantize fixes) are in `external/ncnn-silu-requantize.patch` against ncnn commit `65eb8d8`. |
| NanoDet / NanoDet-Plus (RangiLyu) — pretrained weights in `models/nanodet.*`, `dist-pi/models/nanodet.*` | Apache-2.0 | Decoder in `src/nanodet_decode.c` follows the upstream reference post-processing. |
| YOLO26n (Ultralytics) — weights and ncnn exports in `models/yolo26n_*`, `dist-pi/models/yolo26n_*` | **AGPL-3.0** | Training code, weights and exporter are AGPL-3.0. Fine for personal use; distributing this repository (including the model files) has AGPL implications — see the note in `README.md`. Our own code is MIT (see `LICENSE`), but that does not re-license the YOLO weights. |
| COCO class label semantics (label 0 = person) | — | Standard COCO category ids. |
| cppcheck + MISRA addon (dev/CI only, not bundled) | GPL-3.0 (tool) | Used by `scripts/misra_check.sh`; reports land in `test-out/misra/`. |
