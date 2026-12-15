/* nanodet_ncnn.h - ncnn inference wrapper (ncnn C API, no OpenCV).
 *
 * The application code is C11; ncnn itself is C++ internally but exposes
 * the stable C ABI in c_api.h (ncnn_net_create, ncnn_mat_from_pixels...)
 * which is exactly what this wrapper uses. Build ncnn with
 * -DNCNN_C_API=ON -DNCNN_SIMPLEOCV=OFF -DNCNN_VULKAN=OFF.
 *
 * Two published model exports are supported (see nanodet_decode.h):
 *   - upstream demo_ncnn single-output (flat) model
 *   - pnnx/torchscript 4-output CHW model (nihui/ncnn-assets)
 * Output blobs are enumerated by index; no blob names are assumed.
 *
 * A YOLO26 (Ultralytics) ncnn export is also accepted: its single
 * (4+classes, points) blob is recognised at load time and decoded with
 * yolo26_decode.h. YOLO inputs are letterboxed (stride-preserving resize
 * + 114 grey padding) and normalised by 1/255, unlike the stretched
 * NanoDet path. Model kind is probed once with a dummy forward pass.
 */
#ifndef NANODET_NCNN_H
#define NANODET_NCNN_H

#include <c_api.h>

#include "det_limits.h"
#include "image.h"
#include "nanodet_decode.h"

typedef struct
{
    ncnn_net_t net;
    ncnn_option_t opt;
    DetConfig cfg;
    float nms_threshold;
    float min_height_frac;
    int32_t model_kind;         /* DET_MODEL_* below */
    /* Scratch for the letterboxed YOLO input (uint8 RGB24). Static like
     * every other buffer in this program; max input is 416x416. */
    uint8_t yolo_input[DET_INPUT_MAX * DET_INPUT_MAX * 3U];
    DetBox candidates[DET_MAX_CANDIDATES];
} NanodetNet;

#define DET_MODEL_NANODET  (0)
#define DET_MODEL_YOLO26   (1)

/* Load .param/.bin. num_threads in 1..8 (use 4 on a Pi Zero 2W).
 * cfg is copied. min_height_frac discards boxes whose height is below
 * that fraction of the source frame height (small-object FPs at range). */
DetStatus nanodet_net_load(NanodetNet *self, const char *param_path,
                           const char *bin_path, uint32_t num_threads,
                           const DetConfig *cfg, float nms_threshold,
                           float min_height_frac);

/* Release ncnn objects. Safe on a zeroed / failed-load struct. */
void nanodet_net_unload(NanodetNet *self);

/* Model family detected at load time ("NanoDet" or "YOLO26"). */
const char *nanodet_net_model_name(const NanodetNet *self);

/* Run detection on one RGB24 image. Boxes are written in source-image
 * pixel coordinates, sorted by descending score, after NMS. */
DetStatus nanodet_net_detect(NanodetNet *self, const Image *rgb,
                             DetBox *out, uint32_t capacity,
                             uint32_t *out_count);

#endif /* NANODET_NCNN_H */
