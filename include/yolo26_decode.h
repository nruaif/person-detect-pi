/* yolo26_decode.h - pure-C decode of a YOLO26 / YOLOv8-style detection head.
 *
 * Ultralytics ncnn exports emit one output blob shaped
 *     (4 + num_classes, points)   [feature-major]  or its transpose,
 * where the first four features are the box centre/size in model-input
 * pixels (cx, cy, w, h) and the remaining features are per-class
 * probabilities (the export graph applies sigmoid; det_score_to_prob()
 * still accepts raw logits for robustness).
 *
 * There is no objectness channel and no DFL bins in this head - the
 * decoder is therefore much simpler than the NanoDet one.
 *
 * No allocation, no recursion, all loops have fixed bounds.
 */
#ifndef YOLO26_DECODE_H
#define YOLO26_DECODE_H

#include "det_limits.h"
#include "nanodet_decode.h"

/* Upper bound for YOLO grid points (640 input = 8400 anchors). */
#define DET_YOLO_MAX_POINTS   (8400U)

/* Decode one YOLO-style output blob.
 *   data[p*point_stride + f*feat_stride] is feature f of anchor p.
 * Boxes are written in model-input pixel coordinates, clamped to the
 * input rectangle, when their selected class score is >= score_threshold.
 * target_label >= 0 selects that class (COCO person = 0); -1 takes the
 * argmax class. At most `capacity` boxes are written; *out_count receives
 * the number written. */
DetStatus det_yolo26_decode(const float *data, uint32_t points,
                            uint32_t point_stride, uint32_t feat_stride,
                            uint32_t num_classes, uint32_t input_w,
                            uint32_t input_h, float score_threshold,
                            int32_t target_label,
                            DetBox *out, uint32_t capacity,
                            uint32_t *out_count);

#endif /* YOLO26_DECODE_H */
