/* nanodet_decode.h - pure-C decode of a NanoDet / NanoDet-Plus head.
 *
 * This is a faithful C port of the reference post-processing in
 * RangiLyu/nanodet demo_ncnn/nanodet.cpp and Tencent/ncnn
 * examples/nanodetplus_pnnx.cpp:
 *
 *   - anchor-free centre priors on strides {8,16,32,64}
 *   - per-class scores (sigmoid)
 *   - box regression distance decoding by Distribution Focal Loss:
 *     softmax over (reg_max+1) bins per side, expectation * stride
 *
 * Two serialized layouts are supported so both published ncnn exports
 * work unchanged:
 *   (a) flat:    one blob, rows = total grid points across all strides,
 *                row length = num_classes + 4*(reg_max+1)
 *                (upstream RangiLyu demo_ncnn model, output "output")
 *   (b) CHW:     one blob per stride, c = num_classes + 4*(reg_max+1),
 *                w x h = feature map for that stride
 *                (pnnx/torchscript export used by ncnn examples)
 *
 * Scores may be probabilities already (upstream export applies sigmoid in
 * graph) or raw logits (pnnx export). det_score_to_prob() accepts both:
 * a value inside [0,1] is taken as a probability, anything else is passed
 * through a sigmoid. Argmax behaviour on an all-logit row is unaffected.
 *
 * No allocation, no recursion, all loops have fixed bounds.
 */
#ifndef NANODET_DECODE_H
#define NANODET_DECODE_H

#include "det_limits.h"

typedef struct
{
    uint32_t input_w;
    uint32_t input_h;
    uint32_t num_classes;
    uint32_t reg_max;                     /* bins per side = reg_max + 1 */
    uint32_t strides[DET_MAX_STRIDES];
    uint32_t num_strides;
    float score_threshold;                /* probability, 0..1 */
    int32_t target_label;                 /* -1 = all classes, 0 = person */
} DetConfig;

typedef struct
{
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t label;
} DetBox;

/* Validate a configuration (ranges and stride divisibility). */
DetStatus det_config_validate(const DetConfig *cfg);

/* Features per grid point: num_classes + 4*(reg_max+1). */
uint32_t det_features_per_point(const DetConfig *cfg);

/* Total grid points across all strides for cfg input size. */
uint32_t det_total_points(const DetConfig *cfg);

/* Numerically stable sigmoid / probability normalisation helper. */
float det_score_to_prob(float raw_score);

/* Intersection over union of two boxes (0 if union is degenerate). */
float det_box_iou(const DetBox *a, const DetBox *b);

/* Decode layout (a): flat blob.
 *   element(point p, feature f) = data[p*point_stride + f*feat_stride]
 * Row-major flat model: point_stride = features, feat_stride = 1.
 * Column-major flat model: point_stride = 1, feat_stride = total_points.
 * Output boxes are in model-input pixel coordinates. At most `capacity`
 * boxes are written; *out_count receives the number written. */
DetStatus det_decode_flat(const float *data, uint32_t point_stride,
                          uint32_t feat_stride, const DetConfig *cfg,
                          DetBox *out, uint32_t capacity, uint32_t *out_count);

/* Decode layout (b): one CHW blob for a single stride level.
 * element(channel c, y, x) = data[c*grid_w*grid_h + y*grid_w + x] */
DetStatus det_decode_chw(const float *data, uint32_t grid_w, uint32_t grid_h,
                         const DetConfig *cfg, uint32_t scale_index,
                         DetBox *out, uint32_t capacity, uint32_t *out_count);

/* Decode layout (c): paired cls / dis blobs for one stride level
 * (upstream int8 export: cls_pred_stride_N + dis_pred_stride_N).
 *   cls element(point p, class c) = cls_data[p*cls_point_stride + c*cls_feat_stride]
 *   dis element(point p, feature f) = dis_data[p*dis_point_stride + f*dis_feat_stride]
 * where dis features are the 4*(reg_max+1) DFL bins with no class offset.
 * Point p runs over the grid row-major (gy*grid_w + gx). */
DetStatus det_decode_clsdis(const float *cls_data, uint32_t cls_point_stride,
                            uint32_t cls_feat_stride,
                            const float *dis_data, uint32_t dis_point_stride,
                            uint32_t dis_feat_stride,
                            const DetConfig *cfg, uint32_t scale_index,
                            uint32_t grid_w, uint32_t grid_h,
                            DetBox *out, uint32_t capacity,
                            uint32_t *out_count);

/* In-place sort by descending score, then greedy class-aware NMS.
 * boxes[0..count) are compacted; *out_count receives the kept count. */
DetStatus det_nms(DetBox *boxes, uint32_t count, float nms_threshold,
                  uint32_t *out_count);

#endif /* NANODET_DECODE_H */
