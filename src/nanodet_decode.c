/* nanodet_decode.c - see nanodet_decode.h. */

#include "nanodet_decode.h"

#include <math.h>

static float clamp_box_value(float v, float hi)
{
    float r = v;
    if (!(r >= 0.0f))
    {
        r = 0.0f; /* also catches NaN */
    }
    else if (r > hi)
    {
        r = hi;
    }
    else
    {
        r = v;
    }
    return r;
}

static bool score_in_range(float v, float lo, float hi)
{
    bool ok = false;
    if (v >= lo)
    {
        if (v <= hi)
        {
            ok = true;
        }
    }
    return ok;
}

DetStatus det_config_validate(const DetConfig *cfg)
{
    DetStatus status = DET_ERR_ARG;
    if (cfg != NULL)
    {
        bool ok = true;
        ok = ok && score_in_range(cfg->score_threshold, 0.0f, 1.0f);
        ok = ok && (cfg->input_w >= DET_INPUT_MIN) && (cfg->input_w <= DET_INPUT_MAX);
        ok = ok && (cfg->input_h >= DET_INPUT_MIN) && (cfg->input_h <= DET_INPUT_MAX);
        ok = ok && (cfg->num_classes >= 1U) && (cfg->num_classes <= DET_MAX_CLASSES);
        ok = ok && ((cfg->reg_max + 1U) >= DET_MIN_REG_BINS) &&
             ((cfg->reg_max + 1U) <= DET_MAX_REG_BINS);
        ok = ok && (cfg->num_strides >= 1U) && (cfg->num_strides <= DET_MAX_STRIDES);
        ok = ok && ((cfg->target_label >= -1) &&
                    (cfg->target_label < (int32_t)cfg->num_classes));
        if (ok)
        {
            uint32_t s = 0U;
            while ((s < cfg->num_strides) && ok)
            {
                uint32_t stride = cfg->strides[s];
                if ((stride < 1U) || (stride > 64U))
                {
                    ok = false;
                }
                /* Feature maps are ceil(input/stride): a 416 input at
                 * stride 64 yields a 7x7 map (416 = 6.5 strides). The
                 * reference prior generator uses ceil() the same way. */
                s++;
            }
        }
        if (ok)
        {
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

uint32_t det_features_per_point(const DetConfig *cfg)
{
    uint32_t features = 0U;
    if (cfg != NULL)
    {
        features = cfg->num_classes + (4U * (cfg->reg_max + 1U));
    }
    return features;
}

uint32_t det_total_points(const DetConfig *cfg)
{
    uint32_t total = 0U;
    if ((cfg != NULL) && (det_config_validate(cfg) == DET_OK))
    {
        uint32_t s = 0U;
        while (s < cfg->num_strides)
        {
            uint32_t stride = cfg->strides[s];
            uint32_t fw = (cfg->input_w + stride - 1U) / stride;
            uint32_t fh = (cfg->input_h + stride - 1U) / stride;
            total += fw * fh;
            s++;
        }
    }
    return total;
}

float det_score_to_prob(float raw_score)
{
    float prob;
    if ((raw_score >= 0.0f) && (raw_score <= 1.0f))
    {
        prob = raw_score;
    }
    else if (raw_score >= 0.0f)
    {
        prob = 1.0f / (1.0f + expf(-raw_score));
    }
    else
    {
        float e = expf(raw_score);
        prob = e / (1.0f + e);
    }
    return prob;
}

float det_box_iou(const DetBox *a, const DetBox *b)
{
    float iou = 0.0f;
    if ((a != NULL) && (b != NULL))
    {
        float x1 = (a->x1 > b->x1) ? a->x1 : b->x1;
        float y1 = (a->y1 > b->y1) ? a->y1 : b->y1;
        float x2 = (a->x2 < b->x2) ? a->x2 : b->x2;
        float y2 = (a->y2 < b->y2) ? a->y2 : b->y2;
        float w = x2 - x1;
        float h = y2 - y1;
        if ((w > 0.0f) && (h > 0.0f))
        {
            float inter = w * h;
            float area_a = (a->x2 - a->x1) * (a->y2 - a->y1);
            float area_b = (b->x2 - b->x1) * (b->y2 - b->y1);
            float uni = area_a + area_b - inter;
            if (uni > 0.0f)
            {
                iou = inter / uni;
            }
        }
    }
    return iou;
}

/* Decode one DFL distance: softmax expectation over bins, times stride.
 * data points at the (reg_max+1) logits for this side. */
static float decode_distance(const float *data, uint32_t bins, uint32_t stride)
{
    float max_v = data[0];
    uint32_t i = 1U;
    while (i < bins)
    {
        if (data[i] > max_v)
        {
            max_v = data[i];
        }
        i++;
    }
    float sum = 0.0f;
    float weighted = 0.0f;
    i = 0U;
    while (i < bins)
    {
        float e = expf(data[i] - max_v);
        sum += e;
        weighted += (float)i * e;
        i++;
    }
    float dis = 0.0f;
    if (sum > 0.0f)
    {
        dis = (weighted / sum) * (float)stride;
    }
    return dis;
}

/* Decode grid point (gx,gy).
 * Scores are read from score_data, DFL bins from dist_data; for combined
 * blobs both pointers are equal and dist_base_feature == num_classes,
 * for paired cls/dis blobs dist_base_feature == 0.
 * Appends to out[*count] when above threshold and capacity remains.
 * Returns false when capacity is exhausted (caller stops). */
static bool decode_one_point(const float *score_data, uint32_t score_ps,
                             uint32_t score_fs,
                             const float *dist_data, uint32_t dist_ps,
                             uint32_t dist_fs, uint32_t dist_base_feature,
                             uint64_t point_index,
                             const DetConfig *cfg,
                             uint32_t gx, uint32_t gy, uint32_t stride,
                             DetBox *out, uint32_t capacity,
                             uint32_t *count)
{
    bool keep_going = true;
    uint64_t sbase = point_index * (uint64_t)score_ps;
    uint64_t dbase = point_index * (uint64_t)dist_ps;

    float best_score_raw = 0.0f;
    int32_t best_label = 0;
    if (cfg->target_label >= 0)
    {
        uint64_t idx = sbase +
            ((uint64_t)(uint32_t)cfg->target_label * (uint64_t)score_fs);
        best_score_raw = score_data[(size_t)idx];
        best_label = cfg->target_label;
    }
    else
    {
        uint32_t c = 0U;
        float best = score_data[(size_t)sbase];
        int32_t lab = 0;
        while (c < cfg->num_classes)
        {
            uint64_t idx = sbase + ((uint64_t)c * (uint64_t)score_fs);
            float v = score_data[(size_t)idx];
            if (v > best)
            {
                best = v;
                lab = (int32_t)c;
            }
            c++;
        }
        best_score_raw = best;
        best_label = lab;
    }
    float prob = det_score_to_prob(best_score_raw);
    if (prob >= cfg->score_threshold)
    {
        if (*count < capacity)
        {
            uint32_t bins = cfg->reg_max + 1U;
            float dists[4];
            uint32_t side = 0U;
            while (side < 4U)
            {
                uint32_t f0 = dist_base_feature + (side * bins);
                /* side logits are dist_fs apart in column-major / CHW
                 * layouts, contiguous in row-major. Handle both by
                 * gathering into a small fixed buffer when needed. */
                if (dist_fs == 1U)
                {
                    const float *side_data =
                        &dist_data[(size_t)(dbase + (uint64_t)f0)];
                    dists[side] = decode_distance(side_data, bins, stride);
                }
                else
                {
                    float gathered[DET_MAX_REG_BINS];
                    uint32_t b = 0U;
                    while (b < bins)
                    {
                        uint64_t feat_idx =
                            (uint64_t)f0 + (uint64_t)b;
                        uint64_t idx = dbase +
                            (feat_idx * (uint64_t)dist_fs);
                        gathered[b] = dist_data[(size_t)idx];
                        b++;
                    }
                    dists[side] = decode_distance(gathered, bins, stride);
                }
                side++;
            }
            float cx = (float)gx * (float)stride;
            float cy = (float)gy * (float)stride;
            DetBox *box = &out[*count];
            box->x1 = clamp_box_value(cx - dists[0], (float)cfg->input_w);
            box->y1 = clamp_box_value(cy - dists[1], (float)cfg->input_h);
            box->x2 = clamp_box_value(cx + dists[2], (float)cfg->input_w);
            box->y2 = clamp_box_value(cy + dists[3], (float)cfg->input_h);
            box->score = prob;
            box->label = best_label;
            *count = *count + 1U;
        }
        else
        {
            keep_going = false;
        }
    }
    return keep_going;
}

DetStatus det_decode_flat(const float *data, uint32_t point_stride,
                          uint32_t feat_stride, const DetConfig *cfg,
                          DetBox *out, uint32_t capacity, uint32_t *out_count)
{
    DetStatus status = DET_ERR_ARG;
    if ((data != NULL) && (cfg != NULL) && (out != NULL) &&
        (out_count != NULL) && (capacity >= 1U))
    {
        if (det_config_validate(cfg) == DET_OK)
        {
            *out_count = 0U;
            uint64_t global_point = 0U;
            bool keep_going = true;
            uint32_t s = 0U;
            status = DET_OK;
            while ((s < cfg->num_strides) && keep_going)
            {
                uint32_t stride = cfg->strides[s];
                uint32_t feat_w = (cfg->input_w + stride - 1U) / stride;
                uint32_t feat_h = (cfg->input_h + stride - 1U) / stride;
                uint32_t gy = 0U;
                while ((gy < feat_h) && keep_going)
                {
                    uint32_t gx = 0U;
                    while ((gx < feat_w) && keep_going)
                    {
                        keep_going = decode_one_point(
                            data, point_stride, feat_stride,
                            data, point_stride, feat_stride,
                            cfg->num_classes,
                            global_point,
                            cfg, gx, gy, stride,
                            out, capacity, out_count);
                        global_point++;
                        gx++;
                    }
                    gy++;
                }
                s++;
            }
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus det_decode_chw(const float *data, uint32_t grid_w, uint32_t grid_h,
                         const DetConfig *cfg, uint32_t scale_index,
                         DetBox *out, uint32_t capacity, uint32_t *out_count)
{
    DetStatus status = DET_ERR_ARG;
    if ((data != NULL) && (cfg != NULL) && (out != NULL) &&
        (out_count != NULL) && (capacity >= 1U) &&
        (scale_index < cfg->num_strides))
    {
        if (det_config_validate(cfg) == DET_OK)
        {
            uint32_t stride = cfg->strides[scale_index];
            uint32_t expect_w = (cfg->input_w + stride - 1U) / stride;
            uint32_t expect_h = (cfg->input_h + stride - 1U) / stride;
            if ((grid_w == expect_w) && (grid_h == expect_h))
            {
                *out_count = 0U;
                uint32_t plane = grid_w * grid_h;
                bool keep_going = true;
                uint32_t gy = 0U;
                status = DET_OK;
                while ((gy < grid_h) && keep_going)
                {
                    uint32_t gx = 0U;
                    while ((gx < grid_w) && keep_going)
                    {
                        uint64_t p = ((uint64_t)gy * (uint64_t)grid_w) +
                                     (uint64_t)gx;
                        keep_going = decode_one_point(
                            data, 1U, plane,
                            data, 1U, plane, cfg->num_classes,
                            p,
                            cfg, gx, gy, stride,
                            out, capacity, out_count);
                        gx++;
                    }
                    gy++;
                }
            }
            else
            {
                status = DET_ERR_FORMAT;
            }
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus det_decode_clsdis(const float *cls_data, uint32_t cls_ps,
                            uint32_t cls_fs,
                            const float *dis_data, uint32_t dis_ps,
                            uint32_t dis_fs,
                            const DetConfig *cfg, uint32_t scale_index,
                            uint32_t grid_w, uint32_t grid_h,
                            DetBox *out, uint32_t capacity,
                            uint32_t *out_count)
{
    DetStatus status = DET_ERR_ARG;
    if ((cls_data != NULL) && (dis_data != NULL) && (cfg != NULL) &&
        (out != NULL) && (out_count != NULL) && (capacity >= 1U) &&
        (scale_index < cfg->num_strides))
    {
        if (det_config_validate(cfg) == DET_OK)
        {
            uint32_t stride = cfg->strides[scale_index];
            uint32_t expect_w = (cfg->input_w + stride - 1U) / stride;
            uint32_t expect_h = (cfg->input_h + stride - 1U) / stride;
            if ((grid_w == expect_w) && (grid_h == expect_h))
            {
                *out_count = 0U;
                bool keep_going = true;
                uint32_t gy = 0U;
                status = DET_OK;
                while ((gy < grid_h) && keep_going)
                {
                    uint32_t gx = 0U;
                    while ((gx < grid_w) && keep_going)
                    {
                        uint64_t p = ((uint64_t)gy * (uint64_t)grid_w) +
                                     (uint64_t)gx;
                        keep_going = decode_one_point(
                            cls_data, cls_ps, cls_fs,
                            dis_data, dis_ps, dis_fs, 0U,
                            p,
                            cfg, gx, gy, stride,
                            out, capacity, out_count);
                        gx++;
                    }
                    gy++;
                }
            }
            else
            {
                status = DET_ERR_FORMAT;
            }
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus det_nms(DetBox *boxes, uint32_t count, float nms_threshold,
                  uint32_t *out_count)
{
    DetStatus status = DET_ERR_ARG;
    if ((boxes != NULL) && (out_count != NULL) &&
        score_in_range(nms_threshold, 0.0f, 1.0f) &&
        (count <= (DET_MAX_CANDIDATES + DET_MAX_DETECTIONS)))
    {
        status = DET_OK;
        /* Selection sort, descending score. n is capped at a few hundred,
         * so O(n^2) is cheaper than a comparator callback on an A53. */
        uint32_t i = 0U;
        while (i < count)
        {
            uint32_t best = i;
            uint32_t j = i + 1U;
            while (j < count)
            {
                if (boxes[j].score > boxes[best].score)
                {
                    best = j;
                }
                j++;
            }
            if (best != i)
            {
                DetBox tmp = boxes[i];
                boxes[i] = boxes[best];
                boxes[best] = tmp;
            }
            i++;
        }
        /* Greedy suppression, compacted in place. */
        uint32_t kept = 0U;
        i = 0U;
        while (i < count)
        {
            bool suppress = false;
            uint32_t k = 0U;
            while (k < kept)
            {
                if (boxes[i].label == boxes[k].label)
                {
                    if (det_box_iou(&boxes[i], &boxes[k]) > nms_threshold)
                    {
                        suppress = true;
                    }
                }
                k++;
            }
            if (!suppress)
            {
                if (kept != i)
                {
                    boxes[kept] = boxes[i];
                }
                kept++;
            }
            i++;
        }
        *out_count = kept;
    }
    return status;
}
