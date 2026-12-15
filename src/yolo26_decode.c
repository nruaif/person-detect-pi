/* yolo26_decode.c - see yolo26_decode.h. */

#include "yolo26_decode.h"

static float clamp_input_coord(float v, float hi)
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

DetStatus det_yolo26_decode(const float *data, uint32_t points,
                            uint32_t point_stride, uint32_t feat_stride,
                            uint32_t num_classes, uint32_t input_w,
                            uint32_t input_h, float score_threshold,
                            int32_t target_label,
                            DetBox *out, uint32_t capacity,
                            uint32_t *out_count)
{
    DetStatus status = DET_ERR_ARG;
    bool args_ok = true;
    args_ok = args_ok && (data != NULL) && (out != NULL) &&
              (out_count != NULL);
    args_ok = args_ok && (points >= 1U) && (points <= DET_YOLO_MAX_POINTS);
    args_ok = args_ok && (point_stride >= 1U) && (feat_stride >= 1U);
    args_ok = args_ok && (num_classes >= 1U) &&
              (num_classes <= DET_MAX_CLASSES);
    args_ok = args_ok && (input_w >= 1U) && (input_h >= 1U);
    args_ok = args_ok && (score_threshold >= 0.0f) &&
              (score_threshold <= 1.0f);
    args_ok = args_ok && (target_label >= -1) &&
              (target_label < (int32_t)num_classes);
    if (args_ok)
    {
        if (capacity >= 1U)
        {
            *out_count = 0U;
            status = DET_OK;
            uint32_t p = 0U;
            bool keep_going = true;
            while ((p < points) && keep_going)
            {
                uint64_t base = (uint64_t)p * (uint64_t)point_stride;
                float cx = data[(size_t)base];
                float cy = data[(size_t)(base + (uint64_t)feat_stride)];
                float w = data[(size_t)(base +
                             (uint64_t)(2U * feat_stride))];
                float h = data[(size_t)(base +
                             (uint64_t)(3U * feat_stride))];

                float best_raw = 0.0f;
                int32_t best_label = 0;
                uint64_t score_base = base +
                    ((uint64_t)4U * (uint64_t)feat_stride);
                if (target_label >= 0)
                {
                    uint64_t idx = score_base +
                        ((uint64_t)(uint32_t)target_label *
                         (uint64_t)feat_stride);
                    best_raw = data[(size_t)idx];
                    best_label = target_label;
                }
                else
                {
                    float best = data[(size_t)score_base];
                    int32_t lab = 0;
                    uint32_t c = 0U;
                    while (c < num_classes)
                    {
                        uint64_t idx = score_base +
                            ((uint64_t)c * (uint64_t)feat_stride);
                        float v = data[(size_t)idx];
                        if (v > best)
                        {
                            best = v;
                            lab = (int32_t)c;
                        }
                        c++;
                    }
                    best_raw = best;
                    best_label = lab;
                }

                float prob = det_score_to_prob(best_raw);
                if ((prob >= score_threshold) && (w > 0.0f) && (h > 0.0f))
                {
                    float half_w = w * 0.5f;
                    float half_h = h * 0.5f;
                    DetBox box;
                    box.x1 = clamp_input_coord(cx - half_w, (float)input_w);
                    box.y1 = clamp_input_coord(cy - half_h, (float)input_h);
                    box.x2 = clamp_input_coord(cx + half_w, (float)input_w);
                    box.y2 = clamp_input_coord(cy + half_h, (float)input_h);
                    box.score = prob;
                    box.label = best_label;
                    if ((box.x2 > box.x1) && (box.y2 > box.y1))
                    {
                        if (*out_count < capacity)
                        {
                            out[*out_count] = box;
                            *out_count = *out_count + 1U;
                        }
                        else
                        {
                            keep_going = false;
                        }
                    }
                }
                p++;
            }
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}
