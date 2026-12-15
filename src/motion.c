/* motion.c - see motion.h. */

#include "motion.h"

DetStatus motion_gate_init(MotionGate *gate, uint32_t width, uint32_t height,
                           uint32_t diff_threshold,
                           float change_ratio_threshold)
{
    DetStatus status = DET_ERR_ARG;
    if (gate != NULL)
    {
        bool ok = true;
        ok = ok && (width >= 1U) && (width <= MOTION_MAX_WIDTH);
        ok = ok && (height >= 1U) && (height <= MOTION_MAX_HEIGHT);
        ok = ok && (diff_threshold <= 255U);
        ok = ok && (change_ratio_threshold >= 0.0f) &&
             (change_ratio_threshold <= 1.0f);
        if (ok)
        {
            uint32_t i = 0U;
            uint32_t npix = width * height;
            while (i < npix)
            {
                gate->prev[i] = 0U;
                gate->curr[i] = 0U;
                i++;
            }
            gate->width = width;
            gate->height = height;
            gate->diff_threshold = diff_threshold;
            gate->change_ratio_threshold = change_ratio_threshold;
            gate->prev_valid = false;
            gate->last_ratio = 0.0f;
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

void motion_gate_reset(MotionGate *gate)
{
    if (gate != NULL)
    {
        gate->prev_valid = false;
        gate->last_ratio = 0.0f;
    }
}

DetStatus motion_gate_update(MotionGate *gate, const uint8_t *gray,
                             uint32_t gray_size, bool *is_motion)
{
    DetStatus status = DET_ERR_ARG;
    if ((gate != NULL) && (gray != NULL) && (is_motion != NULL))
    {
        uint32_t npix = gate->width * gate->height;
        if ((gate->width >= 1U) && (gray_size >= npix))
        {
            uint32_t i = 0U;
            while (i < npix)
            {
                gate->curr[i] = gray[i];
                i++;
            }
            if (!gate->prev_valid)
            {
                *is_motion = true;
                gate->last_ratio = 1.0f;
            }
            else
            {
                uint32_t changed = 0U;
                i = 0U;
                while (i < npix)
                {
                    int32_t d = (int32_t)gate->curr[i] - (int32_t)gate->prev[i];
                    if (d < 0)
                    {
                        d = -d;
                    }
                    if ((uint32_t)d > gate->diff_threshold)
                    {
                        changed++;
                    }
                    i++;
                }
                float ratio = (float)changed / (float)npix;
                gate->last_ratio = ratio;
                /* Global illumination jump: almost everything changed.
                 * Report motion (an initial detection is cheap insurance)
                 * but the re-baseline below stops it re-firing. */
                (*is_motion) = (ratio >= gate->change_ratio_threshold);
            }
            /* prev := curr */
            i = 0U;
            while (i < npix)
            {
                gate->prev[i] = gate->curr[i];
                i++;
            }
            gate->prev_valid = true;
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}
