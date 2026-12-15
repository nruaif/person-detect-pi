/* motion.h - cheap motion gate ahead of the neural network.
 *
 * A security camera on a Pi Zero 2W cannot afford inference on every
 * frame, and most frames of a fixed camera contain nothing. This gate
 * runs on a luma thumbnail (<=160x120) and only requests inference when
 * a configurable fraction of pixels changed by more than a configurable
 * delta versus the previous thumbnail. A global illumination jump
 * (fires on >90% of pixels - sunrise, IR-cut relay, auto-exposure hunting)
 * is reported as motion but also re-baselines the gate.
 *
 * The application still runs the detector periodically (heartbeat) and
 * whenever a track is active, so a standing-still intruder is found.
 */
#ifndef MOTION_H
#define MOTION_H

#include "det_limits.h"

typedef struct
{
    uint32_t width;
    uint32_t height;
    uint32_t diff_threshold;      /* luma delta counted as "changed" */
    float change_ratio_threshold; /* fraction of pixels that must change */
    uint8_t prev[MOTION_MAX_PIXELS];
    uint8_t curr[MOTION_MAX_PIXELS];
    bool prev_valid;
    float last_ratio;
} MotionGate;

/* Bind/configure a gate. width/height are the thumbnail dimensions the
 * caller will supply (must fit MOTION_MAX_WIDTH x MOTION_MAX_HEIGHT). */
DetStatus motion_gate_init(MotionGate *gate, uint32_t width, uint32_t height,
                           uint32_t diff_threshold,
                           float change_ratio_threshold);

/* Feed one thumbnail (gate->width x gate->height, row major).
 * Sets *is_motion. The first sample after init/reset always reports
 * motion so the caller performs an initial detection. */
DetStatus motion_gate_update(MotionGate *gate, const uint8_t *gray,
                             uint32_t gray_size, bool *is_motion);

/* Forget the reference frame (next sample is treated as the first). */
void motion_gate_reset(MotionGate *gate);

#endif /* MOTION_H */
