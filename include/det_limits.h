/* det_limits.h - fixed capacities for the person-detection pipeline.
 *
 * MISRA C:2012 approach: every buffer in the core pipeline has a compile
 * time bound and is owned by the caller (static storage in this
 * application).  There is no dynamic allocation in the core (Rule 21.3).
 */
#ifndef DET_LIMITS_H
#define DET_LIMITS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* NanoDet / COCO geometry. */
#define DET_MAX_CLASSES       (80U)
#define DET_MAX_STRIDES       (4U)
#define DET_MIN_REG_BINS      (2U)    /* reg_max >= 1  */
#define DET_MAX_REG_BINS      (16U)   /* reg_max <= 15 */
#define DET_INPUT_MIN         (64U)
#define DET_INPUT_MAX         (416U)

/* Candidate / detection caps. 512 pre-NMS candidates is far above what a
 * 320x320 NanoDet head emits above a 0.45 threshold on a fixed camera. */
#define DET_MAX_CANDIDATES    (512U)
#define DET_MAX_DETECTIONS    (128U)

/* Source frame caps: 1280x720 RGB24 = 2,764,800 bytes of static buffer. */
#define IMAGE_MAX_WIDTH       (1280U)
#define IMAGE_MAX_HEIGHT      (720U)
#define IMAGE_MAX_RGB_BYTES   (2764800U)

/* Motion gate works on a tiny luma thumbnail. */
#define MOTION_MAX_WIDTH      (160U)
#define MOTION_MAX_HEIGHT     (120U)
#define MOTION_MAX_PIXELS     (19200U)

/* Tracker capacity. */
#define TRACK_MAX_TRACKS      (16U)
#define TRACK_EVENT_QUEUE     (32U)

/* CLI string bounds (host boundary code only). */
#define APP_PATH_MAX          (255U)

/* Status codes returned by every core function.  No errno, no globals. */
typedef enum
{
    DET_OK = 0,
    DET_ERR_ARG = -1,
    DET_ERR_RANGE = -2,
    DET_ERR_IO = -3,
    DET_ERR_FORMAT = -4,
    DET_ERR_MODEL = -5,
    DET_ERR_UNSUPPORTED = -6
} DetStatus;

#endif /* DET_LIMITS_H */
