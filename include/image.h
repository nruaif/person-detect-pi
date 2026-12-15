/* image.h - RGB24 still-image handling: PPM I/O, resize, luma, drawing.
 *
 * The Image struct never owns memory.  The caller supplies a fixed buffer
 * and its capacity; every function checks the requested geometry against
 * that capacity before touching the buffer (MISRA C:2012 Rules 18.1, 18.4
 * intent: indices are computed, bounds are checked).
 */
#ifndef IMAGE_H
#define IMAGE_H

#include "det_limits.h"

typedef struct
{
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;   /* >= width*3 */
    uint32_t capacity_bytes; /* size of data[] supplied by caller */
    uint8_t *data;           /* RGB24, row major */
} Image;

/* Bind an Image view to caller storage. */
DetStatus image_init(Image *img, uint8_t *buffer, uint32_t capacity_bytes,
                     uint32_t width, uint32_t height);

/* PPM file I/O is declared in ppm_io.h (host-boundary file). */

/* Bilinear resize src -> dst (both RGB24 Image views). */
DetStatus image_resize_rgb(const Image *src, Image *dst);

/* Aspect-preserving letterbox: scale src into dst (which stays fixed
 * size) and fill the remaining margins with pad_value.  Reports where the
 * scaled image landed and how large it is, so detections in dst pixel
 * coordinates can be mapped back. */
DetStatus image_letterbox_rgb(const Image *src, Image *dst,
                              uint8_t pad_value, uint32_t *pad_x,
                              uint32_t *pad_y, uint32_t *scaled_w,
                              uint32_t *scaled_h);

/* Sample a small grey thumbnail from an RGB24 image (nearest neighbour on
 * pixel centres - adequate for a motion gate, not for display). */
DetStatus image_to_gray_small_rgb(const Image *src, uint8_t *gray,
                                  uint32_t gray_capacity,
                                  uint32_t gray_w, uint32_t gray_h);

/* Sample a small grey thumbnail from a single-plane luma source
 * (e.g. the Y plane of a YUV420P frame from a CSI camera). */
DetStatus image_to_gray_small_plane(const uint8_t *plane, uint32_t stride_bytes,
                                    uint32_t width, uint32_t height,
                                    uint8_t *gray, uint32_t gray_capacity,
                                    uint32_t gray_w, uint32_t gray_h);

/* Convert a whole YUV420P (I420) frame to RGB24, BT.601 limited range.
 * Frame dimensions must be even. src_size must be width*height*3/2. */
DetStatus image_yuv420_to_rgb(const uint8_t *src, uint32_t src_size,
                              uint32_t width, uint32_t height, Image *dst);

/* Draw a clipped rectangle outline. Coordinates are signed so callers can
 * pass box corners without pre-clipping. thickness >= 1. */
DetStatus image_draw_rect(Image *img, int32_t x1, int32_t y1,
                          int32_t x2, int32_t y2, uint32_t thickness,
                          uint8_t r, uint8_t g, uint8_t b);

/* Fill an axis aligned rectangle (clipped). Used for the label bar. */
DetStatus image_fill_rect(Image *img, int32_t x1, int32_t y1,
                          int32_t x2, int32_t y2,
                          uint8_t r, uint8_t g, uint8_t b);

#endif /* IMAGE_H */
