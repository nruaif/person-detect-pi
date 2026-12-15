/* cam.h - camera capture abstraction (host boundary).
 *
 * The real camera hardware is not chosen yet, so capture is behind this
 * small interface:
 *
 *   - device == NULL / "" / "placeholder": synthetic animated test frames
 *     (moving person-shaped silhouette on a gradient scene). This is the
 *     DEFAULT so the REST server, video stream and auto-capture logic can
 *     be exercised end-to-end with no hardware attached. Frames are
 *     clearly synthetic and will usually not trigger the person detector.
 *
 *   - device == "file:<path.ppm>": still-image source; that PPM file is
 *     returned for every frame. Handy for bench-testing classification,
 *     the stream and auto-capture with no camera attached (and the only
 *     mode that also works under QEMU, where popen's /bin/sh is the
 *     host's, not the guest's).
 *
 *   - device == "cmd:<shell command>": runs the command for every frame;
 *     its stdout must be one binary PPM (P6, maxval 255). This is the
 *     integration point for a real camera until a native driver exists,
 *     e.g.:
 *       cmd:ffmpeg -v error -f v4l2 -i /dev/video0 -frames:v 1 \
 *             -f image2pipe -vcodec ppm -
 *     or a wrapper script around rpicam-still / fswebcam that writes a
 *     PPM to stdout.
 *
 * Frames are delivered as RGB24 into a caller-supplied Image (the same
 * view the detector consumes). cam_get_frame() is thread-safe: calls are
 * serialised internally, so the stream handler, manual capture and the
 * auto-capture worker may share one Cam.
 */
#ifndef CAM_H
#define CAM_H

#include "det_limits.h"
#include "image.h"

typedef struct Cam Cam;

/* Create a capture source. device may be NULL (placeholder). The string
 * is copied. Returns NULL on allocation failure. */
Cam *cam_create(const char *device);

/* Release a capture source. Safe on NULL. */
void cam_destroy(Cam *cam);

/* "placeholder", "file" or "cmd" - for /api/health reporting. */
const char *cam_kind(const Cam *cam);

/* Frame geometry the source produces (placeholder: 640x480). */
uint32_t cam_width(const Cam *cam);
uint32_t cam_height(const Cam *cam);

/* Capture one frame into out (must be image_init()'ed with enough
 * capacity for cam_width()*cam_height()*3). For cmd mode the produced
 * PPM must match that geometry (after the call out->width/height may
 * differ if the command changes size - they always describe the frame
 * actually written). */
DetStatus cam_get_frame(Cam *cam, Image *out);

#endif /* CAM_H */
