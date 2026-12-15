/* rest_server.h - tiny REST/HTTP server around the person detector.
 *
 * Intended deployment: the Pi and the phone share one WiFi LAN. The Pi
 * serves a video stream plus a small JSON API; the Android app is a thin
 * WebView wrapper around the embedded page (see web_ui.h and
 * android/MainActivity.kt). There is deliberately no TLS and no auth -
 * keep this on a trusted home LAN, never port-forward it.
 *
 * Endpoints
 *   GET  /                  embedded web UI (video, capture, toggles)
 *   GET  /stream            multipart PPM video stream (~CONFIG fps)
 *   POST /api/capture       capture one frame, classify it, save the
 *                           photo. Optional query: ?score=0.30&min_height=0.02
 *   GET  /api/photo/<id>    a saved snapshot (binary PPM)
 *   GET  /api/snapshots     {"snapshots":["<id>", ...]} newest first
 *   GET  /api/detections    recent detection events (with boxes)
 *   GET  /api/events        Server-Sent Events push of new events
 *   GET  /api/health        {"ok":true,"camera":"placeholder",...}
 *   GET  /api/settings      current score/min_height/auto_capture
 *   POST /api/settings      {"auto_capture":true,"score":0.45,
 *                            "min_height_frac":0.06} (any subset)
 *
 * Auto-capture (OFF by default): when enabled, a worker thread grabs a
 * frame every ~0.2 s but only runs inference when the motion gate sees
 * movement (plus a 5 s heartbeat classify for motionless scenes), so an
 * idle camera costs almost no CPU. On a person detection it saves a
 * timestamped snapshot into snap_dir, records an event and pushes it to
 * /api/events subscribers (the phone shows a notification). A 5 s
 * cooldown between auto snapshots stops a standing person from filling
 * the SD card; snap_dir is also capped (oldest snapshot unlinked past
 * REST_MAX_SNAPSHOTS). Settings persist to ./person_rest-settings.json
 * across restarts (see rest_server.c).
 *
 * Per-request score/min_height overrides are applied to the shared
 * NanodetNet under the detect mutex and restored afterwards.
 */
#ifndef REST_SERVER_H
#define REST_SERVER_H

#include <stdbool.h>
#include <stdint.h>

typedef struct
{
    const char *bind_addr;   /* e.g. "0.0.0.0" */
    uint16_t port;           /* e.g. 8080 */
    const char *param_path;  /* ncnn .param */
    const char *bin_path;    /* ncnn .bin */
    uint32_t input_size;     /* 320 or 416 */
    uint32_t num_threads;    /* detector threads (4 on Pi Zero 2W) */
    float score_threshold;   /* default 0.45 */
    float min_height_frac;   /* default 0.06 */
    bool auto_capture;       /* default OFF (see above) */
    const char *snap_dir;    /* snapshots directory, created if needed */
    const char *cam_device;  /* NULL/"placeholder", "file:<x.ppm>" or "cmd:<command>" */
    uint32_t stream_fps;     /* video stream frame rate, e.g. 5 */
} RestConfig;

/* Load the model, start the auto-capture worker (idle unless enabled),
 * and serve HTTP forever. Returns nonzero only on a fatal startup error
 * (bad config/model, bind failure); individual bad requests get HTTP
 * error responses and the server keeps running. */
int rest_server_run(const RestConfig *cfg);

#endif /* REST_SERVER_H */
