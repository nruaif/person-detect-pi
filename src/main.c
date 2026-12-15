/* main.c - person-detection security camera for Raspberry Pi Zero 2W.
 *
 * Pipeline (all C11, core logic MISRA C:2012 style, see README for the
 * documented deviations at the Linux/stdio/ncnn boundary):
 *
 *   source (PPM file | raw RGB24/YUV420P pipe on stdin)
 *     -> luma thumbnail -> motion gate
 *     -> NanoDet-Plus (ncnn int8, person class)     [when gate/cadence say so]
 *     -> DFL decode + NMS + size filter
 *     -> IoU tracker (velocity coast between inferences)
 *     -> events as JSON lines on stdout, snapshots as PPM on alert
 *
 * Camera on the Pi:  rpicam-vid (CSI, YUV420) or ffmpeg (USB, RGB24)
 * both pipe straight into this program's stdin. See README/deploy. */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if defined(_WIN32)
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#include "det_limits.h"
#include "image.h"
#include "motion.h"
#include "nanodet_ncnn.h"
#include "ppm_io.h"
#include "tracker.h"

/* ------------------------------------------------------------------ */
/* static storage (no dynamic allocation anywhere in this program)     */

static uint8_t frame_buf[IMAGE_MAX_RGB_BYTES];
static uint8_t raw_buf[IMAGE_MAX_RGB_BYTES];
static uint8_t gray_buf[MOTION_MAX_PIXELS];

static NanodetNet net;
static DetBox dets[DET_MAX_DETECTIONS];
static MotionGate gate;
static Tracker tracker;

/* ------------------------------------------------------------------ */
/* configuration                                                       */

typedef enum
{
    FMT_RGB24 = 0,
    FMT_YUV420 = 1
} InputFormat;

typedef struct
{
    char param_path[APP_PATH_MAX];
    char bin_path[APP_PATH_MAX];
    char image_path[APP_PATH_MAX];
    char out_path[APP_PATH_MAX];
    char snap_dir[APP_PATH_MAX];
    uint32_t input_size;
    uint32_t num_threads;
    float score_threshold;
    float nms_threshold;
    int32_t target_label;
    float min_height_frac;
    uint32_t frame_width;
    uint32_t frame_height;
    InputFormat format;
    uint32_t motion_diff;
    float motion_ratio;
    bool motion_gate_enabled;
    uint32_t heartbeat_frames;
    uint32_t detect_every_tracked;
    uint32_t max_frames; /* 0 = until EOF */
    bool zone_enabled;
    float zone_x1;
    float zone_y1;
    float zone_x2;
    float zone_y2;
} AppConfig;

static void config_defaults(AppConfig *cfg)
{
    uint32_t i;
    for (i = 0U; i < APP_PATH_MAX; i++)
    {
        cfg->param_path[i] = '\0';
        cfg->bin_path[i] = '\0';
        cfg->image_path[i] = '\0';
        cfg->out_path[i] = '\0';
        cfg->snap_dir[i] = '\0';
    }
    /* install-friendly defaults (see scripts/fetch_models.sh) */
    const char *p = "nanodet.param";
    const char *b = "nanodet.bin";
    uint32_t k = 0U;
    while ((k < (APP_PATH_MAX - 1U)) && (p[k] != '\0'))
    {
        cfg->param_path[k] = p[k];
        k++;
    }
    k = 0U;
    while ((k < (APP_PATH_MAX - 1U)) && (b[k] != '\0'))
    {
        cfg->bin_path[k] = b[k];
        k++;
    }
    cfg->input_size = 320U;
    cfg->num_threads = 4U;
    cfg->score_threshold = 0.45f;
    cfg->nms_threshold = 0.5f;
    cfg->target_label = 0; /* COCO person */
    cfg->min_height_frac = 0.06f;
    cfg->frame_width = 640U;
    cfg->frame_height = 480U;
    cfg->format = FMT_RGB24;
    cfg->motion_diff = 25U;
    cfg->motion_ratio = 0.02f;
    cfg->motion_gate_enabled = true;
    cfg->heartbeat_frames = 30U;
    cfg->detect_every_tracked = 2U;
    cfg->max_frames = 0U;
    cfg->zone_enabled = false;
    cfg->zone_x1 = 0.0f;
    cfg->zone_y1 = 0.0f;
    cfg->zone_x2 = 0.0f;
    cfg->zone_y2 = 0.0f;
}

/* ------------------------------------------------------------------ */
/* small helpers                                                       */

static bool str_equal(const char *a, const char *b)
{
    bool eq = true;
    uint32_t i = 0U;
    bool done = false;
    while (!done)
    {
        if (a[i] != b[i])
        {
            eq = false;
            done = true;
        }
        else if (a[i] == '\0')
        {
            done = true;
        }
        else
        {
            i++;
        }
    }
    return eq;
}

static bool copy_path(char *dst, uint32_t cap, const char *src)
{
    bool ok = false;
    uint32_t n = 0U;
    uint32_t i = 0U;
    while (src[n] != '\0')
    {
        n++;
    }
    if ((cap >= 2U) && (n >= 1U) && (n < cap))
    {
        while (i < n)
        {
            dst[i] = src[i];
            i++;
        }
        dst[n] = '\0';
        ok = true;
    }
    return ok;
}

static bool parse_u32(const char *text, uint32_t *value)
{
    bool ok = false;
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(text, &end, 10);
    if ((errno == 0) && (end != NULL) && (*end == '\0') && (end != text) &&
        (v <= 4294967295UL))
    {
        *value = (uint32_t)v;
        ok = true;
    }
    return ok;
}

static bool parse_float(const char *text, float *value)
{
    bool ok = false;
    char *end = NULL;
    errno = 0;
    float v = strtof(text, &end);
    if ((errno == 0) && (end != NULL) && (*end == '\0') && (end != text) &&
        (v == v) && (v >= -1.0e30f) && (v <= 1.0e30f))
    {
        *value = v;
        ok = true;
    }
    return ok;
}

static void print_usage(const char *prog)
{
    (void)fprintf(stderr, "Usage: %s [options]\n", prog);
    (void)fprintf(stderr, "  --param FILE --bin FILE   ncnn model (default nanodet.param/.bin)\n");
    (void)fprintf(stderr, "  --input-size N            320 (default) or 416\n");
    (void)fprintf(stderr, "  --threads N               ncnn threads 1..4 (default 4)\n");
    (void)fprintf(stderr, "  --score F                 person threshold (default 0.45)\n");
    (void)fprintf(stderr, "  --nms F                   NMS IoU (default 0.5)\n");
    (void)fprintf(stderr, "  --all-classes             report all COCO classes (debug)\n");
    (void)fprintf(stderr, "  --min-height-frac F       min box height / frame height (0.06)\n");
    (void)fprintf(stderr, "  --image in.ppm            single PPM image mode\n");
    (void)fprintf(stderr, "  --out out.ppm             annotated output for --image mode\n");
    (void)fprintf(stderr, "  --width N --height N      stdin raw frame size (640x480)\n");
    (void)fprintf(stderr, "  --format rgb24|yuv420     stdin raw format (default rgb24)\n");
    (void)fprintf(stderr, "  --no-motion-gate          run detector on every frame\n");
    (void)fprintf(stderr, "  --motion-diff N           luma delta for motion (25)\n");
    (void)fprintf(stderr, "  --motion-ratio F          changed-pixel fraction (0.02)\n");
    (void)fprintf(stderr, "  --heartbeat-frames N      forced detect interval, idle (30)\n");
    (void)fprintf(stderr, "  --detect-every-tracked N  detect interval while tracked (2)\n");
    (void)fprintf(stderr, "  --zone x1 y1 x2 y2        normalised intrusion rectangle\n");
    (void)fprintf(stderr, "  --snap-dir DIR            write PPM snapshot on alert events\n");
    (void)fprintf(stderr, "  --max-frames N            stop after N frames (0 = EOF)\n");
    (void)fprintf(stderr, "  --help\n");
}

/* Parse argv. Returns 0 ok, 1 help shown, -1 error. */
static int32_t parse_args(int32_t argc, char **argv, AppConfig *cfg)
{
    int32_t rc = 0;
    int32_t i = 1;
    bool done = false;
    while ((i < argc) && !done)
    {
        const char *arg = argv[i];
        bool is_help = str_equal(arg, "--help") || str_equal(arg, "-h");
        if (is_help)
        {
            print_usage(argv[0]);
            rc = 1;
            done = true;
        }
        else if (str_equal(arg, "--param") && ((i + 1) < argc))
        {
            bool ok = copy_path(cfg->param_path, APP_PATH_MAX, argv[i + 1]);
            if (!ok) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--bin") && ((i + 1) < argc))
        {
            bool ok = copy_path(cfg->bin_path, APP_PATH_MAX, argv[i + 1]);
            if (!ok) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--image") && ((i + 1) < argc))
        {
            bool ok = copy_path(cfg->image_path, APP_PATH_MAX, argv[i + 1]);
            if (!ok) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--out") && ((i + 1) < argc))
        {
            bool ok = copy_path(cfg->out_path, APP_PATH_MAX, argv[i + 1]);
            if (!ok) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--snap-dir") && ((i + 1) < argc))
        {
            bool ok = copy_path(cfg->snap_dir, APP_PATH_MAX, argv[i + 1]);
            if (!ok) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--input-size") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->input_size)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--threads") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->num_threads)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--width") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->frame_width)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--height") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->frame_height)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--max-frames") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->max_frames)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--motion-diff") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->motion_diff)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--heartbeat-frames") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->heartbeat_frames)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--detect-every-tracked") && ((i + 1) < argc))
        {
            if (!parse_u32(argv[i + 1], &cfg->detect_every_tracked)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--score") && ((i + 1) < argc))
        {
            if (!parse_float(argv[i + 1], &cfg->score_threshold)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--nms") && ((i + 1) < argc))
        {
            if (!parse_float(argv[i + 1], &cfg->nms_threshold)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--min-height-frac") && ((i + 1) < argc))
        {
            if (!parse_float(argv[i + 1], &cfg->min_height_frac)) { rc = -1; done = true; } else { i += 2; }
        }
        else if (str_equal(arg, "--format") && ((i + 1) < argc))
        {
            if (str_equal(argv[i + 1], "rgb24"))
            {
                cfg->format = FMT_RGB24;
                i += 2;
            }
            else if (str_equal(argv[i + 1], "yuv420"))
            {
                cfg->format = FMT_YUV420;
                i += 2;
            }
            else { rc = -1; done = true; }
        }
        else if (str_equal(arg, "--all-classes"))
        {
            cfg->target_label = -1;
            i++;
        }
        else if (str_equal(arg, "--no-motion-gate"))
        {
            cfg->motion_gate_enabled = false;
            i++;
        }
        else if (str_equal(arg, "--zone") && ((i + 4) < argc))
        {
            float x1 = 0.0f; float y1 = 0.0f; float x2 = 0.0f; float y2 = 0.0f;
            bool ok = parse_float(argv[i + 1], &x1) && parse_float(argv[i + 2], &y1) &&
                      parse_float(argv[i + 3], &x2) && parse_float(argv[i + 4], &y2);
            if (ok)
            {
                cfg->zone_enabled = true;
                cfg->zone_x1 = x1; cfg->zone_y1 = y1;
                cfg->zone_x2 = x2; cfg->zone_y2 = y2;
                i += 5;
            }
            else { rc = -1; done = true; }
        }
        else
        {
            fprintf(stderr, "unknown or incomplete option: %s\n", arg);
            rc = -1;
            done = true;
        }
    }
    return rc;
}

static bool config_sane(const AppConfig *cfg)
{
    bool ok = true;
    ok = ok && ((cfg->input_size == 320U) || (cfg->input_size == 416U));
    ok = ok && (cfg->num_threads >= 1U) && (cfg->num_threads <= 4U);
    ok = ok && (cfg->score_threshold >= 0.0f) && (cfg->score_threshold <= 1.0f);
    ok = ok && (cfg->nms_threshold >= 0.0f) && (cfg->nms_threshold <= 1.0f);
    ok = ok && (cfg->min_height_frac >= 0.0f) && (cfg->min_height_frac <= 1.0f);
    ok = ok && (cfg->motion_ratio >= 0.0f) && (cfg->motion_ratio <= 1.0f);
    ok = ok && (cfg->motion_diff <= 255U);
    ok = ok && (cfg->heartbeat_frames >= 1U);
    ok = ok && (cfg->detect_every_tracked >= 1U);
    ok = ok && (cfg->frame_width >= 16U) && (cfg->frame_width <= IMAGE_MAX_WIDTH);
    ok = ok && (cfg->frame_height >= 16U) && (cfg->frame_height <= IMAGE_MAX_HEIGHT);
    if (cfg->format == FMT_YUV420)
    {
        ok = ok && ((cfg->frame_width & 1U) == 0U) &&
             ((cfg->frame_height & 1U) == 0U);
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* bounded string append for snapshot paths                            */

static bool append_str(char *dst, uint32_t cap, uint32_t *len, const char *src)
{
    bool ok = true;
    uint32_t i = 0U;
    while (src[i] != '\0')
    {
        if ((*len + 1U) >= cap)
        {
            ok = false;
        }
        else
        {
            dst[*len] = src[i];
            *len = *len + 1U;
            dst[*len] = '\0';
        }
        i++;
    }
    return ok;
}

static bool append_u32(char *dst, uint32_t cap, uint32_t *len, uint32_t value)
{
    char digits[10];
    uint32_t nd = 0U;
    uint32_t v = value;
    bool ok = true;
    if (v == 0U)
    {
        digits[0] = '0';
        nd = 1U;
    }
    else
    {
        while (v > 0U)
        {
            digits[nd] = (char)('0' + (v % 10U));
            nd++;
            v /= 10U;
        }
    }
    while ((nd > 0U) && ok)
    {
        nd--;
        if ((*len + 1U) >= cap)
        {
            ok = false;
        }
        else
        {
            dst[*len] = digits[nd];
            *len = *len + 1U;
            dst[*len] = '\0';
        }
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* events / snapshots                                                  */

static int32_t clamp_coord(float v)
{
    int32_t r = 0;
    if (v >= 0.0f)
    {
        r = (int32_t)(v + 0.5f);
    }
    return r;
}

static void print_event_json(uint32_t frame_no, const char *type,
                             uint32_t track_id, bool confirmed,
                             const DetBox *box)
{
    uint32_t score_pm = 0U;
    if (box->score > 0.0f)
    {
        float sp = box->score * 1000.0f;
        if (sp > 1000.0f)
        {
            sp = 1000.0f;
        }
        score_pm = (uint32_t)(sp + 0.5f);
    }
    fprintf(stdout,
            "{\"frame\":%u,\"event\":\"%s\",\"track\":%u,\"confirmed\":%d,"
            "\"label\":%d,\"score_permille\":%u,\"box\":[%d,%d,%d,%d]}\n",
            (unsigned int)frame_no, type, (unsigned int)track_id,
            confirmed ? 1 : 0, (int)box->label, (unsigned int)score_pm,
            (int)clamp_coord(box->x1), (int)clamp_coord(box->y1),
            (int)clamp_coord(box->x2), (int)clamp_coord(box->y2));
    (void)fflush(stdout);
}

static const char *event_type_name(TrackEventType type)
{
    const char *name = "unknown";
    if (type == TRACK_EVT_NEW)
    {
        name = "track_new";
    }
    else if (type == TRACK_EVT_LOST)
    {
        name = "track_lost";
    }
    else if (type == TRACK_EVT_ZONE_ENTER)
    {
        name = "zone_enter";
    }
    else if (type == TRACK_EVT_ZONE_EXIT)
    {
        name = "zone_exit";
    }
    else
    {
        /* unknown type: keep "unknown" */
    }
    return name;
}

static void draw_zone_and_tracks(const AppConfig *cfg, Image *frame)
{
    if (cfg->zone_enabled)
    {
        int32_t zx1 = clamp_coord(cfg->zone_x1 * (float)frame->width);
        int32_t zy1 = clamp_coord(cfg->zone_y1 * (float)frame->height);
        int32_t zx2 = clamp_coord(cfg->zone_x2 * (float)frame->width);
        int32_t zy2 = clamp_coord(cfg->zone_y2 * (float)frame->height);
        (void)image_draw_rect(frame, zx1, zy1, zx2, zy2, 2U,
                              255U, 255U, 0U);
    }
    uint32_t t = 0U;
    while (t < TRACK_MAX_TRACKS)
    {
        const Track *track = &tracker.tracks[t];
        if (track->active && track->confirmed)
        {
            (void)image_draw_rect(frame,
                                  clamp_coord(track->box.x1),
                                  clamp_coord(track->box.y1),
                                  clamp_coord(track->box.x2),
                                  clamp_coord(track->box.y2),
                                  2U, 255U, 30U, 30U);
        }
        t++;
    }
}

static void maybe_snapshot(const AppConfig *cfg, Image *frame,
                           uint32_t frame_no, const TrackEvent *event)
{
    bool want = false;
    if (cfg->snap_dir[0] != '\0')
    {
        if ((event->type == TRACK_EVT_NEW) ||
            (event->type == TRACK_EVT_ZONE_ENTER))
        {
            want = true;
        }
    }
    if (want)
    {
        char path[APP_PATH_MAX];
        uint32_t len = 0U;
        bool ok = true;
        uint32_t i = 0U;
        while (i < APP_PATH_MAX)
        {
            path[i] = '\0';
            i++;
        }
        ok = ok && append_str(path, APP_PATH_MAX, &len, cfg->snap_dir);
        ok = ok && append_str(path, APP_PATH_MAX, &len, "/snap_f");
        ok = ok && append_u32(path, APP_PATH_MAX, &len, frame_no);
        ok = ok && append_str(path, APP_PATH_MAX, &len, "_t");
        ok = ok && append_u32(path, APP_PATH_MAX, &len, event->track_id);
        ok = ok && append_str(path, APP_PATH_MAX, &len, ".ppm");
        if (ok)
        {
            DetStatus st = image_write_ppm(path, frame);
            if (st != DET_OK)
            {
                fprintf(stderr, "snapshot write failed: %s\n", path);
            }
        }
    }
}

static void ensure_snap_dir(const AppConfig *cfg)
{
    if (cfg->snap_dir[0] != '\0')
    {
#if defined(_WIN32)
        (void)_mkdir(cfg->snap_dir);
#else
        (void)mkdir(cfg->snap_dir, 0755);
#endif
    }
}

/* ------------------------------------------------------------------ */
/* timing                                                              */

static uint64_t now_ms(void)
{
    struct timespec ts;
    (void)timespec_get(&ts, TIME_UTC);
    return ((uint64_t)ts.tv_sec * 1000u) + ((uint64_t)ts.tv_nsec / 1000000u);
}

static uint32_t elapsed_ms(uint64_t start, uint64_t end)
{
    uint32_t ms = 0U;
    if (end > start)
    {
        uint64_t delta = end - start;
        ms = (delta > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)delta;
    }
    return ms;
}

/* ------------------------------------------------------------------ */
/* single-image mode                                                   */

static int32_t run_image_mode(const AppConfig *cfg)
{
    int32_t rc = 1;
    Image frame;
    DetStatus st = image_init(&frame, frame_buf, IMAGE_MAX_RGB_BYTES,
                              IMAGE_MAX_WIDTH, IMAGE_MAX_HEIGHT);
    if (st == DET_OK)
    {
        st = image_read_ppm(cfg->image_path, &frame);
    }
    if (st == DET_OK)
    {
        uint32_t count = 0U;
        uint64_t t0 = now_ms();
        st = nanodet_net_detect(&net, &frame, dets, DET_MAX_DETECTIONS, &count);
        uint32_t ms = elapsed_ms(t0, now_ms());
        if (st == DET_OK)
        {
            uint32_t i = 0U;
            while (i < count)
            {
                print_event_json(0U, "detection", 0U, true, &dets[i]);
                (void)image_draw_rect(&frame, clamp_coord(dets[i].x1),
                                      clamp_coord(dets[i].y1),
                                      clamp_coord(dets[i].x2),
                                      clamp_coord(dets[i].y2), 2U,
                                      255U, 30U, 30U);
                i++;
            }
            fprintf(stderr, "image: %u detections, inference %u ms\n",
                    (unsigned int)count, (unsigned int)ms);
            if (cfg->out_path[0] != '\0')
            {
                DetStatus ws = image_write_ppm(cfg->out_path, &frame);
                if (ws == DET_OK)
                {
                    rc = 0;
                }
                else
                {
                    fprintf(stderr, "cannot write %s\n", cfg->out_path);
                }
            }
            else
            {
                rc = 0;
            }
        }
        else
        {
            fprintf(stderr, "detection failed (model/output mismatch?)\n");
        }
    }
    else
    {
        fprintf(stderr, "cannot read PPM image: %s\n", cfg->image_path);
    }
    return rc;
}

/* ------------------------------------------------------------------ */
/* streaming mode                                                      */

/* Read exactly n bytes. Returns bytes read (short at EOF). */
static uint32_t read_exact(FILE *fp, uint8_t *dst, uint32_t n)
{
    uint32_t got = 0U;
    bool full = true;
    while ((got < n) && full)
    {
        size_t r = fread(&dst[got], 1U, (size_t)(n - got), fp);
        if (r == 0U)
        {
            full = false;
        }
        else
        {
            got += (uint32_t)r;
        }
    }
    /* silence -Wconversion about size_t->uint32_t on 64-bit: r <= n-got */
    return got;
}

static bool any_track_active(void)
{
    bool any = false;
    uint32_t t = 0U;
    while (t < TRACK_MAX_TRACKS)
    {
        if (tracker.tracks[t].active)
        {
            any = true;
        }
        t++;
    }
    return any;
}

static int32_t run_stream_mode(const AppConfig *cfg)
{
    int32_t rc = 1;
    Image frame;
    DetStatus st = image_init(&frame, frame_buf, IMAGE_MAX_RGB_BYTES,
                              cfg->frame_width, cfg->frame_height);

    /* Motion thumbnail geometry: keep aspect, clamp to gate capacity. */
    uint32_t thumb_w = 80U;
    uint32_t thumb_h = (80U * cfg->frame_height) / cfg->frame_width;
    if (thumb_h < 12U)
    {
        thumb_h = 12U;
    }
    if (thumb_h > MOTION_MAX_HEIGHT)
    {
        thumb_h = MOTION_MAX_HEIGHT;
    }
    if (thumb_w > MOTION_MAX_WIDTH)
    {
        thumb_w = MOTION_MAX_WIDTH;
    }

    if (st == DET_OK)
    {
        st = motion_gate_init(&gate, thumb_w, thumb_h, cfg->motion_diff,
                              cfg->motion_ratio);
    }
    if (st == DET_OK)
    {
        st = tracker_init(&tracker, 2U, 8U, 0.3f, cfg->zone_enabled,
                          cfg->zone_x1, cfg->zone_y1, cfg->zone_x2,
                          cfg->zone_y2);
    }
    if (st == DET_OK)
    {
        ensure_snap_dir(cfg);
        uint32_t frame_bytes = cfg->frame_width * cfg->frame_height * 3U;
        if (cfg->format == FMT_YUV420)
        {
            frame_bytes = (cfg->frame_width * cfg->frame_height * 3U) / 2U;
        }
        uint32_t frame_no = 0U;
        uint32_t since_detect = cfg->heartbeat_frames; /* force 1st detect */
        uint32_t inferences = 0U;
        uint64_t infer_ms_total = 0U;
        bool stream_done = false;
        rc = 0;
        while (!stream_done)
        {
            /* RGB24 reads straight into the frame buffer; only the
             * YUV420 path needs the raw scratch buffer. */
            uint8_t *read_dst = raw_buf;
            if (cfg->format == FMT_RGB24)
            {
                read_dst = frame.data;
            }
            uint32_t got = read_exact(stdin, read_dst, frame_bytes);
            if (got < frame_bytes)
            {
                if (got > 0U)
                {
                    fprintf(stderr, "short frame at EOF (%u/%u bytes)\n",
                            (unsigned int)got, (unsigned int)frame_bytes);
                }
                stream_done = true;
            }
            else
            {
                if (cfg->format == FMT_YUV420)
                {
                    DetStatus cs = image_yuv420_to_rgb(
                        raw_buf, frame_bytes, cfg->frame_width,
                        cfg->frame_height, &frame);
                    if (cs != DET_OK)
                    {
                        fprintf(stderr, "yuv420 conversion failed\n");
                        stream_done = true;
                        rc = 1;
                    }
                }
                /* RGB24 is already in frame.data (see read above). */
                frame.width = cfg->frame_width;
                frame.height = cfg->frame_height;
                frame.stride_bytes = cfg->frame_width * 3U;

                if (!stream_done)
                {
                    /* 1. luma thumbnail + motion gate */
                    bool is_motion = true;
                    DetStatus gs = DET_OK;
                    if (cfg->format == FMT_YUV420)
                    {
                        gs = image_to_gray_small_plane(
                            raw_buf, cfg->frame_width, cfg->frame_width,
                            cfg->frame_height, gray_buf,
                            MOTION_MAX_PIXELS, thumb_w, thumb_h);
                    }
                    else
                    {
                        gs = image_to_gray_small_rgb(
                            &frame, gray_buf, MOTION_MAX_PIXELS,
                            thumb_w, thumb_h);
                    }
                    if (gs == DET_OK)
                    {
                        DetStatus ms = motion_gate_update(
                            &gate, gray_buf, thumb_w * thumb_h, &is_motion);
                        if (ms != DET_OK)
                        {
                            is_motion = true; /* fail open: detect */
                        }
                    }

                    /* 2. detection cadence decision */
                    bool active = any_track_active();
                    bool run_detect = false;
                    if (!cfg->motion_gate_enabled)
                    {
                        run_detect = true;
                    }
                    else if (since_detect >= cfg->heartbeat_frames)
                    {
                        run_detect = true;
                    }
                    else if (active &&
                             (since_detect >= cfg->detect_every_tracked))
                    {
                        run_detect = true;
                    }
                    else if (is_motion)
                    {
                        run_detect = true;
                    }
                    else
                    {
                        /* idle frame: motion gate says nothing changed */
                    }

                    uint32_t det_count = 0U;
                    if (run_detect)
                    {
                        uint64_t t0 = now_ms();
                        DetStatus ds = nanodet_net_detect(
                            &net, &frame, dets, DET_MAX_DETECTIONS,
                            &det_count);
                        infer_ms_total += (uint64_t)elapsed_ms(t0, now_ms());
                        inferences++;
                        since_detect = 0U;
                        if (ds != DET_OK)
                        {
                            fprintf(stderr,
                                    "detection failed at frame %u\n",
                                    (unsigned int)frame_no);
                            stream_done = true;
                            rc = 1;
                        }
                    }
                    else
                    {
                        since_detect++;
                    }

                    if (!stream_done)
                    {
                        /* 3. tracking */
                        DetStatus ts = tracker_update(
                            &tracker, dets, det_count, run_detect,
                            cfg->frame_width, cfg->frame_height, frame_no);
                        if (ts != DET_OK)
                        {
                            stream_done = true;
                            rc = 1;
                        }
                        else
                        {
                            /* 4. annotate, then report events/snapshots */
                            bool snap_pending = (cfg->snap_dir[0] != '\0') &&
                                                (tracker.event_count > 0U);
                            if (snap_pending || cfg->zone_enabled)
                            {
                                draw_zone_and_tracks(cfg, &frame);
                            }
                            uint32_t e = 0U;
                            while (e < tracker.event_count)
                            {
                                const TrackEvent *ev = &tracker.events[e];
                                const char *tname = event_type_name(ev->type);
                                print_event_json(frame_no, tname,
                                                 ev->track_id,
                                                 ev->was_confirmed, &ev->box);
                                if (snap_pending)
                                {
                                    maybe_snapshot(cfg, &frame, frame_no, ev);
                                }
                                e++;
                            }
                            tracker_clear_events(&tracker);
                        }
                    }

                    frame_no++;
                    if ((cfg->max_frames > 0U) &&
                        (frame_no >= cfg->max_frames))
                    {
                        stream_done = true;
                    }
                    if ((frame_no % 100U) == 0U)
                    {
                        uint32_t avg = 0U;
                        if (inferences > 0U)
                        {
                            avg = (uint32_t)(infer_ms_total /
                                             (uint64_t)inferences);
                        }
                        fprintf(stderr,
                                "stats frames=%u inferences=%u avg_infer_ms=%u active=%u\n",
                                (unsigned int)frame_no,
                                (unsigned int)inferences,
                                (unsigned int)avg,
                                (unsigned int)tracker_active_count(&tracker));
                    }
                }
            }
        }
        {
            uint32_t avg = 0U;
            if (inferences > 0U)
            {
                avg = (uint32_t)(infer_ms_total / (uint64_t)inferences);
            }
            fprintf(stderr,
                    "done frames=%u inferences=%u avg_infer_ms=%u\n",
                    (unsigned int)frame_no, (unsigned int)inferences,
                    (unsigned int)avg);
        }
    }
    else
    {
        fprintf(stderr, "stream initialisation failed\n");
    }
    return rc;
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
#if defined(_WIN32)
    /* Raw video arrives on stdin: disable text translation (Ctrl-Z EOF,
     * CRLF mangling) or binary frames truncate immediately. */
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
    AppConfig cfg;
    config_defaults(&cfg);
    int32_t prc = parse_args((int32_t)argc, argv, &cfg);
    if (prc != 0)
    {
        if (prc < 0)
        {
            print_usage(argv[0]);
            return 2;
        }
        return 0; /* --help */
    }
    if (!config_sane(&cfg))
    {
        fprintf(stderr, "invalid configuration values\n");
        print_usage(argv[0]);
        return 2;
    }

    DetConfig dc;
    uint32_t s = 0U;
    dc.input_w = cfg.input_size;
    dc.input_h = cfg.input_size;
    dc.num_classes = 80U;
    dc.reg_max = 7U;
    dc.num_strides = 4U;
    dc.strides[0] = 8U;
    dc.strides[1] = 16U;
    dc.strides[2] = 32U;
    dc.strides[3] = 64U;
    for (s = 4U; s < DET_MAX_STRIDES; s++)
    {
        dc.strides[s] = 0U;
    }
    dc.score_threshold = cfg.score_threshold;
    dc.target_label = cfg.target_label;

    DetStatus st = nanodet_net_load(&net, cfg.param_path, cfg.bin_path,
                                    cfg.num_threads, &dc, cfg.nms_threshold,
                                    cfg.min_height_frac);
    if (st != DET_OK)
    {
        fprintf(stderr,
                "failed to load ncnn model: %s / %s\n"
                "hint: scripts/fetch_models.sh can download it.\n",
                cfg.param_path, cfg.bin_path);
        return 1;
    }
    fprintf(stderr, "model family: %s\n", nanodet_net_model_name(&net));

    int32_t rc = 1;
    if (cfg.image_path[0] != '\0')
    {
        rc = run_image_mode(&cfg);
    }
    else
    {
        rc = run_stream_mode(&cfg);
    }
    nanodet_net_unload(&net);
    return (int)rc;
}
