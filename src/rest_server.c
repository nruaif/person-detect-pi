/* rest_server.c - tiny REST/HTTP server (see rest_server.h).
 *
 * POSIX sockets + pthreads only; no external HTTP library. One detached
 * thread per connection. The detector (NanodetNet) is shared but every
 * classify call is serialised on g_det_lock, and per-request
 * score/min-height overrides are applied/restored under that lock.
 * The camera is likewise shared through cam.c's internal lock.
 *
 * Wire image format is binary PPM (P6) everywhere (stream parts and
 * /api/photo/<id> files): the Pi has no JPEG encoder linked, and the
 * embedded page parses P6 rasters directly into canvas ImageData.
 */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1

#include "rest_server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "cam.h"
#include "det_limits.h"
#include "image.h"
#include "motion.h"
#include "nanodet_ncnn.h"
#include "ppm_io.h"
#include "web_ui.h"

#define REST_MAX_EVENTS    (64U)
#define REST_MAX_SNAPSHOTS (512U)
#define REST_MAX_HEADER    (8192U)
#define REST_MAX_BODY      (4096U)
#define REST_EVENT_BOXES   (4U)
#define REST_AUTO_COOLDOWN_MS (5000U)

/* ------------------------------------------------------------------ */
/* shared state                                                        */
/* ------------------------------------------------------------------ */

typedef struct
{
    float score;
    float min_height;
    bool auto_capture;
} Settings;

typedef struct
{
    uint64_t seq;
    char time_str[32];
    char type[24];
    char photo_id[64];
    uint32_t nboxes;                 /* boxes stored <= REST_EVENT_BOXES */
    DetBox boxes[REST_EVENT_BOXES];
} EventRec;

typedef struct Sub
{
    int fd;
    bool dead;
    struct Sub *next;
} Sub;

static RestConfig g_cfg;
static NanodetNet g_net;
static Cam *g_cam = NULL;
static Settings g_settings;
static pthread_mutex_t g_det_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_settings_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_ev_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sub_lock = PTHREAD_MUTEX_INITIALIZER;

static EventRec g_events[REST_MAX_EVENTS];
static uint32_t g_event_count = 0U;      /* valid entries (ring fill) */
static uint32_t g_event_next = 0U;       /* ring write index */
static uint64_t g_event_seq = 0U;
static char g_snap_ids[REST_MAX_SNAPSHOTS][64];
static uint32_t g_snap_count = 0U;
static uint32_t g_id_counter = 0U;
static Sub *g_subs = NULL;
static uint64_t g_last_auto_ms = 0U;
static uint64_t g_start_ms = 0U;

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static uint64_t now_ms(void)
{
    struct timespec ts;
    (void)timespec_get(&ts, TIME_UTC);
    return ((uint64_t)ts.tv_sec * 1000ULL) + ((uint64_t)ts.tv_nsec / 1000000ULL);
}

static void sleep_ms(uint32_t ms)
{
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000U);
    req.tv_nsec = (long)((ms % 1000U) * 1000000U);
    while (nanosleep(&req, &req) != 0)
    {
        if (errno != EINTR)
        {
            break;
        }
    }
}

static bool send_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    bool ok = true;
    while (ok && (len > 0U))
    {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n > 0)
        {
            p += (size_t)n;
            len -= (size_t)n;
        }
        else if ((n < 0) && (errno == EINTR))
        {
            continue;
        }
        else
        {
            ok = false;
        }
    }
    return ok;
}

static void send_status(int fd, int code, const char *ctype,
                        const void *body, size_t body_len)
{
    const char *reason = "500 Internal Server Error";
    char hdr[256];
    int n;

    if (code == 200)
    {
        reason = "200 OK";
    }
    else if (code == 400)
    {
        reason = "400 Bad Request";
    }
    else if (code == 404)
    {
        reason = "404 Not Found";
    }
    else if (code == 405)
    {
        reason = "405 Method Not Allowed";
    }
    else if (code == 413)
    {
        reason = "413 Payload Too Large";
    }
    else
    {
        /* unknown code: keep the 500 default */
    }
    n = snprintf(hdr, sizeof(hdr),
                 "HTTP/1.1 %s\r\nContent-Type: %s\r\n"
                 "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                 reason, ctype, body_len);
    (void)send_all(fd, hdr, (size_t)n);
    if ((body != NULL) && (body_len > 0U))
    {
        (void)send_all(fd, body, body_len);
    }
}

static void send_json(int fd, int code, const char *json)
{
    send_status(fd, code, "application/json", json, strlen(json));
}

static void send_error(int fd, int code, const char *msg)
{
    char buf[160];
    (void)snprintf(buf, sizeof(buf), "{\"error\":\"%s\"}", msg);
    send_json(fd, code, buf);
}

/* Minimal growable string for JSON assembly. Host-boundary code only. */
typedef struct
{
    char *buf;
    size_t len;
    size_t cap;
} Str;

static void sb_put(Str *s, const char *txt)
{
    size_t tl = strlen(txt);
    if ((s->len + tl + 1U) > s->cap)
    {
        size_t ncap = (s->cap == 0U) ? 256U : s->cap * 2U;
        char *nb;
        while ((s->len + tl + 1U) > ncap)
        {
            ncap *= 2U;
        }
        nb = (char *)realloc(s->buf, ncap);
        if (nb == NULL)
        {
            return;
        }
        s->buf = nb;
        s->cap = ncap;
    }
    memcpy(s->buf + s->len, txt, tl);
    s->len += tl;
    s->buf[s->len] = '\0';
}

static void sb_putf(Str *s, const char *fmt, ...)
{
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    sb_put(s, tmp);
}

static void sb_free(Str *s)
{
    free(s->buf);
    s->buf = NULL;
    s->len = 0U;
    s->cap = 0U;
}

static uint32_t clamp_u32(float v)
{
    if (!(v > 0.0f))
    {
        return 0U;
    }
    return (uint32_t)(v + 0.5f);
}

static void box_to_json(Str *s, const DetBox *b)
{
    uint32_t pm = clamp_u32(b->score * 1000.0f);
    if (pm > 1000U)
    {
        pm = 1000U;
    }
    sb_putf(s,
            "{\"score_permille\":%u,\"label\":%d,\"box\":[%u,%u,%u,%u]}",
            (unsigned int)pm, (int)b->label,
            clamp_u32(b->x1), clamp_u32(b->y1),
            clamp_u32(b->x2), clamp_u32(b->y2));
}

static void event_to_json(Str *s, const EventRec *e)
{
    uint32_t i;
    sb_putf(s,
            "{\"seq\":%llu,\"time\":\"%s\",\"type\":\"%s\","
            "\"photo_id\":\"%s\",\"detections\":[",
            (unsigned long long)e->seq, e->time_str, e->type, e->photo_id);
    for (i = 0U; i < e->nboxes; i++)
    {
        if (i > 0U)
        {
            sb_put(s, ",");
        }
        box_to_json(s, &e->boxes[i]);
    }
    sb_put(s, "]}");
}

/* ------------------------------------------------------------------ */
/* settings / snapshots / events                                       */
/* ------------------------------------------------------------------ */

static Settings settings_get(void)
{
    Settings cur;
    (void)pthread_mutex_lock(&g_settings_lock);
    cur = g_settings;
    (void)pthread_mutex_unlock(&g_settings_lock);
    return cur;
}

/* Emit a float as a fixed 3-decimal JSON number without printf %f
 * (MISRA C:2012 rule 21.6 forbids floating conversions in printf). */
static void sb_put_fixed3(Str *s, float v)
{
    uint32_t pm = clamp_u32(v * 1000.0f);
    sb_putf(s, "%u.%03u", (unsigned int)(pm / 1000U),
            (unsigned int)(pm % 1000U));
}

static void settings_to_json(Str *s, const Settings *st)
{
    sb_putf(s, "{\"score_threshold\":");
    sb_put_fixed3(s, st->score);
    sb_putf(s, ",\"min_height_frac\":");
    sb_put_fixed3(s, st->min_height);
    sb_putf(s,
            ",\"auto_capture\":%s,\"camera\":\"%s\",\"input_size\":%u,"
            "\"model_family\":\"%s\"}",
            st->auto_capture ? "true" : "false",
            cam_kind(g_cam), (unsigned int)g_cfg.input_size,
            nanodet_net_model_name(&g_net));
}

static void make_photo_id(char *out, size_t out_cap)
{
    time_t t = time(NULL);
    struct tm tmv;
    char stamp[32];
    uint32_t ctr;

    (void)pthread_mutex_lock(&g_ev_lock);
    ctr = g_id_counter;
    g_id_counter++;
    (void)pthread_mutex_unlock(&g_ev_lock);

    (void)localtime_r(&t, &tmv);
    (void)strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tmv);
    (void)snprintf(out, out_cap, "snap_%s_%03u", stamp,
                   (unsigned int)(ctr % 1000U));
}

static void register_snapshot(const char *id)
{
    char dropped[64];
    bool have_dropped = false;

    dropped[0] = '\0';
    (void)pthread_mutex_lock(&g_ev_lock);
    if (g_snap_count >= REST_MAX_SNAPSHOTS)
    {
        /* drop oldest (and unlink its file below, so snap_dir cannot
         * grow without bound on the SD card) */
        uint32_t i;
        (void)snprintf(dropped, sizeof(dropped), "%s", g_snap_ids[0]);
        have_dropped = true;
        for (i = 1U; i < g_snap_count; i++)
        {
            memcpy(g_snap_ids[i - 1U], g_snap_ids[i], sizeof(g_snap_ids[0]));
        }
        g_snap_count = REST_MAX_SNAPSHOTS - 1U;
    }
    (void)snprintf(g_snap_ids[g_snap_count], sizeof(g_snap_ids[0]), "%s", id);
    g_snap_count++;
    (void)pthread_mutex_unlock(&g_ev_lock);

    if (have_dropped)
    {
        char path[512];
        int n = snprintf(path, sizeof(path), "%s/%s.ppm",
                         g_cfg.snap_dir, dropped);
        if ((n > 0) && ((size_t)n < sizeof(path)))
        {
            (void)unlink(path);
        }
    }
}

/* Save img as <snap_dir>/<id>.ppm and remember the id. Returns false on
 * any I/O failure (id buffer then holds an empty string). */
static bool save_snapshot(const Image *img, char *id_out, size_t id_cap)
{
    char path[512];
    bool ok = false;

    make_photo_id(id_out, id_cap);
    {
        int n = snprintf(path, sizeof(path), "%s/%s.ppm",
                         g_cfg.snap_dir, id_out);
        ok = (n > 0) && ((size_t)n < sizeof(path)) &&
             (image_write_ppm(path, img) == DET_OK);
    }
    if (ok)
    {
        register_snapshot(id_out);
    }
    else
    {
        id_out[0] = '\0';
    }
    return ok;
}

/* Push an SSE payload to every subscriber. Caller must NOT hold
 * g_sub_lock. Dead sockets are marked; their own thread reaps them. */
static void broadcast_event(const char *payload, size_t len)
{
    Sub *sub;
    (void)pthread_mutex_lock(&g_sub_lock);
    for (sub = g_subs; sub != NULL; sub = sub->next)
    {
        if (!sub->dead &&
            !send_all(sub->fd, payload, len))
        {
            sub->dead = true;
        }
    }
    (void)pthread_mutex_unlock(&g_sub_lock);
}

/* Record an event in the ring; optionally broadcast it as SSE. */
static void record_event(const char *type, const char *photo_id,
                         const DetBox *boxes, uint32_t count, bool broadcast)
{
    EventRec e;
    Str s;
    uint32_t i;
    time_t t = time(NULL);
    struct tm tmv;

    memset(&e, 0, sizeof(e));
    (void)localtime_r(&t, &tmv);
    (void)strftime(e.time_str, sizeof(e.time_str), "%Y-%m-%d %H:%M:%S", &tmv);
    (void)snprintf(e.type, sizeof(e.type), "%s", type);
    (void)snprintf(e.photo_id, sizeof(e.photo_id), "%s", photo_id);
    e.nboxes = (count < REST_EVENT_BOXES) ? count : REST_EVENT_BOXES;
    for (i = 0U; i < e.nboxes; i++)
    {
        e.boxes[i] = boxes[i];
    }

    (void)pthread_mutex_lock(&g_ev_lock);
    e.seq = ++g_event_seq;
    g_events[g_event_next] = e;
    g_event_next = (g_event_next + 1U) % REST_MAX_EVENTS;
    if (g_event_count < REST_MAX_EVENTS)
    {
        g_event_count++;
    }
    (void)pthread_mutex_unlock(&g_ev_lock);

    if (broadcast)
    {
        memset(&s, 0, sizeof(s));
        sb_put(&s, "data: ");
        event_to_json(&s, &e);
        sb_put(&s, "\n\n");
        if (s.buf != NULL)
        {
            broadcast_event(s.buf, s.len);
        }
        sb_free(&s);
    }
}

/* ------------------------------------------------------------------ */
/* classify one frame (serialised; applies per-request overrides)      */
/* ------------------------------------------------------------------ */

static DetStatus classify(Image *img, float score_ovr, float min_h_ovr,
                          DetBox *out, uint32_t capacity,
                          uint32_t *out_count, uint32_t *out_ms)
{
    DetStatus st;
    uint64_t t0;
    uint64_t t1;

    (void)pthread_mutex_lock(&g_det_lock);
    {
        float saved_score = g_net.cfg.score_threshold;
        float saved_min_h = g_net.min_height_frac;
        if (score_ovr >= 0.0f)
        {
            g_net.cfg.score_threshold = score_ovr;
        }
        if (min_h_ovr >= 0.0f)
        {
            g_net.min_height_frac = min_h_ovr;
        }
        t0 = now_ms();
        st = nanodet_net_detect(&g_net, img, out, capacity, out_count);
        t1 = now_ms();
        g_net.cfg.score_threshold = saved_score;
        g_net.min_height_frac = saved_min_h;
    }
    (void)pthread_mutex_unlock(&g_det_lock);
    if (out_ms != NULL)
    {
        *out_ms = (uint32_t)(t1 - t0);
    }
    return st;
}

/* ------------------------------------------------------------------ */
/* request parsing helpers                                             */
/* ------------------------------------------------------------------ */

static bool parse_query_float(const char *query, const char *key, float *out)
{
    bool found = false;
    if ((query != NULL) && (key != NULL) && (out != NULL))
    {
        size_t klen = strlen(key);
        const char *p = query;
        while (p != NULL)
        {
            const char *eq = strstr(p, key);
            if (eq == NULL)
            {
                break;
            }
            if (eq[klen] == '=')
            {
                char *end = NULL;
                float v = strtof(eq + klen + 1, &end);
                if ((end != eq + klen + 1) && (v >= 0.0f) && (v <= 1.0f))
                {
                    *out = v;
                    found = true;
                }
                break;
            }
            p = eq + klen;
        }
    }
    return found;
}

/* Find a JSON-ish "key": value number in body. Deliberately tiny. */
static bool body_find_bool(const char *body, const char *key, bool *out)
{
    bool found = false;
    const char *p = strstr(body, key);
    if (p != NULL)
    {
        const char *colon = strchr(p, ':');
        if (colon != NULL)
        {
            const char *v = colon + 1;
            while ((*v == ' ') || (*v == '\t'))
            {
                v++;
            }
            if (strncmp(v, "true", 4U) == 0)
            {
                *out = true;
                found = true;
            }
            else if (strncmp(v, "false", 5U) == 0)
            {
                *out = false;
                found = true;
            }
            else
            {
                /* neither true nor false: leave *out unchanged */
            }
        }
    }
    return found;
}

static bool body_find_float(const char *body, const char *key, float *out)
{
    bool found = false;
    const char *p = strstr(body, key);
    if (p != NULL)
    {
        const char *colon = strchr(p, ':');
        if (colon != NULL)
        {
            char *end = NULL;
            float v = strtof(colon + 1, &end);
            if ((end != colon + 1) && (v >= 0.0f) && (v <= 1.0f))
            {
                *out = v;
                found = true;
            }
        }
    }
    return found;
}

static bool valid_photo_id(const char *id)
{
    bool ok = (id != NULL) && (id[0] != '\0') && (strlen(id) < 64U);
    size_t i;
    if (ok)
    {
        for (i = 0U; id[i] != '\0'; i++)
        {
            char c = id[i];
            bool alnum = ((c >= 'a') && (c <= 'z')) ||
                         ((c >= 'A') && (c <= 'Z')) ||
                         ((c >= '0') && (c <= '9'));
            ok = ok && (alnum || (c == '_') || (c == '-'));
        }
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* endpoint handlers (fd = client socket)                              */
/* ------------------------------------------------------------------ */

static void handle_root(int fd)
{
    char hdr[256];
    size_t total = strlen(WEB_UI_HTML_PART1) + strlen(WEB_UI_HTML_PART2);
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 200 OK\r\n"
                     "Content-Type: text/html; charset=utf-8\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                     total);
    (void)send_all(fd, hdr, (size_t)n);
    (void)send_all(fd, WEB_UI_HTML_PART1, strlen(WEB_UI_HTML_PART1));
    (void)send_all(fd, WEB_UI_HTML_PART2, strlen(WEB_UI_HTML_PART2));
}

static void handle_health(int fd)
{
    Settings st = settings_get();
    Str s;
    uint32_t snaps;
    memset(&s, 0, sizeof(s));
    (void)pthread_mutex_lock(&g_ev_lock);
    snaps = g_snap_count;
    (void)pthread_mutex_unlock(&g_ev_lock);
    sb_putf(&s,
            "{\"ok\":true,\"camera\":\"%s\",\"model_family\":\"%s\","
            "\"input_size\":%u,\"auto_capture\":%s,\"snapshots\":%u,"
            "\"uptime_s\":%llu,\"score_threshold\":",
            cam_kind(g_cam), nanodet_net_model_name(&g_net),
            (unsigned int)g_cfg.input_size,
            st.auto_capture ? "true" : "false",
            (unsigned int)snaps,
            (unsigned long long)((now_ms() - g_start_ms) / 1000ULL));
    sb_put_fixed3(&s, st.score);
    sb_put(&s, ",\"min_height_frac\":");
    sb_put_fixed3(&s, st.min_height);
    sb_put(&s, "}");
    send_json(fd, 200, (s.buf != NULL) ? s.buf : "{}");
    sb_free(&s);
}

static void handle_settings_get(int fd)
{
    Settings st = settings_get();
    Str s;
    memset(&s, 0, sizeof(s));
    settings_to_json(&s, &st);
    send_json(fd, 200, (s.buf != NULL) ? s.buf : "{}");
    sb_free(&s);
}

/* Settings persistence: score/min_height/auto_capture are saved to
 * ./person_rest-settings.json (CWD) on every POST /api/settings and
 * reloaded at startup, overriding CLI defaults for those three fields.
 * Best-effort: a missing/unreadable file just means "use defaults". */
#define REST_SETTINGS_FILE "person_rest-settings.json"

static void settings_save_file(const Settings *st)
{
    FILE *f = fopen(REST_SETTINGS_FILE, "w");
    if (f != NULL)
    {
        Str s;
        memset(&s, 0, sizeof(s));
        sb_putf(&s, "{\"score\":");
        sb_put_fixed3(&s, st->score);
        sb_put(&s, ",\"min_height_frac\":");
        sb_put_fixed3(&s, st->min_height);
        sb_putf(&s, ",\"auto_capture\":%s}\n",
                st->auto_capture ? "true" : "false");
        if (s.buf != NULL)
        {
            (void)fputs(s.buf, f);
        }
        sb_free(&s);
        (void)fclose(f);
    }
}

static void settings_load_file(Settings *st)
{
    FILE *f = fopen(REST_SETTINGS_FILE, "r");
    if (f != NULL)
    {
        char buf[REST_MAX_BODY + 1U];
        size_t n = fread(buf, 1U, REST_MAX_BODY, f);
        bool b;
        float v;

        buf[n] = '\0';
        (void)fclose(f);
        if (body_find_bool(buf, "auto_capture", &b))
        {
            st->auto_capture = b;
        }
        else
        {
            /* keep startup default */
        }
        if (body_find_float(buf, "score", &v) ||
            body_find_float(buf, "score_threshold", &v))
        {
            st->score = v;
        }
        else
        {
            /* keep startup default */
        }
        if (body_find_float(buf, "min_height_frac", &v) ||
            body_find_float(buf, "min_height", &v))
        {
            st->min_height = v;
        }
        else
        {
            /* keep startup default */
        }
    }
}

static void handle_settings_post(int fd, const char *body)
{
    bool auto_v;
    float f;

    (void)pthread_mutex_lock(&g_settings_lock);
    if (body_find_bool(body, "auto_capture", &auto_v))
    {
        g_settings.auto_capture = auto_v;
    }
    if (body_find_float(body, "score", &f) ||
        body_find_float(body, "score_threshold", &f))
    {
        g_settings.score = f;
    }
    if (body_find_float(body, "min_height_frac", &f) ||
        body_find_float(body, "min_height", &f))
    {
        g_settings.min_height = f;
    }
    (void)pthread_mutex_unlock(&g_settings_lock);

    {
        Settings saved = settings_get();
        settings_save_file(&saved);
    }
    handle_settings_get(fd);
}

/* POST /api/capture: grab a frame, classify it, save the photo. */
static void handle_capture(int fd, const char *query)
{
    uint8_t *buf = NULL;
    Image img;
    DetBox *boxes = NULL;
    uint32_t count = 0U;
    uint32_t ms = 0U;
    float score_ovr = -1.0f;
    float min_h_ovr = -1.0f;
    Settings st = settings_get();
    char photo_id[64];
    bool saved = false;
    DetStatus ds = DET_ERR_IO;
    Str s;
    uint32_t i;

    (void)parse_query_float(query, "score", &score_ovr);
    (void)parse_query_float(query, "min_height", &min_h_ovr);

    buf = (uint8_t *)malloc(IMAGE_MAX_RGB_BYTES);
    boxes = (DetBox *)malloc(sizeof(DetBox) * DET_MAX_DETECTIONS);
    photo_id[0] = '\0';
    if ((buf != NULL) && (boxes != NULL) &&
        (image_init(&img, buf, IMAGE_MAX_RGB_BYTES,
                    cam_width(g_cam), cam_height(g_cam)) == DET_OK) &&
        (cam_get_frame(g_cam, &img) == DET_OK))
    {
        float so = (score_ovr >= 0.0f) ? score_ovr : st.score;
        float mo = (min_h_ovr >= 0.0f) ? min_h_ovr : st.min_height;
        ds = classify(&img, so, mo, boxes, DET_MAX_DETECTIONS, &count, &ms);
        if (ds == DET_OK)
        {
            saved = save_snapshot(&img, photo_id, sizeof(photo_id));
        }
    }

    memset(&s, 0, sizeof(s));
    if (ds == DET_OK)
    {
        sb_putf(&s,
                "{\"ok\":true,\"camera\":\"%s\",\"photo_id\":\"%s\","
                "\"inference_ms\":%u,\"detections\":[",
                cam_kind(g_cam), photo_id, (unsigned int)ms);
        for (i = 0U; i < count; i++)
        {
            if (i > 0U)
            {
                sb_put(&s, ",");
            }
            box_to_json(&s, &boxes[i]);
        }
        sb_put(&s, "]}");
        send_json(fd, 200, (s.buf != NULL) ? s.buf : "{}");
        record_event("capture", photo_id, boxes, count, count > 0U);
    }
    else
    {
        send_error(fd, 500, "capture or inference failed");
    }
    (void)saved;
    sb_free(&s);
    free(buf);
    free(boxes);
}

static void handle_photo(int fd, const char *id)
{
    char path[512];
    FILE *f = NULL;
    bool ok = false;

    if (valid_photo_id(id) &&
        (snprintf(path, sizeof(path), "%s/%s.ppm", g_cfg.snap_dir, id) <
         (int)sizeof(path)))
    {
        f = fopen(path, "rb");
        ok = (f != NULL);
    }
    if (ok)
    {
        uint8_t chunk[8192];
        size_t nread;
        long size = 0L;
        if ((fseek(f, 0L, SEEK_END) == 0) && ((size = ftell(f)) >= 0L) &&
            (fseek(f, 0L, SEEK_SET) == 0))
        {
            char hdr[256];
            int hn = snprintf(hdr, sizeof(hdr),
                              "HTTP/1.1 200 OK\r\n"
                              "Content-Type: image/x-portable-pixmap\r\n"
                              "Content-Length: %ld\r\nConnection: close\r\n\r\n",
                              size);
            ok = send_all(fd, hdr, (size_t)hn);
            while (ok && ((nread = fread(chunk, 1U, sizeof(chunk), f)) > 0U))
            {
                ok = send_all(fd, chunk, nread);
            }
        }
        else
        {
            ok = false;
        }
        (void)fclose(f);
    }
    if (!ok)
    {
        send_error(fd, 404, "photo not found");
    }
}

static void handle_snapshots(int fd)
{
    Str s;
    uint32_t i;
    memset(&s, 0, sizeof(s));
    sb_put(&s, "{\"snapshots\":[");
    (void)pthread_mutex_lock(&g_ev_lock);
    for (i = 0U; i < g_snap_count; i++)
    {
        uint32_t idx = g_snap_count - 1U - i;
        if (i > 0U)
        {
            sb_put(&s, ",");
        }
        sb_putf(&s, "\"%s\"", g_snap_ids[idx]);
    }
    (void)pthread_mutex_unlock(&g_ev_lock);
    sb_put(&s, "]}");
    send_json(fd, 200, (s.buf != NULL) ? s.buf : "{}");
    sb_free(&s);
}

static void handle_detections(int fd)
{
    Str s;
    uint32_t i;
    uint32_t emitted = 0U;
    memset(&s, 0, sizeof(s));
    sb_put(&s, "{\"events\":[");
    (void)pthread_mutex_lock(&g_ev_lock);
    for (i = 0U; i < g_event_count; i++)
    {
        /* newest first: walk the ring backwards from the write index */
        uint32_t idx = (g_event_next + REST_MAX_EVENTS - 1U - i) %
                       REST_MAX_EVENTS;
        if (emitted > 0U)
        {
            sb_put(&s, ",");
        }
        event_to_json(&s, &g_events[idx]);
        emitted++;
    }
    (void)pthread_mutex_unlock(&g_ev_lock);
    sb_put(&s, "]}");
    send_json(fd, 200, (s.buf != NULL) ? s.buf : "{}");
    sb_free(&s);
}

/* GET /stream: multipart/x-mixed-replace with PPM parts. */
static void handle_stream(int fd)
{
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frameboundary\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
    uint8_t *buf = (uint8_t *)malloc(IMAGE_MAX_RGB_BYTES);
    Image img;
    bool ok = (buf != NULL);
    uint32_t fps = (g_cfg.stream_fps == 0U) ? 5U : g_cfg.stream_fps;
    uint32_t delay_ms = 1000U / fps;

    ok = ok && (image_init(&img, buf, IMAGE_MAX_RGB_BYTES,
                           cam_width(g_cam), cam_height(g_cam)) == DET_OK);
    ok = ok && send_all(fd, hdr, sizeof(hdr) - 1U);
    while (ok && (cam_get_frame(g_cam, &img) == DET_OK))
    {
        char part[256];
        char ppm_hdr[48];
        int pn;
        int hn;
        size_t raster = (size_t)img.height * (size_t)img.stride_bytes;

        hn = snprintf(ppm_hdr, sizeof(ppm_hdr), "P6\n%u %u\n255\n",
                      (unsigned int)img.width, (unsigned int)img.height);
        /* part body = PPM header + raster, so length is exact */
        pn = snprintf(part, sizeof(part),
                      "--frameboundary\r\n"
                      "Content-Type: image/x-portable-pixmap\r\n"
                      "Content-Length: %d\r\n\r\n",
                      (int)(raster + (size_t)hn));
        ok = send_all(fd, part, (size_t)pn) &&
             send_all(fd, ppm_hdr, (size_t)hn) &&
             send_all(fd, img.data, raster) &&
             send_all(fd, "\r\n", 2U);
        if (ok)
        {
            sleep_ms(delay_ms);
        }
    }
    free(buf);
}

/* GET /api/events: Server-Sent Events. Blocks until the client goes
 * away or the socket dies; pings every 15 s to spot dead peers. */
static void handle_events(int fd)
{
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
    Sub *sub = (Sub *)calloc(1U, sizeof(Sub));
    bool ok = (sub != NULL);
    bool done = false;

    if (ok)
    {
        sub->fd = fd;
        sub->dead = false;
        ok = send_all(fd, hdr, sizeof(hdr) - 1U) &&
             send_all(fd, ": connected\n\n", 13U);
    }
    if (ok)
    {
        (void)pthread_mutex_lock(&g_sub_lock);
        sub->next = g_subs;
        g_subs = sub;
        (void)pthread_mutex_unlock(&g_sub_lock);

        while (!done)
        {
            struct pollfd pfd;
            int pr;
            pfd.fd = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            pr = poll(&pfd, 1, 15000);
            if ((pr > 0) && ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0))
            {
                uint8_t tmp;
                ssize_t n = recv(fd, &tmp, 1U, MSG_PEEK);
                if (n <= 0)
                {
                    done = true; /* peer closed (GET has no body) */
                }
            }
            else if (pr == 0)
            {
                (void)pthread_mutex_lock(&g_sub_lock);
                if (!sub->dead)
                {
                    sub->dead = !send_all(fd, ": ping\n\n", 8U);
                }
                done = sub->dead;
                (void)pthread_mutex_unlock(&g_sub_lock);
            }
            else if (pr < 0)
            {
                if (errno != EINTR)
                {
                    done = true;
                }
            }
            else
            {
                /* readable with no events set: loop and re-poll */
            }

            (void)pthread_mutex_lock(&g_sub_lock);
            if (sub->dead)
            {
                done = true;
            }
            (void)pthread_mutex_unlock(&g_sub_lock);
        }

        /* unlink, then the caller closes the fd and we free ourselves */
        (void)pthread_mutex_lock(&g_sub_lock);
        {
            Sub **pp = &g_subs;
            while ((*pp != NULL) && (*pp != sub))
            {
                pp = &((*pp)->next);
            }
            if (*pp == sub)
            {
                *pp = sub->next;
            }
        }
        (void)pthread_mutex_unlock(&g_sub_lock);
    }
    free(sub);
}

/* ------------------------------------------------------------------ */
/* auto-capture worker (idle unless settings.auto_capture)             */
/* ------------------------------------------------------------------ */

static void *auto_worker(void *arg)
{
    uint8_t *buf = NULL;
    uint8_t *gray = NULL;
    DetBox *boxes = NULL;
    MotionGate *gate = NULL;
    Image img;
    bool have_img = false;
    bool was_enabled = false;
    uint64_t last_classify_ms = 0U;
    (void)arg;

    buf = (uint8_t *)malloc(IMAGE_MAX_RGB_BYTES);
    gray = (uint8_t *)malloc(MOTION_MAX_PIXELS);
    boxes = (DetBox *)malloc(sizeof(DetBox) * DET_MAX_DETECTIONS);
    gate = (MotionGate *)malloc(sizeof(MotionGate));
    if ((buf != NULL) && (gray != NULL) && (boxes != NULL) && (gate != NULL))
    {
        uint32_t gw = 80U;
        uint32_t gh = (80U * cam_height(g_cam)) / cam_width(g_cam);
        if (gh < 12U)
        {
            gh = 12U;
        }
        else if (gh > MOTION_MAX_HEIGHT)
        {
            gh = MOTION_MAX_HEIGHT;
        }
        else
        {
            /* within range: keep computed height */
        }
        have_img = (image_init(&img, buf, IMAGE_MAX_RGB_BYTES,
                               cam_width(g_cam), cam_height(g_cam)) == DET_OK) &&
                   (motion_gate_init(gate, gw, gh, 25U, 0.02f) == DET_OK);
    }

    for (;;)
    {
        Settings st = settings_get();
        if (have_img && st.auto_capture)
        {
            if (!was_enabled)
            {
                /* fresh reference: first sample reports motion */
                motion_gate_reset(gate);
                last_classify_ms = 0U;
                was_enabled = true;
            }
            if (cam_get_frame(g_cam, &img) == DET_OK)
            {
                bool is_motion = false;
                bool force = ((now_ms() - last_classify_ms) >= 5000U);

                if (image_to_gray_small_rgb(&img, gray, MOTION_MAX_PIXELS,
                                            gate->width,
                                            gate->height) == DET_OK)
                {
                    (void)motion_gate_update(gate, gray,
                                             gate->width * gate->height,
                                             &is_motion);
                }
                /* Classify on motion; a 5 s heartbeat still classifies
                 * a motionless scene (person already standing there,
                 * slow ingress below the motion threshold). Idle scenes
                 * otherwise cost only the thumbnail diff, not inference. */
                if (is_motion || force)
                {
                    uint32_t count = 0U;
                    DetStatus ds;

                    last_classify_ms = now_ms();
                    ds = classify(&img, st.score, st.min_height, boxes,
                                  DET_MAX_DETECTIONS, &count, NULL);
                    if ((ds == DET_OK) && (count > 0U) &&
                        ((now_ms() - g_last_auto_ms) >=
                         REST_AUTO_COOLDOWN_MS))
                    {
                        char photo_id[64];
                        if (save_snapshot(&img, photo_id,
                                          sizeof(photo_id)))
                        {
                            g_last_auto_ms = now_ms();
                            record_event("auto_capture", photo_id, boxes,
                                         count, true);
                        }
                    }
                    else
                    {
                        /* no person, or cooldown: nothing to save */
                    }
                }
                else
                {
                    /* no motion and heartbeat not due: skip inference */
                }
            }
            else
            {
                /* capture failed this tick: retry next tick */
            }
            sleep_ms(200U);
        }
        else
        {
            was_enabled = false;
            sleep_ms(200U);
        }
    }
    return NULL; /* unreachable; worker owns its buffers for process life */
}

/* ------------------------------------------------------------------ */
/* connection handling                                                 */
/* ------------------------------------------------------------------ */

typedef struct
{
    int fd;
} ConnArg;

static void route_request(int fd, const char *method, const char *path,
                          const char *query, const char *body)
{
    bool is_get = (strcmp(method, "GET") == 0);
    bool is_post = (strcmp(method, "POST") == 0);

    if (strcmp(path, "/") == 0)
    {
        if (is_get)
        {
            handle_root(fd);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/stream") == 0)
    {
        if (is_get)
        {
            handle_stream(fd);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/api/health") == 0)
    {
        if (is_get)
        {
            handle_health(fd);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/api/settings") == 0)
    {
        if (is_get)
        {
            handle_settings_get(fd);
        }
        else if (is_post)
        {
            handle_settings_post(fd, body);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/api/capture") == 0)
    {
        if (is_post)
        {
            handle_capture(fd, query);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/api/snapshots") == 0)
    {
        if (is_get)
        {
            handle_snapshots(fd);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/api/detections") == 0)
    {
        if (is_get)
        {
            handle_detections(fd);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strcmp(path, "/api/events") == 0)
    {
        if (is_get)
        {
            handle_events(fd);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else if (strncmp(path, "/api/photo/", 11U) == 0)
    {
        if (is_get)
        {
            handle_photo(fd, path + 11);
        }
        else
        {
            send_error(fd, 405, "method not allowed");
        }
    }
    else
    {
        send_error(fd, 404, "not found");
    }
}

static void *client_thread(void *arg)
{
    ConnArg *ca = (ConnArg *)arg;
    int fd = ca->fd;
    free(ca);

    {
        char header[REST_MAX_HEADER + 1U];
        char body[REST_MAX_BODY + 1U];
        size_t hlen = 0U;
        bool have_hdr = false;
        struct timeval tv;

        body[0] = '\0';
        tv.tv_sec = 10;
        tv.tv_usec = 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        while (!have_hdr && (hlen < REST_MAX_HEADER))
        {
            ssize_t n = recv(fd, header + hlen, REST_MAX_HEADER - hlen, 0);
            if (n > 0)
            {
                hlen += (size_t)n;
                header[hlen] = '\0';
                have_hdr = (strstr(header, "\r\n\r\n") != NULL);
            }
            else if ((n < 0) && (errno == EINTR))
            {
                continue;
            }
            else
            {
                break;
            }
        }

        if (have_hdr)
        {
            char method[16];
            char raw_path[512];
            char version[32];
            const char *cl;
            long clen = 0L;
            char *qmark;
            char query_buf[256];
            const char *query = NULL;

            method[0] = '\0';
            raw_path[0] = '\0';
            version[0] = '\0';
            (void)sscanf(header, "%15s %511s %31s", method, raw_path, version);

            cl = strcasestr(header, "Content-Length:");
            if (cl != NULL)
            {
                clen = strtol(cl + 15, NULL, 10);
            }
            if (clen > (long)REST_MAX_BODY)
            {
                send_error(fd, 413, "request body too large");
            }
            else
            {
                if (clen > 0L)
                {
                    /* body bytes already read past the header, if any */
                    const char *bstart = strstr(header, "\r\n\r\n") + 4;
                    size_t have = hlen - (size_t)(bstart - header);
                    size_t want = (size_t)clen;
                    if (have > want)
                    {
                        have = want;
                    }
                    memcpy(body, bstart, have);
                    while (have < want)
                    {
                        ssize_t n = recv(fd, body + have, want - have, 0);
                        if (n > 0)
                        {
                            have += (size_t)n;
                        }
                        else if ((n < 0) && (errno == EINTR))
                        {
                            continue;
                        }
                        else
                        {
                            break;
                        }
                    }
                    body[have] = '\0';
                }

                query_buf[0] = '\0';
                qmark = strchr(raw_path, '?');
                if (qmark != NULL)
                {
                    (void)snprintf(query_buf, sizeof(query_buf), "%s",
                                   qmark + 1);
                    query = query_buf;
                    *qmark = '\0';
                }
                if ((method[0] != '\0') && (raw_path[0] == '/'))
                {
                    char path_copy[512];
                    (void)snprintf(path_copy, sizeof(path_copy), "%s", raw_path);
                    route_request(fd, method, path_copy, query, body);
                }
                else
                {
                    send_error(fd, 400, "bad request");
                }
            }
        }
        else if (hlen > 0U)
        {
            send_error(fd, 400, "bad request");
        }
        else
        {
            /* peer connected and closed without sending: just close */
        }
    }

    (void)shutdown(fd, SHUT_RDWR);
    (void)close(fd);
    return NULL;
}

/* ------------------------------------------------------------------ */
/* server entry point                                                  */
/* ------------------------------------------------------------------ */

int rest_server_run(const RestConfig *cfg)
{
    int rc = 1;
    DetConfig dc;
    uint32_t s;
    int listen_fd = -1;
    struct sockaddr_in addr;
    bool ok = false;

    g_start_ms = now_ms();
    if (cfg != NULL)
    {
        g_cfg = *cfg;
        ok = (g_cfg.param_path != NULL) && (g_cfg.bin_path != NULL) &&
             (g_cfg.snap_dir != NULL) && (g_cfg.port != 0U) &&
             ((g_cfg.input_size == 320U) || (g_cfg.input_size == 416U));
    }

    if (ok)
    {
        (void)mkdir(g_cfg.snap_dir, 0755);
        g_cam = cam_create(g_cfg.cam_device);
        ok = (g_cam != NULL);
    }

    if (ok)
    {
        memset(&dc, 0, sizeof(dc));
        dc.input_w = g_cfg.input_size;
        dc.input_h = g_cfg.input_size;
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
        dc.score_threshold = g_cfg.score_threshold;
        dc.target_label = 0; /* COCO person */
        g_settings.score = g_cfg.score_threshold;
        g_settings.min_height = g_cfg.min_height_frac;
        g_settings.auto_capture = g_cfg.auto_capture;
        /* persisted settings (if any) override CLI defaults */
        settings_load_file(&g_settings);
        ok = (nanodet_net_load(&g_net, g_cfg.param_path, g_cfg.bin_path,
                               g_cfg.num_threads, &dc, 0.5f,
                               g_cfg.min_height_frac) == DET_OK);
    }

    if (ok)
    {
        pthread_t worker;
        (void)signal(SIGPIPE, SIG_IGN);
        ok = (pthread_create(&worker, NULL, auto_worker, NULL) == 0);
        if (ok)
        {
            (void)pthread_detach(worker);
        }
    }

    if (ok)
    {
        int reuse = 1;
        listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        ok = (listen_fd >= 0);
        if (ok)
        {
            (void)setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR,
                             &reuse, sizeof(reuse));
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons(g_cfg.port);
            if ((g_cfg.bind_addr != NULL) &&
                (strcmp(g_cfg.bind_addr, "0.0.0.0") != 0))
            {
                ok = (inet_pton(AF_INET, g_cfg.bind_addr, &addr.sin_addr) == 1);
            }
            else
            {
                addr.sin_addr.s_addr = htonl(INADDR_ANY);
            }
            ok = ok && (bind(listen_fd, (struct sockaddr *)&addr,
                             sizeof(addr)) == 0);
            ok = ok && (listen(listen_fd, 16) == 0);
        }
    }

    if (ok)
    {
        fprintf(stderr,
                "person_rest: model family %s, camera %s, "
                "auto_capture %s\nlistening on %s:%u  (snapshots: %s)\n",
                nanodet_net_model_name(&g_net), cam_kind(g_cam),
                g_settings.auto_capture ? "ON" : "off",
                (g_cfg.bind_addr != NULL) ? g_cfg.bind_addr : "0.0.0.0",
                (unsigned int)g_cfg.port, g_cfg.snap_dir);
        (void)fflush(stderr);
        rc = 0;

        for (;;)
        {
            int cfd = accept(listen_fd, NULL, NULL);
            if (cfd < 0)
            {
                if (errno == EINTR)
                {
                    continue;
                }
                break;
            }
            {
                ConnArg *arg = (ConnArg *)malloc(sizeof(ConnArg));
                pthread_t th;
                if (arg == NULL)
                {
                    (void)close(cfd);
                    continue;
                }
                arg->fd = cfd;
                if (pthread_create(&th, NULL, client_thread, arg) == 0)
                {
                    (void)pthread_detach(th);
                }
                else
                {
                    free(arg);
                    (void)close(cfd);
                }
            }
        }
    }

    if (listen_fd >= 0)
    {
        (void)close(listen_fd);
    }
    if (g_cam != NULL)
    {
        nanodet_net_unload(&g_net);
        cam_destroy(g_cam);
        g_cam = NULL;
    }
    return rc;
}
