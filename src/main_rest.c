/* main_rest.c - person_rest: REST/HTTP server front-end for the detector.
 *
 * Serves the video stream, capture+classify API and (opt-in) automatic
 * snapshot-on-person-detection described in rest_server.h. Camera is a
 * placeholder unless --cam-device "cmd:<command>" is given (cam.h).
 *
 * Examples (Pi, from the dist-pi bundle directory):
 *   ./person_rest --param models/yolo26n_320/yolo320-int8.param \
 *       --bin models/yolo26n_320/yolo320-int8.bin --input-size 320
 *
 *   # with a real USB camera via ffmpeg (stdout = one PPM frame):
 *   ./person_rest ... --cam-device \
 *     "cmd:ffmpeg -v error -f v4l2 -i /dev/video0 -frames:v 1 -f image2pipe -vcodec ppm -"
 *
 *   # auto-capture on person detection (default OFF):
 *   ./person_rest ... --auto-capture
 *
 * Then browse to http://<pi-ip>:8080/ from the phone (same WiFi).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rest_server.h"

static void print_usage(const char *prog)
{
    (void)fprintf(stderr,
            "usage: %s [options]\n"
            "  --param PATH        ncnn model .param\n"
            "  --bin PATH          ncnn model .bin\n"
            "  --input-size N      320 (default) or 416\n"
            "  --port N            HTTP port (default 8080)\n"
            "  --bind ADDR         listen address (default 0.0.0.0)\n"
            "  --threads N         detector threads 1..8 (default 4)\n"
            "  --score F           person threshold (default 0.45)\n"
            "  --min-height F      min box height fraction (default 0.06)\n"
            "  --auto-capture      snapshot+notify on person (default OFF)\n"
            "  --snap-dir PATH     snapshot directory (default ./snapshots)\n"
            "  --cam-device DEV    placeholder (default), file:<x.ppm> or cmd:<command>\n"
            "  --stream-fps N      video stream fps (default 5)\n",
            prog);
}

static bool parse_u32(const char *s, uint32_t *out)
{
    bool ok = false;
    if ((s != NULL) && (out != NULL) && (s[0] >= '0') && (s[0] <= '9'))
    {
        char *end = NULL;
        unsigned long v = strtoul(s, &end, 10);
        if ((end != NULL) && (*end == '\0') && (v <= 0xFFFFFFFFUL))
        {
            *out = (uint32_t)v;
            ok = true;
        }
    }
    return ok;
}

static bool parse_f32(const char *s, float *out)
{
    bool ok = false;
    if ((s != NULL) && (out != NULL))
    {
        char *end = NULL;
        float v = strtof(s, &end);
        if ((end != s) && (end != NULL) && (*end == '\0') &&
            (v >= 0.0f) && (v <= 1.0f))
        {
            *out = v;
            ok = true;
        }
    }
    return ok;
}

int main(int argc, char **argv)
{
    RestConfig cfg;
    int i;
    bool bad = false;

    memset(&cfg, 0, sizeof(cfg));
    cfg.bind_addr = "0.0.0.0";
    cfg.port = 8080U;
    cfg.param_path = "models/yolo26n_320/yolo320-int8.param";
    cfg.bin_path = "models/yolo26n_320/yolo320-int8.bin";
    cfg.input_size = 320U;
    cfg.num_threads = 4U;
    cfg.score_threshold = 0.45f;
    cfg.min_height_frac = 0.06f;
    cfg.auto_capture = false;
    cfg.snap_dir = "./snapshots";
    cfg.cam_device = NULL; /* placeholder */
    cfg.stream_fps = 5U;

    i = 1;
    while (i < argc)
    {
        const char *a = argv[i];
        if (strcmp(a, "--param") == 0 && (i + 1 < argc))
        {
            cfg.param_path = argv[i + 1];
            i += 2;
        }
        else if (strcmp(a, "--bin") == 0 && (i + 1 < argc))
        {
            cfg.bin_path = argv[i + 1];
            i += 2;
        }
        else if (strcmp(a, "--bind") == 0 && (i + 1 < argc))
        {
            cfg.bind_addr = argv[i + 1];
            i += 2;
        }
        else if (strcmp(a, "--snap-dir") == 0 && (i + 1 < argc))
        {
            cfg.snap_dir = argv[i + 1];
            i += 2;
        }
        else if (strcmp(a, "--cam-device") == 0 && (i + 1 < argc))
        {
            cfg.cam_device = argv[i + 1];
            i += 2;
        }
        else if (strcmp(a, "--input-size") == 0 && (i + 1 < argc))
        {
            bad = bad || !parse_u32(argv[i + 1], &cfg.input_size);
            i += 2;
        }
        else if (strcmp(a, "--port") == 0 && (i + 1 < argc))
        {
            uint32_t p = 0U;
            bad = bad || !parse_u32(argv[i + 1], &p) || (p == 0U) ||
                  (p > 65535U);
            cfg.port = (uint16_t)p;
            i += 2;
        }
        else if (strcmp(a, "--threads") == 0 && (i + 1 < argc))
        {
            uint32_t t = 0U;
            bad = bad || !parse_u32(argv[i + 1], &t) || (t == 0U) || (t > 8U);
            cfg.num_threads = t;
            i += 2;
        }
        else if (strcmp(a, "--stream-fps") == 0 && (i + 1 < argc))
        {
            uint32_t f = 0U;
            bad = bad || !parse_u32(argv[i + 1], &f) || (f == 0U) || (f > 30U);
            cfg.stream_fps = f;
            i += 2;
        }
        else if (strcmp(a, "--score") == 0 && (i + 1 < argc))
        {
            bad = bad || !parse_f32(argv[i + 1], &cfg.score_threshold);
            i += 2;
        }
        else if (strcmp(a, "--min-height") == 0 && (i + 1 < argc))
        {
            bad = bad || !parse_f32(argv[i + 1], &cfg.min_height_frac);
            i += 2;
        }
        else if (strcmp(a, "--auto-capture") == 0)
        {
            cfg.auto_capture = true;
            i += 1;
        }
        else if ((strcmp(a, "-h") == 0) || (strcmp(a, "--help") == 0))
        {
            print_usage(argv[0]);
            return 0;
        }
        else
        {
            (void)fprintf(stderr, "unknown or incomplete option: %s\n", a);
            bad = true;
            i += 1;
        }
    }

    if (bad || ((cfg.input_size != 320U) && (cfg.input_size != 416U)) ||
        (cfg.num_threads == 0U) || (cfg.num_threads > 8U) ||
        (cfg.port == 0U))
    {
        (void)fprintf(stderr, "invalid configuration values\n");
        print_usage(argv[0]);
        return 2;
    }

    return rest_server_run(&cfg);
}
