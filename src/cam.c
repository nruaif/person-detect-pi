/* cam.c - camera capture placeholder (see cam.h).
 *
 * Two sources:
 *   placeholder - animated synthetic RGB24 frames, generated in-process.
 *   cmd:<...>   - shell command whose stdout is one binary PPM frame.
 *
 * The placeholder scene (gradient sky/floor, sun, a walking person-shaped
 * silhouette and a bouncing ball) exists so motion is visible in the
 * video stream and the capture/classify/auto-capture paths can be tested
 * before the real camera is chosen. Swap in a real source by passing
 * --cam-device "cmd:..." (see cam.h for examples); no other code changes.
 */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1

#include "cam.h"

#include "ppm_io.h"

#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CAM_PLACEHOLDER_W (640U)
#define CAM_PLACEHOLDER_H (480U)

struct Cam
{
    char *device;          /* copied device string (may be "") */
    bool use_cmd;          /* device starts with "cmd:" */
    bool use_file;         /* device starts with "file:" */
    const char *file_path; /* points into device, after "file:" */
    uint8_t *scratch;      /* file: mode read buffer */
    Image file_img;        /* file: mode scratch view */
    uint32_t width;        /* placeholder geometry / last frame geometry */
    uint32_t height;
    uint32_t frame_no;     /* synthetic animation counter */
    pthread_mutex_t lock;  /* serialises cam_get_frame() */
};

/* ------------------------------------------------------------------ */
/* small drawing helpers (clipped, RGB24 Image)                        */
/* ------------------------------------------------------------------ */

static void px(Image *img, int32_t x, int32_t y,
               uint8_t r, uint8_t g, uint8_t b)
{
    if ((x >= 0) && (y >= 0) &&
        ((uint32_t)x < img->width) && ((uint32_t)y < img->height))
    {
        uint8_t *p = img->data + ((uint32_t)y * img->stride_bytes) +
                     ((uint32_t)x * 3U);
        p[0] = r;
        p[1] = g;
        p[2] = b;
    }
}

static void fill_rect(Image *img, int32_t x1, int32_t y1,
                      int32_t x2, int32_t y2,
                      uint8_t r, uint8_t g, uint8_t b)
{
    int32_t x;
    int32_t y;
    for (y = y1; y <= y2; y++)
    {
        for (x = x1; x <= x2; x++)
        {
            px(img, x, y, r, g, b);
        }
    }
}

static void fill_circle(Image *img, int32_t cx, int32_t cy, int32_t rad,
                        uint8_t r, uint8_t g, uint8_t b)
{
    int32_t x;
    int32_t y;
    for (y = cy - rad; y <= cy + rad; y++)
    {
        for (x = cx - rad; x <= cx + rad; x++)
        {
            int32_t dx = x - cx;
            int32_t dy = y - cy;
            if ((dx * dx) + (dy * dy) <= rad * rad)
            {
                px(img, x, y, r, g, b);
            }
        }
    }
}

/* Person-shaped silhouette walking across the frame at ground level. */
static void draw_walker(Image *img, int32_t cx, uint32_t frame_no)
{
    const int32_t ground = (int32_t)img->height - 70;
    const int32_t head_r = 16;
    const int32_t head_cy = ground - 118;
    uint32_t phase = (frame_no / 6U) % 4U;
    int32_t leg_dx = 0;

    if (phase == 1U)
    {
        leg_dx = 10;
    }
    else if (phase == 3U)
    {
        leg_dx = -10;
    }
    else
    {
        leg_dx = 0;
    }

    /* legs */
    fill_rect(img, cx - 14, ground - 62, cx - 4 + leg_dx, ground, 45, 45, 120);
    fill_rect(img, cx + 4 - leg_dx, ground - 62, cx + 14, ground, 45, 45, 120);
    /* torso (shirt) */
    fill_rect(img, cx - 20, head_cy + head_r + 6, cx + 20, ground - 58,
              200, 60, 50);
    /* arms swinging opposite the legs */
    fill_rect(img, cx - 30 - leg_dx, head_cy + head_r + 10,
              cx - 22 - leg_dx, ground - 66, 200, 60, 50);
    fill_rect(img, cx + 22 + leg_dx, head_cy + head_r + 10,
              cx + 30 + leg_dx, ground - 66, 200, 60, 50);
    /* head (skin) + cap */
    fill_circle(img, cx, head_cy, head_r, 235, 195, 160);
    fill_rect(img, cx - head_r, head_cy - head_r, cx + head_r,
              head_cy - head_r + 8, 40, 90, 200);
}

/* One synthetic frame; frame_no drives all motion. */
static void render_placeholder(Image *img, uint32_t frame_no)
{
    uint32_t x;
    uint32_t y;
    const uint32_t horizon = (img->height * 3U) / 5U;

    for (y = 0U; y < img->height; y++)
    {
        for (x = 0U; x < img->width; x++)
        {
            uint8_t r;
            uint8_t g;
            uint8_t b;
            if (y < horizon)
            {
                /* sky: light blue at top to pale at horizon */
                r = (uint8_t)(120U + ((y * 90U) / horizon));
                g = (uint8_t)(180U + ((y * 50U) / horizon));
                b = 235U;
            }
            else
            {
                /* ground: grass gradient */
                uint32_t t = y - horizon;
                uint32_t span = img->height - horizon;
                r = (uint8_t)(70U - ((t * 30U) / span));
                g = (uint8_t)(150U - ((t * 50U) / span));
                b = 80U;
            }
            px(img, (int32_t)x, (int32_t)y, r, g, b);
        }
    }

    /* sun drifting slowly */
    {
        int32_t sun_x = 90 + (int32_t)((frame_no * 2U) % 220U);
        fill_circle(img, sun_x, 70, 34, 250, 225, 110);
    }

    /* distant hills */
    {
        int32_t hx;
        for (hx = 0; hx < (int32_t)img->width; hx++)
        {
            int32_t top = (int32_t)horizon -
                          (int32_t)(30U + ((uint32_t)(hx * 7) % 50U));
            px(img, hx, top, 90, 140, 90);
            px(img, hx, top + 1, 90, 140, 90);
        }
    }

    /* walker crossing left->right, wrapping around */
    {
        uint32_t span = img->width + 160U;
        int32_t cx = (int32_t)((frame_no * 6U) % span) - 80;
        draw_walker(img, cx, frame_no);
    }

    /* bouncing ball */
    {
        uint32_t period = 48U;
        uint32_t ph = frame_no % period;
        uint32_t tri = (ph < (period / 2U)) ? ph : (period - ph);
        int32_t bx = 60 + (int32_t)((frame_no * 11U) % (img->width - 120U));
        int32_t by = (int32_t)(img->height - 90U) - (int32_t)(tri * 6U);
        fill_circle(img, bx, by, 15, 250, 190, 40);
    }

    /* frame-counter ticks along the bottom edge (8 bits, LSB left) */
    {
        uint32_t bit;
        for (bit = 0U; bit < 8U; bit++)
        {
            uint8_t v = ((frame_no >> bit) & 1U) != 0U ? 255U : 70U;
            fill_rect(img, 8 + (int32_t)(bit * 22U),
                      (int32_t)img->height - 22,
                      24 + (int32_t)(bit * 22U),
                      (int32_t)img->height - 8, v, v, v);
        }
    }

    /* corner markers so framing problems are obvious on the stream */
    fill_rect(img, 4, 4, 28, 8, 255, 255, 255);
    fill_rect(img, 4, 4, 8, 28, 255, 255, 255);
    fill_rect(img, (int32_t)img->width - 29, 4,
              (int32_t)img->width - 5, 8, 255, 255, 255);
    fill_rect(img, (int32_t)img->width - 9, 4,
              (int32_t)img->width - 5, 28, 255, 255, 255);
}

/* ------------------------------------------------------------------ */
/* cmd:<command> source: stdout must be one binary P6 PPM              */
/* ------------------------------------------------------------------ */

static bool ppm_skip_space(const uint8_t *buf, size_t len, size_t *pos)
{
    bool ok = true;
    while (ok && (*pos < len))
    {
        uint8_t c = buf[*pos];
        if (c == '#')
        {
            while ((*pos < len) && (buf[*pos] != '\n'))
            {
                (*pos)++;
            }
        }
        else if (isspace((int)c) != 0)
        {
            (*pos)++;
        }
        else
        {
            ok = false;
        }
    }
    return true;
}

static bool ppm_read_uint(const uint8_t *buf, size_t len, size_t *pos,
                          uint32_t *out)
{
    uint64_t v = 0U;
    bool any = false;
    bool ok = true;

    ok = ppm_skip_space(buf, len, pos);
    while (ok && (*pos < len) && isdigit((int)buf[*pos]) != 0)
    {
        v = (v * 10U) + (uint64_t)(buf[*pos] - (uint8_t)'0');
        if (v > 0xFFFFFFFFULL)
        {
            ok = false;
        }
        (*pos)++;
        any = true;
    }
    if (ok && any)
    {
        *out = (uint32_t)v;
    }
    return ok && any;
}

/* Run the command, parse its PPM stdout into out. */
static DetStatus capture_via_cmd(const Cam *cam, Image *out)
{
    DetStatus status = DET_ERR_IO;
    const char *cmd = cam->device + 4; /* skip "cmd:" */
    FILE *pipe = NULL;

    if ((cmd[0] != '\0') && (out->data != NULL))
    {
        /* NOTE: glibc popen() rejects mode "rb" (EINVAL); "r" is
         * identical on Linux (no text/binary distinction). */
        pipe = popen(cmd, "r");
    }
    if (pipe != NULL)
    {
        uint8_t *raw = (uint8_t *)malloc(IMAGE_MAX_RGB_BYTES + 4096U);
        if (raw != NULL)
        {
            size_t n = fread(raw, 1U, IMAGE_MAX_RGB_BYTES + 4096U, pipe);
            size_t pos = 0U;
            uint32_t w = 0U;
            uint32_t h = 0U;
            uint32_t maxval = 0U;
            bool ok = (n > 3U) && (raw[0] == (uint8_t)'P') &&
                      (raw[1] == (uint8_t)'6');
            pos = 2U;
            ok = ok && ppm_read_uint(raw, n, &pos, &w);
            ok = ok && ppm_read_uint(raw, n, &pos, &h);
            ok = ok && ppm_read_uint(raw, n, &pos, &maxval);
            /* exactly one whitespace byte separates header from raster */
            ok = ok && (pos < n) && (isspace((int)raw[pos]) != 0);
            if (ok)
            {
                pos++;
            }
            ok = ok && (maxval == 255U) && (w >= 1U) && (h >= 1U) &&
                 (w <= IMAGE_MAX_WIDTH) && (h <= IMAGE_MAX_HEIGHT);
            if (ok)
            {
                uint64_t need = (uint64_t)w * (uint64_t)h * 3U;
                ok = (need <= (uint64_t)out->capacity_bytes) &&
                     ((uint64_t)(n - pos) >= need);
                if (ok)
                {
                    out->width = w;
                    out->height = h;
                    out->stride_bytes = w * 3U;
                    memcpy(out->data, raw + pos, (size_t)need);
                    status = DET_OK;
                }
                else
                {
                    status = DET_ERR_RANGE;
                }
            }
            free(raw);
        }
        (void)pclose(pipe);
    }
    return status;
}

/* ------------------------------------------------------------------ */
/* public interface                                                    */
/* ------------------------------------------------------------------ */

Cam *cam_create(const char *device)
{
    Cam *cam = (Cam *)calloc(1U, sizeof(Cam));
    if (cam != NULL)
    {
        size_t len = 0U;
        cam->width = CAM_PLACEHOLDER_W;
        cam->height = CAM_PLACEHOLDER_H;
        cam->frame_no = 0U;
        if (device != NULL)
        {
            len = strlen(device);
        }
        cam->device = (char *)malloc(len + 1U);
        if (cam->device == NULL)
        {
            free(cam);
            cam = NULL;
        }
        else
        {
            if (len > 0U)
            {
                memcpy(cam->device, device, len);
            }
            cam->device[len] = '\0';
            cam->use_cmd = (strncmp(cam->device, "cmd:", 4U) == 0);
            cam->use_file = (strncmp(cam->device, "file:", 5U) == 0);
            if (cam->use_file)
            {
                cam->file_path = cam->device + 5;
                cam->scratch =
                    (uint8_t *)malloc(IMAGE_MAX_RGB_BYTES);
                if ((cam->scratch == NULL) ||
                    (image_init(&cam->file_img, cam->scratch,
                                IMAGE_MAX_RGB_BYTES, IMAGE_MAX_WIDTH,
                                IMAGE_MAX_HEIGHT) != DET_OK))
                {
                    free(cam->scratch);
                    free(cam->device);
                    free(cam);
                    cam = NULL;
                }
            }
            if (cam != NULL)
            {
                (void)pthread_mutex_init(&cam->lock, NULL);
            }
        }
    }
    return cam;
}

void cam_destroy(Cam *cam)
{
    if (cam != NULL)
    {
        (void)pthread_mutex_destroy(&cam->lock);
        free(cam->scratch);
        free(cam->device);
        free(cam);
    }
}

const char *cam_kind(const Cam *cam)
{
    const char *kind = "placeholder";
    if (cam != NULL)
    {
        if (cam->use_cmd)
        {
            kind = "cmd";
        }
        else if (cam->use_file)
        {
            kind = "file";
        }
        else
        {
            /* placeholder (default) */
        }
    }
    return kind;
}

uint32_t cam_width(const Cam *cam)
{
    uint32_t w = CAM_PLACEHOLDER_W;
    if (cam != NULL)
    {
        w = cam->width;
    }
    return w;
}

uint32_t cam_height(const Cam *cam)
{
    uint32_t h = CAM_PLACEHOLDER_H;
    if (cam != NULL)
    {
        h = cam->height;
    }
    return h;
}

DetStatus cam_get_frame(Cam *cam, Image *out)
{
    DetStatus status = DET_ERR_ARG;
    if ((cam != NULL) && (out != NULL) && (out->data != NULL))
    {
        (void)pthread_mutex_lock(&cam->lock);
        if (cam->use_cmd)
        {
            status = capture_via_cmd(cam, out);
            if (status == DET_OK)
            {
                cam->width = out->width;
                cam->height = out->height;
            }
        }
        else if (cam->use_file)
        {
            if (image_read_ppm(cam->file_path, &cam->file_img) == DET_OK)
            {
                uint64_t need = (uint64_t)cam->file_img.height *
                                (uint64_t)cam->file_img.stride_bytes;
                if (need <= (uint64_t)out->capacity_bytes)
                {
                    out->width = cam->file_img.width;
                    out->height = cam->file_img.height;
                    out->stride_bytes = cam->file_img.stride_bytes;
                    memcpy(out->data, cam->file_img.data, (size_t)need);
                    cam->width = out->width;
                    cam->height = out->height;
                    status = DET_OK;
                }
                else
                {
                    status = DET_ERR_RANGE;
                }
            }
        }
        else
        {
            uint64_t need = (uint64_t)CAM_PLACEHOLDER_W *
                            (uint64_t)CAM_PLACEHOLDER_H * 3U;
            if (need <= (uint64_t)out->capacity_bytes)
            {
                out->width = CAM_PLACEHOLDER_W;
                out->height = CAM_PLACEHOLDER_H;
                out->stride_bytes = CAM_PLACEHOLDER_W * 3U;
                render_placeholder(out, cam->frame_no);
                cam->frame_no++;
                status = DET_OK;
            }
            else
            {
                status = DET_ERR_RANGE;
            }
        }
        (void)pthread_mutex_unlock(&cam->lock);
    }
    return status;
}
