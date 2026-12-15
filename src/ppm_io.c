/* ppm_io.c - PPM (P6/P5) file I/O. Host-boundary file: this is the
 * one part of the image module that uses <stdio.h> (MISRA Rule 21.6
 * deviation, documented in README). All lengths are checked against
 * the caller-supplied Image capacity before any read/write. */

#include "ppm_io.h"

#include <stdio.h>

static bool ppm_image_view_ok(const Image *img)
{
    bool ok = false;
    if (img != NULL)
    {
        if (img->data != NULL)
        {
            if ((img->width >= 1U) && (img->height >= 1U))
            {
                if (img->stride_bytes >= (img->width * 3U))
                {
                    ok = true;
                }
            }
        }
    }
    return ok;
}

/* Skip PPM whitespace and # comments. Returns EOF or first byte. */
static int ppm_next_token_char(FILE *fp)
{
    int c = EOF;
    bool done = false;
    while (!done)
    {
        c = fgetc(fp);
        if (c == '#')
        {
            /* consume to end of line */
            int d = fgetc(fp);
            while ((d != EOF) && (d != '\n') && (d != '\r'))
            {
                d = fgetc(fp);
            }
            c = d;
        }
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
        {
            done = true;
        }
        if (c == EOF)
        {
            done = true;
        }
    }
    return c;
}

/* Read one unsigned decimal token. First digit already consumed.
 * Returns DET_OK and stores value, or DET_ERR_FORMAT. */
static DetStatus ppm_read_uint(FILE *fp, int first_char, uint32_t *value)
{
    DetStatus status = DET_ERR_FORMAT;
    uint32_t v = 0U;
    int c = first_char;
    bool overflow = false;
    bool any = false;
    while ((c >= '0') && (c <= '9'))
    {
        any = true;
        if (v > 100000U)
        {
            overflow = true;
        }
        else
        {
            v = (v * 10U) + (uint32_t)(c - '0');
        }
        c = fgetc(fp);
    }
    if (any && !overflow)
    {
        *value = v;
        status = DET_OK;
        /* put back the delimiter if it is not EOF: use ungetc */
        if (c != EOF)
        {
            (void)ungetc(c, fp);
        }
    }
    return status;
}

DetStatus image_read_ppm(const char *path, Image *img)
{
    DetStatus status = DET_ERR_ARG;
    FILE *fp = NULL;

    if ((path != NULL) && (img != NULL) && (img->data != NULL))
    {
        fp = fopen(path, "rb");
        if (fp != NULL)
        {
            int p0 = fgetc(fp);
            int p1 = fgetc(fp);
            bool is_color = false;
            bool format_ok = false;
            if (p0 == 'P')
            {
                if (p1 == '6')
                {
                    is_color = true;
                    format_ok = true;
                }
                else if (p1 == '5')
                {
                    format_ok = true;
                }
                else
                {
                    /* unknown PPM variant: format_ok stays false */
                }
            }
            else
            {
                /* not a PPM magic: format_ok stays false */
            }
            if (format_ok)
            {
                uint32_t w = 0U;
                uint32_t h = 0U;
                uint32_t maxval = 0U;
                int c = ppm_next_token_char(fp);
                DetStatus s1 = ppm_read_uint(fp, c, &w);
                c = ppm_next_token_char(fp);
                DetStatus s2 = ppm_read_uint(fp, c, &h);
                c = ppm_next_token_char(fp);
                DetStatus s3 = ppm_read_uint(fp, c, &maxval);
                if ((s1 == DET_OK) && (s2 == DET_OK) && (s3 == DET_OK) &&
                    (maxval == 255U) && (w >= 1U) && (h >= 1U) &&
                    (w <= IMAGE_MAX_WIDTH) && (h <= IMAGE_MAX_HEIGHT))
                {
                    uint64_t need = (uint64_t)w * (uint64_t)h * 3U;
                    if (need <= (uint64_t)img->capacity_bytes)
                    {
                        /* consume the single whitespace after maxval */
                        int ws = fgetc(fp);
                        (void)ws;
                        status = DET_ERR_IO;
                        if (is_color)
                        {
                            uint32_t need32 = (uint32_t)need;
                            size_t got = fread(img->data, 1U, (size_t)need32, fp);
                            if (got == (size_t)need32)
                            {
                                img->width = w;
                                img->height = h;
                                img->stride_bytes = w * 3U;
                                status = DET_OK;
                            }
                        }
                        else
                        {
                            uint32_t npix = w * h;
                            uint32_t i = 0U;
                            bool read_ok = true;
                            while (i < npix)
                            {
                                uint8_t g = 0U;
                                size_t got = fread(&g, 1U, 1U, fp);
                                if (got == 1U)
                                {
                                    uint32_t base = i * 3U;
                                    img->data[base] = g;
                                    img->data[base + 1U] = g;
                                    img->data[base + 2U] = g;
                                }
                                else
                                {
                                    read_ok = false;
                                }
                                i++;
                                if (!read_ok)
                                {
                                    i = npix; /* abort loop */
                                }
                            }
                            if (read_ok)
                            {
                                img->width = w;
                                img->height = h;
                                img->stride_bytes = w * 3U;
                                status = DET_OK;
                            }
                        }
                    }
                    else
                    {
                        status = DET_ERR_RANGE;
                    }
                }
                else
                {
                    status = DET_ERR_FORMAT;
                }
            }
            else
            {
                status = DET_ERR_FORMAT;
            }
            (void)fclose(fp);
        }
        else
        {
            status = DET_ERR_IO;
        }
    }
    return status;
}

DetStatus image_write_ppm(const char *path, const Image *img)
{
    DetStatus status = DET_ERR_ARG;
    if ((path != NULL) && ppm_image_view_ok(img))
    {
        FILE *fp = fopen(path, "wb");
        if (fp != NULL)
        {
            char header[64];
            int n = snprintf(header, sizeof(header), "P6\n%u %u\n255\n",
                             (unsigned int)img->width,
                             (unsigned int)img->height);
            status = DET_ERR_IO;
            if ((n > 0) && (n < (int)sizeof(header)))
            {
                size_t wrote = fwrite(header, 1U, (size_t)n, fp);
                bool ok = (wrote == (size_t)n);
                uint32_t y = 0U;
                while (ok && (y < img->height))
                {
                    const uint8_t *row = &img->data[(size_t)y * img->stride_bytes];
                    size_t w = fwrite(row, 1U, (size_t)(img->width * 3U), fp);
                    if (w != (size_t)(img->width * 3U))
                    {
                        ok = false;
                    }
                    y++;
                }
                if (ok)
                {
                    status = DET_OK;
                }
            }
            (void)fclose(fp);
        }
        else
        {
            status = DET_ERR_IO;
        }
    }
    return status;
}

