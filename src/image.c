/* image.c - see image.h. Pure pixel work over caller buffers:
 * bounded index arithmetic only, no library I/O in this file.
 * PPM file I/O lives in ppm_io.c (host boundary). */

#include "image.h"


/* ------------------------------------------------------------------ */
/* helpers (static)                                                    */

static bool image_view_ok(const Image *img)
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

static uint32_t img_clamp_u32(uint32_t value, uint32_t lo, uint32_t hi)
{
    uint32_t result = value;
    if (result < lo)
    {
        result = lo;
    }
    else if (result > hi)
    {
        result = hi;
    }
    else
    {
        result = value;
    }
    return result;
}

/* ------------------------------------------------------------------ */
/* public API                                                          */

DetStatus image_init(Image *img, uint8_t *buffer, uint32_t capacity_bytes,
                     uint32_t width, uint32_t height)
{
    DetStatus status = DET_ERR_ARG;
    if ((img != NULL) && (buffer != NULL))
    {
        if ((width >= 1U) && (width <= IMAGE_MAX_WIDTH) &&
            (height >= 1U) && (height <= IMAGE_MAX_HEIGHT))
        {
            uint64_t need = (uint64_t)width * (uint64_t)height * 3U;
            if (need <= (uint64_t)capacity_bytes)
            {
                img->width = width;
                img->height = height;
                img->stride_bytes = width * 3U;
                img->capacity_bytes = capacity_bytes;
                img->data = buffer;
                status = DET_OK;
            }
            else
            {
                status = DET_ERR_RANGE;
            }
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus image_resize_rgb(const Image *src, Image *dst)
{
    DetStatus status = DET_ERR_ARG;
    if (image_view_ok(src) && image_view_ok(dst))
    {
        uint64_t need = (uint64_t)dst->width * (uint64_t)dst->height * 3U;
        if (need <= (uint64_t)dst->capacity_bytes)
        {
            /* Fixed point (15 fractional bits) centre-aligned mapping:
             *   fx = ((2*dx+1)*src_w)/(2*dst_w) - 0.5          */
            uint32_t dy = 0U;
            while (dy < dst->height)
            {
                uint64_t fy_num_u =
                    ((((uint64_t)2U * (uint64_t)dy) + (uint64_t)1U) *
                     (uint64_t)src->height * (uint64_t)32768U) /
                    ((uint64_t)2U * (uint64_t)dst->height);
                int64_t fy_num = (int64_t)fy_num_u;
                int64_t fy = fy_num - 16384;
                int64_t y0 = fy / 32768;
                int64_t y1 = y0 + 1;
                int64_t wy = fy - (y0 * (int64_t)32768);
                if (y0 < 0)
                {
                    y0 = 0;
                    y1 = 0;
                    wy = 0;
                }
                if (y1 > (int64_t)src->height - 1)
                {
                    y1 = (int64_t)src->height - 1;
                }
                uint32_t dx = 0U;
                while (dx < dst->width)
                {
                    uint64_t fx_num_u =
                        ((((uint64_t)2U * (uint64_t)dx) + (uint64_t)1U) *
                         (uint64_t)src->width * (uint64_t)32768U) /
                        ((uint64_t)2U * (uint64_t)dst->width);
                    int64_t fx_num = (int64_t)fx_num_u;
                    int64_t fx = fx_num - 16384;
                    int64_t x0 = fx / 32768;
                    int64_t x1 = x0 + 1;
                    int64_t wx = fx - (x0 * (int64_t)32768);
                    if (x0 < 0)
                    {
                        x0 = 0;
                        x1 = 0;
                        wx = 0;
                    }
                    if (x1 > (int64_t)src->width - 1)
                    {
                        x1 = (int64_t)src->width - 1;
                    }
                    const uint8_t *r0 = &src->data[(size_t)y0 * src->stride_bytes];
                    const uint8_t *r1 = &src->data[(size_t)y1 * src->stride_bytes];
                    uint8_t *drow = &dst->data[(size_t)dy * dst->stride_bytes];
                    uint32_t c = 0U;
                    while (c < 3U)
                    {
                        int64_t p00 = (int64_t)r0[((size_t)x0 * 3U) + c];
                        int64_t p10 = (int64_t)r0[((size_t)x1 * 3U) + c];
                        int64_t p01 = (int64_t)r1[((size_t)x0 * 3U) + c];
                        int64_t p11 = (int64_t)r1[((size_t)x1 * 3U) + c];
                        int64_t top = p00 + ((p10 - p00) * wx) / 32768;
                        int64_t bot = p01 + ((p11 - p01) * wx) / 32768;
                        int64_t v = top + ((bot - top) * wy) / 32768;
                        if (v < 0)
                        {
                            v = 0;
                        }
                        if (v > 255)
                        {
                            v = 255;
                        }
                        drow[(dx * 3U) + c] = (uint8_t)v;
                        c++;
                    }
                    dx++;
                }
                dy++;
            }
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus image_letterbox_rgb(const Image *src, Image *dst,
                              uint8_t pad_value, uint32_t *pad_x,
                              uint32_t *pad_y, uint32_t *scaled_w,
                              uint32_t *scaled_h)
{
    DetStatus status = DET_ERR_ARG;
    if (image_view_ok(src) && image_view_ok(dst) && (pad_x != NULL) &&
        (pad_y != NULL) && (scaled_w != NULL) && (scaled_h != NULL))
    {
        uint64_t need = (uint64_t)dst->width * (uint64_t)dst->height * 3U;
        if ((need <= (uint64_t)dst->capacity_bytes) &&
            (dst->stride_bytes >= (dst->width * 3U)))
        {
            /* Width-bound when src/aspect is wider than dst, else
             * height-bound. Rounded to nearest, at least one pixel. */
            uint64_t sw = (uint64_t)src->width;
            uint64_t sh = (uint64_t)src->height;
            uint64_t dw = (uint64_t)dst->width;
            uint64_t dh = (uint64_t)dst->height;
            uint32_t nw = 0U;
            uint32_t nh = 0U;
            if ((sw * dh) >= (sh * dw))
            {
                nw = dst->width;
                nh = (uint32_t)(((sh * dw) + (sw / 2U)) / sw);
            }
            else
            {
                nh = dst->height;
                nw = (uint32_t)(((sw * dh) + (sh / 2U)) / sh);
            }
            if (nw < 1U)
            {
                nw = 1U;
            }
            if (nh < 1U)
            {
                nh = 1U;
            }
            if (nw > dst->width)
            {
                nw = dst->width;
            }
            if (nh > dst->height)
            {
                nh = dst->height;
            }
            uint32_t px = (dst->width - nw) / 2U;
            uint32_t py = (dst->height - nh) / 2U;

            /* Fill margins (and the image area, overwritten below). */
            uint32_t fill_y = 0U;
            while (fill_y < dst->height)
            {
                uint8_t *row = &dst->data[(size_t)fill_y * dst->stride_bytes];
                uint32_t fill_x = 0U;
                while (fill_x < (dst->width * 3U))
                {
                    row[fill_x] = pad_value;
                    fill_x++;
                }
                fill_y++;
            }

            uint32_t dy = 0U;
            while (dy < nh)
            {
                /* Same fixed-point centre mapping as image_resize_rgb,
                 * but against the scaled sub-rectangle. */
                uint64_t fy_num_u =
                    ((((uint64_t)2U * (uint64_t)dy) + (uint64_t)1U) *
                     (uint64_t)src->height * (uint64_t)32768U) /
                    ((uint64_t)2U * (uint64_t)nh);
                int64_t fy_num = (int64_t)fy_num_u;
                int64_t fy = fy_num - 16384;
                int64_t y0 = fy / 32768;
                int64_t y1 = y0 + 1;
                int64_t wy = fy - (y0 * (int64_t)32768);
                if (y0 < 0)
                {
                    y0 = 0;
                    y1 = 0;
                    wy = 0;
                }
                if (y1 > (int64_t)src->height - 1)
                {
                    y1 = (int64_t)src->height - 1;
                }
                uint32_t dx = 0U;
                while (dx < nw)
                {
                    uint64_t fx_num_u =
                        ((((uint64_t)2U * (uint64_t)dx) + (uint64_t)1U) *
                         (uint64_t)src->width * (uint64_t)32768U) /
                        ((uint64_t)2U * (uint64_t)nw);
                    int64_t fx_num = (int64_t)fx_num_u;
                    int64_t fx = fx_num - 16384;
                    int64_t x0 = fx / 32768;
                    int64_t x1 = x0 + 1;
                    int64_t wx = fx - (x0 * (int64_t)32768);
                    if (x0 < 0)
                    {
                        x0 = 0;
                        x1 = 0;
                        wx = 0;
                    }
                    if (x1 > (int64_t)src->width - 1)
                    {
                        x1 = (int64_t)src->width - 1;
                    }
                    const uint8_t *r0 =
                        &src->data[(size_t)y0 * src->stride_bytes];
                    const uint8_t *r1 =
                        &src->data[(size_t)y1 * src->stride_bytes];
                    const size_t drow_off =
                        (((size_t)py + (size_t)dy) * dst->stride_bytes);
                    uint8_t *drow = &dst->data[drow_off];
                    uint32_t c = 0U;
                    while (c < 3U)
                    {
                        int64_t p00 = (int64_t)r0[((size_t)x0 * 3U) + c];
                        int64_t p10 = (int64_t)r0[((size_t)x1 * 3U) + c];
                        int64_t p01 = (int64_t)r1[((size_t)x0 * 3U) + c];
                        int64_t p11 = (int64_t)r1[((size_t)x1 * 3U) + c];
                        int64_t top = p00 + ((p10 - p00) * wx) / 32768;
                        int64_t bot = p01 + ((p11 - p01) * wx) / 32768;
                        int64_t v = top + ((bot - top) * wy) / 32768;
                        if (v < 0)
                        {
                            v = 0;
                        }
                        if (v > 255)
                        {
                            v = 255;
                        }
                        drow[(((size_t)px + (size_t)dx) * 3U) + c] =
                            (uint8_t)v;
                        c++;
                    }
                    dx++;
                }
                dy++;
            }

            *pad_x = px;
            *pad_y = py;
            *scaled_w = nw;
            *scaled_h = nh;
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus image_to_gray_small_rgb(const Image *src, uint8_t *gray,
                                  uint32_t gray_capacity,
                                  uint32_t gray_w, uint32_t gray_h)
{
    DetStatus status = DET_ERR_ARG;
    if (image_view_ok(src) && (gray != NULL))
    {
        uint64_t need = (uint64_t)gray_w * (uint64_t)gray_h;
        if ((gray_w >= 1U) && (gray_h >= 1U) &&
            (need <= (uint64_t)gray_capacity))
        {
            uint32_t gy = 0U;
            while (gy < gray_h)
            {
                uint64_t sy_num =
                    ((((uint64_t)2U * (uint64_t)gy) + (uint64_t)1U) *
                     (uint64_t)src->height);
                uint64_t sy_den = (uint64_t)2U * (uint64_t)gray_h;
                uint32_t sy = (uint32_t)(sy_num / sy_den);
                sy = img_clamp_u32(sy, 0U, src->height - 1U);
                const uint8_t *row = &src->data[(size_t)sy * src->stride_bytes];
                uint32_t gx = 0U;
                while (gx < gray_w)
                {
                    uint64_t sx_num =
                        ((((uint64_t)2U * (uint64_t)gx) + (uint64_t)1U) *
                         (uint64_t)src->width);
                    uint64_t sx_den = (uint64_t)2U * (uint64_t)gray_w;
                    uint32_t sx = (uint32_t)(sx_num / sx_den);
                    sx = img_clamp_u32(sx, 0U, src->width - 1U);
                    uint32_t base = sx * 3U;
                    uint32_t r = (uint32_t)row[base];
                    uint32_t g = (uint32_t)row[base + 1U];
                    uint32_t b = (uint32_t)row[base + 2U];
                    /* BT.601 luma, 8-bit fixed point. */
                    uint32_t luma =
                        (((77U * r) + (150U * g) + (29U * b)) >> 8U);
                    gray[(gy * gray_w) + gx] = (uint8_t)luma;
                    gx++;
                }
                gy++;
            }
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus image_to_gray_small_plane(const uint8_t *plane, uint32_t stride_bytes,
                                    uint32_t width, uint32_t height,
                                    uint8_t *gray, uint32_t gray_capacity,
                                    uint32_t gray_w, uint32_t gray_h)
{
    DetStatus status = DET_ERR_ARG;
    if ((plane != NULL) && (width >= 1U) && (height >= 1U) &&
        (stride_bytes >= width) && (gray != NULL))
    {
        uint64_t need = (uint64_t)gray_w * (uint64_t)gray_h;
        if ((gray_w >= 1U) && (gray_h >= 1U) &&
            (need <= (uint64_t)gray_capacity))
        {
            uint32_t gy = 0U;
            while (gy < gray_h)
            {
                uint64_t sy_num =
                    ((((uint64_t)2U * (uint64_t)gy) + (uint64_t)1U) *
                     (uint64_t)height);
                uint64_t sy_den = (uint64_t)2U * (uint64_t)gray_h;
                uint32_t sy = (uint32_t)(sy_num / sy_den);
                sy = img_clamp_u32(sy, 0U, height - 1U);
                const uint8_t *row = &plane[(size_t)sy * stride_bytes];
                uint32_t gx = 0U;
                while (gx < gray_w)
                {
                    uint64_t sx_num =
                        ((((uint64_t)2U * (uint64_t)gx) + (uint64_t)1U) *
                         (uint64_t)width);
                    uint64_t sx_den = (uint64_t)2U * (uint64_t)gray_w;
                    uint32_t sx = (uint32_t)(sx_num / sx_den);
                    sx = img_clamp_u32(sx, 0U, width - 1U);
                    gray[(gy * gray_w) + gx] = row[sx];
                    gx++;
                }
                gy++;
            }
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

static int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    int32_t r = v;
    if (r < lo)
    {
        r = lo;
    }
    else if (r > hi)
    {
        r = hi;
    }
    else
    {
        r = v;
    }
    return r;
}

static int32_t clamp_pixel(float v, uint32_t dim)
{
    int32_t r = 0;
    int32_t dim32 = (int32_t)dim;
    int32_t dim_m1 = dim32 - (int32_t)1;
    if (v >= 0.0f)
    {
        if (v > (float)dim_m1)
        {
            r = dim_m1;
        }
        else
        {
            r = (int32_t)(v + 0.5f);
        }
    }
    else
    {
        r = 0;
    }
    return r;
}

DetStatus image_yuv420_to_rgb(const uint8_t *src, uint32_t src_size,
                              uint32_t width, uint32_t height, Image *dst)
{
    DetStatus status = DET_ERR_ARG;
    if ((src != NULL) && image_view_ok(dst))
    {
        uint64_t npix = (uint64_t)width * (uint64_t)height;
        uint64_t need_src = (npix * (uint64_t)3U) / (uint64_t)2U;
        uint64_t need_dst = npix * (uint64_t)3U;
        bool even = (((width & 1U) == 0U) && ((height & 1U) == 0U));
        if (even && ((uint64_t)src_size >= need_src) &&
            (dst->width == width) && (dst->height == height) &&
            (need_dst <= (uint64_t)dst->capacity_bytes))
        {
            const uint8_t *y_plane = src;
            const uint8_t *u_plane = &src[(size_t)width * (size_t)height];
            const uint8_t *v_plane =
                &u_plane[((size_t)width * (size_t)height) / (size_t)4U];
            uint32_t cw = width / 2U;
            uint32_t y = 0U;
            while (y < height)
            {
                const uint8_t *yr = &y_plane[(size_t)y * width];
                const uint8_t *ur =
                    &u_plane[((size_t)y / (size_t)2U) * (size_t)cw];
                const uint8_t *vr =
                    &v_plane[((size_t)y / (size_t)2U) * (size_t)cw];
                uint8_t *drow = &dst->data[(size_t)y * dst->stride_bytes];
                uint32_t x = 0U;
                while (x < width)
                {
                    int32_t cval = (int32_t)yr[x] - (int32_t)16;
                    int32_t dval = (int32_t)ur[x / 2U] - (int32_t)128;
                    int32_t eval_ = (int32_t)vr[x / 2U] - (int32_t)128;
                    /* Clamp before dividing by 256 (the >>8): keeps the
                     * result in 0..255 without shifting a negative. */
                    int32_t rsum = (((int32_t)298 * cval) +
                                    ((int32_t)409 * eval_) +
                                    (int32_t)128);
                    int32_t gsum = (((int32_t)298 * cval) -
                                    ((int32_t)100 * dval) -
                                    ((int32_t)208 * eval_) +
                                    (int32_t)128);
                    int32_t bsum = (((int32_t)298 * cval) +
                                    ((int32_t)516 * dval) +
                                    (int32_t)128);
                    int32_t r = clamp_i32(rsum, 0, 65535) / (int32_t)256;
                    int32_t g = clamp_i32(gsum, 0, 65535) / (int32_t)256;
                    int32_t b = clamp_i32(bsum, 0, 65535) / (int32_t)256;
                    uint32_t base = x * 3U;
                    drow[base] = (uint8_t)clamp_i32(r, 0, 255);
                    drow[base + 1U] = (uint8_t)clamp_i32(g, 0, 255);
                    drow[base + 2U] = (uint8_t)clamp_i32(b, 0, 255);
                    x++;
                }
                y++;
            }
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

DetStatus image_fill_rect(Image *img, int32_t x1, int32_t y1,
                          int32_t x2, int32_t y2,
                          uint8_t r, uint8_t g, uint8_t b)
{
    DetStatus status = DET_ERR_ARG;
    if (image_view_ok(img))
    {
        /* Fully off-screen rect: no-op (clamping alone would smear a
         * 1px line along the nearest edge). */
        bool visible = !((x2 < 0) || (y2 < 0) ||
                         (x1 >= (int32_t)img->width) ||
                         (y1 >= (int32_t)img->height));
        int32_t xa = clamp_pixel((float)x1, img->width);
        int32_t xb = clamp_pixel((float)x2, img->width);
        int32_t ya = clamp_pixel((float)y1, img->height);
        int32_t yb = clamp_pixel((float)y2, img->height);
        int32_t yy = ya;
        status = DET_OK;
        while (visible && (yy <= yb))
        {
            uint8_t *row = &img->data[(size_t)yy * img->stride_bytes];
            int32_t xx = xa;
            while (xx <= xb)
            {
                uint32_t base = ((uint32_t)xx * 3U);
                row[base] = r;
                row[base + 1U] = g;
                row[base + 2U] = b;
                xx++;
            }
            yy++;
        }
    }
    return status;
}

DetStatus image_draw_rect(Image *img, int32_t x1, int32_t y1,
                          int32_t x2, int32_t y2, uint32_t thickness,
                          uint8_t r, uint8_t g, uint8_t b)
{
    DetStatus status = DET_ERR_ARG;
    if (image_view_ok(img) && (thickness >= 1U))
    {
        status = DET_OK;
        uint32_t t = 0U;
        while (t < thickness)
        {
            /* four edges, each a filled 1px line via fill_rect */
            DetStatus s1 = image_fill_rect(img, x1, y1 + (int32_t)t,
                                           x2, y1 + (int32_t)t, r, g, b);
            DetStatus s2 = image_fill_rect(img, x1, y2 - (int32_t)t,
                                           x2, y2 - (int32_t)t, r, g, b);
            DetStatus s3 = image_fill_rect(img, x1 + (int32_t)t, y1,
                                           x1 + (int32_t)t, y2, r, g, b);
            DetStatus s4 = image_fill_rect(img, x2 - (int32_t)t, y1,
                                           x2 - (int32_t)t, y2, r, g, b);
            if ((s1 != DET_OK) || (s2 != DET_OK) || (s3 != DET_OK) ||
                (s4 != DET_OK))
            {
                status = DET_ERR_RANGE;
                t = thickness;
            }
            else
            {
                t++;
            }
        }
    }
    return status;
}
