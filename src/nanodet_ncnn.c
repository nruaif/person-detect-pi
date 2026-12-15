/* nanodet_ncnn.c - see nanodet_ncnn.h. */

#include "nanodet_ncnn.h"

#include <stddef.h>

#include "yolo26_decode.h"

/* COCO training normalisation, channels in R,G,B order for our RGB24
 * inputs: mean = {123.675, 116.28, 103.53},
 * norm = {1/58.395, 1/57.12, 1/57.375}.
 * (The upstream C++ demo feeds BGR OpenCV frames and therefore lists
 * the channels B,G,R. Input channel order and mean order must match.) */
static const float k_mean[3] = { 123.675f, 116.28f, 103.53f };
static const float k_norm[3] = { 0.017125f, 0.017507f, 0.017429f };

/* Ultralytics YOLO preprocessing: RGB, 0..1, letterbox pad 114. */
static const float k_yolo_mean[3] = { 0.0f, 0.0f, 0.0f };
static const float k_yolo_norm[3] = {
    0.0039215686f, 0.0039215686f, 0.0039215686f
};
static const uint8_t k_yolo_pad = 114U;

#define MAX_OUTPUT_BLOBS (8U)

static void fill_bytes(uint8_t *dst, uint32_t count, uint8_t value)
{
    uint32_t i = 0U;
    while (i < count)
    {
        dst[i] = value;
        i++;
    }
}

/* Recognise a YOLO raw detection head: (4+classes, points) in either
 * orientation, as a 2-D blob or a 3-D blob with the feature axis on c.
 * Returns the element strides the decoder needs. */
static bool yolo_blob_layout(const DetConfig *cfg, ncnn_mat_t mat,
                             uint32_t *points, uint32_t *point_stride,
                             uint32_t *feat_stride)
{
    bool ok = false;
    if ((cfg != NULL) && (mat != NULL) && (points != NULL) &&
        (point_stride != NULL) && (feat_stride != NULL))
    {
        int dims = ncnn_mat_get_dims(mat);
        int bw = ncnn_mat_get_w(mat);
        int bh = ncnn_mat_get_h(mat);
        int bc = ncnn_mat_get_c(mat);
        if ((ncnn_mat_get_elempack(mat) == 1) &&
            (ncnn_mat_get_elemsize(mat) == (size_t)sizeof(float)) &&
            (ncnn_mat_get_data(mat) != NULL) && (bw >= 1) && (bh >= 1) &&
            (bc >= 1))
        {
            uint32_t w = (uint32_t)bw;
            uint32_t h = (uint32_t)bh;
            uint32_t c = (uint32_t)bc;
            uint32_t features = 4U + cfg->num_classes;
            if ((dims == 2) || ((dims == 3) && (c == 1U)))
            {
                if (w == features)
                {
                    *points = h;
                    *point_stride = w;
                    *feat_stride = 1U;
                    ok = (*points <= DET_YOLO_MAX_POINTS);
                }
                else if (h == features)
                {
                    *points = w;
                    *point_stride = 1U;
                    *feat_stride = w;
                    ok = (*points <= DET_YOLO_MAX_POINTS);
                }
                else
                {
                    ok = false;
                }
            }
            else if ((dims == 3) && (c == features))
            {
                *points = h * w;
                *point_stride = 1U;
                *feat_stride = h * w;
                ok = (*points <= DET_YOLO_MAX_POINTS);
            }
            else
            {
                ok = false;
            }
        }
    }
    return ok;
}

/* One dummy forward at the configured input size decides whether the
 * loaded model is a YOLO head. The probe size must match the exported
 * input size: pnnx bakes reshape dimensions into the graph. */
static void probe_model_kind(NanodetNet *self)
{
    const DetConfig *cfg = &self->cfg;
    uint32_t pixels = cfg->input_w * cfg->input_h * 3U;
    fill_bytes(self->yolo_input, pixels, k_yolo_pad);
    ncnn_mat_t in = ncnn_mat_from_pixels(
        self->yolo_input, NCNN_MAT_PIXEL_RGB, (int)cfg->input_w,
        (int)cfg->input_h, (int)(cfg->input_w * 3U), NULL);
    if (in != NULL)
    {
        ncnn_mat_substract_mean_normalize(in, k_yolo_mean, k_yolo_norm);
        ncnn_extractor_t ex = ncnn_extractor_create(self->net);
        if (ex != NULL)
        {
            int out_blobs = ncnn_net_get_output_count(self->net);
            if ((ncnn_extractor_input_index(ex, 0, in) == 0) &&
                (out_blobs >= 1) && (out_blobs <= (int)MAX_OUTPUT_BLOBS))
            {
                int oi = 0;
                while ((oi < out_blobs) &&
                       (self->model_kind == DET_MODEL_NANODET))
                {
                    ncnn_mat_t blob = NULL;
                    int blob_index =
                        ncnn_net_get_output_index(self->net, oi);
                    if ((ncnn_extractor_extract_index(ex, blob_index,
                                                      &blob) == 0) &&
                        (blob != NULL))
                    {
                        uint32_t p = 0U;
                        uint32_t ps = 0U;
                        uint32_t fs = 0U;
                        if (yolo_blob_layout(cfg, blob, &p, &ps, &fs))
                        {
                            self->model_kind = DET_MODEL_YOLO26;
                        }
                        ncnn_mat_destroy(blob);
                    }
                    oi++;
                }
            }
            ncnn_extractor_destroy(ex);
        }
        ncnn_mat_destroy(in);
    }
}

DetStatus nanodet_net_load(NanodetNet *self, const char *param_path,
                           const char *bin_path, uint32_t num_threads,
                           const DetConfig *cfg, float nms_threshold,
                           float min_height_frac)
{
    DetStatus status = DET_ERR_ARG;
    if ((self != NULL) && (param_path != NULL) && (bin_path != NULL) &&
        (cfg != NULL))
    {
        bool ok = true;
        ok = ok && (num_threads >= 1U) && (num_threads <= 8U);
        ok = ok && (nms_threshold >= 0.0f) && (nms_threshold <= 1.0f);
        ok = ok && (min_height_frac >= 0.0f) && (min_height_frac <= 1.0f);
        ok = ok && (det_config_validate(cfg) == DET_OK);
        self->net = NULL;
        self->opt = NULL;
        if (ok)
        {
            self->cfg = *cfg;
            self->nms_threshold = nms_threshold;
            self->min_height_frac = min_height_frac;
            self->model_kind = DET_MODEL_NANODET;
            self->opt = ncnn_option_create();
            if (self->opt != NULL)
            {
                ncnn_option_set_num_threads(self->opt, (int)num_threads);
                /* Pi Zero 2W: CPU only, unpacked output (so element
                 * addressing in the decoder is plain), fp32 storage for
                 * deterministic behaviour on Cortex-A53 (no fast FP16
                 * path). Int8 storage stays enabled: the recommended
                 * Pi model is int8-quantized. */
                ncnn_option_set_use_vulkan_compute(self->opt, 0);
                ncnn_option_set_use_packing_layout(self->opt, 0);
                ncnn_option_set_use_fp16_storage(self->opt, 0);
                ncnn_option_set_use_fp16_arithmetic(self->opt, 0);
                ncnn_option_set_use_int8_storage(self->opt, 1);
                self->net = ncnn_net_create();
            }
            if (self->net != NULL)
            {
                ncnn_net_set_option(self->net, self->opt);
                int rp = ncnn_net_load_param(self->net, param_path);
                int rm = ncnn_net_load_model(self->net, bin_path);
                if ((rp == 0) && (rm == 0))
                {
                    status = DET_OK;
                    probe_model_kind(self);
                }
                else
                {
                    status = DET_ERR_MODEL;
                }
            }
            else
            {
                status = DET_ERR_MODEL;
            }
            if (status != DET_OK)
            {
                nanodet_net_unload(self);
            }
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

void nanodet_net_unload(NanodetNet *self)
{
    if (self != NULL)
    {
        if (self->net != NULL)
        {
            ncnn_net_destroy(self->net);
            self->net = NULL;
        }
        if (self->opt != NULL)
        {
            ncnn_option_destroy(self->opt);
            self->opt = NULL;
        }
    }
}

const char *nanodet_net_model_name(const NanodetNet *self)
{
    const char *name = "unknown";
    if (self != NULL)
    {
        if (self->model_kind == DET_MODEL_YOLO26)
        {
            name = "YOLO26";
        }
        else if (self->model_kind == DET_MODEL_NANODET)
        {
            name = "NanoDet";
        }
        else
        {
            name = "unknown";
        }
    }
    return name;
}

/* ------------------------------------------------------------------ */
/* output blob classification                                          */
/*
 * Three serialized layouts exist in the wild for NanoDet ncnn models:
 *  (a) one flat blob (all strides concatenated)     - upstream demo model
 *  (b) one CHW blob per stride, c = classes + DFL  - pnnx conversion
 *  (c) cls/dis blob pair per stride                - upstream int8 zip
 * Blobs are classified purely by shape against the configured strides,
 * never by name, so any of them (and 3- or 4-level variants) works.
 */

typedef enum
{
    BLOB_UNKNOWN = 0,
    BLOB_COMBINED_FLAT = 1,
    BLOB_COMBINED_CHW = 2,
    BLOB_CLS = 3,
    BLOB_DIS = 4
} BlobKind;

typedef struct
{
    ncnn_mat_t mat;
    const float *data;
    uint32_t w;
    uint32_t h;
    uint32_t c;
    BlobKind kind;
    int32_t scale;         /* stride level index, or -1 */
    uint32_t point_stride; /* elements between adjacent grid points */
    uint32_t feat_stride;  /* elements between adjacent features */
} BlobDesc;

/* Scale index whose grid has exactly `points` cells, or -1. */
static int32_t scale_for_points(const DetConfig *cfg, uint32_t points)
{
    int32_t found = -1;
    uint32_t s = 0U;
    while (s < cfg->num_strides)
    {
        uint32_t stride = cfg->strides[s];
        uint32_t fw = (cfg->input_w + stride - 1U) / stride;
        uint32_t fh = (cfg->input_h + stride - 1U) / stride;
        if ((fw * fh) == points)
        {
            found = (int32_t)s;
            s = cfg->num_strides;
        }
        else
        {
            s++;
        }
    }
    return found;
}

/* Scale index whose expected grid is exactly (grid_w, grid_h), or -1. */
static int32_t match_scale(const DetConfig *cfg, uint32_t grid_w,
                           uint32_t grid_h)
{
    int32_t found = -1;
    uint32_t s = 0U;
    while (s < cfg->num_strides)
    {
        uint32_t stride = cfg->strides[s];
        uint32_t ew = (cfg->input_w + stride - 1U) / stride;
        uint32_t eh = (cfg->input_h + stride - 1U) / stride;
        if ((ew == grid_w) && (eh == grid_h))
        {
            found = (int32_t)s;
            s = cfg->num_strides;
        }
        else
        {
            s++;
        }
    }
    return found;
}

static void classify_blob(const DetConfig *cfg, BlobDesc *d, ncnn_mat_t mat)
{
    uint32_t features = det_features_per_point(cfg);
    uint32_t total_points = det_total_points(cfg);
    uint32_t dist_feats = 4U * (cfg->reg_max + 1U);
    int dims = ncnn_mat_get_dims(mat);
    int bw = ncnn_mat_get_w(mat);
    int bh = ncnn_mat_get_h(mat);
    int bc = ncnn_mat_get_c(mat);
    int pack = ncnn_mat_get_elempack(mat);
    size_t esz = ncnn_mat_get_elemsize(mat);

    d->mat = mat;
    d->data = (const float *)ncnn_mat_get_data(mat);
    d->kind = BLOB_UNKNOWN;
    d->scale = -1;
    d->point_stride = 0U;
    d->feat_stride = 0U;
    d->w = 0U; d->h = 0U; d->c = 0U;
    if ((bw >= 1) && (bh >= 1) && (bc >= 1))
    {
        d->w = (uint32_t)bw;
        d->h = (uint32_t)bh;
        d->c = (uint32_t)bc;
    }
    if ((pack == 1) && (esz == sizeof(float)) && (d->data != NULL) &&
        (bw >= 1) && (bh >= 1) && (bc >= 1))
    {
        uint32_t w = (uint32_t)bw;
        uint32_t h = (uint32_t)bh;
        uint32_t c = (uint32_t)bc;
        if ((dims >= 2) && (c == 1U))
        {
            if ((w == features) && (h == total_points))
            {
                d->kind = BLOB_COMBINED_FLAT;
                d->point_stride = features;
                d->feat_stride = 1U;
            }
            else if ((w == total_points) && (h == features))
            {
                d->kind = BLOB_COMBINED_FLAT;
                d->point_stride = 1U;
                d->feat_stride = total_points;
            }
            else if ((w == cfg->num_classes) &&
                     (scale_for_points(cfg, h) >= 0))
            {
                d->kind = BLOB_CLS;
                d->scale = scale_for_points(cfg, h);
                d->point_stride = w;
                d->feat_stride = 1U;
            }
            else if ((h == cfg->num_classes) &&
                     (scale_for_points(cfg, w) >= 0))
            {
                d->kind = BLOB_CLS;
                d->scale = scale_for_points(cfg, w);
                d->point_stride = 1U;
                d->feat_stride = w;
            }
            else if ((w == dist_feats) && (scale_for_points(cfg, h) >= 0))
            {
                d->kind = BLOB_DIS;
                d->scale = scale_for_points(cfg, h);
                d->point_stride = w;
                d->feat_stride = 1U;
            }
            else if ((h == dist_feats) && (scale_for_points(cfg, w) >= 0))
            {
                d->kind = BLOB_DIS;
                d->scale = scale_for_points(cfg, w);
                d->point_stride = 1U;
                d->feat_stride = w;
            }
            else
            {
                /* unmatched 2-D shape: kind stays BLOB_NONE */
            }
        }
        else if (dims == 3)
        {
            int32_t scale = match_scale(cfg, w, h);
            if ((scale >= 0) && (c == features))
            {
                d->kind = BLOB_COMBINED_CHW;
                d->scale = scale;
            }
            else if ((scale >= 0) && (c == cfg->num_classes))
            {
                d->kind = BLOB_CLS;
                d->scale = scale;
                d->point_stride = 1U;
                d->feat_stride = w * h;
            }
            else if ((scale >= 0) && (c == dist_feats))
            {
                d->kind = BLOB_DIS;
                d->scale = scale;
                d->point_stride = 1U;
                d->feat_stride = w * h;
            }
            else
            {
                /* unmatched 3-D shape: kind stays BLOB_NONE */
            }
        }
        else if ((dims == 1) && (c == 1U) &&
                 (w == (features * total_points)))
        {
            d->kind = BLOB_COMBINED_FLAT;
            d->point_stride = features;
            d->feat_stride = 1U;
        }
        else
        {
            /* unmatched blob shape: kind stays BLOB_NONE */
        }
    }
}

static const BlobDesc *find_blob(const BlobDesc *descs, uint32_t n,
                                 BlobKind kind, int32_t scale)
{
    const BlobDesc *found = NULL;
    uint32_t i = 0U;
    while (i < n)
    {
        if ((descs[i].kind == kind) && (descs[i].scale == scale))
        {
            found = &descs[i];
            i = n;
        }
        else
        {
            i++;
        }
    }
    return found;
}

/* ------------------------------------------------------------------ */

/* Common tail: NMS, map model-input coords back to source pixels, size
 * filter. origin_* is the letterbox offset (0 for the stretched
 * NanoDet path); scale_* converts model pixels to source pixels. */
static DetStatus finish_detections(NanodetNet *self, uint32_t total,
                                   const Image *rgb, DetBox *out,
                                   uint32_t capacity, uint32_t *out_count,
                                   float origin_x, float origin_y,
                                   float scale_x, float scale_y)
{
    DetStatus status = DET_ERR_MODEL;
    uint32_t kept = 0U;
    DetStatus ns = det_nms(self->candidates, total, self->nms_threshold,
                           &kept);
    if (ns == DET_OK)
    {
        uint32_t written = 0U;
        uint32_t m = 0U;
        while (m < kept)
        {
            DetBox b = self->candidates[m];
            b.x1 = (b.x1 - origin_x) * scale_x;
            b.x2 = (b.x2 - origin_x) * scale_x;
            b.y1 = (b.y1 - origin_y) * scale_y;
            b.y2 = (b.y2 - origin_y) * scale_y;
            float fw = (float)rgb->width;
            float fh = (float)rgb->height;
            if (b.x1 < 0.0f) { b.x1 = 0.0f; }
            if (b.y1 < 0.0f) { b.y1 = 0.0f; }
            if (b.x2 > fw) { b.x2 = fw; }
            if (b.y2 > fh) { b.y2 = fh; }
            float hfrac = 0.0f;
            if (rgb->height >= 1U)
            {
                hfrac = (b.y2 - b.y1) / fh;
            }
            if ((hfrac >= self->min_height_frac) &&
                (b.x2 > b.x1) && (b.y2 > b.y1))
            {
                if (written < capacity)
                {
                    out[written] = b;
                    written++;
                }
            }
            m++;
        }
        *out_count = written;
        status = DET_OK;
    }
    return status;
}

/* YOLO26 path: letterbox, normalise 1/255, decode the raw head and NMS.
 * The exported ncnn graph is fixed-size, so cfg->input_w/h must equal
 * the size used at export time. */
static DetStatus detect_yolo(NanodetNet *self, const Image *rgb,
                             DetBox *out, uint32_t capacity,
                             uint32_t *out_count)
{
    DetStatus status = DET_ERR_MODEL;
    const DetConfig *cfg = &self->cfg;
    uint32_t pad_x = 0U;
    uint32_t pad_y = 0U;
    uint32_t scaled_w = 0U;
    uint32_t scaled_h = 0U;
    Image boxed;
    *out_count = 0U;
    DetStatus ls = image_init(&boxed, self->yolo_input,
                              (uint32_t)sizeof(self->yolo_input),
                              cfg->input_w, cfg->input_h);
    if (ls == DET_OK)
    {
        ls = image_letterbox_rgb(rgb, &boxed, k_yolo_pad, &pad_x, &pad_y,
                                 &scaled_w, &scaled_h);
    }
    if ((ls == DET_OK) && (scaled_w >= 1U) && (scaled_h >= 1U))
    {
        ncnn_mat_t in = ncnn_mat_from_pixels(
            boxed.data, NCNN_MAT_PIXEL_RGB, (int)boxed.width,
            (int)boxed.height, (int)boxed.stride_bytes, NULL);
        if (in != NULL)
        {
            ncnn_mat_substract_mean_normalize(in, k_yolo_mean, k_yolo_norm);
            ncnn_extractor_t ex = ncnn_extractor_create(self->net);
            if (ex != NULL)
            {
                int in_count = ncnn_net_get_input_count(self->net);
                int out_blobs = ncnn_net_get_output_count(self->net);
                bool ok = (in_count >= 1) && (out_blobs >= 1) &&
                          ((uint32_t)out_blobs <= MAX_OUTPUT_BLOBS) &&
                          (ncnn_extractor_input_index(ex, 0, in) == 0);
                bool decoded = false;
                uint32_t total = 0U;
                int oi = 0;
                while (ok && (oi < out_blobs) && (!decoded))
                {
                    ncnn_mat_t blob = NULL;
                    int blob_index =
                        ncnn_net_get_output_index(self->net, oi);
                    if ((ncnn_extractor_extract_index(ex, blob_index,
                                                      &blob) == 0) &&
                        (blob != NULL))
                    {
                        uint32_t points = 0U;
                        uint32_t ps = 0U;
                        uint32_t fs = 0U;
                        if (yolo_blob_layout(cfg, blob, &points, &ps, &fs))
                        {
                            uint32_t produced = 0U;
                            DetStatus ds = det_yolo26_decode(
                                (const float *)ncnn_mat_get_data(blob),
                                points, ps, fs, cfg->num_classes,
                                cfg->input_w, cfg->input_h,
                                cfg->score_threshold, cfg->target_label,
                                self->candidates, DET_MAX_CANDIDATES,
                                &produced);
                            if (ds == DET_OK)
                            {
                                total = produced;
                                decoded = true;
                            }
                        }
                        ncnn_mat_destroy(blob);
                    }
                    oi++;
                }
                ncnn_extractor_destroy(ex);
                if (decoded)
                {
                    status = finish_detections(
                        self, total, rgb, out, capacity, out_count,
                        (float)pad_x, (float)pad_y,
                        (float)rgb->width / (float)scaled_w,
                        (float)rgb->height / (float)scaled_h);
                }
            }
            ncnn_mat_destroy(in);
        }
    }
    return status;
}

DetStatus nanodet_net_detect(NanodetNet *self, const Image *rgb,
                             DetBox *out, uint32_t capacity,
                             uint32_t *out_count)
{
    DetStatus status = DET_ERR_ARG;
    if ((self != NULL) && (self->net != NULL) && (rgb != NULL) &&
        (rgb->data != NULL) && (out != NULL) && (out_count != NULL) &&
        (capacity >= 1U) && (capacity <= DET_MAX_DETECTIONS))
    {
        status = DET_ERR_MODEL;
        *out_count = 0U;
        const DetConfig *cfg = &self->cfg;

        if (self->model_kind == DET_MODEL_YOLO26)
        {
            status = detect_yolo(self, rgb, out, capacity, out_count);
            return status;
        }

        ncnn_mat_t in = ncnn_mat_from_pixels_resize(
            rgb->data, NCNN_MAT_PIXEL_RGB, (int)rgb->width,
            (int)rgb->height, (int)rgb->stride_bytes,
            (int)cfg->input_w, (int)cfg->input_h, NULL);
        if (in != NULL)
        {
            ncnn_mat_substract_mean_normalize(in, k_mean, k_norm);
            ncnn_extractor_t ex = ncnn_extractor_create(self->net);
            if (ex != NULL)
            {
                int in_count = ncnn_net_get_input_count(self->net);
                int out_blobs = ncnn_net_get_output_count(self->net);
                BlobDesc descs[MAX_OUTPUT_BLOBS];
                uint32_t ndesc = 0U;
                uint32_t i = 0U;
                while (i < MAX_OUTPUT_BLOBS)
                {
                    descs[i].mat = NULL;
                    descs[i].data = NULL;
                    descs[i].kind = BLOB_UNKNOWN;
                    i++;
                }
                bool ok = false;
                if ((in_count >= 1) && (out_blobs >= 1) &&
                    ((uint32_t)out_blobs <= MAX_OUTPUT_BLOBS))
                {
                    int rc_in = ncnn_extractor_input_index(ex, 0, in);
                    ok = (rc_in == 0);
                }
                int oi = 0;
                while (ok && (oi < out_blobs))
                {
                    /* extract_index takes a *blob* index, not the output
                     * ordinal - map through ncnn_net_get_output_index. */
                    ncnn_mat_t blob = NULL;
                    int blob_index = ncnn_net_get_output_index(self->net, oi);
                    int rc = ncnn_extractor_extract_index(ex, blob_index, &blob);
                    if ((rc == 0) && (blob != NULL))
                    {
                        classify_blob(cfg, &descs[ndesc], blob);
                        ndesc++;
                    }
                    else
                    {
                        ok = false;
                    }
                    oi++;
                }

                /* Decode whatever layouts were found. Levels present in
                 * the model but not cfg (or vice versa) are skipped by
                 * the shape matching above; a model with no usable
                 * pairing at all is an error. */
                uint32_t total = 0U;
                bool decoded_any = false;
                if (ok)
                {
                    uint32_t k = 0U;
                    while (k < ndesc)
                    {
                        const BlobDesc *d = &descs[k];
                        uint32_t produced = 0U;
                        DetStatus ds = DET_ERR_UNSUPPORTED;
                        if (d->kind == BLOB_COMBINED_FLAT)
                        {
                            ds = det_decode_flat(
                                d->data, d->point_stride, d->feat_stride,
                                cfg, &self->candidates[total],
                                DET_MAX_CANDIDATES - total, &produced);
                        }
                        else if (d->kind == BLOB_COMBINED_CHW)
                        {
                            ds = det_decode_chw(
                                d->data, d->w, d->h, cfg, (uint32_t)d->scale,
                                &self->candidates[total],
                                DET_MAX_CANDIDATES - total, &produced);
                        }
                        else
                        {
                            /* split cls/dis blobs: fallback below */
                        }
                        if (ds == DET_OK)
                        {
                            total += produced;
                            decoded_any = true;
                        }
                        k++;
                    }
                    if (!decoded_any)
                    {
                        uint32_t s = 0U;
                        while (s < cfg->num_strides)
                        {
                            const BlobDesc *cls = find_blob(
                                descs, ndesc, BLOB_CLS, (int32_t)s);
                            const BlobDesc *dis = find_blob(
                                descs, ndesc, BLOB_DIS, (int32_t)s);
                            if ((cls != NULL) && (dis != NULL))
                            {
                                uint32_t stride = cfg->strides[s];
                                uint32_t gw =
                                    (cfg->input_w + stride - 1U) / stride;
                                uint32_t gh =
                                    (cfg->input_h + stride - 1U) / stride;
                                uint32_t produced = 0U;
                                DetStatus ds = det_decode_clsdis(
                                    cls->data, cls->point_stride,
                                    cls->feat_stride,
                                    dis->data, dis->point_stride,
                                    dis->feat_stride,
                                    cfg, s, gw, gh,
                                    &self->candidates[total],
                                    DET_MAX_CANDIDATES - total, &produced);
                                if (ds == DET_OK)
                                {
                                    total += produced;
                                    decoded_any = true;
                                }
                            }
                            s++;
                        }
                    }
                }

                i = 0U;
                while (i < ndesc)
                {
                    if (descs[i].mat != NULL)
                    {
                        ncnn_mat_destroy(descs[i].mat);
                    }
                    i++;
                }
                ncnn_extractor_destroy(ex);

                if (ok && decoded_any)
                {
                    /* Stretch-resize geometry, matching NanoDet's
                     * training/eval preprocessing. */
                    status = finish_detections(
                        self, total, rgb, out, capacity, out_count,
                        0.0f, 0.0f,
                        (float)rgb->width / (float)cfg->input_w,
                        (float)rgb->height / (float)cfg->input_h);
                }
            }
            ncnn_mat_destroy(in);
        }
    }
    return status;
}
