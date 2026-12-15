/* test_core.c - host tests for the pure-C core (no ncnn, no camera).
 *
 * Synthetic NanoDet head outputs are constructed by hand so the expected
 * box geometry can be computed exactly. Build: see CMake (ctest). */

#include <stdio.h>
#include <string.h>

#include "image.h"
#include "motion.h"
#include "ppm_io.h"
#include "nanodet_decode.h"
#include "tracker.h"
#include "yolo26_decode.h"

static int checks = 0;
static int failures = 0;

static void check_bool(bool cond, const char *what)
{
    checks++;
    if (!cond)
    {
        failures++;
        printf("FAIL: %s\n", what);
    }
}

static void check_near(float got, float want, float eps, const char *what)
{
    checks++;
    float d = got - want;
    if (d < 0.0f)
    {
        d = -d;
    }
    if (d > eps)
    {
        failures++;
        printf("FAIL: %s got=%f want=%f\n", what, (double)got, (double)want);
    }
}

static DetConfig base_cfg(void)
{
    DetConfig cfg;
    uint32_t i;
    cfg.input_w = 320U;
    cfg.input_h = 320U;
    cfg.num_classes = 80U;
    cfg.reg_max = 7U;
    cfg.num_strides = 4U;
    cfg.strides[0] = 8U;
    cfg.strides[1] = 16U;
    cfg.strides[2] = 32U;
    cfg.strides[3] = 64U;
    for (i = 4U; i < DET_MAX_STRIDES; i++)
    {
        cfg.strides[i] = 0U;
    }
    cfg.score_threshold = 0.4f;
    cfg.target_label = 0; /* person */
    return cfg;
}

/* Put a peaked DFL distribution for one side: bin `peak` (0..7) gets a
 * large logit, the rest a very negative one -> distance ~= peak*stride. */
static void poke_side(float *row, uint32_t feat_base, uint32_t side,
                      uint32_t peak)
{
    uint32_t bins = 8U;
    uint32_t b;
    for (b = 0U; b < bins; b++)
    {
        row[feat_base + (side * bins) + b] = -20.0f;
    }
    row[feat_base + (side * bins) + peak] = 20.0f;
}

static void test_decode_flat(void)
{
    /* Total points for 320 input, strides 8/16/32/64: 1600+400+100+25. */
    static float pred[2125U * 112U];
    DetBox out[8];
    uint32_t count = 0U;
    uint32_t i;
    DetConfig cfg = base_cfg();

    for (i = 0U; i < (2125U * 112U); i++)
    {
        pred[i] = -20.0f;
    }
    /* Grid point at stride 8, gx=10, gy=5 -> linear index 5*40+10 = 210.
     * Person is feature 0. Logit 2.0 -> sigmoid = 0.881.
     * Distances (bins chosen): L=2,T=1,R=4,B=6 (x stride 8). */
    float *row = &pred[210U * 112U];
    row[0] = 2.0f;
    poke_side(row, 80U, 0U, 2U);
    poke_side(row, 80U, 1U, 1U);
    poke_side(row, 80U, 2U, 4U);
    poke_side(row, 80U, 3U, 6U);

    check_bool(det_config_validate(&cfg) == DET_OK, "cfg valid");
    DetStatus st = det_decode_flat(pred, 112U, 1U, &cfg, out, 8U, &count);
    check_bool(st == DET_OK, "flat decode ok");
    check_bool(count == 1U, "flat decode count==1");
    if (count >= 1U)
    {
        /* centre = (10*8, 5*8) = (80,40); L=16,T=8,R=32,B=48 */
        check_near(out[0].x1, 64.0f, 0.6f, "flat x1");
        check_near(out[0].y1, 32.0f, 0.6f, "flat y1");
        check_near(out[0].x2, 112.0f, 0.6f, "flat x2");
        check_near(out[0].y2, 88.0f, 0.6f, "flat y2");
        check_near(out[0].score, 0.8808f, 0.01f, "flat score sigmoid");
        check_bool(out[0].label == 0, "flat label person");
    }

    /* Probability-valued scores (upstream export applies sigmoid in
     * graph): 0.9 must be accepted as-is, below-threshold 0.3 rejected. */
    row[0] = 0.3f;
    st = det_decode_flat(pred, 112U, 1U, &cfg, out, 8U, &count);
    check_bool((st == DET_OK) && (count == 0U), "prob below thr rejected");
    row[0] = 0.9f;
    st = det_decode_flat(pred, 112U, 1U, &cfg, out, 8U, &count);
    check_bool((st == DET_OK) && (count == 1U), "prob 0.9 accepted");
    if (count >= 1U)
    {
        check_near(out[0].score, 0.9f, 0.001f, "prob passthrough");
    }
}

static void test_decode_chw(void)
{
    /* Single-scale 64x64 config, stride 8 -> grid 8x8, 80 classes.
     * Mimics the pnnx multi-output export. */
    static float chw[112U * 64U];
    DetBox out[4];
    uint32_t count = 0U;
    uint32_t i;
    DetConfig cfg;
    cfg.input_w = 64U;
    cfg.input_h = 64U;
    cfg.num_classes = 80U;
    cfg.reg_max = 7U;
    cfg.num_strides = 1U;
    cfg.strides[0] = 8U;
    cfg.strides[1] = 0U;
    cfg.strides[2] = 0U;
    cfg.strides[3] = 0U;
    cfg.score_threshold = 0.4f;
    cfg.target_label = -1; /* argmax over classes */

    for (i = 0U; i < (112U * 64U); i++)
    {
        chw[i] = -20.0f;
    }
    /* point gx=3, gy=2 -> index 19; class 5 logit 3.0 */
    chw[(5U * 64U) + 19U] = 3.0f;
    /* distances bins: L=1,T=2,R=3,B=4 -> side channels start at 80 */
    for (i = 0U; i < 4U; i++)
    {
        uint32_t peak = i + 1U;
        uint32_t b;
        for (b = 0U; b < 8U; b++)
        {
            chw[((80U + (i * 8U) + b) * 64U) + 19U] = -20.0f;
        }
        chw[((80U + (i * 8U) + peak) * 64U) + 19U] = 20.0f;
    }

    DetStatus st = det_decode_chw(chw, 8U, 8U, &cfg, 0U, out, 4U, &count);
    check_bool(st == DET_OK, "chw decode ok");
    check_bool(count == 1U, "chw count==1");
    if (count >= 1U)
    {
        /* centre (24,16); L=8,T=16,R=24,B=32 */
        check_near(out[0].x1, 16.0f, 0.6f, "chw x1");
        check_near(out[0].y1, 0.0f, 0.6f, "chw y1");
        check_near(out[0].x2, 48.0f, 0.6f, "chw x2");
        check_near(out[0].y2, 48.0f, 0.6f, "chw y2");
        check_bool(out[0].label == 5, "chw label argmax");
    }
    /* Wrong grid must be a format error, not silent garbage. */
    st = det_decode_chw(chw, 7U, 8U, &cfg, 0U, out, 4U, &count);
    check_bool(st == DET_ERR_FORMAT, "chw wrong grid rejected");
}

static void test_decode_clsdis(void)
{
    /* Upstream int8 layout: cls (w=80,h=points) + dis (w=32,h=points),
     * paired per stride. 64x64 cfg, stride 8, grid 8x8 = 64 points. */
    static float cls[80U * 64U];
    static float dis[32U * 64U];
    DetBox out[4];
    uint32_t count = 0U;
    uint32_t i;
    DetConfig cfg;
    cfg.input_w = 64U;
    cfg.input_h = 64U;
    cfg.num_classes = 80U;
    cfg.reg_max = 7U;
    cfg.num_strides = 1U;
    cfg.strides[0] = 8U;
    cfg.strides[1] = 0U;
    cfg.strides[2] = 0U;
    cfg.strides[3] = 0U;
    cfg.score_threshold = 0.4f;
    cfg.target_label = 0;

    for (i = 0U; i < (80U * 64U); i++)
    {
        cls[i] = 0.01f; /* probabilities (sigmoid applied in graph) */
    }
    for (i = 0U; i < (32U * 64U); i++)
    {
        dis[i] = -20.0f;
    }
    /* point gx=3, gy=2 -> p=19, row-major w=80: index 19*80+0 */
    cls[(19U * 80U) + 0U] = 0.9f;
    /* peaks L=1,T=2,R=3,B=4, dis row w=32: index 19*32 + side*8+peak */
    for (i = 0U; i < 4U; i++)
    {
        dis[(19U * 32U) + (i * 8U) + (i + 1U)] = 20.0f;
    }
    DetStatus st = det_decode_clsdis(cls, 80U, 1U, dis, 32U, 1U,
                                     &cfg, 0U, 8U, 8U, out, 4U, &count);
    check_bool(st == DET_OK, "clsdis decode ok");
    check_bool(count == 1U, "clsdis count==1");
    if (count >= 1U)
    {
        check_near(out[0].x1, 16.0f, 0.6f, "clsdis x1");
        check_near(out[0].y1, 0.0f, 0.6f, "clsdis y1");
        check_near(out[0].x2, 48.0f, 0.6f, "clsdis x2");
        check_near(out[0].y2, 48.0f, 0.6f, "clsdis y2");
        check_near(out[0].score, 0.9f, 0.001f, "clsdis prob passthrough");
    }
}

static void test_nms(void)
{
    DetBox boxes[4];
    uint32_t count = 0U;
    boxes[0].x1 = 0.0f; boxes[0].y1 = 0.0f; boxes[0].x2 = 10.0f; boxes[0].y2 = 10.0f;
    boxes[0].score = 0.9f; boxes[0].label = 0;
    boxes[1].x1 = 1.0f; boxes[1].y1 = 1.0f; boxes[1].x2 = 11.0f; boxes[1].y2 = 11.0f;
    boxes[1].score = 0.8f; boxes[1].label = 0;   /* heavily overlaps 0 */
    boxes[2].x1 = 1.0f; boxes[2].y1 = 1.0f; boxes[2].x2 = 11.0f; boxes[2].y2 = 11.0f;
    boxes[2].score = 0.85f; boxes[2].label = 1;  /* same box, other class */
    boxes[3].x1 = 50.0f; boxes[3].y1 = 50.0f; boxes[3].x2 = 60.0f; boxes[3].y2 = 60.0f;
    boxes[3].score = 0.7f; boxes[3].label = 0;   /* disjoint */
    DetStatus st = det_nms(boxes, 4U, 0.5f, &count);
    check_bool(st == DET_OK, "nms ok");
    check_bool(count == 3U, "nms keeps 3 of 4");
    if (count >= 3U)
    {
        check_near(boxes[0].score, 0.9f, 0.001f, "nms sorted desc [0]");
        check_near(boxes[1].score, 0.85f, 0.001f, "nms sorted desc [1]");
        check_near(boxes[2].score, 0.7f, 0.001f, "nms sorted desc [2]");
    }
    /* NULL / bad args */
    check_bool(det_nms(NULL, 0U, 0.5f, &count) == DET_ERR_ARG, "nms null arg");
    check_bool(det_decode_flat(NULL, 1U, 1U, NULL, NULL, 0U, NULL) ==
               DET_ERR_ARG, "decode null args");
}

static void test_motion(void)
{
    static MotionGate gate;
    uint8_t frame[80U * 60U];
    uint32_t i;
    bool motion = false;
    check_bool(motion_gate_init(&gate, 80U, 60U, 25U, 0.02f) == DET_OK,
               "motion init");
    for (i = 0U; i < (80U * 60U); i++)
    {
        frame[i] = 100U;
    }
    check_bool(motion_gate_update(&gate, frame, sizeof(frame), &motion) == DET_OK,
               "motion update 1");
    check_bool(motion == true, "first frame is motion");
    check_bool(motion_gate_update(&gate, frame, sizeof(frame), &motion) == DET_OK,
               "motion update 2");
    check_bool(motion == false, "static frame no motion");
    check_near(gate.last_ratio, 0.0f, 0.0001f, "static ratio 0");
    /* Change 10% of pixels by +80 luma. */
    for (i = 0U; i < ((80U * 60U) / 10U); i++)
    {
        frame[i] = 180U;
    }
    check_bool(motion_gate_update(&gate, frame, sizeof(frame), &motion) == DET_OK,
               "motion update 3");
    check_bool(motion == true, "10% change is motion");
    check_near(gate.last_ratio, 0.1f, 0.01f, "ratio ~0.1");
    /* Small change below diff threshold: +10 luma everywhere -> no motion
     * (and not a global jump either, since only delta 10 <= 25). */
    for (i = 0U; i < (80U * 60U); i++)
    {
        frame[i] = (uint8_t)(frame[i] + 10U);
    }
    check_bool(motion_gate_update(&gate, frame, sizeof(frame), &motion) == DET_OK,
               "motion update 4");
    check_bool(motion == false, "delta<=thr no motion");
}

static int count_events(const Tracker *tracker, TrackEventType type)
{
    int n = 0;
    uint32_t i;
    for (i = 0U; i < tracker->event_count; i++)
    {
        if (tracker->events[i].type == type)
        {
            n++;
        }
    }
    return n;
}

static void test_tracker(void)
{
    static Tracker tracker;
    DetBox det;
    DetStatus st;
    /* zone: bottom half of a 640x480 frame */
    st = tracker_init(&tracker, 2U, 3U, 0.3f, true,
                      0.25f, 0.5f, 0.75f, 1.0f);
    check_bool(st == DET_OK, "tracker init");

    det.x1 = 280.0f; det.y1 = 200.0f; det.x2 = 360.0f; det.y2 = 400.0f;
    det.score = 0.9f; det.label = 0;

    /* Frame 10: first hit. Feet y=400/480=0.83 in zone, centre x=320/640=0.5
     * in zone, but unconfirmed -> no events at all. */
    st = tracker_update(&tracker, &det, 1U, true, 640U, 480U, 10U);
    check_bool(st == DET_OK, "tracker f10");
    check_bool(tracker.event_count == 0U, "unconfirmed: no events");
    check_bool(tracker_active_count(&tracker) == 0U, "unconfirmed not active");

    /* Frame 11: second overlapping hit -> confirmed: NEW + ZONE_ENTER. */
    det.x1 = 285.0f; det.x2 = 365.0f;
    st = tracker_update(&tracker, &det, 1U, true, 640U, 480U, 11U);
    check_bool(st == DET_OK, "tracker f11");
    check_bool(count_events(&tracker, TRACK_EVT_NEW) == 1, "NEW on confirm");
    check_bool(count_events(&tracker, TRACK_EVT_ZONE_ENTER) == 1,
               "ZONE_ENTER on confirm in zone");
    check_bool(tracker_active_count(&tracker) == 1U, "one active track");

    /* Frames 12,13: valid detections, none -> misses 1,2 (max 3): alive. */
    st = tracker_update(&tracker, NULL, 0U, true, 640U, 480U, 12U);
    check_bool(st == DET_OK, "tracker f12 empty");
    st = tracker_update(&tracker, NULL, 0U, true, 640U, 480U, 13U);
    check_bool(st == DET_OK, "tracker f13 empty");
    check_bool(tracker_active_count(&tracker) == 1U, "still alive after 2 miss");

    /* Skipped-inference coast frame must not count as a miss, and must
     * still evaluate the zone (box drifts by velocity). */
    st = tracker_update(&tracker, NULL, 0U, false, 640U, 480U, 14U);
    check_bool(st == DET_OK, "tracker f14 coast");
    check_bool(tracker_active_count(&tracker) == 1U, "coast keeps track");

    /* Frames 15,16: misses reach 3 then 4 > max_misses=3 -> LOST.
     * (coast at 14 did not increment, so frame 15 is miss 3, 16 is 4) */
    st = tracker_update(&tracker, NULL, 0U, true, 640U, 480U, 15U);
    check_bool(count_events(&tracker, TRACK_EVT_LOST) == 0, "miss3 no lost yet");
    st = tracker_update(&tracker, NULL, 0U, true, 640U, 480U, 16U);
    check_bool(count_events(&tracker, TRACK_EVT_LOST) == 1, "LOST after expiry");
    check_bool(tracker_active_count(&tracker) == 0U, "expired");

    /* Bad init args. */
    check_bool(tracker_init(&tracker, 2U, 3U, 0.3f, true,
                            0.8f, 0.0f, 0.2f, 1.0f) == DET_ERR_RANGE,
               "inverted zone rejected");
}

static void test_yolo_decode(void)
{
    /* Two anchors, feature-major layout: data[f*points + p]. */
    static float blob[2U * (4U + 80U)];
    uint32_t i;
    for (i = 0U; i < (2U * (4U + 80U)); i++)
    {
        blob[i] = 0.0f;
    }
    /* Anchor 0: centre (100,100), 40x80, person 0.9.
     * Anchor 1: centre (200,200), 20x20, person 0.1. */
    blob[0U * 2U + 0U] = 100.0f;
    blob[1U * 2U + 0U] = 100.0f;
    blob[2U * 2U + 0U] = 40.0f;
    blob[3U * 2U + 0U] = 80.0f;
    blob[(4U * 2U) + 0U] = 0.9f;
    blob[0U * 2U + 1U] = 200.0f;
    blob[1U * 2U + 1U] = 200.0f;
    blob[2U * 2U + 1U] = 20.0f;
    blob[3U * 2U + 1U] = 20.0f;
    blob[(4U * 2U) + 1U] = 0.1f;

    DetBox box[4];
    uint32_t n = 0U;
    DetStatus st = det_yolo26_decode(blob, 2U, 1U, 2U, 80U, 320U, 320U,
                                     0.5f, 0, box, 4U, &n);
    check_bool(st == DET_OK, "yolo decode ok");
    check_bool(n == 1U, "yolo one above threshold");
    check_near(box[0].x1, 80.0f, 0.01f, "yolo x1");
    check_near(box[0].y1, 60.0f, 0.01f, "yolo y1");
    check_near(box[0].x2, 120.0f, 0.01f, "yolo x2");
    check_near(box[0].y2, 140.0f, 0.01f, "yolo y2");
    check_near(box[0].score, 0.9f, 0.001f, "yolo score");
    check_bool(box[0].label == 0, "yolo label");
}

static void test_image(void)
{
    static uint8_t src_buf[4U * 4U * 3U];
    static uint8_t dst_buf[2U * 2U * 3U];
    static uint8_t back_buf[4U * 4U * 3U];
    static uint8_t gray[16U];
    Image src;
    Image dst;
    Image back;
    uint32_t i;

    check_bool(image_init(&src, src_buf, sizeof(src_buf), 4U, 4U) == DET_OK,
               "img init src");
    check_bool(image_init(&dst, dst_buf, sizeof(dst_buf), 2U, 2U) == DET_OK,
               "img init dst");
    /* src: left half black, right half white, all rows identical. */
    for (i = 0U; i < (4U * 4U); i++)
    {
        uint8_t v = ((i % 4U) >= 2U) ? 255U : 0U;
        src_buf[(i * 3U)] = v;
        src_buf[(i * 3U) + 1U] = v;
        src_buf[(i * 3U) + 2U] = v;
    }
    check_bool(image_resize_rgb(&src, &dst) == DET_OK, "resize ok");
    /* dst(0,0) samples centre of src pixels (0..1,0..1) region -> 0.
     * dst(1,0) samples src x centred at 2.5 -> between 255 and 255 -> 255
     * (x0=2,x1=3 both white). Tolerate the bilinear boundary pixel. */
    check_bool(dst_buf[0] == 0U, "resize left dark");
    check_bool(dst_buf[3] == 255U, "resize right bright");

    /* Letterbox 4x4 -> 8x6 (square source in a wider box): scaled 6x6,
     * one pad column left and right, no vertical pad. */
    {
        static uint8_t lb_buf[8U * 6U * 3U];
        Image lb;
        uint32_t px = 9U;
        uint32_t py = 9U;
        uint32_t nw = 0U;
        uint32_t nh = 0U;
        check_bool(image_init(&lb, lb_buf, sizeof(lb_buf), 8U, 6U) == DET_OK,
                   "letterbox init");
        check_bool(image_letterbox_rgb(&src, &lb, 114U, &px, &py, &nw,
                                       &nh) == DET_OK, "letterbox ok");
        check_bool((px == 1U) && (py == 0U), "letterbox pad offset");
        check_bool((nw == 6U) && (nh == 6U), "letterbox scaled size");
        check_bool((lb_buf[0] == 114U) && (lb_buf[2] == 114U),
                   "letterbox left pad");
        check_bool((lb_buf[(7U * 3U)] == 114U), "letterbox right pad");
        check_bool(lb_buf[(1U * 3U)] == 0U, "letterbox image left");
        check_bool(lb_buf[(6U * 3U)] == 255U, "letterbox image right");
    }

    check_bool(image_to_gray_small_rgb(&src, gray, sizeof(gray), 4U, 4U) == DET_OK,
               "gray ok");
    check_bool(gray[0] == 0U && gray[3] == 255U, "gray values");

    /* Draw rect partially off-image must clip, not overflow. */
    src_buf[0] = 1U;
    check_bool(image_draw_rect(&src, -5, -5, 2, 2, 1U, 9U, 8U, 7U) == DET_OK,
               "draw clipped ok");
    /* Bottom edge (y=2) is drawn from x clamped 0..2; the off-screen
     * top edge (y=-5) draws nothing. */
    check_bool(src_buf[26] == 7U, "draw bottom edge at (0,2)");
    check_bool(src_buf[2] != 7U, "off-screen top edge skipped");

    /* PPM round trip through a temp file in cwd. */
    check_bool(image_init(&back, back_buf, sizeof(back_buf), 4U, 4U) == DET_OK,
               "img init back");
    check_bool(image_write_ppm("test_roundtrip.ppm", &src) == DET_OK,
               "ppm write");
    check_bool(image_read_ppm("test_roundtrip.ppm", &back) == DET_OK,
               "ppm read");
    check_bool((back.width == 4U) && (back.height == 4U), "ppm dims");
    check_bool(memcmp(back_buf, src_buf, sizeof(src_buf)) == 0,
               "ppm roundtrip bytes");
    (void)remove("test_roundtrip.ppm");

    /* YUV420: constant Y=128,U=128,V=128 -> grey ~130 (limited range). */
    {
        static uint8_t yuv[4U * 2U + 2U + 2U];
        static uint8_t rgb_buf[4U * 2U * 3U];
        Image rgb;
        for (i = 0U; i < sizeof(yuv); i++)
        {
            yuv[i] = 128U;
        }
        check_bool(image_init(&rgb, rgb_buf, sizeof(rgb_buf), 4U, 2U) == DET_OK,
                   "yuv dst init");
        check_bool(image_yuv420_to_rgb(yuv, (uint32_t)sizeof(yuv),
                                       4U, 2U, &rgb) == DET_OK, "yuv ok");
        check_bool((rgb_buf[0] >= 125U) && (rgb_buf[0] <= 135U),
                   "yuv grey approx");
    }
}

int main(void)
{
    test_decode_flat();
    test_decode_chw();
    test_decode_clsdis();
    test_nms();
    test_yolo_decode();
    test_motion();
    test_tracker();
    test_image();
    printf("checks=%d failures=%d\n", checks, failures);
    if (failures == 0)
    {
        printf("ALL TESTS PASSED\n");
        return 0;
    }
    return 1;
}
