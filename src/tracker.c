/* tracker.c - see tracker.h. */

#include "tracker.h"

static void push_event(Tracker *tracker, TrackEventType type,
                       const Track *track)
{
    if (tracker->event_count < TRACK_EVENT_QUEUE)
    {
        TrackEvent *e = &tracker->events[tracker->event_count];
        e->type = type;
        e->track_id = track->id;
        e->was_confirmed = track->confirmed;
        e->box = track->box;
        tracker->event_count++;
    }
}

static float box_center_x(const DetBox *b)
{
    return (b->x1 + b->x2) * 0.5f;
}

static float box_center_y(const DetBox *b)
{
    return (b->y1 + b->y2) * 0.5f;
}

/* Predict where track's box will be `dt` frames after last_seen_frame. */
static void predicted_box(const Track *track, uint32_t frame_no, DetBox *out)
{
    uint32_t dt = 0U;
    if (frame_no > track->last_seen_frame)
    {
        dt = frame_no - track->last_seen_frame;
    }
    float shift_x = track->vel_x * (float)dt;
    float shift_y = track->vel_y * (float)dt;
    out->x1 = track->box.x1 + shift_x;
    out->y1 = track->box.y1 + shift_y;
    out->x2 = track->box.x2 + shift_x;
    out->y2 = track->box.y2 + shift_y;
    out->score = track->box.score;
    out->label = track->box.label;
}

static bool point_in_zone(const Tracker *tracker, const DetBox *box,
                          uint32_t frame_w, uint32_t frame_h)
{
    bool inside = false;
    if (tracker->zone_enabled && (frame_w >= 1U) && (frame_h >= 1U))
    {
        float fx = box_center_x(box) / (float)frame_w;
        float fy = box->y2 / (float)frame_h; /* feet: bottom centre */
        if ((fx >= tracker->zone_x1) && (fx <= tracker->zone_x2) &&
            (fy >= tracker->zone_y1) && (fy <= tracker->zone_y2))
        {
            inside = true;
        }
    }
    return inside;
}

/* Zone transitions only matter (and only fire) for confirmed tracks. */
static void update_zone(Tracker *tracker, Track *track,
                        uint32_t frame_w, uint32_t frame_h)
{
    if (track->confirmed)
    {
        bool now = point_in_zone(tracker, &track->box, frame_w, frame_h);
        if (now && !track->in_zone)
        {
            track->in_zone = true;
            push_event(tracker, TRACK_EVT_ZONE_ENTER, track);
        }
        else if (!now && track->in_zone)
        {
            track->in_zone = false;
            push_event(tracker, TRACK_EVT_ZONE_EXIT, track);
        }
        else
        {
            /* no zone transition this frame */
        }
    }
}

DetStatus tracker_init(Tracker *tracker, uint32_t min_hits,
                       uint32_t max_misses, float iou_threshold,
                       bool zone_enabled,
                       float zone_x1, float zone_y1,
                       float zone_x2, float zone_y2)
{
    DetStatus status = DET_ERR_ARG;
    if (tracker != NULL)
    {
        bool ok = true;
        ok = ok && (min_hits >= 1U) && (min_hits <= 10U);
        ok = ok && (iou_threshold >= 0.0f) && (iou_threshold <= 1.0f);
        if (zone_enabled)
        {
            ok = ok && (zone_x1 >= 0.0f) && (zone_x2 <= 1.0f) &&
                 (zone_x1 < zone_x2);
            ok = ok && (zone_y1 >= 0.0f) && (zone_y2 <= 1.0f) &&
                 (zone_y1 < zone_y2);
        }
        if (ok)
        {
            uint32_t i = 0U;
            while (i < TRACK_MAX_TRACKS)
            {
                tracker->tracks[i].active = false;
                tracker->tracks[i].id = 0U;
                tracker->tracks[i].hits = 0U;
                tracker->tracks[i].misses = 0U;
                tracker->tracks[i].confirmed = false;
                tracker->tracks[i].in_zone = false;
                i++;
            }
            tracker->next_id = 1U;
            tracker->min_hits = min_hits;
            tracker->max_misses = max_misses;
            tracker->iou_threshold = iou_threshold;
            tracker->zone_enabled = zone_enabled;
            tracker->zone_x1 = zone_x1;
            tracker->zone_y1 = zone_y1;
            tracker->zone_x2 = zone_x2;
            tracker->zone_y2 = zone_y2;
            tracker->event_count = 0U;
            status = DET_OK;
        }
        else
        {
            status = DET_ERR_RANGE;
        }
    }
    return status;
}

uint32_t tracker_active_count(const Tracker *tracker)
{
    uint32_t n = 0U;
    if (tracker != NULL)
    {
        uint32_t i = 0U;
        while (i < TRACK_MAX_TRACKS)
        {
            if (tracker->tracks[i].active && tracker->tracks[i].confirmed)
            {
                n++;
            }
            i++;
        }
    }
    return n;
}

void tracker_clear_events(Tracker *tracker)
{
    if (tracker != NULL)
    {
        tracker->event_count = 0U;
    }
}

DetStatus tracker_update(Tracker *tracker,
                         const DetBox *dets, uint32_t det_count,
                         bool detections_valid,
                         uint32_t frame_width, uint32_t frame_height,
                         uint32_t frame_no)
{
    DetStatus status = DET_ERR_ARG;
    if ((tracker != NULL) && (frame_width >= 1U) && (frame_height >= 1U) &&
        ((det_count == 0U) || (dets != NULL)))
    {
        status = DET_OK;
        tracker->event_count = 0U;

        bool det_used[DET_MAX_DETECTIONS];
        uint32_t d = 0U;
        uint32_t det_cap = det_count;
        if (det_cap > DET_MAX_DETECTIONS)
        {
            det_cap = DET_MAX_DETECTIONS;
        }
        while (d < DET_MAX_DETECTIONS)
        {
            det_used[d] = false;
            d++;
        }

        if (!detections_valid)
        {
            /* Coast: advance every active track by one frame of velocity. */
            uint32_t t = 0U;
            while (t < TRACK_MAX_TRACKS)
            {
                Track *track = &tracker->tracks[t];
                if (track->active)
                {
                    track->box.x1 += track->vel_x;
                    track->box.y1 += track->vel_y;
                    track->box.x2 += track->vel_x;
                    track->box.y2 += track->vel_y;
                    update_zone(tracker, track, frame_width, frame_height);
                }
                t++;
            }
        }
        else
        {
            /* Greedy matching: repeatedly take the best remaining
             * (track, detection) IoU pair above threshold. */
            bool track_used[TRACK_MAX_TRACKS];
            uint32_t ti = 0U;
            while (ti < TRACK_MAX_TRACKS)
            {
                track_used[ti] = false;
                ti++;
            }
            bool matching = true;
            while (matching)
            {
                float best_iou = tracker->iou_threshold;
                int32_t best_track = -1;
                int32_t best_det = -1;
                uint32_t t = 0U;
                while (t < TRACK_MAX_TRACKS)
                {
                    if (tracker->tracks[t].active && !track_used[t])
                    {
                        DetBox pred;
                        predicted_box(&tracker->tracks[t], frame_no, &pred);
                        uint32_t dd = 0U;
                        while (dd < det_cap)
                        {
                            if (!det_used[dd])
                            {
                                float iou = det_box_iou(&pred, &dets[dd]);
                                if ((best_track < 0) || (iou > best_iou))
                                {
                                    if (iou > tracker->iou_threshold)
                                    {
                                        best_iou = iou;
                                        best_track = (int32_t)t;
                                        best_det = (int32_t)dd;
                                    }
                                }
                            }
                            dd++;
                        }
                    }
                    t++;
                }
                if (best_track < 0)
                {
                    matching = false;
                }
                else
                {
                    Track *track = &tracker->tracks[(uint32_t)best_track];
                    const DetBox *det = &dets[(uint32_t)best_det];
                    uint32_t dt = 1U;
                    if (frame_no > track->last_seen_frame)
                    {
                        dt = frame_no - track->last_seen_frame;
                    }
                    float nvx = (box_center_x(det) - box_center_x(&track->box)) /
                                (float)dt;
                    float nvy = (box_center_y(det) - box_center_y(&track->box)) /
                                (float)dt;
                    /* EMA velocity, alpha = 1/2. First hit seeds it. */
                    if (track->hits >= 2U)
                    {
                        track->vel_x = (track->vel_x + nvx) * 0.5f;
                        track->vel_y = (track->vel_y + nvy) * 0.5f;
                    }
                    else
                    {
                        track->vel_x = nvx;
                        track->vel_y = nvy;
                    }
                    track->box = *det;
                    track->hits++;
                    track->misses = 0U;
                    track->last_seen_frame = frame_no;
                    if (!track->confirmed && (track->hits >= tracker->min_hits))
                    {
                        track->confirmed = true;
                        push_event(tracker, TRACK_EVT_NEW, track);
                    }
                    det_used[(uint32_t)best_det] = true;
                    track_used[(uint32_t)best_track] = true;
                    update_zone(tracker, track, frame_width, frame_height);
                }
            }

            /* Unmatched tracks accrue a miss; expire over-age tracks. */
            uint32_t t = 0U;
            while (t < TRACK_MAX_TRACKS)
            {
                Track *track = &tracker->tracks[t];
                if (track->active && !track_used[t])
                {
                    track->misses++;
                    if (track->misses > tracker->max_misses)
                    {
                        if (track->confirmed)
                        {
                            push_event(tracker, TRACK_EVT_LOST, track);
                        }
                        track->active = false;
                    }
                }
                t++;
            }

            /* Spawn tracks for unmatched detections, into free slots. */
            uint32_t dd = 0U;
            while (dd < det_cap)
            {
                if (!det_used[dd])
                {
                    uint32_t slot = 0U;
                    bool placed = false;
                    while ((slot < TRACK_MAX_TRACKS) && !placed)
                    {
                        Track *track = &tracker->tracks[slot];
                        if (!track->active)
                        {
                            track->active = true;
                            track->id = tracker->next_id;
                            tracker->next_id++;
                            if (tracker->next_id == 0U)
                            {
                                tracker->next_id = 1U; /* wrapped: skip 0 */
                            }
                            track->box = dets[dd];
                            track->vel_x = 0.0f;
                            track->vel_y = 0.0f;
                            track->hits = 1U;
                            track->misses = 0U;
                            track->born_frame = frame_no;
                            track->last_seen_frame = frame_no;
                            track->confirmed =
                                (tracker->min_hits <= 1U);
                            track->in_zone = false;
                            if (track->confirmed)
                            {
                                push_event(tracker, TRACK_EVT_NEW, track);
                            }
                            update_zone(tracker, track,
                                        frame_width, frame_height);
                            placed = true;
                        }
                        slot++;
                    }
                }
                dd++;
            }
        }
    }
    return status;
}
