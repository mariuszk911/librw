#ifndef RW_MINI_STATS_H
#define RW_MINI_STATS_H

/*
 * Per-frame MINI render-stats aggregation (see rwminihost.h for the public
 * RwMiniStats snapshot and the pull query).
 *
 * The backend keeps one MiniStatsAccum: the render passes add to `cur` while
 * collection is on (rwminiStatsEnable), and showRaster publishes `cur` into
 * `last` at the frame boundary and clears the per-frame fields. The static caps
 * live in RwMiniStats and are never cleared, so a snapshot is valid even while
 * collection is off.
 *
 * Depends only on the neutral host-seam header, so the exact reset/publish
 * arithmetic runs unchanged in the host test (tests/amigaos/rwministats_test.cpp)
 * like miniarray.h/minilight.h.
 */

#include "rwminihost.h"

typedef struct MiniStatsAccum {
    RwMiniStats cur;	/* accumulating this frame */
    RwMiniStats last;	/* published at the last frame boundary */
} MiniStatsAccum;

/* Zero the per-frame fields, preserving the static caps. */
static inline void
miniStatsClearFrame(RwMiniStats *s)
{
    s->drawUs = 0;
    s->skinUs = 0;
    s->im2dUs = 0;
    s->im3dUs = 0;
    s->meshes = 0;
    s->skinMeshes = 0;
    s->drawCalls = 0;
    s->texBinds = 0;
    s->stateChanges = 0;
    s->chunks = 0;
    s->verts = 0;
}

/* Publish the in-flight frame: copy `cur` into `last`, then clear cur's
 * per-frame fields. `last` is stable until the next publish. */
static inline void
miniStatsPublish(MiniStatsAccum *a)
{
    a->last = a->cur;
    miniStatsClearFrame(&a->cur);
}

/* Drop both frames' per-frame data (disable / restart); caps are preserved. */
static inline void
miniStatsClearAll(MiniStatsAccum *a)
{
    miniStatsClearFrame(&a->cur);
    miniStatsClearFrame(&a->last);
}

#endif /* RW_MINI_STATS_H */
