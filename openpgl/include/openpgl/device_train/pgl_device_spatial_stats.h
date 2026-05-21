// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Device-callable spatial statistics helpers for the kd-tree trainer.
//
// Ports `openpgl::SampleStatistics` (data/SampleStatistics.h) to a
// header-only NVRTC-friendly form. The CPU struct stores per-leaf:
//   mean              — running mean of sample positions
//   sample_variance   — sum-of-squared-deviations (NOT divided by N)
//   bounds            — AABB of the sample positions
//   num_samples       — cumulative sample count (float, for the decay
//                       math to keep precision)
//
// On device, the same data lives in `pgl_device_spatial_stats` (wire
// format) and is loaded into an in-memory `SpatialStats` mirror by
// `spatial_stats_load`. The trainer's decide-to-split pass merges
// per-iter stats into the per-leaf running stats, decides whether to
// split, and applies the post-split decay to both sides.
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_TRAIN_SPATIAL_STATS_H
#define OPENPGL_DEVICE_TRAIN_SPATIAL_STATS_H

#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "../device_query/pgl_device_query_math.h"
#include "pgl_device_train_snapshot.h"
#include "pgl_device_tree_mutate.h"  /* SplitRequest, kdnode tag enum */

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/**
 * In-memory mirror of `pgl_device_spatial_stats`. Same field layout
 * but as a plain C++ struct for in-kernel use. The wire-format struct
 * is the persistence layer; this is the working set.
 */
struct SpatialStats
{
    float mean[3];
    float sample_variance[3];   /* sum-of-squared-deviations × 1 (matches CPU sampleVariance) */
    float bounds_min[3];
    float bounds_max[3];
    float num_samples;
};

OPENPGL_DEVICE_INLINE void spatial_stats_clear(SpatialStats* s)
{
    s->mean[0] = 0.f; s->mean[1] = 0.f; s->mean[2] = 0.f;
    s->sample_variance[0] = 0.f; s->sample_variance[1] = 0.f; s->sample_variance[2] = 0.f;
    /* Match CPU: empty bounds = inverted (+inf, -inf) so extend() works. */
    s->bounds_min[0] = s->bounds_min[1] = s->bounds_min[2] = 3.402823466e+38f;  /* FLT_MAX */
    s->bounds_max[0] = s->bounds_max[1] = s->bounds_max[2] = -3.402823466e+38f;
    s->num_samples = 0.f;
}

OPENPGL_DEVICE_INLINE void spatial_stats_load(const pgl_device_field_header* /*hdr*/,
                                              const uint8_t* buffer,
                                              uint32_t section_offset,
                                              uint32_t leaf_idx,
                                              SpatialStats* s)
{
    const pgl_device_spatial_stats* src =
        snapshot_spatial_stats_at(buffer, section_offset, leaf_idx);
    s->mean[0] = src->mean[0]; s->mean[1] = src->mean[1]; s->mean[2] = src->mean[2];
    s->sample_variance[0] = src->sample_variance[0];
    s->sample_variance[1] = src->sample_variance[1];
    s->sample_variance[2] = src->sample_variance[2];
    s->bounds_min[0] = src->bounds_min[0];
    s->bounds_min[1] = src->bounds_min[1];
    s->bounds_min[2] = src->bounds_min[2];
    s->bounds_max[0] = src->bounds_max[0];
    s->bounds_max[1] = src->bounds_max[1];
    s->bounds_max[2] = src->bounds_max[2];
    s->num_samples = src->num_samples;
}

OPENPGL_DEVICE_INLINE void spatial_stats_store(const pgl_device_field_header* /*hdr*/,
                                               uint8_t* buffer,
                                               uint32_t section_offset,
                                               uint32_t leaf_idx,
                                               const SpatialStats* s)
{
    pgl_device_spatial_stats* dst =
        snapshot_spatial_stats_at(buffer, section_offset, leaf_idx);
    dst->mean[0] = s->mean[0]; dst->mean[1] = s->mean[1]; dst->mean[2] = s->mean[2];
    dst->sample_variance[0] = s->sample_variance[0];
    dst->sample_variance[1] = s->sample_variance[1];
    dst->sample_variance[2] = s->sample_variance[2];
    dst->bounds_min[0] = s->bounds_min[0];
    dst->bounds_min[1] = s->bounds_min[1];
    dst->bounds_min[2] = s->bounds_min[2];
    dst->bounds_max[0] = s->bounds_max[0];
    dst->bounds_max[1] = s->bounds_max[1];
    dst->bounds_max[2] = s->bounds_max[2];
    dst->num_samples = s->num_samples;
    dst->pad[0] = dst->pad[1] = dst->pad[2] = 0u;
}

/**
 * Online addition of one sample position into a `SpatialStats`.
 * Mirrors CPU `SampleStatistics::addSample`:
 *
 *   numSamples += 1
 *   incWeight  = 1 / numSamples
 *   oldMean    = mean
 *   mean       += (sample - oldMean) * incWeight
 *   sampleVariance += (sample - oldMean) * (sample - mean)
 *   bounds.extend(sample)
 */
OPENPGL_DEVICE_INLINE void spatial_stats_add_sample(SpatialStats* s, vec3f sample)
{
    s->num_samples += 1.f;
    const float inv = 1.f / s->num_samples;
    const float old_mx = s->mean[0];
    const float old_my = s->mean[1];
    const float old_mz = s->mean[2];
    s->mean[0] = old_mx + (sample.x - old_mx) * inv;
    s->mean[1] = old_my + (sample.y - old_my) * inv;
    s->mean[2] = old_mz + (sample.z - old_mz) * inv;
    s->sample_variance[0] += (sample.x - old_mx) * (sample.x - s->mean[0]);
    s->sample_variance[1] += (sample.y - old_my) * (sample.y - s->mean[1]);
    s->sample_variance[2] += (sample.z - old_mz) * (sample.z - s->mean[2]);
    if (sample.x < s->bounds_min[0]) s->bounds_min[0] = sample.x;
    if (sample.y < s->bounds_min[1]) s->bounds_min[1] = sample.y;
    if (sample.z < s->bounds_min[2]) s->bounds_min[2] = sample.z;
    if (sample.x > s->bounds_max[0]) s->bounds_max[0] = sample.x;
    if (sample.y > s->bounds_max[1]) s->bounds_max[1] = sample.y;
    if (sample.z > s->bounds_max[2]) s->bounds_max[2] = sample.z;
}

/**
 * Decay all accumulators by `alpha`. Matches CPU
 * `SampleStatistics::decay(alpha)`. Bounds and mean are untouched.
 */
OPENPGL_DEVICE_INLINE void spatial_stats_decay(SpatialStats* s, float alpha)
{
    s->num_samples *= alpha;
    s->sample_variance[0] *= alpha;
    s->sample_variance[1] *= alpha;
    s->sample_variance[2] *= alpha;
}

/**
 * Merge two SpatialStats using the parallel-variance combine formula.
 * Mirrors CPU `SampleStatistics::merge`:
 *
 *   newMean = (meanA * nA + meanB * nB) / (nA + nB)
 *   newVar  = (varA + nA * meanA*meanA + varB + nB * meanB*meanB)
 *             - (nA + nB) * newMean * newMean
 *
 * The bounds are union'd; the merged numSamples is the sum.
 */
OPENPGL_DEVICE_INLINE void spatial_stats_merge(SpatialStats* a, const SpatialStats* b)
{
    const float na = a->num_samples;
    const float nb = b->num_samples;
    const float n  = na + nb;
    if (n <= 0.f) {
        return;
    }
    const float amx = a->mean[0], amy = a->mean[1], amz = a->mean[2];
    const float bmx = b->mean[0], bmy = b->mean[1], bmz = b->mean[2];

    const float nmx = (amx * na + bmx * nb) / n;
    const float nmy = (amy * na + bmy * nb) / n;
    const float nmz = (amz * na + bmz * nb) / n;

    a->sample_variance[0] = (a->sample_variance[0] + na * amx * amx +
                             b->sample_variance[0] + nb * bmx * bmx) - n * nmx * nmx;
    a->sample_variance[1] = (a->sample_variance[1] + na * amy * amy +
                             b->sample_variance[1] + nb * bmy * bmy) - n * nmy * nmy;
    a->sample_variance[2] = (a->sample_variance[2] + na * amz * amz +
                             b->sample_variance[2] + nb * bmz * bmz) - n * nmz * nmz;

    a->mean[0] = nmx; a->mean[1] = nmy; a->mean[2] = nmz;
    a->num_samples = n;

    if (b->bounds_min[0] < a->bounds_min[0]) a->bounds_min[0] = b->bounds_min[0];
    if (b->bounds_min[1] < a->bounds_min[1]) a->bounds_min[1] = b->bounds_min[1];
    if (b->bounds_min[2] < a->bounds_min[2]) a->bounds_min[2] = b->bounds_min[2];
    if (b->bounds_max[0] > a->bounds_max[0]) a->bounds_max[0] = b->bounds_max[0];
    if (b->bounds_max[1] > a->bounds_max[1]) a->bounds_max[1] = b->bounds_max[1];
    if (b->bounds_max[2] > a->bounds_max[2]) a->bounds_max[2] = b->bounds_max[2];
}

/**
 * Per-side update of a leaf's spatial stats after the leaf has been
 * split along `axis` at `split_pos`. Mirrors CPU
 * `SampleStatistics::split` exactly:
 *
 *   - Halves the variance along `axis` (var -= var/4).
 *   - Shifts mean[axis] by ±stddev/2 (toward the new side's center).
 *   - Clamps mean[axis] to the side's bounds.
 *   - Tightens bounds[axis] to the split.
 *   - Decays all accumulators by `decay_alpha` (typically 0.25 to
 *     match CPU's `decayOnSpatialSplit`).
 *
 * `is_upper_side` selects which side this leaf becomes after the
 * split: true → upper (keeps bounds [splitPos, prev_upper]); false
 * → lower (keeps bounds [prev_lower, splitPos]). The CPU code names
 * these `splitLower=true/false` in a confusing way ("splitLower"
 * actually means "this side is the LOWER half being kept" which is
 * the upper side of the split, see SampleStatistics::split:79-87).
 * We use the unambiguous `is_upper_side` naming here.
 */
OPENPGL_DEVICE_INLINE void spatial_stats_split_apply(SpatialStats* s,
                                                     uint8_t axis,
                                                     float split_pos,
                                                     float decay_alpha,
                                                     bool is_upper_side)
{
    if (s->num_samples <= 0.f) return;

    const float n = s->num_samples;
    float var = s->sample_variance[axis] / n;
    if (var < 0.f) var = 0.f;
    const float stddev = sqrtf(var);

    const float new_var = var - var * 0.25f;
    s->sample_variance[axis] = new_var * n;

    if (is_upper_side) {
        if (split_pos > s->bounds_min[axis]) s->bounds_min[axis] = split_pos;
        float shifted = s->mean[axis] + stddev * 0.5f;
        if (shifted > s->bounds_max[axis]) shifted = s->bounds_max[axis];
        s->mean[axis] = shifted;
    }
    else {
        if (split_pos < s->bounds_max[axis]) s->bounds_max[axis] = split_pos;
        float shifted = s->mean[axis] - stddev * 0.5f;
        if (shifted < s->bounds_min[axis]) shifted = s->bounds_min[axis];
        s->mean[axis] = shifted;
    }

    spatial_stats_decay(s, decay_alpha);
}

/* ---------------------------------------------------------------------- */
/* Decide-to-split                                                        */
/* ---------------------------------------------------------------------- */

/**
 * Per-leaf decide-to-split. Mirrors the CPU logic in
 * `KDTreePartitionBuilder::updateTreeNode:248-291`:
 *
 *   if (leaf.numSamples + new.numSamples > max_samples && depth < max_depth)
 *   then split:
 *     merged_stats = leaf.stats merged with new.stats
 *     axis = argmax of merged_stats variance (per-axis variance =
 *            sample_variance / num_samples)
 *     pos  = merged_stats.mean[axis]
 *
 * Returns `true` and populates `*out_req` if the leaf should split;
 * `false` otherwise. The caller hands the populated request to
 * `split_surface_leaf` / `split_volume_leaf`.
 *
 * The merge happens INSIDE this helper so the caller doesn't have to
 * materialise the merged-stats themselves. After the split fires,
 * the caller is responsible for:
 *   1. Calling the tree-mutate primitive.
 *   2. Updating BOTH sides' persisted spatial stats: copy
 *      merged_stats to both leaves, then call
 *      `spatial_stats_split_apply` on each side with
 *      is_upper_side=false / true respectively.
 *
 * Note: `leaf_kd_idx` and `leaf_data_idx` are not the same number
 * once the tree has been mutated. The caller knows the mapping
 * (they descended the tree to find this leaf). We accept both as
 * `req->parent_kd_idx` and `req->leaf_idx` respectively.
 */
struct SplitDecision
{
    bool should_split;
    SpatialStats merged_stats;  /* Always populated — useful even when not splitting */
};

OPENPGL_DEVICE_INLINE SplitDecision decide_to_split(const SpatialStats* leaf_stats,
                                                    const SpatialStats* new_stats,
                                                    uint32_t max_samples_per_leaf,
                                                    uint32_t current_depth,
                                                    uint32_t max_depth)
{
    SplitDecision d;
    d.merged_stats = *leaf_stats;
    spatial_stats_merge(&d.merged_stats, new_stats);

    if (current_depth >= max_depth) {
        d.should_split = false;
        return d;
    }
    if (d.merged_stats.num_samples <= (float)max_samples_per_leaf) {
        d.should_split = false;
        return d;
    }
    d.should_split = true;
    return d;
}

/**
 * Pick (axis, position) for a split based on merged spatial stats.
 * Axis = argmax of per-axis variance (sample_variance / num_samples).
 * Position = mean along that axis.
 * Mirrors `KDTreePartitionBuilder::getSplitDimensionAndPosition` —
 * including its quirky max-finding nested-ternary trick:
 *
 *   axis = v[v[1] > v[0]] > v[2] ? (v[1] > v[0] ? 1 : 0) : 2
 *
 * which evaluates to:
 *   if v[1] > v[0] then candidate=1 else candidate=0
 *   axis = max(candidate, 2 along the value dimension)
 */
OPENPGL_DEVICE_INLINE void pick_split_axis_pos(const SpatialStats* merged,
                                               uint8_t* out_axis,
                                               float* out_pos)
{
    const float n = merged->num_samples > 0.f ? merged->num_samples : 1.f;
    const float vx = merged->sample_variance[0] / n;
    const float vy = merged->sample_variance[1] / n;
    const float vz = merged->sample_variance[2] / n;

    uint8_t cand_axis = vy > vx ? 1u : 0u;
    const float cand_v = (cand_axis == 1u) ? vy : vx;
    *out_axis = (cand_v > vz) ? cand_axis : 2u;
    *out_pos = merged->mean[*out_axis];
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_SPATIAL_STATS_H */
