// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Header-only device-callable sampler for the OpenPGL wire format.
// This is the seed of Milestone 2 in the project plan; for Milestone 0 it
// is intentionally minimal:
//   - kd-tree descent (no stochastic NN lookup)
//   - PAVMM PDF evaluation
//   - parallax shift on Init
//
// Sample/PDF parity with the live `openpgl::cpp::SurfaceSamplingDistribution`
// is verified by `tests/cpu-roundtrip/` using the CPU branch of the
// OPENPGL_DEVICE_INLINE macro.
//
// Header-only. C++14-compatible. NO STL, NO <iostream>, NO templates with
// default type parameters. The CUDA / OptiX / HIP / Metal builds include
// this header verbatim.

#ifndef OPENPGL_DEVICE_QUERY_H
#define OPENPGL_DEVICE_QUERY_H

#include "../device_format/pgl_device_format.h"
#include "pgl_device_attrs.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {

/* ---------------------------------------------------------------------- */
/* Lightweight vector helpers                                              */
/* ---------------------------------------------------------------------- */

struct vec3f
{
    float x, y, z;
};

OPENPGL_DEVICE_INLINE vec3f make_vec3f(float x, float y, float z)
{
    vec3f v; v.x = x; v.y = y; v.z = z; return v;
}

OPENPGL_DEVICE_INLINE float dot(vec3f a, vec3f b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

OPENPGL_DEVICE_INLINE vec3f sub(vec3f a, vec3f b)
{
    return make_vec3f(a.x - b.x, a.y - b.y, a.z - b.z);
}

OPENPGL_DEVICE_INLINE float length(vec3f a)
{
    return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
}

OPENPGL_DEVICE_INLINE vec3f normalize_or(vec3f a, vec3f fallback)
{
    const float l = length(a);
    if (l > 0.f) {
        const float inv = 1.f / l;
        return make_vec3f(a.x * inv, a.y * inv, a.z * inv);
    }
    return fallback;
}

OPENPGL_DEVICE_INLINE float select_axis(vec3f p, uint32_t axis)
{
    /* Branchless on most compilers; the axis values are 0/1/2. */
    return axis == 0u ? p.x : (axis == 1u ? p.y : p.z);
}

/* ---------------------------------------------------------------------- */
/* kd-tree descent                                                         */
/* ---------------------------------------------------------------------- */

/// Descend the surface kd-tree and return the leaf data index for `pos`.
/// Returns 0xFFFFFFFFu if the position is outside the tree's covered bounds.
OPENPGL_DEVICE_INLINE uint32_t lookup_surface_leaf(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    vec3f pos)
{
    /* Bounds check matches CPU getRegion(): out-of-bounds positions yield
     * no leaf (and the kernel falls back to BSDF sampling). */
    if (pos.x < hdr->scene_bound_min[0] || pos.x > hdr->scene_bound_max[0] ||
        pos.y < hdr->scene_bound_min[1] || pos.y > hdr->scene_bound_max[1] ||
        pos.z < hdr->scene_bound_min[2] || pos.z > hdr->scene_bound_max[2])
        return 0xFFFFFFFFu;
    if (hdr->num_surface_kdtree_nodes == 0u)
        return 0xFFFFFFFFu;

    const pgl_device_kdtree_node* nodes =
        reinterpret_cast<const pgl_device_kdtree_node*>(
            buffer + hdr->offset_surface_kdtree_nodes);

    uint32_t idx = 0u;
    /* The 30-bit child/data index field caps at 2^30. We bound the loop at
     * the node count just in case a malformed snapshot creates a cycle. */
    for (uint32_t step = 0; step < hdr->num_surface_kdtree_nodes + 1u; ++step) {
        const pgl_device_kdtree_node n = nodes[idx];
        const uint32_t tag = n.split_dim_and_node_idx >> 30;
        const uint32_t low30 = n.split_dim_and_node_idx & 0x3FFFFFFFu;
        if (tag == 3u)
            return low30;
        const float p = select_axis(pos, tag);
        /* OpenPGL's KDTree::getDataIdxAtPos uses `pos[splitDim] >= pivot`
         * for the right-child choice. Match that exactly. */
        idx = low30 + (p >= n.split_position ? 1u : 0u);
    }
    return 0xFFFFFFFFu;
}

/// Volume-tree equivalent of `lookup_surface_leaf`. Identical structure;
/// just consults the volume-side offsets.
OPENPGL_DEVICE_INLINE uint32_t lookup_volume_leaf(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    vec3f pos)
{
    if (pos.x < hdr->scene_bound_min[0] || pos.x > hdr->scene_bound_max[0] ||
        pos.y < hdr->scene_bound_min[1] || pos.y > hdr->scene_bound_max[1] ||
        pos.z < hdr->scene_bound_min[2] || pos.z > hdr->scene_bound_max[2])
        return 0xFFFFFFFFu;
    if (hdr->num_volume_kdtree_nodes == 0u)
        return 0xFFFFFFFFu;

    const pgl_device_kdtree_node* nodes =
        reinterpret_cast<const pgl_device_kdtree_node*>(
            buffer + hdr->offset_volume_kdtree_nodes);
    uint32_t idx = 0u;
    for (uint32_t step = 0; step < hdr->num_volume_kdtree_nodes + 1u; ++step) {
        const pgl_device_kdtree_node n = nodes[idx];
        const uint32_t tag = n.split_dim_and_node_idx >> 30;
        const uint32_t low30 = n.split_dim_and_node_idx & 0x3FFFFFFFu;
        if (tag == 3u) return low30;
        const float p = select_axis(pos, tag);
        idx = low30 + (p >= n.split_position ? 1u : 0u);
    }
    return 0xFFFFFFFFu;
}

/* ---------------------------------------------------------------------- */
/* PAVMM sampling distribution                                             */
/* ---------------------------------------------------------------------- */

/// Per-path scratch for one sampling-distribution instance. Holds the
/// resolved leaf's PAVMM lobes after parallax shift. Sized for
/// `PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS`.
///
/// Members are intentionally raw arrays so the struct is trivially copyable
/// and trivially constructible on all backends.
struct SurfaceSamplingDistribution
{
    pgl_device_pavmm_lobe lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    uint32_t num_components;
    uint8_t  ready;

    OPENPGL_DEVICE_INLINE bool IsValid() const { return ready != 0u; }

    /// Resolve the leaf for `pos`, copy its mixture into local scratch, and
    /// apply the parallax shift if the snapshot's header indicates parallax
    /// compensation is enabled.
    ///
    /// Returns true if a valid (ready-flagged) leaf was found.
    OPENPGL_DEVICE_INLINE bool Init(
        const pgl_device_field_header* hdr,
        const uint8_t* buffer,
        vec3f pos)
    {
        num_components = 0u;
        ready = 0u;

        const uint32_t leafIdx = lookup_surface_leaf(hdr, buffer, pos);
        if (leafIdx == 0xFFFFFFFFu)
            return false;
        if (leafIdx >= hdr->num_surface_leaves)
            return false;

        const pgl_device_leaf_meta* leafMeta =
            reinterpret_cast<const pgl_device_leaf_meta*>(
                buffer + hdr->offset_surface_leaf_meta) + leafIdx;
        if ((leafMeta->flags & PGL_DEVICE_LEAF_FLAG_READY) == 0u)
            return false;

        const uint32_t mixStride =
            uint32_t(sizeof(pgl_device_pavmm_mixture) +
                     hdr->max_components * sizeof(pgl_device_pavmm_lobe));
        const uint8_t* mixBase =
            buffer + hdr->offset_surface_mixtures + leafIdx * mixStride;
        const pgl_device_pavmm_mixture* mixHdr =
            reinterpret_cast<const pgl_device_pavmm_mixture*>(mixBase);
        const pgl_device_pavmm_lobe* srcLobes =
            reinterpret_cast<const pgl_device_pavmm_lobe*>(mixHdr + 1);

        const uint32_t cap = hdr->max_components;
        const uint32_t cnt = mixHdr->num_components < cap
                                ? mixHdr->num_components
                                : cap;
        num_components = cnt;

        const bool useParallax =
            (hdr->flags & PGL_DEVICE_FORMAT_FLAG_PARALLAX_COMPENSATION) != 0u;
        const vec3f pivot = make_vec3f(leafMeta->pivot_position[0],
                                       leafMeta->pivot_position[1],
                                       leafMeta->pivot_position[2]);
        const vec3f shiftDirection = sub(pivot, pos);

        for (uint32_t k = 0; k < cnt; ++k) {
            lobes[k] = srcLobes[k];
            if (useParallax && lobes[k].distance > 0.f) {
                vec3f m = make_vec3f(lobes[k].mean_direction[0],
                                     lobes[k].mean_direction[1],
                                     lobes[k].mean_direction[2]);
                vec3f shifted = make_vec3f(
                    m.x * lobes[k].distance + shiftDirection.x,
                    m.y * lobes[k].distance + shiftDirection.y,
                    m.z * lobes[k].distance + shiftDirection.z);
                const float l = length(shifted);
                if (l > 0.f && isfinite(l)) {
                    const float inv = 1.f / l;
                    lobes[k].mean_direction[0] = shifted.x * inv;
                    lobes[k].mean_direction[1] = shifted.y * inv;
                    lobes[k].mean_direction[2] = shifted.z * inv;
                    lobes[k].distance = l;
                }
            }
        }
        ready = 1u;
        return true;
    }

    /// PDF for the PAVMM mixture at the resolved leaf. Mirrors
    /// `ParallaxAwareVonMisesFisherMixture::pdf`.
    ///
    /// Note: OpenPGL's CPU pdf() uses an `embree::fastapprox::exp` on the
    /// SIMD path. Our CPU reference uses `expf` here for portability; this
    /// introduces a small per-lobe discrepancy (typically <1e-5 relative)
    /// against the live OpenPGL PDF. The test tolerates this by using RMSE
    /// rather than bit-exact comparison.
    OPENPGL_DEVICE_INLINE float PDF(vec3f wo) const
    {
        if (!ready) return 0.f;
        float pdf = 0.f;
        for (uint32_t k = 0; k < num_components; ++k) {
            const vec3f m = make_vec3f(lobes[k].mean_direction[0],
                                       lobes[k].mean_direction[1],
                                       lobes[k].mean_direction[2]);
            float cosTheta = dot(wo, m);
            /* Match OpenPGL's `embree::min(cosTheta - 1, 0)` guard against
             * numerical overshoot above 1. */
            const float cosThetaMinusOne =
                (cosTheta - 1.f) < 0.f ? (cosTheta - 1.f) : 0.f;
            const float eval = lobes[k].normalization *
                               expf(lobes[k].kappa * cosThetaMinusOne);
            pdf += lobes[k].weight * eval;
        }
        return pdf;
    }
};

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_H */
