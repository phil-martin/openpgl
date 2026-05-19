// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Header-only device-callable sampler for the OpenPGL wire format.
//
// Milestone-2 surface API:
//   - openpgl::device::SurfaceSamplingDistribution
//   - openpgl::device::VolumeSamplingDistribution
//
// Both expose the four CPU-side primitives Cycles' integrator currently
// calls through `openpgl::cpp::SurfaceSamplingDistribution`:
//
//     bool   Init(field_header, buffer, position);
//     void   ApplyCosineProduct(normal);              // surface only
//     bool   Sample(u, &out_wo);
//     float  SamplePDF(u, &out_wo);
//     float  PDF(wo) const;
//     float  IncomingRadiancePDF(wo) const;
//     bool   IsValid() const;
//
// PDF parity vs the live `openpgl::cpp` sampler is verified on CPU by
// `tests/device-query/`; the existing M0 round-trip in
// `tests/cpu-roundtrip/` still uses `SurfaceSamplingDistribution::PDF`.
//
// Header-only. C++14-compatible. NO STL, NO <iostream>, NO templates with
// default type parameters. The CUDA / OptiX / HIP / Metal builds include
// this header verbatim.

#ifndef OPENPGL_DEVICE_QUERY_H
#define OPENPGL_DEVICE_QUERY_H

#include "../device_format/pgl_device_format.h"
#include "pgl_device_attrs.h"
#include "pgl_device_query_kdtree.h"
#include "pgl_device_query_math.h"
#include "pgl_device_query_pavmm.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {

/* ---------------------------------------------------------------------- */
/* Internal: copy a mixture into local lobes and apply parallax shift.   */
/* ---------------------------------------------------------------------- */

/**
 * Resolve `leaf_idx` in the given section, copy its mixture into the
 * lobes array, apply the per-lobe parallax shift if enabled, and store a
 * copy of the original (pre-product) mixture in `li_lobes`. Returns true
 * iff the leaf is marked ready.
 */
OPENPGL_DEVICE_INLINE bool init_from_leaf(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    uint32_t leaf_idx,
    uint32_t num_leaves,
    uint32_t offset_leaf_meta,
    uint32_t offset_mixtures,
    vec3f pos,
    PavmmDistribution* dist)
{
    if (leaf_idx == 0xFFFFFFFFu) return false;
    if (leaf_idx >= num_leaves) return false;

    const pgl_device_leaf_meta* leafMeta =
        reinterpret_cast<const pgl_device_leaf_meta*>(
            buffer + offset_leaf_meta) + leaf_idx;
    if ((leafMeta->flags & PGL_DEVICE_LEAF_FLAG_READY) == 0u)
        return false;

    const uint32_t mixStride =
        uint32_t(sizeof(pgl_device_pavmm_mixture) +
                 hdr->max_components * sizeof(pgl_device_pavmm_lobe));
    const uint8_t* mixBase =
        buffer + offset_mixtures + leaf_idx * mixStride;
    const pgl_device_pavmm_mixture* mixHdr =
        reinterpret_cast<const pgl_device_pavmm_mixture*>(mixBase);
    const pgl_device_pavmm_lobe* srcLobes =
        reinterpret_cast<const pgl_device_pavmm_lobe*>(mixHdr + 1);

    const uint32_t cap = hdr->max_components;
    const uint32_t cnt = mixHdr->num_components < cap
                            ? mixHdr->num_components
                            : cap;
    dist->num_components    = cnt;
    dist->num_li_components = cnt;

    const bool useParallax =
        (hdr->flags & PGL_DEVICE_FORMAT_FLAG_PARALLAX_COMPENSATION) != 0u;
    const vec3f pivot = make_vec3f(leafMeta->pivot_position[0],
                                   leafMeta->pivot_position[1],
                                   leafMeta->pivot_position[2]);
    const vec3f shiftDirection = sub(pivot, pos);

    for (uint32_t k = 0; k < cnt; ++k) {
        pgl_device_pavmm_lobe lob = srcLobes[k];
        if (useParallax && lob.distance > 0.f) {
            const vec3f m = make_vec3f(lob.mean_direction[0],
                                       lob.mean_direction[1],
                                       lob.mean_direction[2]);
            const vec3f shifted = make_vec3f(
                m.x * lob.distance + shiftDirection.x,
                m.y * lob.distance + shiftDirection.y,
                m.z * lob.distance + shiftDirection.z);
            const float l = length(shifted);
            if (l > 0.f && isfinite(l)) {
                const float inv = 1.f / l;
                lob.mean_direction[0] = shifted.x * inv;
                lob.mean_direction[1] = shifted.y * inv;
                lob.mean_direction[2] = shifted.z * inv;
                lob.distance = l;
            }
        }
        dist->lobes[k]    = lob;
        dist->li_lobes[k] = lob;
    }
    dist->ready          = 1u;
    dist->cosine_applied = 0u;
    return true;
}

/* ---------------------------------------------------------------------- */
/* SurfaceSamplingDistribution                                            */
/* ---------------------------------------------------------------------- */

/**
 * Per-path scratch for one surface sampling-distribution instance.
 * Derived from `PavmmDistribution`; see pgl_device_query_pavmm.h for the
 * PDF / Sample / ApplyCosineProduct / IncomingRadiancePDF implementations.
 */
struct SurfaceSamplingDistribution : public PavmmDistribution
{
    /// Resolve the surface leaf for `pos`, copy its mixture into local
    /// scratch, and apply the parallax shift if the snapshot's header
    /// indicates parallax compensation is enabled.
    OPENPGL_DEVICE_INLINE bool Init(
        const pgl_device_field_header* hdr,
        const uint8_t* buffer,
        vec3f pos)
    {
        num_components    = 0u;
        num_li_components = 0u;
        ready             = 0u;
        cosine_applied    = 0u;
        const uint32_t leafIdx = lookup_surface_leaf(hdr, buffer, pos);
        return init_from_leaf(hdr, buffer, leafIdx,
                              hdr->num_surface_leaves,
                              hdr->offset_surface_leaf_meta,
                              hdr->offset_surface_mixtures,
                              pos, this);
    }
};

/* ---------------------------------------------------------------------- */
/* VolumeSamplingDistribution                                             */
/* ---------------------------------------------------------------------- */

/**
 * Per-path scratch for one volume sampling-distribution instance.
 *
 * OpenPGL's CPU implementation uses a plain VMM (no cosine product) for
 * volumes: ApplyCosineProduct is intentionally a no-op here so the GPU
 * matches the CPU contract. Callers may still invoke it without harm.
 */
struct VolumeSamplingDistribution : public PavmmDistribution
{
    /// Resolve the volume leaf for `pos`, copy its mixture into local
    /// scratch, and apply the parallax shift if the snapshot's header
    /// indicates parallax compensation is enabled.
    OPENPGL_DEVICE_INLINE bool Init(
        const pgl_device_field_header* hdr,
        const uint8_t* buffer,
        vec3f pos)
    {
        num_components    = 0u;
        num_li_components = 0u;
        ready             = 0u;
        cosine_applied    = 0u;
        const uint32_t leafIdx = lookup_volume_leaf(hdr, buffer, pos);
        return init_from_leaf(hdr, buffer, leafIdx,
                              hdr->num_volume_leaves,
                              hdr->offset_volume_leaf_meta,
                              hdr->offset_volume_mixtures,
                              pos, this);
    }
};

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_H */
