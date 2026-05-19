// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Header-only device-callable sampler for the OpenPGL wire format.
//
// Public Milestone-2 surface API:
//
//   openpgl::device::SurfaceSamplingDistribution
//     bool   Init(field_header, buffer, position);
//     void   ApplyCosineProduct(normal);
//     bool   Sample(u, &out_wo);
//     float  SamplePDF(u, &out_wo);
//     float  PDF(wo) const;
//     float  IncomingRadiancePDF(wo) const;
//     bool   IsValid() const;
//
//   openpgl::device::VolumeSamplingDistribution
//     bool   Init(field_header, buffer, position);
//     void   ApplySingleLobeHenyeyGreensteinProduct(direction, g);
//     bool   Sample(u, &out_wo);
//     float  SamplePDF(u, &out_wo);
//     float  PDF(wo) const;
//     float  IncomingRadiancePDF(wo) const;
//     bool   IsValid() const;
//
// PDF / Sample parity vs the live `openpgl::cpp` samplers is verified
// on CPU by `tests/device-query/` for both surface and volume.
//
// Header-only. C++14-compatible. NO STL, NO <iostream>, NO templates
// with default type parameters. The CUDA / OptiX / HIP / Metal builds
// include this header verbatim.

#ifndef OPENPGL_DEVICE_QUERY_H
#define OPENPGL_DEVICE_QUERY_H

#include "../device_format/pgl_device_format.h"
#include "pgl_device_attrs.h"
#include "pgl_device_query_hg_table.h"
#include "pgl_device_query_kdtree.h"
#include "pgl_device_query_math.h"
#include "pgl_device_query_pavmm.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {

/* ---------------------------------------------------------------------- */
/* Internal: load + parallax-shift a leaf mixture                          */
/* ---------------------------------------------------------------------- */

/**
 * Resolve `leaf_idx` in the given section, copy its mixture into the
 * supplied PavmmMixture, and apply the per-lobe parallax shift if
 * enabled. Returns true iff the leaf is marked ready.
 */
OPENPGL_DEVICE_INLINE bool load_leaf_mixture(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    uint32_t leaf_idx,
    uint32_t num_leaves,
    uint32_t offset_leaf_meta,
    uint32_t offset_mixtures,
    vec3f pos,
    PavmmMixture* out)
{
    if (leaf_idx == 0xFFFFFFFFu) return false;
    if (leaf_idx >= num_leaves)  return false;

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
    out->num_components = cnt;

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
        out->lobes[k] = lob;
    }
    return true;
}

/* ---------------------------------------------------------------------- */
/* SurfaceSamplingDistribution                                            */
/* ---------------------------------------------------------------------- */

/**
 * Per-path scratch for one surface sampling-distribution instance.
 * Holds the active mixture (post-cosine-product when applied) plus a
 * copy of the pre-product Li mixture used by IncomingRadiancePDF.
 *
 * Size: 2 × (32 × 40 + 4) + 4 = 2568 bytes.
 */
struct SurfaceSamplingDistribution
{
    PavmmMixture active;
    PavmmMixture li;
    uint8_t      ready;
    uint8_t      cosine_applied;
    uint8_t      pad[2];

    OPENPGL_DEVICE_INLINE bool IsValid() const { return ready != 0u; }

    OPENPGL_DEVICE_INLINE bool Init(
        const pgl_device_field_header* hdr,
        const uint8_t* buffer,
        vec3f pos)
    {
        active.num_components = 0u;
        li.num_components     = 0u;
        ready                 = 0u;
        cosine_applied        = 0u;

        const uint32_t leafIdx = lookup_surface_leaf(hdr, buffer, pos);
        if (!load_leaf_mixture(hdr, buffer, leafIdx,
                               hdr->num_surface_leaves,
                               hdr->offset_surface_leaf_meta,
                               hdr->offset_surface_mixtures,
                               pos, &li))
            return false;

        active = li;
        ready  = 1u;
        return true;
    }

    OPENPGL_DEVICE_INLINE float PDF(vec3f wo) const
    {
        return ready ? pavmm_pdf(active, wo) : 0.f;
    }

    OPENPGL_DEVICE_INLINE float IncomingRadiancePDF(vec3f wo) const
    {
        return ready ? pavmm_pdf(li, wo) : 0.f;
    }

    OPENPGL_DEVICE_INLINE bool Sample(vec2f u, vec3f* out_wo) const
    {
        if (!ready) { *out_wo = make_vec3f(0.f, 0.f, 1.f); return false; }
        return pavmm_sample(active, u, out_wo);
    }

    OPENPGL_DEVICE_INLINE float SamplePDF(vec2f u, vec3f* out_wo) const
    {
        if (!Sample(u, out_wo)) return 0.f;
        return PDF(*out_wo);
    }

    /**
     * Multiply the active mixture by a clamped cosine lobe along
     * `normal`. Mirrors `VMMSurfaceSamplingDistribution::applyCosineProduct`
     * which calls `m_distributions[0].product(1.0f, normal, 2.18853f,
     * 2.18853f/(2.0f*M_PI*(1.0f-exp(-2.0f*2.18853f))))`.
     */
    OPENPGL_DEVICE_INLINE void ApplyCosineProduct(vec3f normal)
    {
        if (!ready) return;
        const float cosKappa = 2.18853f;
        const float cosE2K   = expf(-2.f * cosKappa);
        const float cosNorm  = cosKappa / (PGL_DEVICE_TWO_PI * (1.f - cosE2K));
        pavmm_product_in_place(&active,
                               /*weight=*/1.f, normal, cosKappa, cosNorm);
        cosine_applied = 1u;
    }
};

/* ---------------------------------------------------------------------- */
/* VolumeSamplingDistribution                                             */
/* ---------------------------------------------------------------------- */

/**
 * Per-path scratch for one volume sampling-distribution instance.
 * Holds up to PGL_DEVICE_HG_NUM_COMP active sub-mixtures (one per
 * Henyey-Greenstein representation lobe), their mixture weights, and
 * the pre-product Li mixture. After Init, num_sub_distributions=1 and
 * sub[0] is a copy of `li`.
 *
 * Size:
 *   PGL_DEVICE_HG_NUM_COMP × (32 × 40 + 4)   = 4 × 1284 = 5136
 *   + (32 × 40 + 4)                         = 1284
 *   + 4 × float                              = 16
 *   + 4 (num_sub) + 4 (bookkeeping)          = 8
 *   = 6444 bytes per VolumeSamplingDistribution.
 *
 * Coupled with SurfaceSamplingDistribution (~2.5 KB) the per-path
 * total is ~9 KB, dominated by the volume slot. The plan's pitfall
 * item 8 budgeted ~2 KB per distribution; volume blew through that
 * because OpenPGL's HG product expands into K=4 sub-mixtures rather
 * than collapsing into one. Worth tracking — OptiX stack will need a
 * bump.
 */
struct VolumeSamplingDistribution
{
    PavmmMixture sub[PGL_DEVICE_HG_NUM_COMP];
    float        sub_weights[PGL_DEVICE_HG_NUM_COMP];
    PavmmMixture li;
    uint32_t     num_sub_distributions;
    uint8_t      ready;
    uint8_t      hg_applied;
    uint8_t      pad[2];

    OPENPGL_DEVICE_INLINE bool IsValid() const { return ready != 0u; }

    OPENPGL_DEVICE_INLINE bool Init(
        const pgl_device_field_header* hdr,
        const uint8_t* buffer,
        vec3f pos)
    {
        for (int i = 0; i < PGL_DEVICE_HG_NUM_COMP; ++i) {
            sub[i].num_components = 0u;
            sub_weights[i]        = 0.f;
        }
        li.num_components     = 0u;
        num_sub_distributions = 0u;
        ready                 = 0u;
        hg_applied            = 0u;

        const uint32_t leafIdx = lookup_volume_leaf(hdr, buffer, pos);
        if (!load_leaf_mixture(hdr, buffer, leafIdx,
                               hdr->num_volume_leaves,
                               hdr->offset_volume_leaf_meta,
                               hdr->offset_volume_mixtures,
                               pos, &li))
            return false;

        sub[0]                = li;
        sub_weights[0]        = 1.f;
        num_sub_distributions = 1u;
        ready                 = 1u;
        return true;
    }

    /**
     * Mirrors `VMMVolumeSamplingDistribution::pdf`:
     *   pdf(dir) = Σ_i sub_weights[i] · sub[i].pdf(dir)
     */
    OPENPGL_DEVICE_INLINE float PDF(vec3f wo) const
    {
        if (!ready) return 0.f;
        float pdf = 0.f;
        for (uint32_t i = 0; i < num_sub_distributions; ++i) {
            pdf += sub_weights[i] * pavmm_pdf(sub[i], wo);
        }
        return pdf;
    }

    OPENPGL_DEVICE_INLINE float IncomingRadiancePDF(vec3f wo) const
    {
        return ready ? pavmm_pdf(li, wo) : 0.f;
    }

    /**
     * Sample by picking a sub-distribution from `u.x` via CDF over
     * `sub_weights`, then sampling within that sub-mixture using
     * `((u.x - weight) / sub_weights[i], u.y)`. Matches
     * `VMMVolumeSamplingDistribution::sample` exactly.
     */
    OPENPGL_DEVICE_INLINE bool Sample(vec2f u, vec3f* out_wo) const
    {
        if (!ready || num_sub_distributions == 0u) {
            *out_wo = make_vec3f(0.f, 0.f, 1.f);
            return false;
        }

        float weight = 0.f;
        uint32_t i = 0u;
        for (; i + 1u < num_sub_distributions; ++i) {
            const float nextWeight = weight + sub_weights[i];
            if (nextWeight > u.x) break;
            weight = nextWeight;
        }

        const float wsel = sub_weights[i];
        const float invW = wsel > 0.f ? (1.f / wsel) : 0.f;
        const vec2f inner = make_vec2f((u.x - weight) * invW, u.y);
        return pavmm_sample(sub[i], inner, out_wo);
    }

    OPENPGL_DEVICE_INLINE float SamplePDF(vec2f u, vec3f* out_wo) const
    {
        if (!Sample(u, out_wo)) return 0.f;
        return PDF(*out_wo);
    }

    /**
     * Multiply the Li mixture by a single-lobe Henyey-Greenstein phase
     * function with mean cosine `g`. Mirrors
     * `VMMVolumeSamplingDistribution::applySingleLobeHenyeyGreensteinProduct`
     * (directional/vmm/VMMVolumeSamplingDistribution.h:54):
     *
     *   1. Look up the K-component vMF representation for |g| via the
     *      pre-baked oracle table (pgl_device_query_hg_table.h).
     *   2. For each of K ≤ PGL_DEVICE_HG_NUM_COMP lobes:
     *        - copy `li` into sub[i];
     *        - flip the lobe direction if g·rep.meanCosines[i] is
     *          negative (matches the `meanCosine * pfRep.meanCosines[i]
     *          > 0.f ? dir : -dir` check on the CPU side);
     *        - apply the product → sub[i] mutated, returns the
     *          per-lobe product integral, used as the sub-mixture
     *          weight.
     *   3. Normalize sub_weights to sum to 1.
     */
    OPENPGL_DEVICE_INLINE void ApplySingleLobeHenyeyGreensteinProduct(
        vec3f direction, float g)
    {
        if (!ready) return;

        const int idx = hg_representation_index(g);
        const HGPhaseRepresentation rep = kHGPhaseRepresentations[idx];

        float sum = 0.f;
        const uint32_t K = uint32_t(rep.K);
        for (uint32_t i = 0; i < K; ++i) {
            sub[i] = li;
            const float signGate = g * rep.mean_cosines[i];
            const vec3f outDir = signGate > 0.f
                                     ? direction
                                     : make_vec3f(-direction.x,
                                                  -direction.y,
                                                  -direction.z);
            sub_weights[i] = pavmm_product_in_place(
                &sub[i],
                rep.weights[i], outDir,
                rep.kappas[i], rep.normalizations[i]);
            sum += sub_weights[i];
        }
        /* Clear unused slots so PDF / Sample don't read garbage. */
        for (uint32_t i = K; i < uint32_t(PGL_DEVICE_HG_NUM_COMP); ++i) {
            sub[i].num_components = 0u;
            sub_weights[i] = 0.f;
        }
        const float invSum = sum > 0.f ? (1.f / sum) : 0.f;
        for (uint32_t i = 0; i < K; ++i) {
            sub_weights[i] *= invSum;
        }
        num_sub_distributions = K;
        hg_applied = 1u;
    }
};

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_H */
