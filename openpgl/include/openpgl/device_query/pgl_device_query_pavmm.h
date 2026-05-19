// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// PAVMM mixture operations for the device-callable sampler.
//
// The CPU implementations these mirror live in:
//   openpgl/directional/vmm/ParallaxAwareVonMisesFisherMixture.h
//   openpgl/directional/vmm/VMMSurfaceSamplingDistribution.h
//   openpgl/directional/vmm/VMMVolumeSamplingDistribution.h
//   openpgl/directional/vmm/VMMPhaseFunctions.{h,cpp}
//
// The CPU implementation is SIMD-templated over `embree::vfloat<VecSize>`;
// here we iterate lobes as plain scalars. Numerically the only difference
// is that OpenPGL's PDF / product / Sample use `embree::fastapprox::exp`
// (and equivalent log), while we use libm's `expf` / `logf`. The
// tests/device-query parity harness shows max-rel ~5e-6 on PDF and
// ~2e-3 on SamplePDF due to the inverse-CDF log path.
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_QUERY_PAVMM_H
#define OPENPGL_DEVICE_QUERY_PAVMM_H

#include "../device_format/pgl_device_format.h"
#include "pgl_device_query_hg_table.h"
#include "pgl_device_query_math.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {

/* ---------------------------------------------------------------------- */
/* PavmmMixture                                                            */
/* ---------------------------------------------------------------------- */

/**
 * One PAVMM mixture: up to MAX lobes, used as the building block for
 * both surface and volume sampling distributions. After Init the
 * mixture stores the post-parallax-shift lobes; the surface
 * ApplyCosineProduct and the volume ApplySingleLobeHG mutate copies of
 * this mixture, not the original.
 */
struct PavmmMixture
{
    pgl_device_pavmm_lobe lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    uint32_t num_components;
};

OPENPGL_DEVICE_INLINE float pavmm_pdf(const PavmmMixture& M, vec3f wo)
{
    float pdf = 0.f;
    for (uint32_t k = 0; k < M.num_components; ++k) {
        const vec3f m = make_vec3f(M.lobes[k].mean_direction[0],
                                   M.lobes[k].mean_direction[1],
                                   M.lobes[k].mean_direction[2]);
        float cosTheta = dot(wo, m);
        /* Match OpenPGL's `embree::min(cosTheta - 1, 0)` clamp against
         * numerical overshoot above 1. */
        const float cosThetaMinusOne =
            (cosTheta - 1.f) < 0.f ? (cosTheta - 1.f) : 0.f;
        const float eval = M.lobes[k].normalization *
                           expf(M.lobes[k].kappa * cosThetaMinusOne);
        pdf += M.lobes[k].weight * eval;
    }
    return pdf;
}

/**
 * Sample a direction from a single PAVMM mixture. Mirrors
 * `ParallaxAwareVonMisesFisherMixture::sample` exactly. `u.y` selects
 * the lobe (running CDF), `u.x` is the inverse-CDF input for theta.
 * After the lobe is picked, `u.y` is rescaled to
 * `(searched - sumWeights) / cdf` and used as the phi angle.
 */
OPENPGL_DEVICE_INLINE bool pavmm_sample(const PavmmMixture& M, vec2f u, vec3f* out_wo)
{
    if (M.num_components == 0u) {
        *out_wo = make_vec3f(0.f, 0.f, 1.f);
        return false;
    }
    const float searched = u.y;

    uint32_t selected = 0u;
    float sumWeights = 0.f;
    float cdf = 0.f;
    for (uint32_t k = 0; k < M.num_components; ++k) {
        cdf = M.lobes[k].weight;
        if (sumWeights + cdf >= searched || k + 1u == M.num_components) {
            selected = k;
            break;
        }
        sumWeights += cdf;
    }

    const float invCdf = cdf > 0.f ? (1.f / cdf) : 0.f;
    float v = (searched - sumWeights) * invCdf;
    const float oneMinusEps = 1.f - 1.1920929e-7f;  /* FLT_EPSILON */
    v = minf(oneMinusEps, maxf(0.f, v));

    const pgl_device_pavmm_lobe lobe = M.lobes[selected];
    const float sKappa        = lobe.kappa;
    const float sEMinus2Kappa = lobe.e_minus_2_kappa;
    const vec3f mean = make_vec3f(lobe.mean_direction[0],
                                  lobe.mean_direction[1],
                                  lobe.mean_direction[2]);

    vec3f localDir;
    if (sKappa == 0.f) {
        /* squareToUniformSphere (openpgl_common.h:142) uses
         * sample.y for z and sample.x for phi. */
        const float z = 1.f - 2.f * v;
        const float r = sqrtf(maxf(0.f, 1.f - z * z));
        float sinPhi, cosPhi;
        device_sincos(PGL_DEVICE_TWO_PI * u.x, &sinPhi, &cosPhi);
        localDir = make_vec3f(r * cosPhi, r * sinPhi, z);
    } else {
        float cosTheta =
            1.f + logf(1.f + (sEMinus2Kappa - 1.f) * u.x) / sKappa;
        cosTheta = clampf(cosTheta, -1.f, 1.f);
        const float sinTheta = sqrtf(maxf(0.f, 1.f - cosTheta * cosTheta));
        float sinPhi, cosPhi;
        device_sincos(PGL_DEVICE_TWO_PI * v, &sinPhi, &cosPhi);
        /* sphericalDirection convention (openpgl_common.h:125):
         *   (sinTheta*cosPhi, sinTheta*sinPhi, cosTheta). */
        localDir = make_vec3f(sinTheta * cosPhi,
                              sinTheta * sinPhi,
                              cosTheta);
    }

    vec3f dx, dy, dz;
    make_frame(mean, &dx, &dy, &dz);
    *out_wo = frame_to_world(dx, dy, dz, localDir);
    return true;
}

/**
 * In-place vMF product update. Mirrors
 * `ParallaxAwareVonMisesFisherMixture::product(weight, meanDirection,
 * kappa, normalization)` from
 * directional/vmm/ParallaxAwareVonMisesFisherMixture.h:609.
 *
 * Updates `_weights`, `_kappas`, `_meanDirections`, `_normalizations`,
 * `_eMinus2Kappa`. Does NOT touch `_meanCosines` or `_distances`; the
 * CPU code follows the same convention (only the fields the sampler
 * needs are updated).
 *
 * Returns the product integral (= sum of new weights before
 * normalization). The CPU API uses this as the mixture-level weight
 * when the volume distribution composes K HG sub-products.
 */
OPENPGL_DEVICE_INLINE float pavmm_product_in_place(
    PavmmMixture* M,
    float prod_weight,
    vec3f prod_mean,
    float prod_kappa,
    float prod_norm)
{
    float sum = 0.f;
    for (uint32_t k = 0; k < M->num_components; ++k) {
        const vec3f mk = make_vec3f(M->lobes[k].mean_direction[0],
                                    M->lobes[k].mean_direction[1],
                                    M->lobes[k].mean_direction[2]);
        const float kk = M->lobes[k].kappa;
        vec3f newMean = make_vec3f(
            kk * mk.x + prod_kappa * prod_mean.x,
            kk * mk.y + prod_kappa * prod_mean.y,
            kk * mk.z + prod_kappa * prod_mean.z);
        float newKappa = sqrtf(dot(newMean, newMean));

        float newE2K;
        float newNorm;
        if (newKappa > 1e-3f) {
            const float inv = 1.f / newKappa;
            newMean.x *= inv;
            newMean.y *= inv;
            newMean.z *= inv;
            newE2K   = expf(-2.f * newKappa);
            newNorm  = newKappa / (PGL_DEVICE_TWO_PI * (1.f - newE2K));
        } else {
            newKappa = 0.f;
            newMean  = mk;
            newE2K   = 1.f;
            newNorm  = PGL_DEVICE_ONE_OVER_FOUR_PI;
        }

        const float cosTheta0 = dot(mk, newMean);
        const float cosTheta1 = dot(prod_mean, newMean);
        const float eval = expf(kk * (cosTheta0 - 1.f) +
                                prod_kappa * (cosTheta1 - 1.f));
        float scale = (M->lobes[k].normalization * prod_norm) / newNorm;
        scale *= eval;
        scale *= M->lobes[k].weight * prod_weight;

        M->lobes[k].weight = scale;
        M->lobes[k].kappa = newKappa;
        M->lobes[k].mean_direction[0] = newMean.x;
        M->lobes[k].mean_direction[1] = newMean.y;
        M->lobes[k].mean_direction[2] = newMean.z;
        M->lobes[k].normalization = newNorm;
        M->lobes[k].e_minus_2_kappa = newE2K;
        sum += M->lobes[k].weight;
    }

    const float invSum = sum > 0.f ? (1.f / sum) : 0.f;
    for (uint32_t k = 0; k < M->num_components; ++k) {
        M->lobes[k].weight *= invSum;
    }
    return sum;
}

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_PAVMM_H */
