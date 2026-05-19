// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// PAVMM mixture operations for the device-callable sampler.
//
// The CPU implementations these mirror live in:
//   openpgl/directional/vmm/ParallaxAwareVonMisesFisherMixture.h
//   openpgl/directional/vmm/VMMSurfaceSamplingDistribution.h
//
// The CPU implementation is SIMD-templated over `embree::vfloat<VecSize>`;
// here we iterate lobes as plain scalars. Numerically the only difference
// is that OpenPGL's PDF / product use `embree::fastapprox::exp` while we
// use libm's `expf`. The CPU-reference comparison test (M0b) measured
// ~5.5e-6 max relative error; ApplyCosineProduct adds another exp call so
// expect a similar error budget.
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_QUERY_PAVMM_H
#define OPENPGL_DEVICE_QUERY_PAVMM_H

#include "../device_format/pgl_device_format.h"
#include "pgl_device_query_math.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {

/* ---------------------------------------------------------------------- */
/* PavmmDistribution                                                       */
/* ---------------------------------------------------------------------- */

/**
 * Per-path scratch for one PAVMM sampling distribution. Holds:
 *   - the active mixture (`lobes`), which is mutated by ApplyCosineProduct;
 *   - a copy of the Li (incoming-radiance, pre-cosine-product) mixture
 *     (`li_lobes`), used by IncomingRadiancePDF after ApplyCosineProduct;
 *   - bookkeeping flags.
 *
 * Size: `2 * 32 * 40 + 16` bytes = 2576 bytes. The plan's per-path budget
 * for the two distributions (surface + volume) is ~5 KB; we land at
 * 5152 bytes total. See "Pitfalls log" item 8 in docs/01-plan.md.
 */
struct PavmmDistribution
{
    pgl_device_pavmm_lobe lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    pgl_device_pavmm_lobe li_lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    uint32_t num_components;
    uint32_t num_li_components;
    uint8_t  ready;
    uint8_t  cosine_applied;
    uint8_t  pad[2];

    OPENPGL_DEVICE_INLINE bool IsValid() const { return ready != 0u; }

    /* ---------------------------------------------------------- */
    /* PDF and IncomingRadiancePDF                                 */
    /* ---------------------------------------------------------- */

    /// PDF of the active (post-product) mixture. Mirrors
    /// `ParallaxAwareVonMisesFisherMixture::pdf`. See note in the file
    /// header about expf vs fastapprox::exp.
    OPENPGL_DEVICE_INLINE float PDF(vec3f wo) const
    {
        return mixture_pdf(lobes, num_components, wo);
    }

    /// PDF of the Li (pre-cosine-product) mixture. Mirrors VMM
    /// `pdfLi(dir) = m_liDistribution.pdf(dir)` (see
    /// VMMSurfaceSamplingDistribution.h:105).
    ///
    /// Before ApplyCosineProduct is called the Li mixture and the active
    /// mixture are identical, so `IncomingRadiancePDF == PDF`.
    OPENPGL_DEVICE_INLINE float IncomingRadiancePDF(vec3f wo) const
    {
        return mixture_pdf(li_lobes, num_li_components, wo);
    }

    /* ---------------------------------------------------------- */
    /* Sample / SamplePDF                                          */
    /* ---------------------------------------------------------- */

    /// Sample a direction from the active mixture. Mirrors
    /// `ParallaxAwareVonMisesFisherMixture::sample`.
    ///
    /// Out-of-band convention: `u.y` selects the lobe (running CDF over
    /// weights); `u.x` is the inverse-CDF input for theta; after the lobe
    /// is picked, `u.y` is rescaled to `(searched - sumWeights) / cdf`
    /// and used as the phi angle. This matches OpenPGL exactly so the same
    /// (u, mixture) pair yields the same direction.
    OPENPGL_DEVICE_INLINE bool Sample(vec2f u, vec3f* out_wo) const
    {
        if (!ready || num_components == 0u) {
            *out_wo = make_vec3f(0.f, 0.f, 1.f);
            return false;
        }

        const float searched = u.y;

        /* Linear CDF search over component weights. We don't bother with
         * the SIMD-block reduce_add fast-path OpenPGL has on CPU; the
         * lobe count is bounded at 32 and a scalar walk wins on GPU. */
        uint32_t selected = 0u;
        float sumWeights = 0.f;
        float cdf = 0.f;
        for (uint32_t k = 0; k < num_components; ++k) {
            cdf = lobes[k].weight;
            if (sumWeights + cdf >= searched || k + 1u == num_components) {
                selected = k;
                break;
            }
            sumWeights += cdf;
        }

        /* Match OpenPGL's `_sample[1] = std::min(1 - FLT_EPSILON,
         * (searched - sumWeights) / cdf);` reparameterization. */
        const float invCdf = cdf > 0.f ? (1.f / cdf) : 0.f;
        float v = (searched - sumWeights) * invCdf;
        const float oneMinusEps = 1.f - 1.1920929e-7f;  /* FLT_EPSILON */
        v = minf(oneMinusEps, maxf(0.f, v));

        const pgl_device_pavmm_lobe lobe = lobes[selected];
        const float sKappa        = lobe.kappa;
        const float sEMinus2Kappa = lobe.e_minus_2_kappa;
        const vec3f mean = make_vec3f(lobe.mean_direction[0],
                                      lobe.mean_direction[1],
                                      lobe.mean_direction[2]);

        vec3f localDir;
        if (sKappa == 0.f) {
            /* Uniform-sphere fallback: `squareToUniformSphere`
             * (openpgl_common.h:142) uses `sample.y` for z and
             * `sample.x` for phi. */
            const float z = 1.f - 2.f * v;
            const float r = sqrtf(maxf(0.f, 1.f - z * z));
            float sinPhi, cosPhi;
            device_sincos(PGL_DEVICE_TWO_PI * u.x, &sinPhi, &cosPhi);
            localDir = make_vec3f(r * cosPhi, r * sinPhi, z);
        } else {
            /* Inverse CDF of the vMF lobe along its mean axis. The
             * libm-side `log1pf` is more accurate than `logf(1 + x)` for
             * small x but OpenPGL's CPU code uses
             * `fastapprox::log(1 + ...)`. We match the latter's accuracy
             * envelope with plain logf here. */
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

        /* Rotate from frame-local space to world space. */
        vec3f dx, dy, dz;
        make_frame(mean, &dx, &dy, &dz);
        *out_wo = frame_to_world(dx, dy, dz, localDir);
        return true;
    }

    /// Convenience: Sample then PDF. Mirrors VMM `samplePdf`.
    OPENPGL_DEVICE_INLINE float SamplePDF(vec2f u, vec3f* out_wo) const
    {
        if (!Sample(u, out_wo)) return 0.f;
        return PDF(*out_wo);
    }

    /* ---------------------------------------------------------- */
    /* ApplyCosineProduct                                          */
    /* ---------------------------------------------------------- */

    /**
     * Multiply the active mixture by a clamped cosine lobe along
     * `normal`. Mirrors `VMMSurfaceSamplingDistribution::applyCosineProduct`
     * which calls `m_distributions[0].product(1.0f, normal, 2.18853f,
     * 2.18853f/(2.0f*M_PI*(1.0f-exp(-2.0f*2.18853f))))`.
     *
     * After the call, `PDF()` returns the cosine-product PDF and
     * `IncomingRadiancePDF()` keeps returning the pre-product PDF.
     * Calling this twice is undefined (matches CPU; the CPU code asserts
     * single application via the integrator's prepare_guiding helper).
     */
    OPENPGL_DEVICE_INLINE void ApplyCosineProduct(vec3f normal)
    {
        if (!ready) return;

        const float cosKappa = 2.18853f;
        const float cosE2K   = expf(-2.f * cosKappa);
        const float cosNorm  = cosKappa / (PGL_DEVICE_TWO_PI * (1.f - cosE2K));

        product_in_place(lobes, num_components,
                         /*weight=*/1.f, normal, cosKappa, cosNorm);
        cosine_applied = 1u;
    }

private:
    OPENPGL_DEVICE_INLINE static float mixture_pdf(
        const pgl_device_pavmm_lobe* L,
        uint32_t cnt,
        vec3f wo)
    {
        float pdf = 0.f;
        for (uint32_t k = 0; k < cnt; ++k) {
            const vec3f m = make_vec3f(L[k].mean_direction[0],
                                       L[k].mean_direction[1],
                                       L[k].mean_direction[2]);
            float cosTheta = dot(wo, m);
            /* Match OpenPGL's `embree::min(cosTheta - 1, 0)` clamp against
             * numerical overshoot above 1. */
            const float cosThetaMinusOne =
                (cosTheta - 1.f) < 0.f ? (cosTheta - 1.f) : 0.f;
            const float eval = L[k].normalization *
                               expf(L[k].kappa * cosThetaMinusOne);
            pdf += L[k].weight * eval;
        }
        return pdf;
    }

    /**
     * In-place vMF product update on a lobe array. Mirrors
     * `ParallaxAwareVonMisesFisherMixture::product(weight, meanDirection,
     * kappa, normalization)` from
     * directional/vmm/ParallaxAwareVonMisesFisherMixture.h:609.
     *
     * Updates `_weights`, `_kappas`, `_meanDirections`, `_normalizations`,
     * `_eMinus2Kappa`. Does NOT touch `_meanCosines` or `_distances`; the
     * CPU code follows the same convention (only the fields the sampler
     * needs are updated).
     */
    OPENPGL_DEVICE_INLINE static void product_in_place(
        pgl_device_pavmm_lobe* L,
        uint32_t cnt,
        float prod_weight,
        vec3f prod_mean,
        float prod_kappa,
        float prod_norm)
    {
        float sum = 0.f;
        for (uint32_t k = 0; k < cnt; ++k) {
            const vec3f mk = make_vec3f(L[k].mean_direction[0],
                                        L[k].mean_direction[1],
                                        L[k].mean_direction[2]);
            const float kk = L[k].kappa;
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
                /* Degenerate product: fall back to the original lobe's
                 * direction; null out kappa and use the uniform-disc
                 * normalization. */
                newKappa = 0.f;
                newMean  = mk;
                newE2K   = 1.f;
                newNorm  = PGL_DEVICE_ONE_OVER_FOUR_PI;
            }

            const float cosTheta0 = dot(mk, newMean);
            const float cosTheta1 = dot(prod_mean, newMean);
            const float eval = expf(kk * (cosTheta0 - 1.f) +
                                    prod_kappa * (cosTheta1 - 1.f));
            float scale = (L[k].normalization * prod_norm) / newNorm;
            scale *= eval;
            scale *= L[k].weight * prod_weight;

            L[k].weight = scale;
            L[k].kappa = newKappa;
            L[k].mean_direction[0] = newMean.x;
            L[k].mean_direction[1] = newMean.y;
            L[k].mean_direction[2] = newMean.z;
            L[k].normalization = newNorm;
            L[k].e_minus_2_kappa = newE2K;
            sum += L[k].weight;
        }

        /* Normalize weights to sum to 1; product integral is returned by
         * the CPU API but the device's ApplyCosineProduct doesn't expose
         * it (Cycles does not currently consume it from the GPU path). */
        const float invSum = sum > 0.f ? (1.f / sum) : 0.f;
        for (uint32_t k = 0; k < cnt; ++k) {
            L[k].weight *= invSum;
        }
    }
};

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_PAVMM_H */
