// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Device-callable chi-square mixture-component merger for the trainer.
//
// Ports `openpgl::VonMisesFisherChiSquareComponentMerger` to a
// header-only NVRTC-friendly form. Used by the M9.4 ASMF driver to
// collapse mixture-lobe pairs whose merge-cost is below threshold —
// the counter-balance to the chi-square splitter (which grows the
// lobe count when individual lobes don't fit the empirical
// distribution well).
//
// What this header covers (this turn): the three vMF combinator math
// helpers and the CalculateMergeCost function. The
// merge_components_*, thresholded_merge_next, perform_merging
// driver pieces land in a follow-up turn.
//
// CPU sources:
//   openpgl/directional/vmm/VMMChiSquareComponentMerger.h
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_TRAIN_CHI_SQUARE_MERGE_H
#define OPENPGL_DEVICE_TRAIN_CHI_SQUARE_MERGE_H

#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "../device_query/pgl_device_query_math.h"
#include "pgl_device_em.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/* ---------------------------------------------------------------------- */
/* vMF combinator math                                                    */
/* ---------------------------------------------------------------------- */

/**
 * Compute the parameters of the unnormalised product of two vMF lobes
 * (the analytical lobe `c * vMF(meanDir, kappa, normalization)` that
 * arises from multiplying two vMF PDFs) and return the leading scale
 * factor `c`. Mirrors CPU `_Product`.
 *
 *   product_mean_unit_kappa = kappa0 * mean0 + kappa1 * mean1
 *   product_kappa           = ||product_mean_unit_kappa||
 *   product_mean            = product_mean_unit_kappa / product_kappa
 *                             (or mean0 if product_kappa <= 1e-3)
 *   product_normalization   = kappa / (2π (1 - exp(-2 kappa)))
 *                             (or 1/(4π) if product_kappa <= 1e-3)
 *
 *   scale = (norm0 * norm1 / product_normalization)
 *           * exp(kappa0 * (cosTheta0 - 1) + kappa1 * (cosTheta1 - 1))
 *
 * where cosTheta_i = dot(mean_i, product_mean).
 */
OPENPGL_DEVICE_INLINE float vmf_product(vec3f mean0, float kappa0, float normalization0,
                                        vec3f mean1, float kappa1, float normalization1,
                                        vec3f* out_product_mean,
                                        float* out_product_kappa,
                                        float* out_product_normalization)
{
    vec3f product_mean = make_vec3f(kappa0 * mean0.x + kappa1 * mean1.x,
                                    kappa0 * mean0.y + kappa1 * mean1.y,
                                    kappa0 * mean0.z + kappa1 * mean1.z);
    float product_kappa = sqrtf(product_mean.x * product_mean.x +
                                product_mean.y * product_mean.y +
                                product_mean.z * product_mean.z);
    float product_normalization = PGL_DEVICE_ONE_OVER_FOUR_PI;
    if (product_kappa > 1e-3f) {
        const float emk = expf(-2.f * product_kappa);
        product_normalization = product_kappa / (PGL_DEVICE_TWO_PI * (1.f - emk));
        const float inv = 1.f / product_kappa;
        product_mean.x *= inv;
        product_mean.y *= inv;
        product_mean.z *= inv;
    }
    else {
        product_kappa = 0.f;
        product_mean = mean0;
    }

    const float cosTheta0 = mean0.x * product_mean.x + mean0.y * product_mean.y + mean0.z * product_mean.z;
    const float cosTheta1 = mean1.x * product_mean.x + mean1.y * product_mean.y + mean1.z * product_mean.z;
    float scale = (normalization0 * normalization1) / product_normalization;
    scale *= expf(kappa0 * (cosTheta0 - 1.f) + kappa1 * (cosTheta1 - 1.f));

    *out_product_mean = product_mean;
    *out_product_kappa = product_kappa;
    *out_product_normalization = product_normalization;
    return scale;
}

/**
 * Integrated form of `vmf_product`: returns ∫ scale * vMF_product(ω) dω
 * which simplifies to just `scale` (since vMF integrates to 1). Mirrors
 * CPU `_IntegratedProduct`. Useful when the caller wants the integral
 * value without needing the product's lobe parameters.
 */
OPENPGL_DEVICE_INLINE float vmf_integrated_product(vec3f mean0, float kappa0, float normalization0,
                                                   vec3f mean1, float kappa1, float normalization1)
{
    vec3f tmp_mean;
    float tmp_kappa, tmp_norm;
    return vmf_product(mean0, kappa0, normalization0,
                       mean1, kappa1, normalization1,
                       &tmp_mean, &tmp_kappa, &tmp_norm);
}

/**
 * Integral of vmf_a(ω) / vmf_b(ω) over the sphere — used by the merge
 * cost (chi-square distance between merged pair vs original
 * components). Mirrors CPU `_IntegratedDivision`. `eMinus2Kappa1` is
 * the precomputed exp(-2*kappa1) (caller usually has it cached from
 * the live mixture's `_eMinus2Kappa` field).
 *
 *   scale = vmf_product scale(0, 1)
 *           * (4 π² (1 - exp(-2 k1)) / k1²)
 *           * exp(2 * kappa1)
 */
OPENPGL_DEVICE_INLINE float vmf_integrated_division(vec3f mean0, float kappa0, float normalization0,
                                                    vec3f mean1, float kappa1, float normalization1,
                                                    float eMinus2Kappa1)
{
    vec3f product_mean = make_vec3f(kappa0 * mean0.x + kappa1 * mean1.x,
                                    kappa0 * mean0.y + kappa1 * mean1.y,
                                    kappa0 * mean0.z + kappa1 * mean1.z);
    float product_kappa = sqrtf(product_mean.x * product_mean.x +
                                product_mean.y * product_mean.y +
                                product_mean.z * product_mean.z);
    float product_normalization = PGL_DEVICE_ONE_OVER_FOUR_PI;
    if (product_kappa > 1e-3f) {
        const float emk = expf(-2.f * product_kappa);
        product_normalization = product_kappa / (PGL_DEVICE_TWO_PI * (1.f - emk));
        const float inv = 1.f / product_kappa;
        product_mean.x *= inv;
        product_mean.y *= inv;
        product_mean.z *= inv;
    }
    else {
        product_kappa = 0.f;
        product_mean = mean0;
    }

    const float cosTheta0 = mean0.x * product_mean.x + mean0.y * product_mean.y + mean0.z * product_mean.z;
    const float cosTheta1 = mean1.x * product_mean.x + mean1.y * product_mean.y + mean1.z * product_mean.z;
    float scale = (normalization0 * normalization1) / product_normalization;
    /* (4π² (1 - exp(-2 k1)) / k1²) factor. */
    const float k1_sq = kappa1 * kappa1;
    const float inv_k1_sq = k1_sq > 0.f ? (1.f / k1_sq) : 0.f;
    scale *= (4.f * 3.14159265358979323846f * 3.14159265358979323846f * (1.f - eMinus2Kappa1)) * inv_k1_sq;
    scale *= expf(kappa0 * (cosTheta0 - 1.f) + kappa1 * (cosTheta1 - 1.f) + 2.f * kappa1);
    return scale;
}

/* ---------------------------------------------------------------------- */
/* CalculateMergeCost                                                     */
/* ---------------------------------------------------------------------- */

/**
 * Chi-square distance between (the proposed merged lobe) and (the
 * original two-lobe sub-mixture). Lower cost → merge is "safe"
 * (the merged lobe approximates the pair well). The merger picks
 * the lowest-cost pair below `merging_threshold` each iteration.
 *
 * Mirrors CPU `CalculateMergeCost`:
 *   merged.weight   = weight_i + weight_j
 *   merged.mean     = (w_i * mc_i * m_i + w_j * mc_j * m_j) / merged.weight
 *                     normalised (or m_i if degenerate)
 *   merged.kappa    = MeanCosineToKappa(||merged.mean||)
 *                     (set to 0 if computed kappa < 1e-3)
 *   merged.norm     = kappa / (2π (1 - exp(-2 kappa)))
 *                     (or 1/(4π) if degenerate)
 *
 *   chi_sq_ij =
 *     (w_i^2/merged.weight) * scale_ii * integrated_division(ii, -merged)
 *   + (w_j^2/merged.weight) * scale_jj * integrated_division(jj, -merged)
 *   + 2 * (w_i*w_j/merged.weight) * scale_ij * integrated_division(ij, -merged)
 *   - merged.weight
 *
 * where (ii, jj, ij) come from vmf_product of (i,i), (j,j), (i,j).
 */
OPENPGL_DEVICE_INLINE float calculate_merge_cost(
    vec3f mean_i, float kappa_i, float normalization_i, float weight_i, float mean_cosine_i,
    vec3f mean_j, float kappa_j, float normalization_j, float weight_j, float mean_cosine_j)
{
    /* Build the merged lobe. */
    const float merged_weight = weight_i + weight_j;
    vec3f merged_mean = make_vec3f(weight_i * mean_cosine_i * mean_i.x + weight_j * mean_cosine_j * mean_j.x,
                                   weight_i * mean_cosine_i * mean_i.y + weight_j * mean_cosine_j * mean_j.y,
                                   weight_i * mean_cosine_i * mean_i.z + weight_j * mean_cosine_j * mean_j.z);
    merged_mean.x /= merged_weight;
    merged_mean.y /= merged_weight;
    merged_mean.z /= merged_weight;
    float merged_mc = merged_mean.x * merged_mean.x +
                      merged_mean.y * merged_mean.y +
                      merged_mean.z * merged_mean.z;
    float merged_kappa = 0.f;
    float merged_normalization = PGL_DEVICE_ONE_OVER_FOUR_PI;
    float merged_eMinus2Kappa = 1.f;
    if (merged_mc > 0.f) {
        merged_mc = sqrtf(merged_mc);
        merged_kappa = em_mean_cosine_to_kappa(merged_mc);
        if (merged_kappa < 1e-3f) merged_kappa = 0.f;
        merged_eMinus2Kappa = expf(-2.f * merged_kappa);
        merged_normalization = merged_kappa / (PGL_DEVICE_TWO_PI * (1.f - merged_eMinus2Kappa));
        merged_mean.x /= merged_mc;
        merged_mean.y /= merged_mc;
        merged_mean.z /= merged_mc;
    }
    else {
        merged_mean = mean_i;
    }

    /* Compute the three vmf_product combinations (i*i, j*j, i*j). */
    vec3f mean_ii; float kappa_ii, norm_ii;
    const float scale_ii = vmf_product(mean_i, kappa_i, normalization_i,
                                       mean_i, kappa_i, normalization_i,
                                       &mean_ii, &kappa_ii, &norm_ii);
    vec3f mean_jj; float kappa_jj, norm_jj;
    const float scale_jj = vmf_product(mean_j, kappa_j, normalization_j,
                                       mean_j, kappa_j, normalization_j,
                                       &mean_jj, &kappa_jj, &norm_jj);
    vec3f mean_ij; float kappa_ij, norm_ij;
    const float scale_ij = vmf_product(mean_i, kappa_i, normalization_i,
                                       mean_j, kappa_j, normalization_j,
                                       &mean_ij, &kappa_ij, &norm_ij);

    /* Negated merged direction — the integrated_division is against
     * `-merged`. */
    const vec3f neg_merged = make_vec3f(-merged_mean.x, -merged_mean.y, -merged_mean.z);

    const float w_ii = weight_i * weight_i;
    const float w_jj = weight_j * weight_j;
    const float w_ij = weight_i * weight_j;

    float chi_sq_ij = 0.f;
    chi_sq_ij += (w_ii / merged_weight) * (scale_ii *
                  vmf_integrated_division(mean_ii, kappa_ii, norm_ii,
                                          neg_merged, merged_kappa, merged_normalization,
                                          merged_eMinus2Kappa));
    chi_sq_ij += (w_jj / merged_weight) * (scale_jj *
                  vmf_integrated_division(mean_jj, kappa_jj, norm_jj,
                                          neg_merged, merged_kappa, merged_normalization,
                                          merged_eMinus2Kappa));
    chi_sq_ij += 2.f * (w_ij / merged_weight) * (scale_ij *
                  vmf_integrated_division(mean_ij, kappa_ij, norm_ij,
                                          neg_merged, merged_kappa, merged_normalization,
                                          merged_eMinus2Kappa));
    chi_sq_ij -= merged_weight;

    return chi_sq_ij;
}

/// Convenience wrapper that pulls per-lobe quantities out of an
/// `EmMixture` and calls `calculate_merge_cost`.
OPENPGL_DEVICE_INLINE float calculate_merge_cost(const EmMixture* M,
                                                 uint32_t i, uint32_t j)
{
    const vec3f mean_i = make_vec3f(M->lobes[i].mean_direction[0],
                                    M->lobes[i].mean_direction[1],
                                    M->lobes[i].mean_direction[2]);
    const vec3f mean_j = make_vec3f(M->lobes[j].mean_direction[0],
                                    M->lobes[j].mean_direction[1],
                                    M->lobes[j].mean_direction[2]);
    return calculate_merge_cost(mean_i, M->lobes[i].kappa, M->lobes[i].normalization,
                                M->lobes[i].weight, M->lobes[i].mean_cosine,
                                mean_j, M->lobes[j].kappa, M->lobes[j].normalization,
                                M->lobes[j].weight, M->lobes[j].mean_cosine);
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_CHI_SQUARE_MERGE_H */
