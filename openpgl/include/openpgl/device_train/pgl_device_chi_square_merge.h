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
#include "pgl_device_chi_square.h"  /* for ChiSquareStats + lobe-stats helpers */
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

/* ---------------------------------------------------------------------- */
/* merge_components_* helpers                                             */
/* ---------------------------------------------------------------------- */

/**
 * Combine mixture lobes `idx0` and `idx1` into one at `idx0`, then
 * swap-with-last `idx1` (so the live mixture stays packed) and
 * decrement `num_components`. Mirrors CPU
 * `ParallaxAwareVonMisesFisherMixture::mergeComponents`. Caller is
 * expected to call this BEFORE `merge_components_em_stats` and
 * `merge_components_chi_square_stats`, since they read the new
 * mean direction + weight from the post-merge mixture.
 *
 * Returns the new merged-lobe info (weightK, meanDirectionK) so the
 * chi-square merger driver can hand them to the splitStats updater.
 */
struct MergedLobeInfo
{
    float weight_i;          /* pre-merge weight of i */
    float weight_j;          /* pre-merge weight of j */
    vec3f mean_dir_i;        /* pre-merge mean of i */
    vec3f mean_dir_j;        /* pre-merge mean of j */
    float weight_k;          /* post-merge weight (== w_i + w_j) */
    vec3f mean_dir_k;        /* post-merge mean direction */
};

OPENPGL_DEVICE_INLINE MergedLobeInfo merge_components_mixture(
    EmMixture* M, uint32_t idx0, uint32_t idx1)
{
    MergedLobeInfo info{};
    info.weight_i = M->lobes[idx0].weight;
    info.weight_j = M->lobes[idx1].weight;
    info.mean_dir_i = make_vec3f(M->lobes[idx0].mean_direction[0],
                                 M->lobes[idx0].mean_direction[1],
                                 M->lobes[idx0].mean_direction[2]);
    info.mean_dir_j = make_vec3f(M->lobes[idx1].mean_direction[0],
                                 M->lobes[idx1].mean_direction[1],
                                 M->lobes[idx1].mean_direction[2]);
    if (idx0 == idx1) {
        info.weight_k = info.weight_i;
        info.mean_dir_k = info.mean_dir_i;
        return info;
    }

    const float mc_i = M->lobes[idx0].mean_cosine;
    const float mc_j = M->lobes[idx1].mean_cosine;
    const float w_k = info.weight_i + info.weight_j;
    float mean_x = info.weight_i * mc_i * info.mean_dir_i.x +
                   info.weight_j * mc_j * info.mean_dir_j.x;
    float mean_y = info.weight_i * mc_i * info.mean_dir_i.y +
                   info.weight_j * mc_j * info.mean_dir_j.y;
    float mean_z = info.weight_i * mc_i * info.mean_dir_i.z +
                   info.weight_j * mc_j * info.mean_dir_j.z;
    mean_x /= w_k;
    mean_y /= w_k;
    mean_z /= w_k;
    float mc_k_sq = mean_x * mean_x + mean_y * mean_y + mean_z * mean_z;
    float kappa_k = 0.f;
    float mc_k = 0.f;
    float norm_k = PGL_DEVICE_ONE_OVER_FOUR_PI;
    float emk_k = 1.f;
    if (mc_k_sq > 0.f) {
        mc_k = sqrtf(mc_k_sq);
        kappa_k = em_mean_cosine_to_kappa(mc_k);
        if (kappa_k < 1e-3f) kappa_k = 0.f;
        emk_k = expf(-2.f * kappa_k);
        norm_k = kappa_k / (PGL_DEVICE_TWO_PI * (1.f - emk_k));
        mean_x /= mc_k;
        mean_y /= mc_k;
        mean_z /= mc_k;
    }
    else {
        /* Collinear-opposite pair → keep the original idx0's mean. */
        mean_x = info.mean_dir_i.x;
        mean_y = info.mean_dir_i.y;
        mean_z = info.mean_dir_i.z;
    }

    M->lobes[idx0].weight = w_k;
    M->lobes[idx0].kappa = kappa_k;
    M->lobes[idx0].mean_cosine = mc_k;
    M->lobes[idx0].normalization = norm_k;
    M->lobes[idx0].e_minus_2_kappa = emk_k;
    M->lobes[idx0].mean_direction[0] = mean_x;
    M->lobes[idx0].mean_direction[1] = mean_y;
    M->lobes[idx0].mean_direction[2] = mean_z;

    info.weight_k = w_k;
    info.mean_dir_k = make_vec3f(mean_x, mean_y, mean_z);

    /* Swap-with-last for idx1, then decrement num_components. */
    const uint32_t last = M->num_components - 1u;
    if (idx1 != last) {
        M->lobes[idx1] = M->lobes[last];
    }
    /* Clear the now-unused last slot (sentinel-safe). */
    M->lobes[last].weight = 0.f;
    M->lobes[last].kappa = 0.f;
    M->lobes[last].mean_direction[0] = 0.f;
    M->lobes[last].mean_direction[1] = 0.f;
    M->lobes[last].mean_direction[2] = 1.f;
    M->lobes[last].normalization = PGL_DEVICE_ONE_OVER_FOUR_PI;
    M->lobes[last].e_minus_2_kappa = 1.f;
    M->lobes[last].mean_cosine = 0.f;

    M->num_components = last;
    return info;
}

/**
 * Combine the EM sufficient stats for the same lobe pair after a
 * mixture merge. Mirrors CPU
 * `SufficientStatistics::mergeComponentStats(idx0, idx1)`:
 *   - Add idx1's accumulators into idx0.
 *   - Copy last slot's stats into idx1.
 *   - Zero last slot.
 *   - num_components--.
 *
 * Caller passes `num_components_before_merge` so we know which slot is
 * "last" (since this happens AFTER `merge_components_mixture` already
 * decremented its own counter on `M`).
 */
OPENPGL_DEVICE_INLINE void merge_components_em_stats(
    EmStats* S, uint32_t idx0, uint32_t idx1, uint32_t num_components_before)
{
    if (idx0 == idx1) return;
    const uint32_t last = num_components_before - 1u;

    /* Add idx1 into idx0. */
    S->lobes[idx0].sum_dir[0]  += S->lobes[idx1].sum_dir[0];
    S->lobes[idx0].sum_dir[1]  += S->lobes[idx1].sum_dir[1];
    S->lobes[idx0].sum_dir[2]  += S->lobes[idx1].sum_dir[2];
    S->lobes[idx0].sum_weight  += S->lobes[idx1].sum_weight;

    /* Copy last → idx1. */
    if (idx1 != last) {
        S->lobes[idx1] = S->lobes[last];
    }

    /* Clear last. */
    S->lobes[last].sum_dir[0] = 0.f;
    S->lobes[last].sum_dir[1] = 0.f;
    S->lobes[last].sum_dir[2] = 0.f;
    S->lobes[last].sum_weight = 0.f;

    S->num_components = last;
}

/**
 * Combine chi-square accumulators for the same lobe pair. Mirrors
 * CPU `ComponentSplitStatistics::mergeComponentStats(idxI, idxJ,
 * weightI, meanDirectionI, weightJ, meanDirectionJ, weightK,
 * meanDirectionK)`. Uses the OPENPGL_ZERO_MEAN branch (the CPU
 * default — see the `#define` at the top of
 * VMMChiSquareComponentSplitter.h).
 *
 * Algorithm:
 *   - Take pre-merge means in 3D, project into the merged lobe's
 *     local tangent-plane frame via Map3DTo2D ∘ inv(frame(K)).
 *   - Combine per-axis covariance using the parallel-axis-theorem-like
 *     formula:
 *       cov_K = (w_i * cov_i + w_i * mean_i_2D outer + w_j * cov_j +
 *                w_j * mean_j_2D outer) / w_K
 *     (no `- mean_K outer` term because mean_K = 0 in ZERO_MEAN).
 *     sample_cov_K = cov_K * sum_weights_K.
 *   - num_samples_K = (w_i * num_samples_i + w_j * num_samples_j) / w_K
 *     chi_square_K  = chi_i + chi_j
 *     sum_assigned_K = sum_assigned_i + sum_assigned_j
 *     sum_weights_K  = sum_weights_i + sum_weights_j
 *   - Write merged record at idxI; copy-then-clear last → idxJ;
 *     decrement num_components.
 */
OPENPGL_DEVICE_INLINE void merge_components_chi_square_stats(
    ChiSquareStats* stats,
    uint32_t idxI, uint32_t idxJ,
    float weight_i, vec3f mean_i,
    float weight_j, vec3f mean_j,
    float weight_k, vec3f mean_k)
{
    if (idxI == idxJ) return;
    /* Defensive: the snapshot writer's chi-square `num_components` and the
     * mixture's can drift on real-Cycles data that's been touched by the
     * CPU's ASMF across many iterations. Validate before using it as an
     * index. */
    if (stats->num_components == 0u) return;
    if (stats->num_components > (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS) {
        stats->num_components = (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS;
    }
    const uint32_t last = stats->num_components - 1u;

    /* Project the pre-merge mean directions into the merged frame. */
    vec3f kdx, kdy, kdz;
    make_frame(mean_k, &kdx, &kdy, &kdz);
    /* inv(frame) * v = (dot(dx, v), dot(dy, v), dot(dz, v)). Then
     * Map3DTo2D (logmap) → 2D. */
    const float idot_i_dx = kdx.x * mean_i.x + kdx.y * mean_i.y + kdx.z * mean_i.z;
    const float idot_i_dy = kdy.x * mean_i.x + kdy.y * mean_i.y + kdy.z * mean_i.z;
    const float idot_i_dz = kdz.x * mean_i.x + kdz.y * mean_i.y + kdz.z * mean_i.z;
    const float idot_j_dx = kdx.x * mean_j.x + kdx.y * mean_j.y + kdx.z * mean_j.z;
    const float idot_j_dy = kdy.x * mean_j.x + kdy.y * mean_j.y + kdy.z * mean_j.z;
    const float idot_j_dz = kdz.x * mean_j.x + kdz.y * mean_j.y + kdz.z * mean_j.z;

    /* Map3DTo2D (logmap, OPENPGL_USE_LOGMAP branch which the CPU header
     * forces on with `#define OPENPGL_USE_LOGMAP`):
     *   α = acos(z); inv_sinc = α / sin(α);
     *   (out_x, out_y) = (x, y) * inv_sinc   if α > 0; (0, 0) otherwise. */
    auto map3to2 = [](float x, float y, float z) -> vec2f {
        /* Clamp z to [-1, 1] to be safe — acos is undefined past that. */
        if (z > 1.f) z = 1.f;
        else if (z < -1.f) z = -1.f;
        const float alpha = acosf(z);
        if (alpha > 0.f) {
            const float s = sinf(alpha);
            if (s > 0.f) {
                const float inv_sinc = alpha / s;
                return make_vec2f(x * inv_sinc, y * inv_sinc);
            }
        }
        return make_vec2f(0.f, 0.f);
    };

    const vec2f md_i_to_k = map3to2(idot_i_dx, idot_i_dy, idot_i_dz);
    const vec2f md_j_to_k = map3to2(idot_j_dx, idot_j_dy, idot_j_dz);

    const float inv_wk = (weight_k > 0.f) ? (1.f / weight_k) : 1.f;
    const float sw_i = stats->lobes[idxI].sum_weights;
    const float sw_j = stats->lobes[idxJ].sum_weights;
    const float sw_k = sw_i + sw_j;

    /* Per-side covariance (cov = sample_cov / sum_weights). */
    vec3f cov_i = make_vec3f(0.f, 0.f, 0.f);
    if (sw_i > 0.f) {
        const float inv = 1.f / sw_i;
        cov_i = make_vec3f(stats->lobes[idxI].split_covariance[0] * inv,
                           stats->lobes[idxI].split_covariance[1] * inv,
                           stats->lobes[idxI].split_covariance[2] * inv);
    }
    vec3f cov_j = make_vec3f(0.f, 0.f, 0.f);
    if (sw_j > 0.f) {
        const float inv = 1.f / sw_j;
        cov_j = make_vec3f(stats->lobes[idxJ].split_covariance[0] * inv,
                           stats->lobes[idxJ].split_covariance[1] * inv,
                           stats->lobes[idxJ].split_covariance[2] * inv);
    }

    /* "Outer products" (per CPU): mean_ii = (x², y², xy). */
    const vec3f mean_ii = make_vec3f(md_i_to_k.x * md_i_to_k.x,
                                     md_i_to_k.y * md_i_to_k.y,
                                     md_i_to_k.x * md_i_to_k.y);
    const vec3f mean_jj = make_vec3f(md_j_to_k.x * md_j_to_k.x,
                                     md_j_to_k.y * md_j_to_k.y,
                                     md_j_to_k.x * md_j_to_k.y);

    vec3f cov_k = make_vec3f(weight_i * cov_i.x + weight_i * mean_ii.x +
                                 weight_j * cov_j.x + weight_j * mean_jj.x,
                             weight_i * cov_i.y + weight_i * mean_ii.y +
                                 weight_j * cov_j.y + weight_j * mean_jj.y,
                             weight_i * cov_i.z + weight_i * mean_ii.z +
                                 weight_j * cov_j.z + weight_j * mean_jj.z);
    cov_k.x *= inv_wk;
    cov_k.y *= inv_wk;
    cov_k.z *= inv_wk;
    /* OPENPGL_ZERO_MEAN: no `- mean_K outer` term. */
    const vec3f sample_cov_k = make_vec3f(cov_k.x * sw_k, cov_k.y * sw_k, cov_k.z * sw_k);

    const float sum_assigned_k = stats->lobes[idxI].sum_assigned_samples +
                                 stats->lobes[idxJ].sum_assigned_samples;
    const float num_samples_k = inv_wk * (weight_i * stats->lobes[idxI].num_samples +
                                          weight_j * stats->lobes[idxJ].num_samples);
    const float chi_k = stats->lobes[idxI].chi_square_est +
                        stats->lobes[idxJ].chi_square_est;

    /* Write merged record at idxI. */
    stats->lobes[idxI].split_mean[0] = 0.f;  /* OPENPGL_ZERO_MEAN */
    stats->lobes[idxI].split_mean[1] = 0.f;
    stats->lobes[idxI].split_covariance[0] = sample_cov_k.x;
    stats->lobes[idxI].split_covariance[1] = sample_cov_k.y;
    stats->lobes[idxI].split_covariance[2] = sample_cov_k.z;
    stats->lobes[idxI].sum_weights = sw_k;
    stats->lobes[idxI].num_samples = num_samples_k;
    stats->lobes[idxI].sum_assigned_samples = sum_assigned_k;
    stats->lobes[idxI].chi_square_est = chi_k;

    /* Swap last → idxJ. */
    if (idxJ != last) {
        stats->lobes[idxJ] = stats->lobes[last];
    }
    /* Clear last. */
    ChiSquareLobeStats& L = stats->lobes[last];
    L.chi_square_est = 0.f;
    L.split_mean[0] = 0.f;
    L.split_mean[1] = 0.f;
    L.split_covariance[0] = 0.f;
    L.split_covariance[1] = 0.f;
    L.split_covariance[2] = 0.f;
    L.num_samples = 0.f;
    L.sum_weights = 0.f;
    L.sum_assigned_samples = 0.f;

    stats->num_components = last;
}

/* ---------------------------------------------------------------------- */
/* ThresholdedMergeNext / PerformMerging                                  */
/* ---------------------------------------------------------------------- */

/**
 * Scan every lobe pair, find the one with lowest merge cost below
 * `merging_threshold`, merge it. Mirrors CPU
 * `ThresholdedMergeNext(vmm, threshold, mergeCost, suffStats, splitStats)`.
 *
 * The CPU code also requires both lobes to have num_samples > 0 in
 * the split stats. We mirror that gate.
 *
 * Returns true if a merge happened (and updates *out_merge_cost);
 * false if no eligible pair was found.
 */
OPENPGL_DEVICE_INLINE bool chi_square_thresholded_merge_next(
    EmMixture* M,
    EmStats* S,
    ChiSquareStats* stats,
    float merging_threshold,
    float* out_merge_cost)
{
    const uint32_t K = M->num_components;
    if (K < 2u) return false;

    uint32_t cand_i = 0u, cand_j = 0u;
    float min_cost = 3.402823466e+38f;  /* FLT_MAX */
    bool found = false;

    for (uint32_t i = 0; i + 1u < K; ++i) {
        if (stats->lobes[i].num_samples <= 0.f) continue;
        for (uint32_t j = i + 1u; j < K; ++j) {
            if (stats->lobes[j].num_samples <= 0.f) continue;
            const float cost = calculate_merge_cost(M, i, j);
            if (cost < merging_threshold && cost < min_cost) {
                cand_i = i;
                cand_j = j;
                min_cost = cost;
                found = true;
            }
        }
    }

    if (!found) return false;

    /* Take a snapshot of pre-merge num_components — both the EM and
     * chi-square mergers need it to compute "last" before the mixture
     * merge has shrunk M->num_components. */
    const uint32_t before = K;

    /* 1. Merge the mixture and capture the new merged mean direction +
     *    weight. */
    const MergedLobeInfo info = merge_components_mixture(M, cand_i, cand_j);

    /* 2. Merge the EM sufficient stats (no per-lobe extras needed). */
    if (S) merge_components_em_stats(S, cand_i, cand_j, before);

    /* 3. Merge the chi-square stats using the pre-merge weights +
     *    means + post-merge merged weight/direction. */
    merge_components_chi_square_stats(stats, cand_i, cand_j,
                                      info.weight_i, info.mean_dir_i,
                                      info.weight_j, info.mean_dir_j,
                                      info.weight_k, info.mean_dir_k);

    if (out_merge_cost) *out_merge_cost = min_cost;
    return true;
}

/**
 * Repeatedly call `chi_square_thresholded_merge_next` until no eligible
 * pair is left or the mixture is at its floor. Mirrors CPU
 * `PerformMerging`. Returns the number of merges performed.
 *
 * `min_components` is the floor — once `num_components <= min_components`
 * the loop exits even if more cost-eligible pairs remain. CPU's
 * default uses `VMM::VectorSize` (4 for the Cycles `PGL_DEVICE_TYPE_CPU_4`
 * instantiation) to keep the SIMD layout fully populated; the device
 * doesn't have that SIMD-padding constraint but for parity testing it
 * helps to mirror CPU. Pass 1 if the caller wants merging-to-one
 * allowed.
 */
OPENPGL_DEVICE_INLINE uint32_t chi_square_perform_merging(
    EmMixture* M,
    EmStats* S,
    ChiSquareStats* stats,
    float merging_threshold,
    uint32_t min_components = 1u)
{
    uint32_t merges = 0u;
    while (M->num_components > min_components) {
        float cost = 0.f;
        const bool merged = chi_square_thresholded_merge_next(
            M, S, stats, merging_threshold, &cost);
        if (!merged) break;
        ++merges;
    }
    return merges;
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_CHI_SQUARE_MERGE_H */
